import asyncio
import json
import logging
from typing import Any, AsyncGenerator
import openai
from openai import AsyncOpenAI
import httpx
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type

from app.config import settings
from app.core.errors import LLMUnavailableError
from app.core.cache import cache, generate_cache_key

logger = logging.getLogger(__name__)

llm_telemetry = []

# Lỗi tạm thời (transient) nên retry với exponential backoff trước khi fallback.
TRANSIENT_LLM_ERRORS = (
    httpx.RequestError,
    httpx.HTTPStatusError,
    openai.APIConnectionError,
    openai.InternalServerError,
    openai.RateLimitError,
)


def _is_placeholder_key(key: str | None) -> bool:
    """True nếu API key là rỗng hoặc giá trị placeholder mặc định (chưa cấu hình)."""
    if not key:
        return True
    normalized = key.strip().lower()
    return normalized in {"", "dummy", "dummy_key", "changeme"} or normalized.startswith("dummy")


def _is_openai_model(model: str) -> bool:
    m = (model or "").strip().lower()
    return m.startswith(("gpt-", "o1", "o3", "o4", "chatgpt-"))


def _uses_max_completion_tokens(model: str) -> bool:
    m = (model or "").strip().lower()
    return m.startswith(("gpt-5", "o1", "o3", "o4"))


class LLMClient:
    def __init__(self):
        self.openai_client = AsyncOpenAI(
            api_key=settings.OPENAI_API_KEY or "dummy_key",
            base_url=settings.OPENAI_BASE_URL,
        )
        self.groq_client = AsyncOpenAI(
            api_key=settings.GROQ_API_KEY or "dummy_key",
            base_url="https://api.groq.com/openai/v1",
        )
        self.gemini_client = AsyncOpenAI(
            api_key=settings.GEMINI_API_KEY or "dummy_key",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        )
        self.semaphore = asyncio.Semaphore(settings.LLM_CONCURRENCY)

    def get_primary_client(self, model: str | None = None) -> tuple[AsyncOpenAI, str]:
        target_model = model or settings.MODEL_MAIN
        if _is_openai_model(target_model) or not _is_placeholder_key(settings.OPENAI_API_KEY):
            return self.openai_client, "OpenAI"
        return self.groq_client, "Groq"

    @retry(
        wait=wait_exponential(multiplier=1, min=2, max=30),
        stop=stop_after_attempt(4),
        retry=retry_if_exception_type(TRANSIENT_LLM_ERRORS),
        reraise=True,
    )
    async def _call_provider(self, client: AsyncOpenAI, model: str, prompt: str, json_mode: bool) -> tuple[str, str]:
        import time
        t_call_start = time.perf_counter()
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        from app.core.rate_limiter import token_limiter
        estimated_output = getattr(settings, "MAX_CONCEPTS_PER_GROUP", 15) * 60
        estimated_tokens = (len(prompt) // 4) + estimated_output

        if _uses_max_completion_tokens(model):
            kwargs["max_completion_tokens"] = max(estimated_output, 4096)
        else:
            kwargs["max_tokens"] = estimated_output

        await token_limiter.wait_and_deduct(estimated_tokens)

        rate_limit_429 = 0
        try:
            raw_response = await client.chat.completions.with_raw_response.create(**kwargs)
            headers = raw_response.headers
            await token_limiter.update_from_headers(headers)
        except openai.BadRequestError as bad_req_err:
            err_msg = str(bad_req_err).lower()
            retried = False
            if "temperature" in err_msg and "temperature" in kwargs:
                kwargs.pop("temperature", None)
                retried = True
            if "max_completion_tokens" in err_msg and "max_tokens" in kwargs:
                kwargs["max_completion_tokens"] = max(kwargs.pop("max_tokens"), 4096)
                retried = True
            if retried:
                raw_response = await client.chat.completions.with_raw_response.create(**kwargs)
                headers = raw_response.headers
                await token_limiter.update_from_headers(headers)
            else:
                await token_limiter.refund(estimated_tokens)
                raise bad_req_err
        except Exception as e:
            if hasattr(e, "response") and e.response:
                retry_after = e.response.headers.get("retry-after")
                if retry_after:
                    rate_limit_429 += 1
                    print(f"[RateLimit] 429 Too Many Requests. Retry-After: {retry_after}s. Đợi...")
                    await asyncio.sleep(float(retry_after))
                    return await self._call_provider(client, model, prompt, json_mode)
            await token_limiter.refund(estimated_tokens)
            raise e

        parsed = raw_response.parse()
        choice = parsed.choices[0]
        content = choice.message.content or ""
        finish_reason = getattr(choice, "finish_reason", "unknown")
        usage = getattr(parsed, "usage", None)

        actual_total = estimated_tokens
        prompt_tokens = 0
        completion_tokens = 0
        if usage:
            actual_total = getattr(usage, "total_tokens", estimated_tokens)
            prompt_tokens = getattr(usage, "prompt_tokens", 0)
            completion_tokens = getattr(usage, "completion_tokens", 0)
            diff = estimated_tokens - actual_total
            print(f"[TokenLog] Est: {estimated_tokens} | Actual: {actual_total} (P: {prompt_tokens}, C: {completion_tokens}) | Diff: {diff}")
            if diff > 0:
                await token_limiter.refund(diff)

        call_duration = time.perf_counter() - t_call_start
        llm_telemetry.append({
            "model": model,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": actual_total,
            "finish_reason": finish_reason,
            "duration_s": call_duration,
            "is_429": rate_limit_429 > 0,
        })

        # Strip Qwen <think>
        if json_mode and "<think>" in content:
            import re
            content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL)
            content = content.strip()
            start = content.find("{")
            end = content.rfind("}")
            if start != -1 and end != -1 and end >= start:
                content = content[start : end + 1]

        return content, model

    async def generate(self, prompt: str, prompt_version: str, input_data: Any, json_mode: bool = False) -> dict | str:
        # Check cache for main model first
        cache_key_main = generate_cache_key(settings.MODEL_MAIN, prompt_version, input_data)
        if cache_key_main in cache:
            return cache[cache_key_main]

        # Check cache for fallback model
        cache_key_fallback = generate_cache_key(settings.MODEL_FALLBACK, prompt_version, input_data)
        if cache_key_fallback in cache:
            return cache[cache_key_fallback]

        primary_client, provider_name = self.get_primary_client(settings.MODEL_MAIN)

        async with self.semaphore:
            content = None
            used_model = None
            try:
                content, used_model = await self._call_provider(
                    primary_client, settings.MODEL_MAIN, prompt, json_mode
                )
            except Exception as e:
                logger.warning(f"{provider_name} ({settings.MODEL_MAIN}) failed: {e}.")
                if _is_placeholder_key(settings.GEMINI_API_KEY):
                    logger.error(
                        "Gemini fallback bị bỏ qua vì GEMINI_API_KEY chưa được cấu hình "
                        "(đang là placeholder). Hãy kiểm tra OPENAI_API_KEY / GROQ_API_KEY trong .env."
                    )
                    raise LLMUnavailableError(
                        f"Primary LLM ({settings.MODEL_MAIN} qua {provider_name}) failed và GEMINI_API_KEY "
                        f"chưa được cấu hình nên không có fallback. Lỗi gốc: {e}"
                    ) from e
                try:
                    content, used_model = await self._call_provider(
                        self.gemini_client, settings.MODEL_FALLBACK, prompt, json_mode
                    )
                except Exception as e2:
                    logger.error(f"Gemini also failed: {e2}")
                    raise LLMUnavailableError("Both primary and fallback LLMs failed.") from e2

            # Parse JSON safely if json_mode
            if json_mode:
                try:
                    parsed_content = json.loads(content)
                    if not isinstance(parsed_content, dict):
                        parsed_content = {"result": parsed_content}
                except json.JSONDecodeError:
                    parsed_content = {"result": content, "error": "Invalid JSON"}

                cache_key = generate_cache_key(used_model, prompt_version, input_data)
                cache.set(cache_key, parsed_content)
                return parsed_content

            cache_key = generate_cache_key(used_model, prompt_version, input_data)
            cache.set(cache_key, content)
            return content

    async def generate_stream(self, prompt: str, priority: bool = True) -> AsyncGenerator[str, None]:
        from app.core.rate_limiter import token_limiter
        estimated_output = 600
        estimated_tokens = (len(prompt) // 4) + estimated_output
        await token_limiter.wait_and_deduct(estimated_tokens, priority=priority)

        primary_client, provider_name = self.get_primary_client(settings.MODEL_MAIN)
        stream_kwargs: dict[str, Any] = {
            "model": settings.MODEL_MAIN,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
        }
        if not _uses_max_completion_tokens(settings.MODEL_MAIN):
            stream_kwargs["temperature"] = 0.0

        try:
            stream = await asyncio.wait_for(
                primary_client.chat.completions.create(**stream_kwargs),
                timeout=settings.STREAM_FIRST_TOKEN_TIMEOUT,
            )
            first_chunk = await stream.__anext__()
        except (asyncio.TimeoutError, Exception) as e:
            if isinstance(e, StopAsyncIteration):
                return
            logger.warning(f"{provider_name} stream failed before first token: {e}.")

            if _is_placeholder_key(settings.GEMINI_API_KEY):
                logger.error(
                    "Gemini stream fallback bị bỏ qua vì GEMINI_API_KEY chưa được cấu hình."
                )
                yield (
                    "\n\n[ERROR: LLM không khả dụng — lỗi từ "
                    f"{settings.MODEL_MAIN}: {str(e)}. "
                    "GEMINI_API_KEY chưa được cấu hình nên không có fallback.]"
                )
                return
            try:
                stream = await self.gemini_client.chat.completions.create(
                    model=settings.MODEL_FALLBACK,
                    messages=[{"role": "user", "content": prompt}],
                    stream=True,
                    temperature=0.0,
                )
                async for chunk in stream:
                    if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                        yield chunk.choices[0].delta.content
                return
            except Exception as e2:
                logger.error(f"Gemini stream also failed: {e2}")
                yield f"\n\n[ERROR: Stream interrupted - {str(e2)}]"
                return

        try:
            if first_chunk.choices and first_chunk.choices[0].delta and first_chunk.choices[0].delta.content:
                yield first_chunk.choices[0].delta.content

            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except Exception as e:
            logger.error(f"{provider_name} stream interrupted mid-stream: {e}")
            yield f"\n\n[ERROR: Stream interrupted - {str(e)}]"


llm_client = LLMClient()
