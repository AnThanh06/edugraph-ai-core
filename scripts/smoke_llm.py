import asyncio
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.core.llm import llm_client, _uses_max_completion_tokens
from app.config import settings


async def test_primary_model(model_name: str):
    client, provider_name = llm_client.get_primary_client(model_name)
    print(f"\n--- Testing Primary Model: {model_name} (Provider: {provider_name}) ---")
    try:
        kwargs = {
            "model": model_name,
            "messages": [{"role": "user", "content": "Say 'hello world' in lowercase."}],
        }
        if not _uses_max_completion_tokens(model_name):
            kwargs["temperature"] = 0.0

        response = await client.chat.completions.create(**kwargs)
        print(f"[OK] Text response: {response.choices[0].message.content.strip()}")

        json_kwargs = {
            "model": model_name,
            "messages": [{"role": "user", "content": "Return a JSON object with key 'message' and value 'hello'."}],
            "response_format": {"type": "json_object"},
        }
        if not _uses_max_completion_tokens(model_name):
            json_kwargs["temperature"] = 0.0

        response_json = await client.chat.completions.create(**json_kwargs)
        content_json = response_json.choices[0].message.content.strip()
        print(f"[OK] JSON response: {content_json}")
    except Exception as e:
        print(f"[FAILED] Error calling {model_name} ({provider_name}): {e.__class__.__name__}: {e}")


async def main():
    print("Testing LLM connections...")
    print(f"MODEL_MAIN = {settings.MODEL_MAIN}")
    print(f"OPENAI_API_KEY configured = {bool(settings.OPENAI_API_KEY and settings.OPENAI_API_KEY.strip())}")

    await test_primary_model(settings.MODEL_MAIN)

    print("\nTesting unified LLMClient.generate()...")
    try:
        res = await llm_client.generate(
            "Return a JSON object with key 'status' and value 'ok'.",
            "smoke_v1",
            {"smoke_test": settings.MODEL_MAIN},
            json_mode=True,
        )
        print(f"[OK] Unified generate() JSON: {res}")
    except Exception as e:
        print(f"[ERROR] Unified generate() failed: {e}")


if __name__ == "__main__":
    asyncio.run(main())
