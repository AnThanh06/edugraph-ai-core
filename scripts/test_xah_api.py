import argparse
import json
import os
import sys
import time
from typing import Any

from dotenv import load_dotenv
import httpx

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
load_dotenv()

from app.concept_extraction.mention_scanner import verify_and_map_evidence


SAMPLE_ML_CHUNK = (
    "In supervised learning, we are given a training data set with labeled examples. "
    "Linear regression predicts a continuous output by minimizing a squared error loss function, "
    "often optimized using gradient descent with a chosen learning rate. "
    "When the model fits the training data too closely and fails to generalize to unseen test data, "
    "this problem is called overfitting, which can be mitigated using regularization."
)


class XahApiTester:
    """Test OpenAI-compatible chat completions endpoints (e.g., api.xah.io) for extraction readiness."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.xah.io/v1",
        model: str = "dungcsnd113/DeepSeek-V4.1-Flash-1017",
        timeout: float = 120.0,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("API key is required. Pass --api-key or set XAH_API_KEY.")
        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def post_chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 4096,
        json_mode: bool = False,
    ) -> dict[str, Any]:
        """Send one chat completion request and return status, parsed text, usage, and latency."""
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        t0 = time.perf_counter()
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(url, headers=headers, json=payload)
        elapsed_s = time.perf_counter() - t0

        result: dict[str, Any] = {
            "status_code": resp.status_code,
            "elapsed_s": round(elapsed_s, 3),
            "raw_text": resp.text,
            "content": "",
            "finish_reason": None,
            "usage": {},
            "output_tok_per_s": None,
        }

        if resp.status_code != 200:
            return result

        data = resp.json()
        choices = data.get("choices") or []
        if choices:
            msg = choices[0].get("message") or {}
            result["content"] = (msg.get("content") or "").strip()
            result["finish_reason"] = choices[0].get("finish_reason")

        usage = data.get("usage") or {}
        result["usage"] = usage
        comp_tokens = usage.get("completion_tokens")
        if isinstance(comp_tokens, (int, float)) and elapsed_s > 0:
            result["output_tok_per_s"] = round(comp_tokens / elapsed_s, 2)

        return result

    def test_basic_chat(self) -> bool:
        """Verify basic connectivity and response latency."""
        print("\n=== [1/3] Basic Chat Test ===")
        res = self.post_chat(
            messages=[{"role": "user", "content": "Xin chào, bạn là ai?"}],
            max_tokens=512,
        )
        print(f"HTTP {res['status_code']} | {res['elapsed_s']}s | usage={res['usage']} | tok/s={res['output_tok_per_s']}")
        if res["status_code"] != 200:
            print(f"[FAIL] Body: {res['raw_text'][:500]}")
            return False
        print(f"[OK] Reply: {res['content'][:300]}")
        return True

    def test_json_mode(self) -> bool:
        """Verify response_format={'type': 'json_object'} support without markdown wrapping."""
        print("\n=== [2/3] JSON Mode Test ===")
        res = self.post_chat(
            messages=[
                {
                    "role": "user",
                    "content": 'Return a JSON object with keys "status" ("ok") and "items" (["a", "b"]).',
                }
            ],
            max_tokens=256,
            json_mode=True,
        )
        print(f"HTTP {res['status_code']} | {res['elapsed_s']}s | finish={res['finish_reason']} | usage={res['usage']}")
        if res["status_code"] != 200:
            print(f"[FAIL] json_mode rejected. Body: {res['raw_text'][:500]}")
            return False
        try:
            parsed = json.loads(res["content"])
            print(f"[OK] Valid JSON parsed: {parsed}")
            return isinstance(parsed, dict)
        except json.JSONDecodeError as err:
            print(f"[FAIL] Invalid JSON returned ({err}): {res['content'][:400]}")
            return False

    def test_concept_extraction(self) -> bool:
        """Run prompts/concept_filter.txt (llm_only style) and check Verbatim Gate survival."""
        print("\n=== [3/3] Mini Concept Extraction (llm_only + Verbatim Gate) ===")
        prompt_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "prompts",
            "concept_filter.txt",
        )
        with open(prompt_path, "r", encoding="utf-8") as f:
            lines = f.read().splitlines()
        template = "\n".join(line for line in lines if not line.startswith("PROMPT_VERSION="))
        prompt = template.replace("<<TEXT>>", f"[CHUNK 1]\n{SAMPLE_ML_CHUNK}").replace("<<CANDIDATES>>", "")

        res = self.post_chat(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=4096,
            json_mode=True,
        )
        print(
            f"HTTP {res['status_code']} | {res['elapsed_s']}s | finish={res['finish_reason']} "
            f"| usage={res['usage']} | tok/s={res['output_tok_per_s']}"
        )
        if res["status_code"] != 200:
            print(f"[FAIL] Body: {res['raw_text'][:500]}")
            return False

        try:
            data = json.loads(res["content"])
        except json.JSONDecodeError as err:
            print(f"[FAIL] Invalid JSON ({err}): {res['content'][:500]}")
            return False

        concepts = data.get("concepts") if isinstance(data, dict) else None
        if not isinstance(concepts, list):
            print(f"[FAIL] Missing 'concepts' list in JSON: {data}")
            return False

        kept, dropped = [], []
        for item in concepts:
            ev = (item.get("evidence") or "").strip() if isinstance(item, dict) else ""
            chunk_idx = (item.get("chunk", 1) - 1) if isinstance(item, dict) else 0
            mapped = verify_and_map_evidence([SAMPLE_ML_CHUNK], ev, chunk_idx) if ev else None
            if mapped:
                kept.append(item.get("canonical"))
            else:
                dropped.append((item.get("canonical") if isinstance(item, dict) else item, ev))

        print(f"[OK] Returned={len(concepts)} | Passed Verbatim Gate={len(kept)} | Dropped={len(dropped)}")
        print(f"     Kept concepts: {kept}")
        if dropped:
            print(f"     Dropped sample: {dropped[:3]}")
        return len(kept) > 0

    def run_all(self) -> bool:
        """Execute all API readiness checks."""
        print(f"Testing endpoint={self.base_url}/chat/completions | model={self.model}")
        ok1 = self.test_basic_chat()
        ok2 = self.test_json_mode()
        ok3 = self.test_concept_extraction()
        overall = ok1 and ok2 and ok3
        print(f"\n=== SUMMARY: {'ALL PASSED' if overall else 'SOME CHECKS FAILED'} ===")
        return overall


def main() -> None:
    parser = argparse.ArgumentParser(description="Test OpenAI-compatible API endpoint with XahApiTester.")
    parser.add_argument(
        "--api-key",
        default=os.getenv("XAH_API_KEY", ""),
        help="API key (mặc định đọc XAH_API_KEY từ .env).",
    )
    parser.add_argument(
        "--base-url",
        default=os.getenv("XAH_BASE_URL", "https://api.xah.io/v1"),
        help="Base URL của API (mặc định đọc XAH_BASE_URL từ .env).",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("XAH_MODEL", "dungcsnd113/DeepSeek-V4.1-Flash-1017"),
        help="Tên model cần test (mặc định đọc XAH_MODEL từ .env).",
    )
    parser.add_argument("--timeout", type=float, default=120.0, help="HTTP timeout (giây)")
    args = parser.parse_args()

    tester = XahApiTester(
        api_key=args.api_key,
        base_url=args.base_url,
        model=args.model,
        timeout=args.timeout,
    )
    success = tester.run_all()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
