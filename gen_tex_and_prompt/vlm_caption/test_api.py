#!/usr/bin/env python3
"""Send one small Responses API request using the local .env configuration."""

import json
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def main() -> int:
    env = {}
    for line in Path(__file__).with_name(".env").read_text().splitlines():
        if line.strip() and not line.lstrip().startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            env[key.strip()] = value.strip().strip("\"'")

    api_key = env.get("API_KEY") or env.get("OPENAI_API_KEY")
    base_url = env.get("URL") or env.get("OPENAI_BASE_URL")
    model = env.get("MODEL") or env.get("OPENAI_MODEL") or "gpt-5.5"
    if not api_key or not base_url:
        print("FAIL: .env must contain API_KEY and URL.")
        return 1

    payload = {
        "model": model,
        "reasoning": {"effort": "low"},
        "store": False,
        "max_output_tokens": 256,
        "input": "Reply with exactly OK.",
    }
    request = Request(
        base_url.rstrip("/") + "/responses",
        data=json.dumps(payload).encode(),
        headers={
            "Authorization": "Bearer " + api_key,
            "Content-Type": "application/json",
        },
        method="POST",
    )
    started = time.monotonic()
    print(f"Testing Responses API; model={model}; timeout=60s", flush=True)
    try:
        with urlopen(request, timeout=60) as response:
            result = json.load(response)
        output = " ".join(
            content.get("text", "")
            for item in result.get("output", [])
            for content in item.get("content", [])
            if content.get("type") == "output_text"
        )
        if not output.strip():
            print(f"FAIL: no text returned; status={result.get('status')}")
            return 1
        print(f"PASS: {time.monotonic() - started:.1f}s; response={output.replace(api_key, '[REDACTED]')[:200]}")
        return 0
    except HTTPError as exc:
        detail = exc.read().decode(errors="replace").replace(api_key, "[REDACTED]")
        print(f"FAIL: HTTP {exc.code}; {detail[:1000]}")
    except (URLError, TimeoutError, ValueError) as exc:
        print(f"FAIL: {type(exc).__name__}: {str(exc).replace(api_key, '[REDACTED]')}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
