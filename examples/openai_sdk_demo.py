"""Example showing drop-in usage of LLMRouter via standard HTTP or OpenAI SDK clients."""

import httpx


def main() -> None:
    base_url = "http://127.0.0.1:8000/v1"
    headers = {"Authorization": "Bearer sk-demo-local"}

    # 1. Auto-routed simple prompt
    resp = httpx.post(
        f"{base_url}/chat/completions",
        headers=headers,
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "Summarize HTTP 429 Retry-After in one line."}],
        },
        timeout=15.0,
    )
    resp.raise_for_status()
    data = resp.json()
    print("Model selected:", data["model"])
    print("Gateway telemetry:", data["x_gateway"])
    print("Assistant:", data["choices"][0]["message"]["content"])


if __name__ == "__main__":
    main()
