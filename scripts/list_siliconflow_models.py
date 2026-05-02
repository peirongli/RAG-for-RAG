#!/usr/bin/env python3
"""List available models from SiliconFlow (OpenAI-compatible)."""

from __future__ import annotations

import argparse
import json
import os
import urllib.request


def main() -> None:
    parser = argparse.ArgumentParser(description="List SiliconFlow models")
    parser.add_argument("--base-url", default=os.environ.get("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1"))
    parser.add_argument("--api-key", default=os.environ.get("SILICONFLOW_API_KEY"))
    args = parser.parse_args()

    api_key = args.api_key
    if not api_key:
        raise SystemExit("Set SILICONFLOW_API_KEY or pass --api-key")

    url = args.base_url.rstrip("/") + "/models"
    req = urllib.request.Request(
        url,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="GET",
    )

    with urllib.request.urlopen(req, timeout=60) as resp:
        body = resp.read().decode("utf-8", errors="ignore")

    obj = json.loads(body)
    data = obj.get("data", [])
    for m in data:
        mid = m.get("id")
        if not mid:
            continue
        print(mid)


if __name__ == "__main__":
    main()
