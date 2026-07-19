"""Minimal client: stream a generation and print per-step acceptance.

    python examples/client.py "def fib(n): return" --draft auto
"""

import argparse
import json

import httpx


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--draft", default="auto")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    args = ap.parse_args()

    with httpx.stream("POST", f"{args.url}/v1/generate", json={
        "prompt": args.prompt, "draft": args.draft,
        "max_new_tokens": args.max_new_tokens, "stream": True,
    }, timeout=60) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith("data: "):
                continue
            ev = json.loads(line[len("data: "):])
            if ev.get("type") == "token":
                print(ev["text"], end=" ", flush=True)
            elif ev.get("type") == "scheduled":
                print(f"[scheduler chose {ev['chosen']} for domain={ev['domain']}]")
            elif ev.get("type") == "done":
                s = ev["stats"]
                print(f"\n-- {s['generated_tokens']} tokens, "
                      f"acceptance {s['acceptance_rate']:.2f}, "
                      f"{s['tokens_per_s']} tok/s via {s['draft']}")


if __name__ == "__main__":
    main()
