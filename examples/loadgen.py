"""Load generator: mixed-domain traffic to light up the heatmap.

Run the server, open http://localhost:8000, then:

    python examples/loadgen.py --requests 40 --concurrency 8

With --draft auto (default) you can watch the bandit converge: early requests
spread across the pool, later ones concentrate on each domain's best draft.
"""

import argparse
import asyncio
import random

import httpx

PROMPTS = {
    "code": [
        "def binary_search(arr, x): return",
        "class LinkedList: def __init__(self):",
        "import numpy as np\ndef softmax(x): return",
        "SELECT name FROM users WHERE age >",
    ],
    "math": [
        "solve 3 * 14 + 7 = for the unknown",
        "the derivative of the equation is",
        "probability of two dice summing to 7 equals",
    ],
    "science": [
        "the enzyme catalyzes the molecule by",
        "in quantum physics the experiment shows",
        "the protein folds because the neuron",
    ],
    "chat": [
        "hey can you tell me about your day",
        "hello please recommend a good movie",
        "thanks what do you think about music",
    ],
    "general": [
        "the weather tomorrow will likely be",
        "history of the ancient city began",
    ],
}


async def one(client: httpx.AsyncClient, url: str, draft: str, mode: str,
              rng: random.Random):
    domain = rng.choice(list(PROMPTS))
    prompt = rng.choice(PROMPTS[domain])
    chosen_mode = mode if mode != "mixed" else rng.choice(["chain", "chain", "tree"])
    r = await client.post(f"{url}/v1/generate", json={
        "prompt": prompt, "draft": draft, "stream": False,
        "mode": chosen_mode, "priority": rng.choice([0, 0, 0, 1, 5]),
        "max_new_tokens": rng.randint(24, 96),
    }, timeout=120)
    r.raise_for_status()
    s = r.json()
    acc = s["stats"]["acceptance_rate"]
    print(f"{s['domain']:>12} -> {s['draft']:<18} {s['mode']:<6} "
          f"acc={acc:.2f} " if acc is not None else
          f"{s['domain']:>12} -> {s['draft']:<18} {s['mode']:<6} acc=  n/a ",
          end="")
    print(f"{s['stats']['estimated_speedup']}x {s['stats']['generated_tokens']} tok")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--requests", type=int, default=40)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--draft", default="auto")
    ap.add_argument("--mode", default="mixed",
                    choices=["chain", "tree", "mixed"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    sem = asyncio.Semaphore(args.concurrency)

    async with httpx.AsyncClient() as client:
        async def bounded():
            async with sem:
                await one(client, args.url, args.draft, args.mode, rng)
        await asyncio.gather(*[bounded() for _ in range(args.requests)])


if __name__ == "__main__":
    asyncio.run(main())
