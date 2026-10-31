"""Compare greedy completions across interleaved requests to an idle local server."""
import argparse
import json
from urllib.request import Request, urlopen


PROMPTS = (
    "Write a Python function to reverse a string.",
    "Repeat this exact line six times.\n"
    + "The smooth blue stone rested beside the river under the tall pine trees.\n" * 3,
    "Explain in one sentence why water freezes.",
)


def complete(port, prompt):
    body = dict(prompt=prompt, temperature=0, seed=31, n_predict=64,
                cache_prompt=False, return_tokens=True)
    req = Request(f"http://127.0.0.1:{port}/completion", json.dumps(body).encode(),
                  {"Content-Type": "application/json"})
    with urlopen(req, timeout=120) as response:
        data = json.load(response)
    if data["tokens_predicted"] < 1 or not data.get("tokens"):
        raise ValueError("Expected generated token IDs from /completion")
    return data["tokens"], data["content"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    baseline = [complete(args.port, p) for p in PROMPTS]
    for run in (2, 3):
        for number, prompt in enumerate(PROMPTS, 1):
            if complete(args.port, prompt) != baseline[number - 1]:
                raise SystemExit(f"Mismatch on pass {run}, prompt {number}")
    print("PASS: three uncached passes matched on token IDs and text")


if __name__ == "__main__":
    main()
