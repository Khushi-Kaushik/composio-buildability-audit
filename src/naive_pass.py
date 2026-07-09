"""
STEP 3a: THE "NAIVE" BASELINE PASS.

This deliberately does NOT use tools -- it just asks the model to answer
from memory alone. This is your "before" number: how accurate is the
model's answer WITHOUT search/verification?

We run this on a random SAMPLE (not all 100) because its only purpose is
comparison -- you'll hand-check this same sample against real docs later
in verify_sample.py, and compare naive vs tool-grounded accuracy.

Usage:
    python3 src/naive_pass.py --sample-size 20
"""

import os
import json
import random
import argparse
from dotenv import load_dotenv

load_dotenv()

from openai import OpenAI

GROQ_API_KEY = os.environ["GROQ_API_KEY"]
APPS_FILE = "data/apps.json"
SAMPLE_FILE = "output/verification_sample_ids.json"  # so both passes use the SAME sample
NAIVE_OUTPUT_FILE = "output/naive_pass_results.jsonl"

# These are apps likely to be genuinely gated/undocumented -- force them
# into the verification sample so we're not only proving the agent is
# good at the easy, well-known apps.
FORCE_INCLUDE_APPS = {"Waterfall.io", "fanbasis", "PitchBook", "DealCloud", "Paygent Connect"}

MODEL = "llama-3.1-8b-instant"  # switched from 70b: separate daily quota, 5x bigger budget

NAIVE_PROMPT = """
Answer from your own knowledge only. Do not say you can't -- give your best
answer based on what you already know about this product.

App: {app}
Category: {category}

Respond with ONLY a single JSON object (no markdown fences, no commentary):

{{
  "app": "{app}",
  "auth_methods": ["OAuth2" | "API key" | "Basic" | "token" | "other", ...],
  "self_serve": "self-serve-free" | "self-serve-trial" | "paid-plan-gated" | "admin-approval-gated" | "partner-gated" | "unknown",
  "buildability_verdict": "buildable-today" | "buildable-with-friction" | "blocked"
}}
"""


def pick_stratified_sample(apps, sample_size):
    """Pick a sample spread across categories (not just the first N apps),
    so verification covers easy AND obscure apps fairly."""
    by_category = {}
    for a in apps:
        by_category.setdefault(a["category"], []).append(a)

    categories = list(by_category.keys())
    random.shuffle(categories)
    for cat in categories:
        random.shuffle(by_category[cat])

    sample = []
    i = 0
    while len(sample) < sample_size:
        cat = categories[i % len(categories)]
        pool = by_category[cat]
        if pool:
            sample.append(pool.pop())
        i += 1
        if all(len(v) == 0 for v in by_category.values()):
            break
    return sample


def extract_json(text):
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    return json.loads(text.strip())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-size", type=int, default=20)
    args = parser.parse_args()

    with open(APPS_FILE) as f:
        apps = json.load(f)

    # Reuse the same sample if it already exists (so naive + grounded +
    # hand-check all refer to the exact same apps)
    if os.path.exists(SAMPLE_FILE):
        with open(SAMPLE_FILE) as f:
            sample_ids = json.load(f)
        sample = [a for a in apps if a["id"] in sample_ids]
        print(f"Reusing existing sample of {len(sample)} apps from {SAMPLE_FILE}")
    else:
        sample = pick_stratified_sample(apps, args.sample_size)

        # Force-include known-hard apps if they weren't already picked
        sample_names = {a["app"] for a in sample}
        for app_row in apps:
            if app_row["app"] in FORCE_INCLUDE_APPS and app_row["app"] not in sample_names:
                sample.append(app_row)
                sample_names.add(app_row["app"])

        os.makedirs("output", exist_ok=True)
        with open(SAMPLE_FILE, "w") as f:
            json.dump([a["id"] for a in sample], f)
        print(f"Picked new stratified sample of {len(sample)} apps (incl. forced hard cases), saved to {SAMPLE_FILE}")

    client = OpenAI(api_key=GROQ_API_KEY, base_url="https://api.groq.com/openai/v1")

    with open(NAIVE_OUTPUT_FILE, "w") as out:
        for i, app_row in enumerate(sample, 1):
            print(f"[{i}/{len(sample)}] Naive (no-tools) answer for: {app_row['app']}")
            prompt = NAIVE_PROMPT.format(app=app_row["app"], category=app_row["category"])
            response = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                # NOTE: no `tools` argument at all -- this is the point.
            )
            try:
                parsed = extract_json(response.choices[0].message.content)
                parsed["_app_id"] = app_row["id"]
                out.write(json.dumps(parsed) + "\n")
            except json.JSONDecodeError:
                print(f"    -> couldn't parse JSON, skipping")

    print(f"\nDone. Naive baseline saved to {NAIVE_OUTPUT_FILE}")
    print(f"Sample app IDs saved to {SAMPLE_FILE} -- verify_sample.py will use the same ones.")


if __name__ == "__main__":
    main()
