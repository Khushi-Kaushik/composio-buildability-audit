"""
STEP 2: THE REAL RESEARCH AGENT.

For each app in data/apps.json, this:
  1. Gives Gemini access to Composio's built-in web-search tool
  2. Lets Gemini search + read real pages to answer our research questions
  3. Forces the final answer into a strict JSON schema
  4. Saves each result immediately to output/results.jsonl (one line per app)

Resumable: if it crashes or you stop it halfway, just run it again —
it skips apps that are already in output/results.jsonl.

Usage:
    python3 src/research_agent.py            # runs all 100
    python3 src/research_agent.py --limit 5   # test on just the first 5 apps
"""

import os
import sys
import json
import time
import argparse
from dotenv import load_dotenv

load_dotenv()

from composio import Composio
from composio_google import GoogleProvider
from google import genai
from google.genai import types
from google.genai.errors import ClientError, ServerError

COMPOSIO_API_KEY = os.environ["COMPOSIO_API_KEY"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
USER_ID = "app_research_pipeline"

APPS_FILE = "data/apps.json"
OUTPUT_FILE = "output/results.jsonl"
ERRORS_FILE = "output/errors.log"

MODEL = "gemini-2.5-flash"  # flash has a much higher free daily quota than pro
SECONDS_BETWEEN_APPS = 6     # stay comfortably under free-tier rate limits
MAX_RETRIES = 5

SCHEMA_INSTRUCTIONS = """
You are a research analyst. Research the software product below and answer
using the Composio web search tool as many times as needed to find the
REAL, CURRENT developer documentation. Do not guess — search and read the
actual docs pages before answering.

App: {app}
Category: {category}
Hint: {hint}

Once you are confident in your findings, respond with ONLY a single JSON
object (no markdown fences, no extra commentary, nothing before or after
the JSON) with exactly these fields:

{{
  "app": "{app}",
  "category": "{category}",
  "one_liner": "<what the product does, one sentence>",
  "auth_methods": ["OAuth2" | "API key" | "Basic" | "token" | "other", ...],
  "self_serve": "self-serve-free" | "self-serve-trial" | "paid-plan-gated" | "admin-approval-gated" | "partner-gated" | "unknown",
  "api_surface": "<short description: REST/GraphQL, how broad, roughly how many endpoints/resources>",
  "has_mcp": true | false,
  "buildability_verdict": "buildable-today" | "buildable-with-friction" | "blocked",
  "blocker": "<short reason, or null if not blocked>",
  "evidence_url": "<the actual docs URL you read>",
  "confidence": "high" | "medium" | "low"
}}

If you could not find public docs at all, still return the JSON with
"buildability_verdict": "blocked", a clear "blocker" explaining what you
tried, "confidence": "low", and evidence_url set to the best URL you found
(e.g. the marketing site) even if it wasn't the docs themselves.
"""


def load_apps():
    with open(APPS_FILE) as f:
        return json.load(f)


def already_done_ids():
    if not os.path.exists(OUTPUT_FILE):
        return set()
    ids = set()
    with open(OUTPUT_FILE) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                ids.add(row.get("_app_id"))
            except json.JSONDecodeError:
                pass
    return ids


def extract_json(text):
    """Strip markdown fences if the model added them anyway, then parse."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    return json.loads(text.strip())


def run_agent_for_app(composio, tools, client, app_row):
    """Runs the search -> read -> extract loop for a single app, with retries."""
    prompt = SCHEMA_INSTRUCTIONS.format(
        app=app_row["app"], category=app_row["category"], hint=app_row["hint"]
    )
    config = types.GenerateContentConfig(tools=tools)

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            chat = client.chats.create(model=MODEL, config=config)
            response = chat.send_message(prompt)

            # Agentic loop: keep executing tool calls until Gemini answers with text
            tool_calls_made = 0
            while response.function_calls:
                parts = []
                for fc in response.function_calls:
                    result = composio.provider.execute_tool_call(
                        user_id=USER_ID, function_call=fc
                    )
                    parts.append(types.Part.from_function_response(name=fc.name, response=result))
                    tool_calls_made += 1
                response = chat.send_message(parts)

            parsed = extract_json(response.text)
            parsed["_app_id"] = app_row["id"]
            parsed["_tool_calls_made"] = tool_calls_made
            return parsed

        except (ClientError, ServerError) as e:
            wait = min(60, 5 * attempt)
            print(f"    [retry {attempt}/{MAX_RETRIES}] API error: {e}. Waiting {wait}s...")
            time.sleep(wait)
        except json.JSONDecodeError as e:
            # Model didn't return clean JSON — log it and give up on this app for now
            with open(ERRORS_FILE, "a") as ef:
                ef.write(f"App {app_row['app']}: JSON parse failed: {e}\nRaw text: {response.text}\n---\n")
            return None

    return None  # exhausted retries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N apps (for testing)")
    args = parser.parse_args()

    os.makedirs("output", exist_ok=True)

    apps = load_apps()
    if args.limit:
        apps = apps[: args.limit]

    done_ids = already_done_ids()
    remaining = [a for a in apps if a["id"] not in done_ids]

    print(f"Total apps in this run: {len(apps)}")
    print(f"Already done (resuming): {len(done_ids)}")
    print(f"Remaining to process: {len(remaining)}\n")

    composio = Composio(api_key=COMPOSIO_API_KEY, provider=GoogleProvider())
    tools = composio.tools.get(user_id=USER_ID, toolkits=["COMPOSIO_SEARCH"])
    client = genai.Client(api_key=GEMINI_API_KEY)

    for i, app_row in enumerate(remaining, 1):
        print(f"[{i}/{len(remaining)}] Researching: {app_row['app']} ({app_row['category']})")
        result = run_agent_for_app(composio, tools, client, app_row)

        if result:
            with open(OUTPUT_FILE, "a") as f:
                f.write(json.dumps(result) + "\n")
            print(f"    -> Saved. Verdict: {result.get('buildability_verdict')}, "
                  f"confidence: {result.get('confidence')}")
        else:
            print(f"    -> FAILED after retries. See {ERRORS_FILE}")

        time.sleep(SECONDS_BETWEEN_APPS)

    print(f"\nDone. Results in {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
