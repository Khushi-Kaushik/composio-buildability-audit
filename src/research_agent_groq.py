"""
STEP 2: THE REAL RESEARCH AGENT (Groq version).

Same design as the Gemini version you already validated, ported to Groq's
free, high-quota API:
  1. Gives the model access to Composio's built-in web-search tool
  2. FORCES a tool call on turn 1 (tool_choice="required") -- models will
     otherwise often just answer from memory, which defeats the point of
     this assignment ("do not guess -- verify"). We don't trust wording
     alone; we enforce it in code and refuse to save memory-only answers.
  3. Lets the model keep searching / reading real pages as needed
  4. Forces the final answer into a strict JSON schema
  5. Saves each result immediately to output/results.jsonl (resumable)

Usage:
    python3 src/research_agent_groq.py             # runs all 100
    python3 src/research_agent_groq.py --limit 5    # test on first 5 apps
"""

import os
import json
import time
import argparse
from dotenv import load_dotenv

load_dotenv()

from composio import Composio
from openai import OpenAI, APIError, RateLimitError

COMPOSIO_API_KEY = os.environ["COMPOSIO_API_KEY"]
GROQ_API_KEY = os.environ["GROQ_API_KEY"]
USER_ID = "app_research_pipeline"

APPS_FILE = "data/apps.json"
OUTPUT_FILE = "output/results.jsonl"
ERRORS_FILE = "output/errors.log"

# llama-3.3-70b-versatile: better instruction-following/JSON quality,
# 1,000 requests/day free. If you burn through that, switch MODEL to
# "llama-3.1-8b-instant" (14,400 requests/day, slightly lower quality).
# llama-3.1-8b-instant: switched from 70b-versatile after hitting its
# 100k-tokens/day cap. 8b-instant is a SEPARATE model with its own quota
# (~500k tokens/day, 14,400 requests/day) -- untouched so far. Slightly
# lower reasoning quality, but our forced-tool-call + strict-JSON-schema
# design constrains it enough that this is an acceptable tradeoff under
# time pressure, and it's the honest kind of pipeline adjustment worth
# noting in the README/case study.
MODEL = "llama-3.1-8b-instant"

SECONDS_BETWEEN_APPS = 3   # Groq's free tier allows 30 requests/min, be polite anyway
MAX_RETRIES = 5
MAX_SEARCH_TURNS = 6


class NoToolCallError(Exception):
    """Raised when the model never called the search tool -- we refuse to
    trust a memory-only answer, even if it looks plausible."""
    pass


SCHEMA_INSTRUCTIONS = """
You are a research analyst. Research the software product below and answer
using the web search tool as many times as needed to find the REAL,
CURRENT developer documentation. Do not guess -- search and read the
actual docs pages before answering.

App: {app}
Category: {category}
Hint: {hint}

Tool usage rules (follow exactly, one tool call at a time):
- Call COMPOSIO_SEARCH_DUCK_DUCK_GO with a single string "query" argument.
- Call COMPOSIO_SEARCH_FETCH_URL_CONTENT with "urls" as a JSON array of
  ONE url string, e.g. {{"urls": ["https://developer.example.com/docs"]}}.
  Do not pass urls as a plain string, and do not call it more than once
  per turn.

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


def raw_tools_to_openai_tools(raw_tools):
    out = []
    for tool in raw_tools:
        out.append({
            "type": "function",
            "function": {
                "name": tool.slug,
                "description": tool.description,
                "parameters": tool.input_parameters or {"type": "object", "properties": {}},
            },
        })
    return out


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
                ids.add(json.loads(line).get("_app_id"))
            except json.JSONDecodeError:
                pass
    return ids


def extract_json(text):
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    return json.loads(text.strip())


def run_agent_for_app(composio, tools, client, app_row):
    prompt = SCHEMA_INSTRUCTIONS.format(
        app=app_row["app"], category=app_row["category"], hint=app_row["hint"]
    )

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            messages = [{"role": "user", "content": prompt}]

            # Turn 1: force a tool call -- same safeguard as the Gemini version.
            # parallel_tool_calls=False: the 8b model was trying to call the
            # SAME tool 4x in one turn with malformed args when allowed to
            # batch calls. Forcing one call at a time fixed it.
            response = client.chat.completions.create(
                model=MODEL, messages=messages, tools=tools, tool_choice="required",
                parallel_tool_calls=False,
            )
            message = response.choices[0].message
            messages.append(message.model_dump(exclude_none=True))

            tool_calls_made = 0
            search_queries = []
            search_turns = 0

            while message.tool_calls and search_turns < MAX_SEARCH_TURNS:
                for tc in message.tool_calls:
                    args = json.loads(tc.function.arguments)
                    search_queries.append({"tool": tc.function.name, "args": args})
                    result = composio.tools.execute(
                        slug=tc.function.name,
                        arguments=args,
                        user_id=USER_ID,
                        dangerously_skip_version_check=True,
                    )
                    # Truncate the tool result before it goes back into the
                    # conversation -- fetched web pages can be huge, and the
                    # 8b model's context window is much smaller than 70b's.
                    # Without this, long pages caused a 400 "reduce the
                    # length of the messages" error.
                    result_str = json.dumps(result)
                    MAX_TOOL_RESULT_CHARS = 6000
                    if len(result_str) > MAX_TOOL_RESULT_CHARS:
                        result_str = result_str[:MAX_TOOL_RESULT_CHARS] + "...[truncated]"
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result_str,
                    })
                    tool_calls_made += 1

                search_turns += 1
                # Later turns: allow the model to search again or finish with text.
                response = client.chat.completions.create(
                    model=MODEL, messages=messages, tools=tools, tool_choice="auto",
                    parallel_tool_calls=False,
                )
                message = response.choices[0].message
                messages.append(message.model_dump(exclude_none=True))

            if tool_calls_made == 0:
                raise NoToolCallError("Model never called the search tool -- refusing memory-only answer")

            if message.content is None:
                # Loop was cut off by MAX_SEARCH_TURNS while the model still
                # wanted to keep searching -- force a final text-only answer
                # using whatever evidence it already gathered.
                messages.append({
                    "role": "user",
                    "content": "Stop searching now. Based on everything you found so far, respond with ONLY the JSON object described earlier."
                })
                response = client.chat.completions.create(
                    model=MODEL, messages=messages, tools=tools, tool_choice="none",
                )
                message = response.choices[0].message

            parsed = extract_json(message.content)
            parsed["_app_id"] = app_row["id"]
            parsed["_tool_calls_made"] = tool_calls_made
            parsed["_search_queries"] = search_queries
            return parsed

        except RateLimitError as e:
            wait = min(60, 10 * attempt)
            print(f"    [retry {attempt}/{MAX_RETRIES}] Rate limited. Waiting {wait}s...")
            time.sleep(wait)
        except APIError as e:
            wait = min(60, 5 * attempt)
            print(f"    [retry {attempt}/{MAX_RETRIES}] API error: {e}. Waiting {wait}s...")
            time.sleep(wait)
        except NoToolCallError as e:
            wait = min(30, 5 * attempt)
            print(f"    [retry {attempt}/{MAX_RETRIES}] {e}. Waiting {wait}s...")
            time.sleep(wait)
        except json.JSONDecodeError as e:
            with open(ERRORS_FILE, "a") as ef:
                ef.write(f"App {app_row['app']}: JSON parse failed: {e}\nRaw text: {message.content}\n---\n")
            return None

    with open(ERRORS_FILE, "a") as ef:
        ef.write(f"App {app_row['app']}: exhausted {MAX_RETRIES} retries without a verified answer.\n---\n")
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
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

    composio = Composio(api_key=COMPOSIO_API_KEY)
    # Filter to just search + fetch-url -- sending all 20 COMPOSIO_SEARCH
    # tool schemas on every request blows past Groq's tokens-per-minute cap.
    ALLOWED_SEARCH_TOOLS = {"COMPOSIO_SEARCH_DUCK_DUCK_GO", "COMPOSIO_SEARCH_FETCH_URL_CONTENT"}
    all_raw_tools = composio.tools.get_raw_composio_tools(toolkits=["COMPOSIO_SEARCH"])
    raw_tools = [t for t in all_raw_tools if t.slug in ALLOWED_SEARCH_TOOLS]
    print(f"Using {len(raw_tools)} tool(s): {[t.slug for t in raw_tools]}\n")
    tools = raw_tools_to_openai_tools(raw_tools)
    client = OpenAI(api_key=GROQ_API_KEY, base_url="https://api.groq.com/openai/v1")

    for i, app_row in enumerate(remaining, 1):
        print(f"[{i}/{len(remaining)}] Researching: {app_row['app']} ({app_row['category']})")
        result = run_agent_for_app(composio, tools, client, app_row)

        if result:
            with open(OUTPUT_FILE, "a") as f:
                f.write(json.dumps(result) + "\n")
            print(f"    -> Saved. Verdict: {result.get('buildability_verdict')}, "
                  f"confidence: {result.get('confidence')}, "
                  f"tool calls: {result.get('_tool_calls_made')}")
        else:
            print(f"    -> FAILED after retries. See {ERRORS_FILE}")

        time.sleep(SECONDS_BETWEEN_APPS)

    print(f"\nDone. Results in {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
