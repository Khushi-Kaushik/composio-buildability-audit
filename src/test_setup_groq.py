"""
STEP 1 SANITY CHECK (Groq version).

Proves your two API keys work together and that Composio's built-in
web-search toolkit is reachable, using Groq's free, high-quota API
(OpenAI-compatible format) instead of Gemini.

Run this BEFORE touching the real research agent.
"""

import os
import json
from dotenv import load_dotenv

load_dotenv()

from composio import Composio
from openai import OpenAI

COMPOSIO_API_KEY = os.environ["COMPOSIO_API_KEY"]
GROQ_API_KEY = os.environ["GROQ_API_KEY"]
USER_ID = "app_research_pipeline"

# Groq speaks the same API shape as OpenAI, just with a different base_url.
MODEL = "llama-3.3-70b-versatile"


def raw_tools_to_openai_tools(raw_tools):
    """Composio's raw tool schemas are already standard JSON Schema, so
    unlike Gemini we can hand them almost straight to an OpenAI-shaped
    'tools' list -- just need the {"type": "function", "function": {...}}
    wrapper OpenAI/Groq expect."""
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


print("Step 1/3: Connecting to Composio...")
composio = Composio(api_key=COMPOSIO_API_KEY)
print("  -> Connected.")

print("Step 2/3: Fetching Composio's built-in web search tools (filtered)...")
# Composio's COMPOSIO_SEARCH toolkit has 20 tools total (maps, flights,
# shopping, SEC filings, etc). Sending all 20 schemas on every request
# was blowing past Groq's tokens-per-minute limit before the prompt even
# got processed. We only need two: one to search, one to read a page.
ALLOWED_SEARCH_TOOLS = {"COMPOSIO_SEARCH_DUCK_DUCK_GO", "COMPOSIO_SEARCH_FETCH_URL_CONTENT"}
all_raw_tools = composio.tools.get_raw_composio_tools(toolkits=["COMPOSIO_SEARCH"])
raw_tools = [t for t in all_raw_tools if t.slug in ALLOWED_SEARCH_TOOLS]
print(f"  -> Filtered to {len(raw_tools)} tool(s): {[t.slug for t in raw_tools]}")
tools = raw_tools_to_openai_tools(raw_tools)

print("Step 3/3: Asking Groq (Llama 3.3 70B) to use that tool for a real search (FORCED)...")
client = OpenAI(api_key=GROQ_API_KEY, base_url="https://api.groq.com/openai/v1")

response = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": "Search the web for: Notion API developer docs authentication"}],
    tools=tools,
    tool_choice="required",  # forces at least one tool call, same idea as Gemini's mode="ANY"
)

message = response.choices[0].message
if message.tool_calls:
    print("  -> SUCCESS: Groq correctly triggered a tool call using Composio's search tool.")
    for tc in message.tool_calls:
        args = json.loads(tc.function.arguments)
        print(f"     Tool called: {tc.function.name}, args: {args}")
        result = composio.tools.execute(
            slug=tc.function.name,
            arguments=args,
            user_id=USER_ID,
            dangerously_skip_version_check=True,
        )
        print("  -> Tool executed, got a result back from Composio.")
    print("\nEverything works. You're ready for the real research agent.")
else:
    print("  -> FAILED: Groq responded without using a tool, even when forced.")
    print(message.content)
