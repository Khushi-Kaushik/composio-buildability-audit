"""
STEP 1 SANITY CHECK (Gemini version).

This script does ONE thing: proves your two API keys work together,
and that Composio's built-in web-search toolkit is reachable, using
Google's free Gemini API instead of a paid one.

Run this BEFORE touching the real research agent.
"""

import os
from dotenv import load_dotenv

load_dotenv()  # reads the .env file you created from .env.example

from composio import Composio
from composio_google import GoogleProvider
from google import genai
from google.genai import types

COMPOSIO_API_KEY = os.environ["COMPOSIO_API_KEY"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]

# A "user_id" is just a label Composio uses to keep your tool
# connections separate from anyone else's. Any string works for us.
USER_ID = "app_research_pipeline"

print("Step 1/3: Connecting to Composio...")
composio = Composio(api_key=COMPOSIO_API_KEY, provider=GoogleProvider())
print("  -> Connected.")

print("Step 2/3: Fetching Composio's built-in web search tool...")
# COMPOSIO_SEARCH is Composio's own hosted web-search toolkit —
# using it (instead of writing our own scraper) is the "use Composio's
# own SDK" part the assignment asks for.
tools = composio.tools.get(user_id=USER_ID, toolkits=["COMPOSIO_SEARCH"])
print(f"  -> Got tool definitions back from Composio.")

print("Step 3/3: Asking Gemini to use that tool for a real search...")
client = genai.Client(api_key=GEMINI_API_KEY)
config = types.GenerateContentConfig(tools=tools)

chat = client.chats.create(model="gemini-2.5-flash", config=config)
response = chat.send_message(
    "Search the web for: Notion API developer docs authentication"
)

if response.function_calls:
    print("  -> SUCCESS: Gemini correctly triggered a tool call using Composio's search tool.")
    for fc in response.function_calls:
        result = composio.provider.execute_tool_call(user_id=USER_ID, function_call=fc)
        print("  -> Tool executed, got a result back from Composio.")
    print("\nEverything works. You're ready for the real research agent.")
else:
    print("  -> Gemini responded without using a tool. Response text:")
    print(response.text)
