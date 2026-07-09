# Agent Buildability Audit — 100 SaaS APIs

Research pipeline + case study built for the Composio AI Product Ops Intern
take-home assignment. An agent researches auth, access, and API surface for
100 real apps across 10 categories, then we measure — by hand — how often
it was actually right.

**Live case study:** [ADD YOUR DEPLOYED LINK HERE]

## What's in this repo

```
data/apps.json              The 100-app research set from the assignment
src/research_agent_groq.py  Main pipeline: researches all 100 apps
src/naive_pass.py           "Before" baseline: same apps, no search tool
src/generate_review_sheet.py  Builds the hand-check spreadsheet
src/score_accuracy.py       Turns the hand-check into accuracy numbers
src/build_site_data.py      Converts results into the HTML page's data
site/index.html             The case study page (open this directly)
output/results.jsonl        Full 100-app results
output/human_review_sheet.csv  Hand-checked verification sample (20+5 apps)
output/accuracy_summary.json   Final accuracy numbers
```

## How to run it

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # then paste in your real keys
```

You need two free API keys (no credit card required for either):
- **Composio API key** — console at composio.dev
- **Groq API key** — console.groq.com (used instead of a paid LLM; see
  "Design decisions" below for why)

Then:

```bash
python3 src/research_agent_groq.py       # researches all 100 apps (~30-40 min)
python3 src/naive_pass.py --sample-size 20   # baseline for verification
python3 src/generate_review_sheet.py     # builds the hand-check sheet
# -- open output/human_review_sheet.csv, hand-check each evidence_url,
#    fill in the ACTUAL_* and correct?(y/n) columns --
python3 src/score_accuracy.py            # computes final accuracy
python3 src/build_site_data.py           # regenerates site/data.js
```

Open `site/index.html` directly in a browser — no server needed.

## Design decisions worth knowing (the interview will probably ask about these)

- **Provider switched mid-project: Gemini → Groq.** Started with Google's
  free Gemini tier, hit its daily quota within the first couple dozen apps,
  switched to Groq (also free, higher daily request budget). Verification
  logic and schema were unchanged across the switch.
- **Model switched mid-run: Llama 3.3 70B → Llama 3.1 8B.** Hit the 70B
  model's separate daily token quota partway through the 100-app run.
  Switched to 8B (separate quota pool, ~5x bigger). Traded some
  instruction-following quality for completion — the 8B model occasionally
  sent malformed tool-call arguments, fixed by forcing one tool call per
  turn (`parallel_tool_calls=False`) instead of letting it batch several.
- **Tool call is forced, not optional (`tool_choice="required"`).** Without
  this, models will often just answer from training memory and skip
  searching entirely — verified this actually happens (see the naive-pass
  script, which deliberately does this for comparison).
- **Tool result content is truncated to 6,000 characters** before being
  sent back to the model — full fetched web pages were overflowing the
  smaller model's usable context and causing 400 errors.
- **Only 2 of Composio's 20 `COMPOSIO_SEARCH` tools are used** (general
  search + fetch-URL), not all 20 — sending all 20 tool schemas on every
  request was consuming most of the available token budget before the
  actual prompt was even processed, and irrelevant tools (flights, hotels,
  SEC filings) added no value here.

## Verification: what we actually found

A 20-app stratified sample (plus 5 apps we suspected were hardest —
Waterfall.io, fanbasis, PitchBook, DealCloud, Paygent Connect — force-added)
was hand-checked against real documentation.

- **Naive (memory only, no search): 39% accurate** (7/18 scored)
- **Tool-grounded (search + read + extract): 26% accurate** (5/19 scored)

Grounding scored *lower* than guessing from memory on this sample. This
was surprising, so we traced every miss individually rather than just
reporting the number. Three specific, recurring causes, not random noise:

1. **Wrong-entity matches** — e.g. the search step matched
   `docs.fathom.one` (an unrelated document platform) instead of
   `fathom.video` (the meeting-notes app actually in our list), despite
   the dataset's `hint` field giving the correct domain.
2. **Right site, wrong page** — e.g. citing a repo's local-dev-setup page
   instead of its actual authentication docs page.
3. **One pipeline bug**, not a model error — `auth_methods` was returned
   as a plain string instead of a list for two apps (Brex, Coda), which a
   downstream `", ".join(...)` call silently mis-rendered
   character-by-character (`"O, A, u, t, h, 2"`). Caught during hand-check,
   now fixed in `build_site_data.py` with explicit type normalization.

We also found the agent **never once returned a "blocked" verdict across
all 100 apps** — including the 5 apps we independently confirmed are
genuinely gated (one has a password-locked docs site; one's cited URL
doesn't exist). All five were reported as "high confidence,
self-serve-free, buildable-today." This points to a systemic optimism
bias: the model defaults to the most common/likely answer when evidence is
thin, rather than admitting uncertainty — worth knowing before trusting
any single "buildable-today" verdict at face value.

## Known limitations

- Verification sample is 25 of 100 apps, not all 100 (time-boxed).
- The 8B model's tool-calling is noticeably less reliable than a larger
  model would be; a paid-tier run would likely reduce the wrong-page and
  wrong-entity error modes.
- `output/errors.log` contains apps where the pipeline exhausted retries
  without a usable answer — these are the pipeline's own honest failures.
