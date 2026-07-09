"""
STEP 3b: BUILD THE HAND-REVIEW SHEET.

Combines:
  - the naive (no-tools) answers          (output/naive_pass_results.jsonl)
  - the tool-grounded answers              (output/results.jsonl)
for the SAME sample of apps, into one CSV you fill in by hand while
checking real docs. This produces your before/after accuracy numbers.

Run this AFTER both naive_pass.py and research_agent_groq.py have
processed the sample apps (research_agent_groq.py processes all 100,
so the sample is automatically included in there).

Usage:
    python3 src/generate_review_sheet.py
"""

import os
import json
import csv

SAMPLE_FILE = "output/verification_sample_ids.json"
NAIVE_FILE = "output/naive_pass_results.jsonl"
GROUNDED_FILE = "output/results.jsonl"
REVIEW_FILE = "output/human_review_sheet.csv"


def load_jsonl_by_id(path):
    rows = {}
    if not os.path.exists(path):
        return rows
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rows[row["_app_id"]] = row
    return rows


def main():
    with open(SAMPLE_FILE) as f:
        sample_ids = json.load(f)

    naive = load_jsonl_by_id(NAIVE_FILE)
    grounded = load_jsonl_by_id(GROUNDED_FILE)

    missing_grounded = [i for i in sample_ids if i not in grounded]
    if missing_grounded:
        print(f"WARNING: {len(missing_grounded)} sample app(s) not yet in {GROUNDED_FILE}: {missing_grounded}")
        print("Run research_agent_groq.py to completion first (or at least until these IDs appear).")

    with open(REVIEW_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "app_id", "app",
            "naive_auth", "naive_self_serve", "naive_verdict",
            "grounded_auth", "grounded_self_serve", "grounded_verdict", "grounded_evidence_url",
            "ACTUAL_auth (fill in by hand)",
            "ACTUAL_self_serve (fill in by hand)",
            "ACTUAL_verdict (fill in by hand)",
            "naive_correct? (y/n, fill in)",
            "grounded_correct? (y/n, fill in)",
            "notes",
        ])
        for app_id in sample_ids:
            n = naive.get(app_id, {})
            g = grounded.get(app_id, {})
            writer.writerow([
                app_id, g.get("app", n.get("app", "?")),
                ", ".join(n.get("auth_methods", [])), n.get("self_serve", ""), n.get("buildability_verdict", ""),
                ", ".join(g.get("auth_methods", [])), g.get("self_serve", ""), g.get("buildability_verdict", ""),
                g.get("evidence_url", ""),
                "", "", "", "", "", "",
            ])

    print(f"Review sheet written to {REVIEW_FILE}")
    print(f"Open it in Excel/Google Sheets, click each 'grounded_evidence_url', check the real docs,")
    print(f"and fill in the ACTUAL_* columns plus the two correct?(y/n) columns.")


if __name__ == "__main__":
    main()
