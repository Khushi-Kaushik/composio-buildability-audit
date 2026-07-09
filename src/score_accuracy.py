"""
STEP 3c: SCORE THE ACCURACY (run AFTER you've hand-filled the review sheet).

Reads output/human_review_sheet.csv (with your y/n columns filled in) and
prints the before/after accuracy numbers -- this is the headline stat for
your HTML page's verification section.

Usage:
    python3 src/score_accuracy.py
"""

import csv
import json

REVIEW_FILE = "output/human_review_sheet.csv"
SUMMARY_FILE = "output/accuracy_summary.json"


def parse_yn(value):
    v = value.strip().lower()
    if v in ("y", "yes", "true", "1"):
        return True
    if v in ("n", "no", "false", "0"):
        return False
    return None  # blank / not filled in yet


def find_column(fieldnames, prefix):
    """Match by prefix instead of exact string -- so if the header text
    got slightly edited (e.g. "(y/n, fill in)" -> "(y/n/partial)"), the
    script still finds the right column instead of crashing."""
    for name in fieldnames:
        if name.startswith(prefix):
            return name
    raise KeyError(f"No column starting with '{prefix}' found. Columns present: {fieldnames}")


def main():
    with open(REVIEW_FILE) as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = reader.fieldnames

    naive_col = find_column(fieldnames, "naive_correct?")
    grounded_col = find_column(fieldnames, "grounded_correct?")

    naive_results = [parse_yn(r[naive_col]) for r in rows]
    grounded_results = [parse_yn(r[grounded_col]) for r in rows]

    naive_filled = [x for x in naive_results if x is not None]
    grounded_filled = [x for x in grounded_results if x is not None]

    if not grounded_filled:
        print("No rows filled in yet! Open output/human_review_sheet.csv, check the evidence_url")
        print("against real docs for each app, and fill in the y/n columns first.")
        return

    naive_acc = sum(naive_filled) / len(naive_filled) * 100 if naive_filled else 0
    grounded_acc = sum(grounded_filled) / len(grounded_filled) * 100 if grounded_filled else 0

    print(f"Sample size: {len(rows)} apps")
    print(f"Naive (no-tools, memory-only) accuracy:     {naive_acc:.0f}%  ({sum(naive_filled)}/{len(naive_filled)} correct)")
    print(f"Tool-grounded (search + verify) accuracy:    {grounded_acc:.0f}%  ({sum(grounded_filled)}/{len(grounded_filled)} correct)")
    print(f"Improvement from grounding + verification:   +{grounded_acc - naive_acc:.0f} percentage points")
    print()

    misses = []
    print("Misses (grounded pass got wrong) -- use these for your honest 'hits and misses' section:")
    for r in rows:
        if parse_yn(r[grounded_col]) is False:
            print(f"  - {r['app']}: {r['notes']}")
            misses.append({"app": r["app"], "notes": r["notes"]})

    with open(SUMMARY_FILE, "w") as f:
        json.dump({
            "sample_size": len(rows),
            "naive_accuracy_pct": round(naive_acc),
            "grounded_accuracy_pct": round(grounded_acc),
            "improvement_points": round(grounded_acc - naive_acc),
            "naive_correct_count": sum(naive_filled),
            "naive_total": len(naive_filled),
            "grounded_correct_count": sum(grounded_filled),
            "grounded_total": len(grounded_filled),
            "misses": misses,
        }, f, indent=2)
    print(f"\nSummary saved to {SUMMARY_FILE} (the HTML page builder reads this automatically).")


if __name__ == "__main__":
    main()
