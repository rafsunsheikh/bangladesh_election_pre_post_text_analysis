#!/usr/bin/env python3
"""Write docs/page-data.js for the project page.

The page shows derived results only: counts, shares, top words, topic words
and place counts. No comment text leaves this script.

Inputs (all already in the repo):
  data/unified/unified_comments.csv                  period, sentiment label, label source
  outputs/election_text_analysis/top_terms_*.csv     top words per period
  outputs/election_text_analysis/topics_*.csv        LDA topic words per period
  outputs/location_analytics/location_frequency_by_period.csv
  data/in_use/bangladesh_map_json_files/bd-districts.json         district names in English and Bangla
"""
from __future__ import annotations

import csv
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "page-data.js"
TEXT = ROOT / "outputs" / "election_text_analysis"
MAPS = ROOT / "data" / "in_use" / "bangladesh_map_json_files"

PERIODS = [
    ("before_election", "1_before_election", "Before the election"),
    ("after_election", "2_after_election", "After the election"),
    ("after_forming_government", "3_after_forming_government", "After the government formed"),
    ("june_2026", "4_june_2026", "June 2026"),
    ("post_june_2026", "5_post_june_2026", "After June 2026"),
]
LABELS = ["negative", "sarcastic_negative", "neutral", "positive"]

# Spellings the pipeline keeps apart but that name the same district in
# bd-districts.json.
NAME_FIX = {
    "Jessore": "Jashore",
    "Sirajganj": "Sirajgonj",
    "Moulvibazar": "Maulvibazar",
    "Chapainawabganj": "Nawabganj",
    "Khagrachhari": "Khagrachari",
    "MunশIganj": "Munshiganj",
    "চাঁপাইনবাবগঞ্জ": "Nawabganj",
    "রাঙ্গামাটি": "Rangamati",
    "নেত্রকোনা": "Netrokona",
    "রাজবাড়ী": "Rajbari",
}


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s.strip())


def load_districts():
    rows = json.loads((MAPS / "bd-districts.json").read_text(encoding="utf-8"))["districts"]
    by_name = {}
    for r in rows:
        entry = {"name": r["name"], "bn": r["bn_name"], "lat": float(r["lat"]), "lon": float(r["long"])}
        by_name[r["name"]] = entry
        by_name[nfc(r["bn_name"])] = entry
    return by_name


def period_summary():
    counts = Counter()
    labels = defaultdict(Counter)
    sources = defaultdict(Counter)
    with_place = Counter()
    with open(ROOT / "data" / "unified" / "unified_comments.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            p = row["period"]
            counts[p] += 1
            labels[p][(row["Sentiment"] or "").strip().lower()] += 1
            src = (row["sentiment_source"] or "").strip()
            sources[p]["manual" if src.startswith("manual") else "model"] += 1
            if any((row.get(f"Location {i}") or "").strip() for i in (1, 2, 3)):
                with_place[p] += 1
    return counts, labels, sources, with_place


def top_terms(slug: str, n: int = 12):
    with open(TEXT / f"top_terms_{slug}.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [{"t": r["term"], "n": int(r["count"])} for r in rows[:n]]


def topics(slug: str):
    with open(TEXT / f"topics_{slug}.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: float(r["topic_prevalence"]), reverse=True)
    return [
        {"share": round(float(r["topic_prevalence"]), 3), "words": [r[f"term_{i}"] for i in range(1, 7)]}
        for r in rows
    ]


def places(districts):
    per = defaultdict(Counter)
    unmatched = Counter()
    path = ROOT / "outputs" / "location_analytics" / "location_frequency_by_period.csv"
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            name = nfc(row["location"])
            name = NAME_FIX.get(name, name)
            d = districts.get(name)
            if d is None:
                unmatched[name] += int(row["location_mentions"])
                continue
            per[row["period"]][d["name"]] += int(row["location_mentions"])
    return per, unmatched



def main():
    districts = load_districts()
    counts, labels, sources, with_place = period_summary()
    per_place, unmatched = places(districts)

    periods = []
    for key, slug, title in PERIODS:
        total = counts[key]
        mix = {lab: labels[key][lab] for lab in LABELS}
        top_places = per_place.get(key, Counter()).most_common()
        periods.append({
            "key": key,
            "title": title,
            "comments": total,
            "withPlace": with_place[key],
            "manual": sources[key]["manual"],
            "mix": mix,
            "terms": top_terms(slug),
            "topics": topics(slug),
            "places": [{"name": n, "n": c} for n, c in top_places],
        })

    data = {"periods": periods, "total": sum(counts.values())}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        "// Built by scripts/build_project_page_data.py. Derived counts only, no comment text.\n"
        "window.PAGE_DATA = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1024:.1f} KB)")
    for p in periods:
        print(p["key"], p["comments"], "with place", p["withPlace"], "manual", p["manual"],
              "places", len(p["places"]), "mentions", sum(x["n"] for x in p["places"]))
    if unmatched:
        print("not on the district map:", dict(unmatched))


if __name__ == "__main__":
    main()
