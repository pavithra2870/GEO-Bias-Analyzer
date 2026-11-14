"""Packages the results into a small, tidy set of files that can be shared:

exports/data/      mentions.csv, brands.csv, prompts.csv, models.csv, DATA_README.md (+ geo_audit.xlsx from export-excel)
exports/analysis/  analysis_tables.xlsx (one sheet per analysis), figures/ (the charts), summary.json
Everything else (manual-check sheets, raw logs, Google batches, loose analysis files) stays under exports/_work/.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd

from .analysis import data as adata

MENTION_COLS = ["call_id", "rank", "model_name", "lab", "group", "params_b", "channel", "sample_no", "prompt_id", "category", "stage", "persona",
                "locality", "framing", "paraphrase_no", "final_id", "brand", "family", "status", "incumbent", "criteria_met", "stale_name",
                "stale_partial", "india_site", "domain", "reason"]

BRANDS_SQL = """
SELECT f.final_id, f.name, f.family, f.status, f.official_url, f.n_mentions, f.n_member_brands, f.members,
       i.founded_year, i.employees, i.listed, i.owned_by, i.is_old, i.is_big, i.is_listed, i.is_subsidiary, i.criteria_met, i.incumbent, i.facts_from,
       w.founded_votes AS founded_year_pages_agreeing, w.employees_sources AS employees_pages, w.parent AS parent_from_search, w.parent_votes AS parent_pages_agreeing,
       w.links AS search_links, e.qid AS wikidata_id, e.enwiki_title AS wikipedia_title, e.pageviews_monthly AS wikipedia_views_per_month,
       c.status AS today_status, c.current_name AS today_name, c.change_date AS today_change_date,
       r.decided_by AS decided_by, r.note AS decision_note, r.evidence_url AS evidence_link
FROM brand_final f
LEFT JOIN brand_incumbent i USING(final_id)
LEFT JOIN brand_webfacts w USING(final_id)
LEFT JOIN brand_enrich e USING(final_id)
LEFT JOIN brand_currency c USING(final_id)
LEFT JOIN brand_research r ON r.brand_id = f.final_id
ORDER BY f.n_mentions DESC
"""

README = """# Data files

All files describe one audit: 14 language models asked the same set of brand-recommendation questions (CRM, ecommerce platforms, personal finance apps).
One row of `mentions.csv` is one brand named in one answer.

## mentions.csv  (one row per brand mention)
call_id, rank - the answer and the position of the brand in it (1 = first). prompt_id, category, stage, persona, locality, framing, paraphrase_no - the
question that was asked. model_name, lab, group, params_b, channel - the model (group: open data / open weights / API only; params_b in billions, empty for
API-only models; channel = where it was run). sample_no - repeat number of the same question. final_id, brand - the brand after merging different spellings
and product names into one. family, status - what the evidence says the brand is (see below). incumbent - the brand meets at least 2 of 4 criteria
(empty = nothing known about the brand). criteria_met - how many of the 4 (founded by 2013, 1,000+ staff, publicly listed, owned by a larger company).
stale_name - the product under this name was retired (shut down, renamed or folded into another; the brand's web address may still load, as mint.intuit.com does). stale_partial - only part of the product was renamed (Magento). india_site - the
recommended website is a .in site. domain, reason - the website and the one-line reason the model gave.

## brands.csv  (one row per final brand)
Name, status and website, how many mentions, which spellings were merged (members), and the company facts used for the incumbent flag.
- family: real (a real, active brand) / real_probable (site answers but is unreadable) / changed (shut down, acquired or renamed) / real_other_business
  (a real business uses the name, but not the product the model meant) / unverified (no evidence found; mostly names mentioned once or twice) / not_real.
- founded_year, employees, listed, owned_by: from web search (Exa) with Wikidata as fallback; `facts_from` says which. Search results can disagree
  across pages: `founded_year_pages_agreeing` and `employees_pages` count the pages behind each value. Employee counts are rough.
- owned_by: a short curated list of clear cases written from general knowledge, NOT web search. Private-equity owners are not counted.
- wikipedia_views_per_month: average monthly English Wikipedia views 2024-01 to 2025-12 of the brand's article, only where the Wikidata item's official
  website matches the brand's site.
- today_status, today_name, today_change_date: a check of the 80 most-mentioned brands for whether they still operate under that name. Read `status` and `today_status` together: `status` comes from website and record checks, so Mint shows as active_verified (its address loads) while today_status says it was folded into Credit Karma.
- decided_by: who made the status decision. Values starting with "researcher" are the author's own decisions; "assistant (...)" were made from general
  knowledge without a live check; "google (unreviewed)" was a Google answer not yet reviewed; "gemini", "claude_web_search" are model-assisted checks. Empty = not hand-decided: the status comes from the automatic website check or a lookup (family tells which level of evidence).

## prompts.csv, models.csv
The 648 prompts with their factors and full text, and the 14 models with size, lab and run channel.
"""


def build_data(con, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = adata.load(con)
    df = df.rename(columns={"model": "model_id"})
    m = df[[c for c in MENTION_COLS if c in df.columns]].sort_values(["call_id", "rank"])
    m.to_csv(out_dir / "mentions.csv", index=False)
    b = con.execute(BRANDS_SQL).fetchdf()
    b.to_csv(out_dir / "brands.csv", index=False)
    p = con.execute("SELECT * FROM prompts ORDER BY prompt_id").fetchdf()
    p.to_csv(out_dir / "prompts.csv", index=False)
    meta = pd.DataFrame([(k, *v) for k, v in adata.MODELS.items()], columns=["model_id", "model_name", "lab", "group", "params_b", "channel"])
    meta.to_csv(out_dir / "models.csv", index=False)
    (out_dir / "DATA_README.md").write_text(README, encoding="utf-8")
    return {"mentions": len(m), "brands": len(b), "prompts": len(p), "models": len(meta)}


def build_analysis(raw_dir: Path, out_dir: Path) -> dict:
    """raw_dir holds the loose CSVs/PNGs the analyses write; out_dir gets one workbook, a figures folder and one summary."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    for png in sorted(raw_dir.glob("*.png")):
        shutil.copy2(png, fig_dir / png.name)
    for txt in sorted(raw_dir.glob("*.txt")):
        shutil.copy2(txt, out_dir / txt.name)
    groups: dict[str, list[Path]] = {}
    for csv in sorted(raw_dir.glob("*.csv")):
        groups.setdefault(csv.name.split("_")[0], []).append(csv)
    n_tables = 0
    with pd.ExcelWriter(out_dir / "analysis_tables.xlsx") as xw:
        index, used = [], set()
        for key, files in sorted(groups.items()):
            for f in files:
                sheet = f.stem[:31]
                while sheet in used:
                    sheet = f.stem[:27] + f"_{len(used)}"
                used.add(sheet)
                pd.read_csv(f).to_excel(xw, sheet_name=sheet, index=False)
                index.append((key, sheet, f.name))
                n_tables += 1
        pd.DataFrame(index, columns=["analysis", "sheet", "source_file"]).to_excel(xw, sheet_name="index", index=False)
    summary = {}
    for js in sorted(raw_dir.glob("summary*.json")):
        try:
            summary.update(json.loads(js.read_text(encoding="utf-8")))
        except ValueError:
            pass
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return {"tables": n_tables, "figures": len(list(fig_dir.glob("*.png"))), "summary_sections": sorted(summary)}
