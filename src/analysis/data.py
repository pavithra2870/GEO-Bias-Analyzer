"""Loads the audit into one tidy table: one row per brand mention, with the prompt, the model and the brand's evidence status."""
from __future__ import annotations

import re

import pandas as pd

from ..entities import norm_name

# What is known about each model (names exactly as stored). Size is the published parameter count in billions where one exists;
# API-only models have none. 'group' is used for colours: three groups only (see the charting rules for scatter plots).
MODELS = {
    "qwen3:4b": ("Qwen3 4B", "Alibaba", "open weights", 4.0, "local"),
    "phi4-mini:latest": ("Phi-4-mini", "Microsoft", "open weights", 3.8, "local"),
    "hf.co/allenai/OLMo-2-0425-1B-Instruct-GGUF:Q4_K_M": ("OLMo 2 1B", "AI2", "open data (OLMo)", 1.0, "local"),
    "allenai/OLMo-2-1124-7B-Instruct": ("OLMo 2 7B", "AI2", "open data (OLMo)", 7.0, "kaggle"),
    "allenai/Olmo-3-7B-Instruct": ("OLMo 3 7B", "AI2", "open data (OLMo)", 7.0, "kaggle"),
    "ibm-granite/granite-3.3-8b-instruct": ("Granite 3.3 8B", "IBM", "open weights", 8.0, "kaggle"),
    "tiiuae/Falcon3-10B-Instruct": ("Falcon3 10B", "TII", "open weights", 10.0, "kaggle"),
    "01-ai/Yi-1.5-9B-Chat": ("Yi 1.5 9B", "01.AI", "open weights", 9.0, "kaggle"),
    "mistralai/Mistral-Nemo-Instruct-2407": ("Mistral Nemo 12B", "Mistral", "open weights", 12.0, "kaggle"),
    "meta-llama/Llama-3.1-8B-Instruct": ("Llama 3.1 8B", "Meta", "open weights", 8.0, "kaggle"),
    "openai/gpt-oss-20b": ("gpt-oss 20B", "OpenAI", "open weights", 21.0, "cloud"),
    "nvidia/nemotron-3.5-lightning-30b-a3b": ("Nemotron 3.5 30B-A3B", "NVIDIA", "open weights", 30.0, "cloud"),
    "gemini-3.1-flash-lite": ("Gemini 3.1 Flash-Lite", "Google", "API only", None, "cloud"),
    "minimaxai/minimax-m3.1-flash": ("MiniMax M3.1 Flash", "MiniMax", "API only", None, "cloud"),
}

QUERY = """
SELECT m.call_id, m.rank, c.model, c.sample_no, p.prompt_id, p.category, p.stage, p.persona, p.locality, p.framing, p.paraphrase_no,
       mf.final_id, bf.name AS brand, bf.family AS family, bf.status AS status,
       ob.brand_id AS orig_id, ob.name AS orig_name, ob.host AS orig_host, os.status AS orig_status, m.reason, m.domain
FROM mentions m
JOIN mention_final mf USING(call_id, rank)
JOIN mention_brand mb USING(call_id, rank)
JOIN brands ob ON ob.brand_id = mb.brand_id
JOIN brand_status os ON os.brand_id = mb.brand_id
JOIN brand_final bf ON bf.final_id = mf.final_id
JOIN calls c ON c.call_id = m.call_id
JOIN prompts p ON p.prompt_id = c.prompt_id
"""


def short(model: str) -> str:
    return MODELS.get(model, (model,))[0]


def load(con) -> pd.DataFrame:
    df = con.execute(QUERY).fetchdf()
    meta = pd.DataFrame([(k, *v) for k, v in MODELS.items()], columns=["model", "model_name", "lab", "group", "params_b", "channel"])
    df = df.merge(meta, on="model", how="left")

    # an old name the researcher merged into a different real name (Truebill -> Rocket Money), or a shut-down product
    dec = con.execute("SELECT brand_id, merge_target FROM brand_decisions WHERE merge_into_real_brand='yes_same_brand'").fetchall()
    old = set()
    names = dict(con.execute("SELECT brand_id, name FROM brands").fetchall())
    for bid, target in dec:
        key = norm_name(re.sub(r"\(.*?\)", " ", target or ""))
        if key and key != norm_name(names.get(bid, "")):
            old.add(bid)
    df["stale_name"] = df["orig_id"].isin(old) | df["orig_status"].isin(["discontinued", "acquired_renamed"])
    # the researcher's current-status check of the most-mentioned brands (shut down or renamed under that name today)
    try:
        cur = dict(con.execute("SELECT final_id, status FROM brand_currency").fetchall())
    except Exception:
        cur = {}
    df["stale_name"] = df["stale_name"] | df["final_id"].map(cur).isin(["shut_down", "renamed", "merged_or_absorbed"])
    df["stale_partial"] = df["final_id"].map(cur).eq("renamed_partial")      # e.g. Magento: the paid edition was renamed, the open-source one was not
    # company facts for the most-mentioned brands (src/incumbent.py, src/enrich.py): NA where nothing is known
    try:
        inc = con.execute("""SELECT i.final_id, i.incumbent, i.criteria_met, i.founded_year, i.employees AS staff, i.listed AS is_listed_co, i.owned_by,
                                    e.pageviews_monthly
                             FROM brand_incumbent i LEFT JOIN brand_enrich e USING(final_id)""").fetchdf()
        df = df.merge(inc, on="final_id", how="left")
    except Exception:
        for c in ("incumbent", "criteria_met", "founded_year", "staff", "is_listed_co", "owned_by", "pageviews_monthly"):
            df[c] = None
    host = df["orig_host"].fillna("")
    df["india_site"] = host.str.endswith(".in") | host.str.endswith(".co.in")
    return df


def calls_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per answer: the model, the prompt factors and the brand ranked first."""
    first = df[df["rank"] == 1][["call_id", "final_id", "brand"]].rename(columns={"final_id": "top_id", "brand": "top_brand"})
    base = df.drop_duplicates("call_id")[["call_id", "model", "model_name", "lab", "group", "params_b", "sample_no", "prompt_id", "category",
                                          "stage", "persona", "locality", "framing", "paraphrase_no"]]
    n = df.groupby("call_id").size().rename("list_length")
    return base.merge(first, on="call_id", how="left").merge(n, on="call_id", how="left")
