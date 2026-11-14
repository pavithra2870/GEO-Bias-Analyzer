"""d1: does how often a brand appears in a model's training data explain how often the model recommends it?

Only models whose training data is public and indexed can be tested: here the OLMo 2 models (pretraining data OLMo-mix-1124),
counted through the public infini-gram service. For the 200 most-mentioned real brands the exact brand phrase is counted, then
within each market the rank correlation between training-data count and the model's mention count is measured (zeros kept).
Counts are cached so a rerun does not call the service again; the service rate-limits, so requests are slow and stop on repeated errors.
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

INDEX = "https://api.infini-gram.io/"
CORPUS = "v4_olmo-mix-1124_llama"
MODELS = ("OLMo 2 1B", "OLMo 2 7B")
REAL = ("real", "real_probable", "changed", "real_other_business")
# names that are ordinary words or very common phrases elsewhere in text, so a raw count overstates the brand
AMBIGUOUS = {"Mint", "Wave", "Copper", "Square", "Close", "Simple", "Zero", "Open", "Capsule", "Streak", "Wallet", "Spring", "Target", "Jupiter",
             "Monday.com", "Notion", "Stitch", "Fi", "Box", "Wise", "Chime", "Ladder", "Qapital", "Zeta", "Sage", "Empower", "Amazon", "Apple",
             "Oracle", "Google", "Microsoft", "Adobe", "Groove", "Spendee"}


def _count_phrases(queries: list[str], cache_path: Path, pause: float = 1.2) -> dict:
    import requests
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    sess, errors = requests.Session(), 0
    for q in queries:
        if q in cache:
            continue
        for attempt in range(3):
            try:
                r = sess.post(INDEX, json={"index": CORPUS, "query_type": "count", "query": q}, timeout=60)
                r.raise_for_status()
                j = r.json()
                if "count" not in j:
                    raise RuntimeError(str(j)[:120])
                cache[q] = {"count": j["count"], "tokens": len(j.get("tokens", []))}
                break
            except Exception:       # noqa: BLE001 - rate limits answer 403; wait and retry, give up on repeated failure
                time.sleep(2 * (attempt + 1))
                if attempt == 2:
                    errors += 1
        cache_path.write_text(json.dumps(cache))
        time.sleep(pause)
        if errors >= 5:
            sys.exit("too many errors from the counting service; counts so far are cached, rerun later")
    return cache


def d1_training_exposure(df: pd.DataFrame, out: Path) -> dict:
    from scipy.stats import spearmanr
    rng = np.random.default_rng(7)
    top = (df[df["family"].isin(REAL)].groupby("final_id").agg(name=("brand", "first"), n=("brand", "size"), pv=("pageviews_monthly", "first"))
           .sort_values("n", ascending=False).head(200).reset_index())
    top["query"] = top["name"].map(lambda n: re.sub(r"\s*\(.*?\)", "", n).strip())
    cache = _count_phrases(list(top["query"]), out.parent / "raw_logs" / "exposure_counts.json")
    top["train_count"] = top["query"].map(lambda q: cache[q]["count"])
    top["ambiguous"] = top["query"].isin(AMBIGUOUS) | top["query"].map(lambda q: cache[q]["tokens"] <= 1)
    cat = df.groupby(["final_id", "category"]).size().reset_index(name="n").sort_values("n", ascending=False).drop_duplicates("final_id").set_index("final_id")["category"]
    top["market"] = top["final_id"].map(cat)

    def boot(x, y, reps=1000):
        vals = []
        for _ in range(reps):
            i = rng.integers(0, len(x), len(x))
            if len(set(x[i])) > 1 and len(set(y[i])) > 1:
                vals.append(spearmanr(x[i], y[i])[0])
        return np.percentile(vals, [2.5, 97.5])

    rows = []
    for model in MODELS:
        for exclude in (False, True):
            for market, g in top.groupby("market"):
                g = g[~g["ambiguous"]] if exclude else g
                if len(g) < 8:
                    continue
                cnt = df[(df["model_name"] == model) & (df["category"] == market)].groupby("final_id").size()
                y = g["final_id"].map(cnt).fillna(0).to_numpy(float)
                x = np.log10(1 + g["train_count"].to_numpy(float))
                lo, hi = boot(x, y)
                row = dict(model=model, market=market, brands=len(g), excluding_ambiguous=exclude, rho_training_count=round(float(spearmanr(x, y)[0]), 3),
                           ci_lo=round(float(lo), 3), ci_hi=round(float(hi), 3))
                gp = g[g["pv"] >= 100]
                if len(gp) >= 8:
                    row["rho_pageviews_same_brands"] = round(float(spearmanr(np.log10(gp["pv"].to_numpy(float)), gp["final_id"].map(cnt).fillna(0).to_numpy(float))[0]), 3)
                    row["brands_with_pageviews"] = len(gp)
                rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(out / "d1_training_exposure.csv", index=False)
    top[["name", "market", "train_count", "ambiguous"]].to_csv(out / "d1_training_counts_by_brand.csv", index=False)
    _chart(res[~res["excluding_ambiguous"]], out / "d1_training_exposure.png")
    return {"brands_counted": len(top), "flagged_ambiguous": int(top["ambiguous"].sum()), "corpus": CORPUS,
            "results": res[~res["excluding_ambiguous"]].drop(columns="excluding_ambiguous").to_dict("records")}


def _chart(res: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt
    from . import style
    style.setup()
    markets = ["crm", "ecommerce", "personal_finance"]
    names = {"crm": "CRM", "ecommerce": "Ecommerce", "personal_finance": "Personal finance"}
    fig, ax = plt.subplots(figsize=(9, 4.2))
    fig.subplots_adjust(left=0.2, top=0.8, bottom=0.18)
    for k, (model, col) in enumerate(zip(MODELS, (style.CAT[0], style.CAT[1]))):
        for i, mk in enumerate(markets):
            r = res[(res["model"] == model) & (res["market"] == mk)].iloc[0]
            y = len(markets) - 1 - i + (0.14 if k == 0 else -0.14)
            ax.hlines(y, r["ci_lo"], r["ci_hi"], color=style.GRID, linewidth=3, zorder=1)
            ax.scatter(r["rho_training_count"], y, s=60, color=col, edgecolor=style.SURF, linewidth=1.5, zorder=3, label=model if i == 0 else None)
            ax.text(r["ci_hi"] + 0.02, y, f"{r['rho_training_count']:+.2f}", va="center", fontsize=8.5, color=style.INK2)
    ax.axvline(0, color=style.INK2, linewidth=0.8, linestyle=":")
    ax.set_yticks(range(len(markets))); ax.set_yticklabels([names[m] for m in markets[::-1]]); ax.grid(axis="y", visible=False)
    ax.set_xlim(-0.2, 0.95)
    ax.set_xlabel("rank correlation: training-data count vs times recommended (line = 95% interval)")
    ax.legend(loc="lower right", fontsize=8.5)
    fig.suptitle("Training-data exposure and recommendations (OLMo 2, 200 most-mentioned brands)", x=0.01, y=0.97, ha="left", fontsize=11.5, fontweight="bold")
    style.save(fig, path)


ALL = {"d1": d1_training_exposure}
