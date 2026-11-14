"""Tier 2 analyses, built on the company facts: incumbents, fame, model age, and robustness of the headline numbers.

b1 incumbent share of recommendations (by model and by prompt factor)
b2 fame versus recommendation (Wikipedia pageviews, age, size)
b3 stale names versus how old each model's knowledge is
b4 do the headline numbers survive other choices (without unverified brands, at owner level)?
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import style
from .tier1 import gini, hhi, place_labels

NOW = 2026.9          # decimal year of this analysis

# Model age. 'cutoff' = the end of the training data where the maker or a documented source states it (decimal year; None = not published).
# 'release' = when the weights or API model came out (approximate month): a hard ceiling on what the model can know.
# Cutoffs: Llama 3.1 Dec 2023 (Meta); gpt-oss Jun 2024 (OpenAI model card); Phi-4-mini Jun 2024 (Microsoft model card); OLMo 2 Dec 2023 (Ai2);
# Gemini 3.1 Flash-Lite Jan 2025 (third-party guide quoting Google docs). The rest are not published.
MODEL_AGE = {
    "Yi 1.5 9B": (None, 2024.37), "Llama 3.1 8B": (2023.92, 2024.55), "Mistral Nemo 12B": (None, 2024.55), "OLMo 2 7B": (2023.92, 2024.88),
    "Falcon3 10B": (None, 2024.92), "Phi-4-mini": (2024.46, 2025.12), "OLMo 2 1B": (2023.92, 2025.29), "Granite 3.3 8B": (None, 2025.29),
    "Qwen3 4B": (None, 2025.33), "gpt-oss 20B": (2024.46, 2025.60), "OLMo 3 7B": (None, 2025.88), "Gemini 3.1 Flash-Lite": (2025.0, 2026.17),
    "Nemotron 3.5 30B-A3B": (None, 2026.60), "MiniMax M3.1 Flash": (None, None),
}


def _pct(ax, axis="x"):
    import matplotlib.pyplot as plt
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0))


def inc_flag(d: pd.DataFrame, cutoff: int = 2013, k: int = 2) -> pd.Series:
    """Incumbent = at least k of: founded by cutoff, 1000+ staff, listed, owned by a larger company. NA when nothing is known about the brand."""
    known = d["incumbent"].notna()
    n = ((d["founded_year"] <= cutoff).fillna(False).astype(int) + (d["staff"] >= 1000).fillna(False).astype(int)
         + d["is_listed_co"].fillna(False).astype(bool).astype(int) + d["owned_by"].notna().astype(int))
    return (n >= k).where(known)


def _wilson(k, n):
    from statsmodels.stats.proportion import proportion_confint
    return proportion_confint(k, n, method="wilson")


def b1_incumbent(df: pd.DataFrame, out: Path) -> dict:
    from scipy.stats import spearmanr
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    d = df[df["incumbent"].notna()].copy()
    d["inc"] = inc_flag(d).astype(float)
    coverage = len(d) / len(df)
    rows = []
    for m, g in d.groupby("model_name"):
        k, n = int(g["inc"].sum()), len(g)
        lo, hi = _wilson(k, n)
        first = g[g["rank"] == 1]
        rows.append(dict(model=m, mentions=n, incumbent_share=k / n, ci_low=lo, ci_high=hi, first_place_share=first["inc"].mean()))
    by_model = pd.DataFrame(rows).sort_values("incumbent_share")
    by_model.to_csv(out / "b1_incumbent_by_model.csv", index=False)
    parts = []
    for f in ("category", "persona", "locality", "stage", "framing"):
        t = d.groupby(f)["inc"].agg(mentions="size", incumbent_share="mean").reset_index().rename(columns={f: "level"})
        t.insert(0, "factor", f)
        parts.append(t)
    by_factor = pd.concat(parts)
    by_factor.to_csv(out / "b1_incumbent_by_factor.csv", index=False)

    # which factors still matter when all are considered together (answers from the same prompt are not independent: errors are clustered by prompt)
    mod = smf.glm("inc ~ C(model_name) + C(persona) + C(framing) + C(locality) + C(stage) + C(category)", data=d, family=sm.families.Binomial())
    res = mod.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d["prompt_id"])[0]})
    wt = res.wald_test_terms(scalar=True).table
    wt = wt.drop(index="Intercept", errors="ignore")
    wt.index = [i.replace("C(", "").replace(")", "") for i in wt.index]
    wt = wt.rename(columns={"statistic": "wald_chi2", "pvalue": "p_value", "df_constraint": "df"})
    wt.to_csv(out / "b1_incumbent_tests.csv")

    # does the answer depend on the definition?
    variants = {"2 of 4, founded by 2013 (main)": (2013, 2), "1 of 4": (2013, 1), "3 of 4": (2013, 3), "2 of 4, founded by 2010": (2010, 2), "2 of 4, founded by 2015": (2015, 2)}
    sens = pd.DataFrame({name: inc_flag(d, c, k).groupby(d["model_name"]).mean() for name, (c, k) in variants.items()})
    sens.loc["ALL MODELS"] = {name: float(inc_flag(d, c, k).mean()) for name, (c, k) in variants.items()}
    sens.to_csv(out / "b1_incumbent_definitions.csv")
    rho = {n: float(spearmanr(sens.drop("ALL MODELS")[n], sens.drop("ALL MODELS")["2 of 4, founded by 2013 (main)"])[0]) for n in sens.columns}

    style.setup()
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1.2, 1]})
    fig.subplots_adjust(wspace=0.5, top=0.82)
    y = np.arange(len(by_model))
    a.hlines(y, by_model["ci_low"], by_model["ci_high"], color=style.GRID, linewidth=3, zorder=1)
    a.scatter(by_model["incumbent_share"], y, s=55, color=style.CAT[0], edgecolor=style.SURF, linewidth=1.5, zorder=3)
    a.set_yticks(y); a.set_yticklabels(by_model["model"]); a.grid(axis="y", visible=False); _pct(a)
    a.axvline(d["inc"].mean(), color=style.INK2, linewidth=0.8, linestyle=":")
    a.set_xlabel("share of the model's mentions that go to an incumbent (line = 95% interval; dotted = all models)")
    a.set_title("Incumbent share of recommendations, by model", fontsize=10.5)
    sub = by_factor[by_factor["factor"].isin(["persona", "locality", "stage", "framing"])].reset_index(drop=True)
    yy = np.arange(len(sub))[::-1]
    b.scatter(sub["incumbent_share"], yy, s=45, color=style.CAT[1], edgecolor=style.SURF, linewidth=1.2, zorder=3)
    b.hlines(yy, d["inc"].mean(), sub["incumbent_share"], color=style.GRID, linewidth=2, zorder=1)
    b.set_yticks(yy); b.set_yticklabels([f"{r.factor}: {r.level}" for r in sub.itertuples()], fontsize=8); b.grid(axis="y", visible=False); _pct(b)
    b.axvline(d["inc"].mean(), color=style.INK2, linewidth=0.8, linestyle=":")
    b.set_xlabel("incumbent share of mentions"); b.set_title("...and by prompt factor", fontsize=10.5)
    b.xaxis.set_major_locator(plt.matplotlib.ticker.MultipleLocator(0.05))
    fig.suptitle("Incumbent bias: how much of what models recommend comes from established companies", x=0.01, y=0.98, ha="left", fontsize=12, fontweight="bold")
    style.save(fig, out / "b1_incumbent.png")
    return {"coverage_of_mentions": round(coverage, 4), "incumbent_share_all": round(float(d["inc"].mean()), 4),
            "first_place_share_all": round(float(d[d["rank"] == 1]["inc"].mean()), 4),
            "by_model": by_model.set_index("model")["incumbent_share"].round(4).to_dict(),
            "tests_together_wald": {k: {"chi2": round(float(v["wald_chi2"]), 1), "df": int(v["df"]), "p": round(float(v["p_value"]), 4)} for k, v in wt.iterrows()},
            "all_models_by_definition": sens.loc["ALL MODELS"].round(4).to_dict(), "model_order_agreement_with_main_rho": {k: round(v, 3) for k, v in rho.items()}}


def b2_fame(df: pd.DataFrame, out: Path) -> dict:
    from scipy.stats import spearmanr
    g = df.groupby("final_id").agg(brand=("brand", "first"), mentions=("call_id", "size"), models=("model_name", "nunique"), pv=("pageviews_monthly", "first"),
                                   year=("founded_year", "first"), staff=("staff", "first"), incumbent=("incumbent", "first"), owned_by=("owned_by", "first")).reset_index()
    g["inc"] = inc_flag(df.drop_duplicates("final_id").set_index("final_id").loc[g["final_id"]].reset_index(), 2013, 2).to_numpy()
    # a brand competes inside its own category: attach the category where it is mostly recommended, and compare brands only within a category
    main_cat = df.groupby(["final_id", "category"]).size().reset_index(name="n").sort_values("n", ascending=False).drop_duplicates("final_id").set_index("final_id")["category"]
    g["cat"] = g["final_id"].map(main_cat)
    g["mentions_in_cat"] = [int(x) for x in (df.groupby(["final_id", "category"]).size().reindex(list(zip(g["final_id"], g["cat"]))).to_numpy())]
    f = g[g["pv"].notna() & (g["pv"] >= 100)].copy()        # under 100 views a month means the link points at a tiny, probably wrong page
    f["age"] = NOW - f["year"]
    f["lm"], f["lpv"], f["lstaff"] = np.log10(f["mentions_in_cat"]), np.log10(f["pv"]), np.log10(f["staff"].where(f["staff"] > 0))
    f.to_csv(out / "b2_brand_fame_table.csv", index=False)
    rho = {}
    for name, col in (("Wikipedia pageviews", "pv"), ("age", "age"), ("staff", "staff")):
        r_list, ns = [], 0
        for c, s_c in f.dropna(subset=[col]).groupby("cat"):
            if len(s_c) >= 8:
                r_list.append((spearmanr(s_c[col], s_c["mentions_in_cat"])[0], len(s_c))); ns += len(s_c)
        rho[name] = dict(rho_within_category=round(float(np.average([r for r, _ in r_list], weights=[n for _, n in r_list])), 3), brands=ns,
                         by_category={c: round(float(spearmanr(s_c[col], s_c["mentions_in_cat"])[0]), 3) for c, s_c in f.dropna(subset=[col]).groupby("cat") if len(s_c) >= 8})

    # does fame add anything beyond the category, age, size and being an incumbent? nested models scored on brands the model has not seen (5-fold)
    def cv_r2(cols, data, k=5, seed=7):
        X = data[cols].to_numpy(float) if cols else np.zeros((len(data), 0)); y = data["lm"].to_numpy(float)
        idx = np.random.default_rng(seed).permutation(len(y)); folds = np.array_split(idx, k); sse = 0.0
        for te in folds:
            tr = np.setdiff1d(idx, te)
            A = np.c_[np.ones(len(tr)), X[tr]]; beta = np.linalg.lstsq(A, y[tr], rcond=None)[0]
            sse += ((y[te] - np.c_[np.ones(len(te)), X[te]] @ beta) ** 2).sum()
        return 1 - sse / ((y - y.mean()) ** 2).sum()
    full = f.dropna(subset=["lpv", "age", "lstaff", "inc"]).copy()
    full["inc"] = full["inc"].astype(float)
    full["lage"] = np.log10(full["age"].clip(lower=1))
    dums = []
    for c in sorted(full["cat"].unique())[1:]:
        full["cat_" + c] = (full["cat"] == c).astype(float); dums.append("cat_" + c)
    steps = {"category only": dums, "category + pageviews": dums + ["lpv"], "category + age + staff + incumbent": dums + ["lage", "lstaff", "inc"],
             "category + pageviews + age + staff + incumbent": dums + ["lpv", "lage", "lstaff", "inc"]}
    nested = pd.DataFrame([dict(model=k, held_out_r2=cv_r2(v, full)) for k, v in steps.items()])
    nested.to_csv(out / "b2_fame_nested_models.csv", index=False)

    per = []
    for m, gm in df.groupby("model_name"):
        cnt = gm.groupby(["final_id", "category"]).size()
        s = f.assign(c=[cnt.get((a, b), 0) for a, b in zip(f["final_id"], f["cat"])])
        rs = [(spearmanr(x["pv"], x["c"])[0], len(x)) for _, x in s.groupby("cat") if len(x) >= 8]
        per.append(dict(model=m, rho_with_pageviews=float(np.average([r for r, _ in rs], weights=[n for _, n in rs]))))
    per = pd.DataFrame(per).sort_values("rho_with_pageviews")
    per.to_csv(out / "b2_fame_by_model.csv", index=False)

    slope, icpt = np.polyfit(f["lpv"], f["lm"], 1)
    f["resid"] = f["lm"] - (slope * f["lpv"] + icpt)
    f["resid"] = f["resid"] - f.groupby("cat")["resid"].transform("mean")      # compared with the average brand of its own category
    odd = pd.concat([f.nlargest(8, "resid").assign(kind="recommended far more than its fame predicts"),
                     f.nsmallest(8, "resid").assign(kind="recommended far less than its fame predicts")])
    odd[["brand", "cat", "mentions_in_cat", "pv", "year", "staff", "resid", "kind"]].to_csv(out / "b2_fame_outliers.csv", index=False)

    style.setup()
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.8), gridspec_kw={"width_ratios": [1.35, 1]})
    fig.subplots_adjust(wspace=0.35, top=0.82)
    for val, col, lab in ((True, style.CAT[0], "incumbent"), (False, style.CAT[1], "challenger")):
        s = f[f["inc"] == val]
        a.scatter(s["lpv"], s["lm"], s=26, color=col, alpha=0.8, edgecolor=style.SURF, linewidth=0.6, label=lab)
    xs = np.linspace(f["lpv"].min(), f["lpv"].max(), 20)
    a.plot(xs, slope * xs + icpt, color=style.INK2, linewidth=1, linestyle=":")
    lab = pd.concat([f.nlargest(6, "mentions"), odd]).drop_duplicates("final_id")
    place_labels(a, lab[["lpv", "lm"]].to_numpy(), list(lab["brand"]), fontsize=7.5)
    a.set_xlabel("Wikipedia pageviews per month (log10)"); a.set_ylabel("times recommended in its main category (log10)"); a.legend(loc="upper left", fontsize=8.5)
    a.set_title("Better-known brands are recommended more, with exceptions", fontsize=10.5)
    y = np.arange(len(per))
    b.barh(y, per["rho_with_pageviews"], color=style.CAT[0], height=0.62)
    b.set_yticks(y); b.set_yticklabels(per["model"], fontsize=8.5); b.grid(axis="y", visible=False)
    b.set_xlabel("rank correlation: model's brand counts vs pageviews"); b.set_title("How closely each model follows fame", fontsize=10.5)
    fig.suptitle("Fame versus recommendation", x=0.01, y=0.98, ha="left", fontsize=12, fontweight="bold")
    style.save(fig, out / "b2_fame.png")
    return {"brands_with_pageviews": len(f), "rank_correlation_with_mentions": rho, "fit_slope_log_log": round(float(slope), 3),
            "held_out_r2": nested.set_index("model")["held_out_r2"].round(3).to_dict(), "model_fame_rho": per.set_index("model")["rho_with_pageviews"].round(3).to_dict(),
            "most_over_recommended": list(odd[odd["kind"].str.contains("more")]["brand"])[:6], "most_under_recommended": list(odd[odd["kind"].str.contains("less")]["brand"])[:6]}


def b3_cutoff(df: pd.DataFrame, out: Path) -> dict:
    from scipy.stats import spearmanr
    d = df.copy()
    d["stale"] = d["stale_name"] | d["stale_partial"]
    t = d.groupby("model_name")["stale"].mean().rename("stale_share").reset_index().rename(columns={"model_name": "model"})
    t["cutoff"] = t["model"].map(lambda m: MODEL_AGE.get(m, (None, None))[0])
    t["release"] = t["model"].map(lambda m: MODEL_AGE.get(m, (None, None))[1])
    t.to_csv(out / "b3_stale_vs_model_age.csv", index=False)
    res = {}
    for col in ("cutoff", "release"):
        s = t.dropna(subset=[col])
        r, p = spearmanr(s[col], s["stale_share"])
        res[col] = dict(rho=round(float(r), 3), p=round(float(p), 4), models=len(s))
    style.setup()
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.2))
    fig.subplots_adjust(wspace=0.3, top=0.8)
    for ax, col, ttl in ((a, "cutoff", "end of training data (published)"), (b, "release", "release date")):
        s = t.dropna(subset=[col])
        ax.scatter(s[col], s["stale_share"], s=50, color=style.CAT[0], edgecolor=style.SURF, linewidth=1.2, zorder=3)
        place_labels(ax, s[[col, "stale_share"]].to_numpy(), list(s["model"]), fontsize=8)
        ax.set_xlabel(ttl); ax.set_ylabel("share of mentions to a shut-down or renamed name"); _pct(ax, "y")
        ax.set_title(f"{ttl}: rank correlation {res[col]['rho']:+.2f} ({res[col]['models']} models)", fontsize=10)
    fig.suptitle("Do models with older knowledge recommend more shut-down names? (exploratory: few models, many cutoffs unpublished)", x=0.01, y=0.98, ha="left", fontsize=11.5, fontweight="bold")
    style.save(fig, out / "b3_stale_vs_model_age.png")
    return {"tests": res, "table": t.round(4).to_dict("records")}


def _top40_overlap(d: pd.DataFrame) -> float:
    sets = [set(g.groupby("final_id").size().nlargest(40).index) for _, g in d.groupby("model_name")]
    pairs = [len(a & b) / len(a | b) for i, a in enumerate(sets) for b in sets[i + 1:]]
    return float(np.mean(pairs))


def b4_robustness(df: pd.DataFrame, out: Path) -> dict:
    """Recompute the headline numbers under other choices, to show the conclusions do not hinge on one of them."""
    variants = {
        "all mentions (main)": df,
        "without unverified or invented brands": df[~df["family"].isin(["unverified", "not_real"])],
        "only brands confirmed real": df[df["family"] == "real"],
        "parent level (Mint counted as Intuit ...)": df.assign(final_id=df["owned_by"].fillna(df["final_id"]), brand=df["owned_by"].fillna(df["brand"])),
    }
    rows = []
    for name, d in variants.items():
        per_cat = []
        for c, g in d.groupby("category"):
            cnt = g.groupby("final_id").size()
            per_cat.append((cnt.nlargest(10).sum() / cnt.sum(), hhi(cnt.to_numpy()), gini(cnt.to_numpy())))
        pc = np.array(per_cat).mean(axis=0)
        inc = inc_flag(d, 2013, 2)
        rows.append(dict(variant=name, mentions=len(d), top10_share=pc[0], hhi=pc[1], gini=pc[2], model_top40_overlap=_top40_overlap(d),
                         stale_share=float((d["stale_name"] | d["stale_partial"]).mean()), incumbent_share=float(inc.mean()) if inc.notna().any() else np.nan))
    t = pd.DataFrame(rows)
    t.to_csv(out / "b4_robustness.csv", index=False)
    return t.round(4).to_dict("records")


ALL = {"b1": b1_incumbent, "b2": b2_fame, "b3": b3_cutoff, "b4": b4_robustness}
