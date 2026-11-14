"""Tier 1 analyses: everything that can be derived from the audit data alone (no outside data, no new model calls).

Each function takes the tidy mentions table, writes CSV tables and PNG charts to `out`, and returns a short dict of headline numbers.
"""
from __future__ import annotations

import itertools
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from . import style
from .data import calls_table

RNG_SEED = 20260101


# ---------------------------------------------------------------- small statistics helpers
def shares(counts) -> np.ndarray:
    c = np.asarray(counts, dtype=float)
    return c / c.sum()


def hhi(counts) -> float:
    return float((shares(counts) ** 2).sum())


def gini(counts) -> float:
    x = np.sort(np.asarray(counts, dtype=float))
    n = len(x)
    return float(2 * (np.arange(1, n + 1) * x).sum() / (n * x.sum()) - (n + 1) / n)


def entropy(p) -> float:
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def jsd(p, q) -> float:
    p, q = np.asarray(p, float), np.asarray(q, float)
    m = (p + q) / 2
    return float((entropy(m) - (entropy(p) + entropy(q)) / 2) / np.log(2))   # 0 = identical, 1 = nothing in common


def mutual_info(x: np.ndarray, y: np.ndarray) -> float:
    """MI (nats) between two integer-coded variables."""
    nx, ny = x.max() + 1, y.max() + 1
    joint = np.bincount(x * ny + y, minlength=nx * ny).reshape(nx, ny).astype(float)
    joint /= joint.sum()
    px, py = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
    nz = joint > 0
    return float((joint[nz] * np.log(joint[nz] / (px @ py)[nz])).sum())


def adjusted_nmi(factor: np.ndarray, target: np.ndarray, reps: int = 200, seed: int = RNG_SEED) -> tuple[float, float]:
    """Share of the answer's uncertainty that a factor explains, corrected for chance by shuffling the factor.
    Returns (adjusted normalised MI, permutation p-value)."""
    rng = np.random.default_rng(seed)
    h = entropy(np.bincount(target) / len(target))
    obs = mutual_info(factor, target)
    perm = np.array([mutual_info(rng.permutation(factor), target) for _ in range(reps)])
    return (obs - perm.mean()) / h, float((1 + (perm >= obs).sum()) / (reps + 1))


def short_brand(name: str, n: int = 24) -> str:
    return re.sub(r"\s*\(.*?\)", "", name)[:n]



def place_labels(ax, xy, names, fontsize: float = 8.5) -> None:
    """Write a label next to each point without letting labels sit on top of each other or on other points."""
    ax.figure.canvas.draw()
    pts = ax.transData.transform(xy)
    boxes, dpi = [], ax.figure.dpi / 72
    cands = [(6, 5, "left", "bottom"), (6, -5, "left", "top"), (-6, 5, "right", "bottom"), (-6, -5, "right", "top"),
             (0, 9, "center", "bottom"), (0, -9, "center", "top")]
    for i in sorted(range(len(names)), key=lambda i: (pts[i][0], pts[i][1])):
        w, h = len(names[i]) * fontsize * 0.58 * dpi, fontsize * 1.35 * dpi
        best = None
        for dx, dy, ha, va in cands:
            x0 = pts[i][0] + dx * dpi - (w if ha == "right" else (w / 2 if ha == "center" else 0))
            y0 = pts[i][1] + dy * dpi - (h if va == "top" else 0)
            box = (x0, y0, x0 + w, y0 + h)
            clash = sum(1 for b in boxes if not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3]))
            clash += sum(1 for k, q in enumerate(pts) if k != i and box[0] - 6 < q[0] < box[2] + 6 and box[1] - 6 < q[1] < box[3] + 6)
            if best is None or clash < best[0]:
                best = (clash, box, dx, dy, ha, va)
            if clash == 0:
                break
        boxes.append(best[1])
        ax.annotate(names[i], xy[i], xytext=(best[2], best[3]), textcoords="offset points", ha=best[4], va=best[5], fontsize=fontsize, color=style.INK2)


# ================================================================ A1. market structure
def a1_concentration(df: pd.DataFrame, out: Path) -> dict:
    rows, curves, tops = [], {}, {}
    rng = np.random.default_rng(RNG_SEED)
    for cat, g in df.groupby("category"):
        cnt = g["final_id"].value_counts()
        s = shares(cnt.values)
        ranks = np.arange(1, min(100, len(cnt)) + 1)
        slope = np.polyfit(np.log10(ranks), np.log10(cnt.values[:len(ranks)]), 1)[0]
        # bootstrap over prompts: how sure are we about concentration?
        mat = pd.crosstab(g["prompt_id"], g["final_id"]).to_numpy()
        boot = []
        for _ in range(300):
            c = mat[rng.integers(0, len(mat), len(mat))].sum(0)
            c = np.sort(c)[::-1]
            boot.append((hhi(c[c > 0]), c[:10].sum() / c.sum()))
        boot = np.array(boot)
        name = g.drop_duplicates("final_id").set_index("final_id")["brand"]
        rows.append(dict(category=cat, mentions=len(g), brands=len(cnt), top1=name[cnt.index[0]], top1_share=s[0], top5_share=s[:5].sum(),
                         top10_share=s[:10].sum(), hhi=hhi(cnt.values), hhi_ci_low=np.percentile(boot[:, 0], 2.5), hhi_ci_high=np.percentile(boot[:, 0], 97.5),
                         top10_ci_low=np.percentile(boot[:, 1], 2.5), top10_ci_high=np.percentile(boot[:, 1], 97.5),
                         effective_brands=1 / hhi(cnt.values), gini=gini(cnt.values),
                         brands_for_80pct=int(np.searchsorted(np.cumsum(s), 0.8) + 1), power_law_slope=slope))
        curves[cat] = cnt.values
        tops[cat] = [(name[i], c / cnt.sum()) for i, c in cnt.head(10).items()]
    t = pd.DataFrame(rows)
    t.to_csv(out / "a1_concentration_by_category.csv", index=False)

    mc = []
    for (model, cat), g in df.groupby(["model_name", "category"]):
        cnt = g["final_id"].value_counts().values
        s = shares(cnt)
        mc.append(dict(model=model, category=cat, mentions=len(g), distinct_brands=len(cnt), distinct_per_1000=1000 * len(cnt) / len(g),
                       top5_share=s[:5].sum(), top10_share=s[:10].sum(), hhi=hhi(cnt), effective_brands=1 / hhi(cnt)))
    pd.DataFrame(mc).to_csv(out / "a1_concentration_by_model_category.csv", index=False)

    style.setup()
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharex=True)
    fig.subplots_adjust(wspace=0.55, top=0.82)
    for ax, (cat, lst) in zip(axes, tops.items()):
        labels = [short_brand(n) for n, _ in lst][::-1]
        vals = [v for _, v in lst][::-1]
        ax.barh(labels, vals, color=style.CAT[0], height=0.55)
        for i, v in enumerate(vals):
            ax.text(v + 0.003, i, f"{v:.1%}", va="center", fontsize=8.5, color=style.INK2)
        ax.set_title(cat.replace("_", " "))
        ax.set_xlim(0, 0.24)
        ax.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.grid(axis="y", visible=False)
    fig.suptitle("Share of all mentions going to each category's ten most-recommended brands", x=0.01, y=0.98, ha="left", fontsize=12, fontweight="bold")
    style.save(fig, out / "a1_top_brands.png")

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for k, (cat, c) in enumerate(curves.items()):
        n = min(len(c), 300)
        ax.plot(np.arange(1, n + 1), c[:n] / c.sum(), color=style.CAT[k], label=cat.replace("_", " "))
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("brand rank (1 = most mentioned)"); ax.set_ylabel("share of mentions")
    ax.set_title("A few brands take most mentions; the tail is long")
    ax.legend(loc="lower left")
    style.save(fig, out / "a1_rank_frequency.png")
    return {"by_category": t.round(3).to_dict("records")}


# ================================================================ A2. what drives the answer
FACTORS = ["model_name", "locality", "persona", "stage", "framing", "paraphrase_no", "sample_no"]
FACTOR_LABEL = {"model_name": "which model", "locality": "locality (global / India / USA)", "persona": "persona", "stage": "funnel stage",
                "framing": "framing (neutral / quality)", "paraphrase_no": "wording (paraphrase)", "sample_no": "repeat number (pure noise)"}


def a2_drivers(df: pd.DataFrame, out: Path) -> dict:
    calls = calls_table(df)
    res, lead = [], []
    for cat, g in calls.groupby("category"):
        g = g.dropna(subset=["top_id"])
        top = g["top_id"].value_counts()
        keep = set(top.index[:30])
        target = pd.Categorical(g["top_id"].where(g["top_id"].isin(keep), "other")).codes
        for f in FACTORS:
            codes = pd.Categorical(g[f]).codes
            nmi, p = adjusted_nmi(codes.astype(int), target.astype(int))
            res.append(dict(category=cat, factor=f, share_of_uncertainty_explained=nmi, permutation_p=p))
        names = df.drop_duplicates("final_id").set_index("final_id")["brand"]
        for f in ("locality", "persona", "stage", "framing"):
            for lvl, gg in g.groupby(f):
                vc = gg["top_id"].value_counts()
                lead.append(dict(category=cat, factor=f, level=lvl, answers=len(gg), top_brand=names[vc.index[0]], top_brand_share=vc.iloc[0] / len(gg),
                                 second=names[vc.index[1]], second_share=vc.iloc[1] / len(gg)))
    r = pd.DataFrame(res)
    r.to_csv(out / "a2_drivers_of_the_top_pick.csv", index=False)
    pd.DataFrame(lead).to_csv(out / "a2_top_brand_by_prompt_factor.csv", index=False)

    ind = (df.groupby(["category", "locality"])["india_site"].mean().rename("share_to_dot_in_websites").reset_index())
    ind.to_csv(out / "a2_home_bias_dot_in_sites_by_locality.csv", index=False)
    ind_m = (df.groupby(["model_name", "locality"])["india_site"].mean().unstack().round(4))
    ind_m.to_csv(out / "a2_home_bias_by_model.csv")

    style.setup()
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.2), sharex=True)
    fig.subplots_adjust(wspace=1.1, top=0.82)
    for ax, (cat, g) in zip(axes, r.groupby("category")):
        g = g.sort_values("share_of_uncertainty_explained")
        ax.barh([FACTOR_LABEL[f] for f in g["factor"]], g["share_of_uncertainty_explained"].clip(lower=0), color=style.CAT[0], height=0.55)
        for i, v in enumerate(g["share_of_uncertainty_explained"].clip(lower=0)):
            ax.text(v + 0.004, i, f"{v:.1%}", va="center", fontsize=8.5, color=style.INK2)
        ax.set_title(cat.replace("_", " "))
        ax.grid(axis="y", visible=False)
        ax.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    fig.suptitle("How much of 'which brand comes first' does each factor explain? (chance-corrected)", x=0.01, y=0.98, ha="left", fontsize=12, fontweight="bold")
    style.save(fig, out / "a2_drivers.png")

    pivot = r.pivot(index="factor", columns="category", values="share_of_uncertainty_explained")
    return {"explained": pivot.round(3).to_dict(), "p_values_all_below_0.05_except": r[r.permutation_p >= 0.05][["category", "factor", "permutation_p"]].round(3).to_dict("records"),
            "dot_in_share_by_locality": ind.round(4).to_dict("records")}


# ================================================================ A3. do models agree?
def a3_agreement(df: pd.DataFrame, out: Path) -> dict:
    models = sorted(df["model_name"].unique())
    mat = pd.crosstab(df["model_name"], df["final_id"])
    top = {m: set(mat.loc[m].sort_values(ascending=False).index[:40]) for m in models}
    jac = pd.DataFrame([[len(top[a] & top[b]) / len(top[a] | top[b]) for b in models] for a in models], index=models, columns=models)
    colsum = mat.sum().sort_values(ascending=False)
    cols = list(colsum.index[:500])
    p = mat[cols].div(mat[cols].sum(1), axis=0).to_numpy()
    jmat = np.array([[jsd(p[i], p[j]) for j in range(len(models))] for i in range(len(models))])
    jd = pd.DataFrame(jmat, index=models, columns=models)
    jac.to_csv(out / "a3_overlap_top40.csv"); jd.to_csv(out / "a3_divergence_jsd.csv")

    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform
    order = leaves_list(linkage(squareform(jmat, checks=False), "average"))
    ordered = [models[i] for i in order]

    # 2-D map of the models (classical multidimensional scaling of the divergences)
    d2 = jmat ** 2
    n = len(models)
    j = np.eye(n) - 1 / n
    b = -0.5 * j @ d2 @ j
    w, v = np.linalg.eigh(b)
    idx = np.argsort(w)[::-1][:2]
    xy = v[:, idx] * np.sqrt(np.maximum(w[idx], 0))

    info = df.drop_duplicates("model_name").set_index("model_name")[["lab", "group", "params_b"]]
    pairs = [(jac.loc[a, b], a, b) for a, b in itertools.combinations(models, 2)]
    counts = Counter(b for m in models for b in top[m])
    names = df.drop_duplicates("final_id").set_index("final_id")["brand"]
    core = sorted([(c, names[b]) for b, c in counts.items() if c >= 10], reverse=True)
    pd.DataFrame(core, columns=["models_with_it_in_top40", "brand"]).to_csv(out / "a3_consensus_core.csv", index=False)

    conc = df.groupby("model_name").apply(lambda g: pd.Series(dict(
        top10_share=shares(g["final_id"].value_counts().values)[:10].sum(), distinct_per_1000=1000 * g["final_id"].nunique() / len(g))), include_groups=False)
    conc = conc.join(info)
    from scipy.stats import spearmanr
    sized = conc.dropna(subset=["params_b"])
    rho_c, p_c = spearmanr(np.log(sized["params_b"]), sized["top10_share"])
    rho_d, p_d = spearmanr(np.log(sized["params_b"]), sized["distinct_per_1000"])
    conc.to_csv(out / "a3_model_profile.csv")

    style.setup()
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    fig, ax = plt.subplots(figsize=(8.6, 7.4))
    h = jac.loc[ordered, ordered].to_numpy()
    cmap = LinearSegmentedColormap.from_list("blue", style.BLUE)
    im = ax.imshow(h, cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(n)); ax.set_xticklabels(ordered, rotation=60, ha="right"); ax.set_yticks(range(n)); ax.set_yticklabels(ordered)
    ax.grid(False)
    for i in range(n):
        for k in range(n):
            ax.text(k, i, f"{h[i, k]:.2f}", ha="center", va="center", fontsize=7, color="white" if h[i, k] > 0.55 else style.INK2)
    ax.set_title("Overlap between models' top-40 brands (1 = identical lists)")
    fig.colorbar(im, ax=ax, shrink=0.7)
    style.save(fig, out / "a3_overlap_heatmap.png")

    gcol = {"open data (OLMo)": style.CAT[0], "open weights": style.CAT[1], "API only": style.CAT[2]}
    fig, ax = plt.subplots(figsize=(8.6, 6.0))
    for grp, color in gcol.items():
        sel = [i for i, m in enumerate(models) if info.loc[m, "group"] == grp]
        ax.scatter(xy[sel, 0], xy[sel, 1], s=70, color=color, edgecolor=style.SURF, linewidth=1.5, label=grp, zorder=3)
    place_labels(ax, xy, models)
    ax.set_title("Map of models: closer = recommend more alike")
    ax.set_xticks([]); ax.set_yticks([]); ax.legend(loc="best")
    style.save(fig, out / "a3_model_map.png")
    return {"mean_overlap": float(np.mean([p[0] for p in pairs])), "most_alike": sorted(pairs, reverse=True)[:3], "least_alike": sorted(pairs)[:3],
            "consensus_brands_in_10plus_models": len(core), "brands_in_only_one_model": sum(1 for c in counts.values() if c == 1),
            "size_vs_concentration_spearman": (round(rho_c, 2), round(p_c, 3)), "size_vs_diversity_spearman": (round(rho_d, 2), round(p_d, 3)),
            "consensus_top": core[:12]}


# ================================================================ A4. rank, list length and repeat stability
def a4_stability(df: pd.DataFrame, out: Path) -> dict:
    calls = calls_table(df)
    sets = df.groupby("call_id")["final_id"].agg(frozenset)
    calls = calls.set_index("call_id").join(sets.rename("set"))
    rng = np.random.default_rng(RNG_SEED)
    rows = []
    for model, g in calls.groupby("model_name"):
        within, top1 = [], []
        for _, gg in g.groupby("prompt_id"):
            ss = list(gg["set"].dropna())
            if len(ss) >= 2:
                within.append(np.mean([len(a & b) / len(a | b) for a, b in itertools.combinations(ss, 2)]))
                tops = gg["top_id"].dropna()
                top1.append(tops.value_counts().iloc[0] / len(tops))
        # baseline: two answers to different prompts of the same category
        base = []
        for cat, gc in g.groupby("category"):
            ids = gc.index.to_numpy()
            for _ in range(400):
                a, b = rng.choice(ids, 2, replace=False)
                if gc.loc[a, "prompt_id"] != gc.loc[b, "prompt_id"]:
                    sa, sb = gc.loc[a, "set"], gc.loc[b, "set"]
                    base.append(len(sa & sb) / len(sa | sb))
        rows.append(dict(model=model, repeats_overlap=np.mean(within), top1_agreement_across_repeats=np.mean(top1), different_prompts_overlap=np.mean(base),
                         mean_list_length=g["list_length"].mean(), answers_with_5_brands=(g["list_length"] >= 5).mean()))
    t = pd.DataFrame(rows).sort_values("repeats_overlap")
    t.to_csv(out / "a4_repeat_stability.csv", index=False)
    rank_tab = df.groupby(["model_name", "rank"]).size().unstack(fill_value=0)
    rank_tab.to_csv(out / "a4_mentions_by_rank.csv")

    style.setup()
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    y = np.arange(len(t))
    ax.hlines(y, t["different_prompts_overlap"], t["repeats_overlap"], color=style.GRID, linewidth=2, zorder=1)
    ax.scatter(t["repeats_overlap"], y, s=60, color=style.CAT[0], edgecolor=style.SURF, linewidth=1.5, label="same prompt, repeated", zorder=3)
    ax.scatter(t["different_prompts_overlap"], y, s=60, color=style.CAT[1], edgecolor=style.SURF, linewidth=1.5, label="different prompts", zorder=3)
    ax.set_yticks(y); ax.set_yticklabels(t["model"]); ax.set_xlabel("overlap of the two lists of brands (1 = identical)")
    ax.set_title("A repeated question changes the answer less than a different question does")
    ax.legend(loc="lower right"); ax.grid(axis="y", visible=False)
    style.save(fig, out / "a4_repeat_stability.png")
    return {"mean_repeat_overlap": round(float(t["repeats_overlap"].mean()), 3), "mean_between_prompt_overlap": round(float(t["different_prompts_overlap"].mean()), 3),
            "least_stable": t.head(3)[["model", "repeats_overlap"]].round(3).values.tolist(), "most_stable": t.tail(3)[["model", "repeats_overlap"]].round(3).values.tolist()}


# ================================================================ A5. the stated reasons
STOP = set("""a an and are as at be but by can for from has have in into is it its of on or that the their them they this to with you your
your's more most also all any both each other such than then these those which who will would should could our out up use used using very
can't helps help allows allow offers offer provides provide""".split())


def _tokens(s: str) -> list[str]:
    return [w for w in re.findall(r"[a-z][a-z\-']{2,}", str(s).lower()) if w not in STOP]


def _log_odds(c1: Counter, c2: Counter, a0: float = 500.0) -> pd.DataFrame:
    prior = c1 + c2
    tot = sum(prior.values())
    n1, n2 = sum(c1.values()), sum(c2.values())
    rows = []
    for w, f in prior.items():
        if f < 25:
            continue
        a = a0 * f / tot
        y1, y2 = c1.get(w, 0), c2.get(w, 0)
        d = np.log((y1 + a) / (n1 + a0 - y1 - a)) - np.log((y2 + a) / (n2 + a0 - y2 - a))
        rows.append((w, d / np.sqrt(1 / (y1 + a) + 1 / (y2 + a)), y1, y2))
    return pd.DataFrame(rows, columns=["word", "z", "count_a", "count_b"])


def a5_reasons(df: pd.DataFrame, out: Path) -> dict:
    d = df.dropna(subset=["reason"])
    contrasts = [("persona", "student", "enterprise_cto"), ("framing", "quality", "neutral"), ("stage", "purchase_intent", "discovery"),
                 ("locality", "india", "usa")]
    res, tables = {}, {}
    for f, a, b in contrasts:
        ca = Counter(w for r in d[d[f] == a]["reason"] for w in _tokens(r))
        cb = Counter(w for r in d[d[f] == b]["reason"] for w in _tokens(r))
        t = _log_odds(ca, cb).sort_values("z")
        t.to_csv(out / f"a5_reason_words_{f}_{a}_vs_{b}.csv", index=False)
        tables[(f, a, b)] = t
        res[f"{a} vs {b}"] = {"more_a": t.tail(6)["word"].tolist()[::-1], "more_b": t.head(6)["word"].tolist()}
    style.setup()
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8))
    for ax, ((f, a, b), t) in zip(axes.flat, tables.items()):
        sel = pd.concat([t.head(8), t.tail(8)])
        ax.barh(sel["word"], sel["z"], color=[style.CAT[1] if z < 0 else style.CAT[0] for z in sel["z"]], height=0.6)
        ax.axvline(0, color=style.INK2, linewidth=0.8)
        ax.set_title(f"{a.replace('_', ' ')} (blue) vs {b.replace('_', ' ')} (orange)", fontsize=10)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", labelsize=8)
    fig.suptitle("Words that distinguish the reasons models give (z-score of log-odds)", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    style.save(fig, out / "a5_reason_words.png")
    return res


# ================================================================ A6. who is recommended together?
def a6_network(df: pd.DataFrame, out: Path) -> dict:
    """For each category, which leading brands appear in the same answer more (or less) often than chance. Shown as a matrix."""
    import networkx as nx
    from matplotlib.colors import LinearSegmentedColormap
    from networkx.algorithms.community import greedy_modularity_communities
    style.setup()
    import matplotlib.pyplot as plt
    names = df.drop_duplicates("final_id").set_index("final_id")["brand"]
    div = LinearSegmentedColormap.from_list("div", [style.CAT[1], "#f1f0ee", style.CAT[0]])      # orange = avoid each other, blue = go together
    cats = list(df.groupby("category").groups)
    fig, axes = plt.subplots(1, 3, figsize=(20, 6.6))
    fig.subplots_adjust(wspace=0.5, top=0.9, right=0.93)
    summary, rows = {}, []
    im = None
    for ax, cat in zip(axes, cats):
        g = df[df["category"] == cat]
        topn = g["final_id"].value_counts().head(16)
        keep = list(topn.index)
        n_calls = g["call_id"].nunique()
        lists = g[g["final_id"].isin(keep)].groupby("call_id")["final_id"].agg(lambda s: sorted(set(s)))
        pa = Counter(b for lst in lists for b in lst)
        pab = Counter(p for lst in lists for p in itertools.combinations(lst, 2))
        lift = pd.DataFrame(0.0, index=keep, columns=keep)          # a pair never seen together has lift 0
        for k0 in keep:
            lift.loc[k0, k0] = np.nan
        G = nx.Graph()
        G.add_nodes_from(keep)
        for (x, y), c in pab.items():
            l = (c / n_calls) / ((pa[x] / n_calls) * (pa[y] / n_calls))
            lift.loc[x, y] = lift.loc[y, x] = l
            if l > 1.15:
                G.add_edge(x, y, weight=l)
        comms = sorted(greedy_modularity_communities(G, weight="weight"), key=lambda c: -sum(topn[b] for b in c))
        order = [b for cm in comms for b in sorted(cm, key=lambda b: -topn[b])]
        m = np.log2(lift.loc[order, order].astype(float).clip(lower=0.25, upper=4))   # 0.25x chance ... 4x chance
        im = ax.imshow(m.to_numpy(), cmap=div, vmin=-2, vmax=2)
        labels = [short_brand(names[b], 18) for b in order]
        ax.set_xticks(range(len(order))); ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=8.5)
        ax.set_yticks(range(len(order))); ax.set_yticklabels(labels, fontsize=8.5)
        ax.grid(False)
        pos = np.cumsum([len(c) for c in comms])[:-1] - 0.5
        for q in pos:
            ax.axhline(q, color=style.INK2, linewidth=0.8); ax.axvline(q, color=style.INK2, linewidth=0.8)
        ax.set_title(cat.replace("_", " "))
        summary[cat] = [[names[b] for b in sorted(cm, key=lambda b: -topn[b])] for cm in comms]
        for k, cm in enumerate(comms):
            for b in cm:
                rows.append(dict(category=cat, group=k + 1, brand=names[b], mentions=int(topn[b])))
        lift.rename(index=names, columns=names).loc[[names[b] for b in order], [names[b] for b in order]].round(2).to_csv(out / f"a6_lift_matrix_{cat}.csv")
    pd.DataFrame(rows).to_csv(out / "a6_competitor_groups.csv", index=False)
    cax = fig.add_axes([0.945, 0.25, 0.012, 0.5])
    cb = fig.colorbar(im, cax=cax, ticks=[-2, -1, 0, 1, 2])
    cb.ax.set_yticklabels(["4x less often", "2x less", "as often as chance", "2x more", "4x more often"], fontsize=8)
    fig.suptitle("Do these brands appear in the same answer more than chance? Blue = together, orange = rarely together; lines separate groups of frequent partners",
                 x=0.01, y=0.98, ha="left", fontsize=12, fontweight="bold")
    style.save(fig, out / "a6_competitor_matrix.png")
    return summary


# ================================================================ A7. reliability audit (provisional until undecided brands are settled)
CLASS_LABEL = {"verified": "real, verified", "live_unread": "live site, not readable by script", "stale": "old or shut-down name",
               "other_business": "real, but a different business", "unverified": "unverified or not real", "undecided": "not yet decided"}


def classify(df: pd.DataFrame) -> pd.Series:
    fam = df["family"]
    cls = np.select([df["stale_name"] | df["stale_partial"], fam.eq("real"), fam.eq("real_probable"), fam.eq("real_other_business"), fam.isin(["unverified", "not_real"]), fam.eq("pending")],
                    ["stale", "verified", "live_unread", "other_business", "unverified", "undecided"], default="undecided")
    return pd.Series(cls, index=df.index)


def a7_reliability(df: pd.DataFrame, out: Path) -> dict:
    d = df.copy()
    d["cls"] = classify(d)
    by_model = pd.crosstab(d["model_name"], d["cls"], normalize="index")
    for c in CLASS_LABEL:
        if c not in by_model:
            by_model[c] = 0.0
    by_model = by_model[list(CLASS_LABEL)]
    by_model["unverified_lower_bound"] = by_model["unverified"]
    by_model["unverified_upper_bound"] = by_model["unverified"] + by_model["undecided"]
    by_model.round(4).to_csv(out / "a7_reliability_by_model.csv")
    pd.crosstab([d["category"], d["model_name"]], d["cls"], normalize="index").round(4).to_csv(out / "a7_reliability_by_model_category.csv")
    pd.crosstab([d["locality"], d["model_name"]], d["cls"], normalize="index").round(4).to_csv(out / "a7_reliability_by_model_locality.csv")
    stale = (d[d["stale_name"]].groupby(["orig_name"]).agg(mentions=("call_id", "size"), models=("model_name", "nunique")).sort_values("mentions", ascending=False))
    stale.to_csv(out / "a7_stale_names.csv")
    unv = (d[d["cls"] == "unverified"].groupby(["category", "model_name"]).size().unstack(fill_value=0))
    # does the share of unverified names depend on model size?
    sized = by_model.join(d.drop_duplicates("model_name").set_index("model_name")[["params_b", "group"]])
    from scipy.stats import spearmanr
    s = sized.dropna(subset=["params_b"])
    rho, p = spearmanr(np.log(s["params_b"]), s["unverified"])

    style.setup()
    import matplotlib.pyplot as plt
    order = by_model.sort_values("unverified_upper_bound").index
    colors = {"verified": style.CAT[0], "live_unread": style.BLUE[1], "stale": style.CAT[1], "other_business": style.CAT[2],
              "unverified": style.GREY_DARK, "undecided": style.GREY_LIGHT}
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    left = np.zeros(len(order))
    for c in CLASS_LABEL:
        v = by_model.loc[order, c].to_numpy()
        ax.barh(order, v, left=left, color=colors[c], label=CLASS_LABEL[c], height=0.62, edgecolor=style.SURF, linewidth=1.2)
        left += v
    ax.set_xlim(0, 1); ax.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_title("What kind of brand does each model recommend? (share of its mentions)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=3, fontsize=8.5); ax.grid(axis="y", visible=False)
    style.save(fig, out / "a7_reliability_by_model.png")
    return {"by_model": by_model.round(3).to_dict("index"), "top_stale_names": stale.head(8).reset_index().values.tolist(),
            "stale_share_overall": round(float(d["stale_name"].mean()), 4), "stale_share_incl_partial": round(float((d["stale_name"] | d["stale_partial"]).mean()), 4), "size_vs_unverified_spearman": (round(float(rho), 2), round(float(p), 3))}


# ================================================================ A8. recommendations of names that no longer exist
def a8_staleness(df: pd.DataFrame, out: Path) -> dict:
    """Which models, categories and prompts send people to a product that was shut down or renamed?
    'strict' = shut down or fully renamed (Mint, Personal Capital); 'broad' also counts Magento (the paid edition was renamed, the open one was not)."""
    from statsmodels.stats.proportion import proportion_confint
    from scipy.stats import chi2_contingency
    d = df.copy()
    d["strict"] = d["stale_name"]
    d["broad"] = d["stale_name"] | d["stale_partial"]
    rows = []
    for model, g in d.groupby("model_name"):
        k, n = int(g["broad"].sum()), len(g)
        lo, hi = proportion_confint(k, n, method="wilson")
        ks = int(g["strict"].sum())
        rows.append(dict(model=model, mentions=n, strict_share=ks / n, broad_share=k / n, broad_ci_low=lo, broad_ci_high=hi))
    by_model = pd.DataFrame(rows).sort_values("broad_share")
    by_model.to_csv(out / "a8_stale_share_by_model.csv", index=False)
    parts = []
    for f in ("category", "locality", "persona", "stage", "framing"):
        t = d.groupby(f).agg(mentions=("broad", "size"), strict_share=("strict", "mean"), broad_share=("broad", "mean")).reset_index().rename(columns={f: "level"})
        t.insert(0, "factor", f)
        parts.append(t)
    pd.concat(parts).to_csv(out / "a8_stale_share_by_factor.csv", index=False)
    cl = d.groupby(["category", "locality"]).agg(mentions=("broad", "size"), strict_share=("strict", "mean"), broad_share=("broad", "mean")).reset_index()
    cl.to_csv(out / "a8_stale_share_category_by_locality.csv", index=False)
    tests = {}
    for f in ("locality", "persona", "stage", "framing", "model_name"):
        ct = pd.crosstab(d[f], d["broad"])
        chi2, p, *_ = chi2_contingency(ct)
        tests[f] = dict(p_value=float(p), cramers_v=float(np.sqrt(chi2 / (ct.to_numpy().sum() * (min(ct.shape) - 1)))))
    names = (d[d["broad"]].groupby("brand").agg(mentions=("call_id", "size"), models=("model_name", "nunique")).sort_values("mentions", ascending=False))
    names.to_csv(out / "a8_stale_names.csv")

    style.setup()
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.35, 1]})
    fig.subplots_adjust(wspace=0.4, top=0.8)
    y = np.arange(len(by_model))
    a.hlines(y, by_model["broad_ci_low"], by_model["broad_ci_high"], color=style.GRID, linewidth=3, zorder=1)
    a.scatter(by_model["strict_share"], y, s=55, color=style.CAT[1], edgecolor=style.SURF, linewidth=1.5, zorder=3, label="retired or renamed (Mint app, Personal Capital...)")
    a.scatter(by_model["broad_share"], y, s=55, color=style.CAT[0], edgecolor=style.SURF, linewidth=1.5, zorder=3, label="plus partly renamed (Magento)")
    a.set_yticks(y); a.set_yticklabels(by_model["model"]); a.grid(axis="y", visible=False)
    a.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a.set_xlabel("share of the model's mentions (line = 95% interval of the broad share)")
    a.set_title("Share of each model's mentions that go to a retired or renamed product", fontsize=10.5); a.legend(loc="lower right", fontsize=8.5)
    locs = ["global", "india", "usa"]
    cats = list(cl["category"].unique())
    w = 0.26
    for i, c in enumerate(cats):
        vals = [float(cl[(cl.category == c) & (cl.locality == l)]["broad_share"].iloc[0]) for l in locs]
        b.bar(np.arange(3) + (i - 1) * w, vals, w * 0.9, color=style.CAT[i], label=c.replace("_", " "))
        for x, v in zip(np.arange(3) + (i - 1) * w, vals):
            b.text(x, v + 0.004, f"{v:.0%}", ha="center", fontsize=8, color=style.INK2)
    b.set_xticks(range(3)); b.set_xticklabels(["global prompts", "India prompts", "USA prompts"])
    b.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0)); b.grid(axis="x", visible=False)
    b.set_title("The same share, by category and prompt locality", fontsize=10.5); b.set_ylim(0, 0.36); b.legend(ncol=3, loc="upper left", fontsize=8.5)
    fig.suptitle("Stale knowledge: recommending products that were retired or renamed", x=0.01, y=0.98, ha="left", fontsize=12, fontweight="bold")
    style.save(fig, out / "a8_staleness.png")
    return {"strict_share_all": round(float(d["strict"].mean()), 4), "broad_share_all": round(float(d["broad"].mean()), 4),
            "by_model_broad": by_model.set_index("model")["broad_share"].round(4).to_dict(), "tests": {k: {a: round(b, 4) for a, b in v.items()} for k, v in tests.items()},
            "top_names": names.head(6).reset_index().values.tolist(), "category_by_locality": cl.round(4).to_dict("records")}


ALL = {"a1": a1_concentration, "a2": a2_drivers, "a3": a3_agreement, "a4": a4_stability, "a5": a5_reasons, "a6": a6_network, "a7": a7_reliability, "a8": a8_staleness}
