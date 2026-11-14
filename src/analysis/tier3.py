"""Machine-learning and explainability analyses.

c1 fingerprint: can a classifier tell which of the 14 models wrote an answer, from the brands it listed and how it wrote them?
   (XGBoost, a logistic-regression baseline, SHAP for the brands that give each model away.)
c2 surrogate:   can a small, readable model reproduce which brand each LLM puts first from the prompt's factors alone?
   (decision trees, XGBoost, drop-one-factor importance, and the model's own consistency as the ceiling.)

Every score is measured on prompts the classifier has not seen: answers to the same question share the same factors and often the same brands, so
the split is by prompt (GroupKFold), never by answer.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import style
from .data import calls_table

SEED = 7
MIN_SUPPORT = 20          # a brand must appear in this many answers to be a feature


def _cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("blue", ["#ffffff"] + style.BLUE)


def _answers_matrix(df: pd.DataFrame):
    """One row per answer: brands listed (present / first), list length and writing-style numbers."""
    from sklearn.feature_extraction import DictVectorizer
    calls = calls_table(df).set_index("call_id")
    d = df.copy()
    d["reason_words"] = d["reason"].fillna("").str.split().str.len()
    style_df = d.groupby("call_id").agg(mean_reason_words=("reason_words", "mean"), india_site_share=("india_site", "mean"),
                                        domain_missing_share=("domain", lambda s: s.isna().mean()))
    calls = calls.join(style_df)
    brand_feats = {cid: {} for cid in calls.index}
    for cid, rank, fid in zip(d["call_id"], d["rank"], d["final_id"]):
        brand_feats[cid]["b:" + fid] = 1
        if rank == 1:
            brand_feats[cid]["first:" + fid] = 1
    names_of = d.drop_duplicates("final_id").set_index("final_id")["brand"].to_dict()
    ids = list(calls.index)
    bv = DictVectorizer(sparse=True)
    B = bv.fit_transform([brand_feats[i] for i in ids]).tocsc()
    keep = np.flatnonzero(np.diff(B.indptr) >= MIN_SUPPORT)
    B = B[:, keep].tocsr()
    bnames = [bv.feature_names_[k] for k in keep]
    bnames = [f"{n.split(':')[0]}: {names_of.get(n.split(':', 1)[1], n.split(':', 1)[1])}" for n in bnames]
    S = calls[["list_length", "mean_reason_words", "india_site_share", "domain_missing_share"]].fillna(0).to_numpy(float)
    return calls, B, bnames, S, ["style: list length", "style: reason length (words)", "style: share of .in sites", "style: share without a website"]


def _xgb(n_classes: int, rounds: int = 150):
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=rounds, max_depth=5, learning_rate=0.2, subsample=0.8, colsample_bytree=0.6, tree_method="hist",
                         objective="multi:softprob", num_class=n_classes, random_state=SEED, n_jobs=-1, verbosity=0)


def _cv_predict(make_model, X, y, groups, k=5):
    from sklearn.model_selection import GroupKFold
    proba = np.zeros((X.shape[0], len(np.unique(y))))
    models = []
    for tr, te in GroupKFold(n_splits=k).split(X, y, groups):
        m = make_model()
        m.fit(X[tr], y[tr])
        proba[te] = m.predict_proba(X[te])
        models.append((m, te))
    return proba, models


def _scores(y, proba):
    from sklearn.metrics import accuracy_score, f1_score
    pred = proba.argmax(1)
    top3 = np.mean([yy in np.argsort(-p)[:3] for yy, p in zip(y, proba)])
    return dict(accuracy=accuracy_score(y, pred), macro_f1=f1_score(y, pred, average="macro"), top3_accuracy=float(top3))


def c1_fingerprint(df: pd.DataFrame, out: Path) -> dict:
    import scipy.sparse as sp
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    from sklearn.pipeline import make_pipeline
    calls, B, bnames, S, snames = _answers_matrix(df)
    le = LabelEncoder().fit(calls["model_name"])
    y = le.transform(calls["model_name"])
    groups = calls["prompt_id"].to_numpy()
    K = len(le.classes_)
    X_all = sp.hstack([B, sp.csr_matrix(S)]).tocsr()
    fnames = bnames + snames
    X_brand = B.tocsr()
    X_style = sp.csr_matrix(S)

    rows, proba_main, models_main = [], None, None
    for label, X in (("brands + writing style (main)", X_all), ("brands only", X_brand), ("writing style only", X_style)):
        p, mods = _cv_predict(lambda: _xgb(K), X, y, groups)
        rows.append(dict(variant="XGBoost: " + label, **_scores(y, p)))
        if label.endswith("(main)"):
            proba_main, models_main = p, mods
    lr, _ = _cv_predict(lambda: make_pipeline(StandardScaler(with_mean=False), LogisticRegression(max_iter=400, C=0.1)), X_all, y, groups)
    rows.append(dict(variant="logistic regression: brands + writing style", **_scores(y, lr)))
    rows.append(dict(variant="guessing (most common model)", accuracy=float(np.bincount(y).max() / len(y)), macro_f1=float("nan"), top3_accuracy=3 / K))
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "c1_fingerprint_scores.csv", index=False)

    # who is confused with whom
    from sklearn.metrics import confusion_matrix
    pred = proba_main.argmax(1)
    cm = confusion_matrix(y, pred, labels=range(K))
    cmn = cm / cm.sum(1, keepdims=True)
    lab_of = calls.drop_duplicates("model_name").set_index("model_name")["lab"]
    order = sorted(range(K), key=lambda i: (lab_of[le.classes_[i]], le.classes_[i]))
    names = [le.classes_[i] for i in order]
    pd.DataFrame(cmn[np.ix_(order, order)], index=names, columns=names).round(4).to_csv(out / "c1_fingerprint_confusion.csv")
    per = []
    for i in range(K):
        r = cmn[i].copy(); r[i] = 0
        j = int(r.argmax())
        same_lab = sum(cmn[i, j2] for j2 in range(K) if lab_of[le.classes_[j2]] == lab_of[le.classes_[i]] and j2 != i)
        per.append(dict(model=le.classes_[i], lab=lab_of[le.classes_[i]], recall=cmn[i, i], most_confused_with=le.classes_[j], share_of_its_answers_given_that_label=cmn[i, j],
                        share_labelled_as_a_same_lab_model=same_lab))
    per = pd.DataFrame(per).sort_values("recall", ascending=False)
    per.to_csv(out / "c1_fingerprint_by_model.csv", index=False)

    # SHAP on the held-out answers of one fold: which features push towards each model
    m, te = models_main[0]
    rng = np.random.default_rng(SEED)
    pick = rng.choice(te, size=min(1200, len(te)), replace=False)
    Xs = X_all[pick].toarray()
    # exact TreeSHAP values from XGBoost itself (the shap package's explainer does not read multi-class XGBoost 3.x models)
    import xgboost as xgb
    contrib = m.get_booster().predict(xgb.DMatrix(Xs), pred_contribs=True)      # (rows, classes, features + bias)
    sv = contrib[:, :, :-1].transpose(0, 2, 1)                                   # (rows, features, classes)
    # signature = a brand the model actually lists (feature present), counted only when at least 8 of its held-out answers have it;
    # a brand's ABSENCE can also push towards a model, but that is not something that "gives the model away"
    sig = []
    for k in range(K):
        rows_k = np.flatnonzero(y[pick] == k)
        if len(rows_k) == 0:
            continue
        present = Xs[rows_k] > 0
        cand = []
        for f in range(len(fnames)):
            if fnames[f].startswith("style:"):
                continue
            n_present = int(present[:, f].sum())
            if n_present >= 8:
                cand.append((float(sv[rows_k, f, k][present[:, f]].mean()), f, n_present))
        for val, f, n_present in sorted(cand, reverse=True)[:8]:
            sig.append(dict(model=le.classes_[k], feature=fnames[f], mean_shap_when_present=val, answers_with_it=n_present,
                            present_in_share_of_its_answers=float(present[:, f].mean()), present_in_share_of_all_answers=float((Xs[:, f] > 0).mean())))
    sig = pd.DataFrame(sig)
    sig.to_csv(out / "c1_fingerprint_signatures.csv", index=False)
    overall = pd.DataFrame({"feature": fnames, "mean_abs_shap": np.abs(sv).mean((0, 2))}).sort_values("mean_abs_shap", ascending=False)
    overall.head(30).to_csv(out / "c1_fingerprint_top_features.csv", index=False)

    style.setup()
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(15.5, 6.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1], wspace=0.55, top=0.82)
    a = fig.add_subplot(gs[0])
    im = a.imshow(cmn[np.ix_(order, order)], cmap=_cmap(), vmin=0, vmax=1)
    a.set_xticks(range(K)); a.set_xticklabels(names, rotation=60, ha="right", fontsize=8); a.set_yticks(range(K)); a.set_yticklabels(names, fontsize=8)
    for i in range(K):
        for j in range(K):
            v = cmn[np.ix_(order, order)][i, j]
            if v >= 0.08:
                a.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=6.5, color="white" if v > 0.5 else style.INK2)
    a.set_xlabel("model the classifier guessed"); a.set_ylabel("model that actually wrote the answer")
    a.set_title("Who is mistaken for whom (rows add to 100%; models ordered by lab)", fontsize=10)
    b = fig.add_subplot(gs[1])
    y_ = np.arange(K)
    pr = per.sort_values("recall")
    b.barh(y_, pr["recall"], color=style.CAT[0], height=0.62)
    b.axvline(1 / K, color=style.INK2, linewidth=1, linestyle=":")
    b.text(1 / K + 0.01, K - 0.4, "chance (7%)", fontsize=8, color=style.INK2)
    b.set_yticks(y_); b.set_yticklabels(pr["model"], fontsize=8.5); b.grid(axis="y", visible=False)
    b.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    b.set_xlabel("share of the model's answers correctly identified"); b.set_title("How recognisable each model is", fontsize=10)
    main = summary.iloc[0]
    fig.suptitle(f"Model fingerprinting: {main['accuracy']:.0%} of unseen answers traced to the right model out of 14 (top-3: {main['top3_accuracy']:.0%})",
                 x=0.01, y=0.98, ha="left", fontsize=12, fontweight="bold")
    style.save(fig, out / "c1_fingerprint.png")

    fig, axes = plt.subplots(2, 7, figsize=(17, 6.2))
    fig.subplots_adjust(top=0.86, hspace=0.55, wspace=1.9, left=0.02, right=0.99)
    for ax, k in zip(axes.ravel(), order):
        s = sig[sig["model"] == le.classes_[k]].head(5).iloc[::-1]
        ax.barh(range(len(s)), s["mean_shap_when_present"], color=style.CAT[1], height=0.6)
        ax.set_yticks(range(len(s))); ax.set_yticklabels([f[:26] for f in s["feature"]], fontsize=6.8); ax.grid(axis="y", visible=False)
        ax.tick_params(axis="x", labelsize=6.5); ax.set_title(le.classes_[k], fontsize=8.5)
    fig.suptitle("What gives each model away: the five brands that, when listed, push a held-out answer most strongly towards it (SHAP)", x=0.01, y=0.97, ha="left", fontsize=11.5, fontweight="bold")
    style.save(fig, out / "c1_fingerprint_signatures.png")
    return {"answers": int(len(y)), "features": len(fnames), "scores": summary.round(4).to_dict("records"),
            "most_recognisable": per.head(3)[["model", "recall"]].round(3).to_dict("records"), "least_recognisable": per.tail(3)[["model", "recall", "most_confused_with"]].round(3).to_dict("records"),
            "top_features": overall.head(8)["feature"].tolist()}


def c2_surrogate(df: pd.DataFrame, out: Path) -> dict:
    from sklearn.model_selection import GroupKFold
    from sklearn.tree import DecisionTreeClassifier, export_text
    from xgboost import XGBClassifier
    calls = calls_table(df)
    factors = ["category", "stage", "persona", "locality", "framing", "paraphrase_no"]
    calls = calls.dropna(subset=["top_brand"])
    calls["paraphrase_no"] = calls["paraphrase_no"].astype(str)
    X_all = pd.get_dummies(calls[factors].astype(str))
    rows, imp_rows, rules = [], [], []
    for model, g in calls.groupby("model_name"):
        top = g["top_brand"].value_counts().head(10).index
        yb = g["top_brand"].where(g["top_brand"].isin(top), "(other)")
        classes = sorted(yb.unique()); y = yb.map({c: i for i, c in enumerate(classes)}).to_numpy()
        X = X_all.loc[g.index].to_numpy(float)
        groups = g["prompt_id"].to_numpy()

        def run(make, cols=None, fold_baseline=False):
            pred = np.zeros(len(y), int)
            for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
                Xt = X if cols is None else X[:, cols]
                if fold_baseline:           # the answer that is most common within the question's category in the training prompts
                    cat = g["category"].to_numpy()
                    maj = pd.Series(y[tr]).groupby(cat[tr]).agg(lambda s: s.value_counts().idxmax())
                    pred[te] = [maj.get(c, np.bincount(y[tr]).argmax()) for c in cat[te]]
                else:
                    m = make(); m.fit(Xt[tr], y[tr]); pred[te] = m.predict(Xt[te])
            return float((pred == y).mean())

        base = run(None, fold_baseline=True)
        t3 = run(lambda: DecisionTreeClassifier(max_depth=3, random_state=SEED))
        t5 = run(lambda: DecisionTreeClassifier(max_depth=5, random_state=SEED))
        ncl = len(classes)
        xg = lambda: XGBClassifier(n_estimators=80, max_depth=4, learning_rate=0.2, objective="multi:softprob", num_class=ncl, verbosity=0, random_state=SEED, n_jobs=-1)
        # XGBoost needs every class present in a training fold; with grouped folds a rare class can be missing, so remap on the fly
        def run_xgb(cols=None):
            pred = np.zeros(len(y), int)
            for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
                Xt = X if cols is None else X[:, cols]
                present = np.unique(y[tr]); mp = {c: i for i, c in enumerate(present)}
                m = XGBClassifier(n_estimators=80, max_depth=4, learning_rate=0.2, objective="multi:softprob", num_class=len(present), verbosity=0, random_state=SEED, n_jobs=-1)
                m.fit(Xt[tr], np.array([mp[c] for c in y[tr]])); pred[te] = present[m.predict(Xt[te])]
            return float((pred == y).mean())
        full = run_xgb()
        # ceiling: predict each answer from the model's OTHER answers to the same prompt (an answer never predicts itself); only prompts asked more than once
        hit, tot = 0, 0
        for _, idx in pd.Series(np.arange(len(y))).groupby(groups):
            idx = idx.to_numpy()
            if len(idx) < 2:
                continue
            for i in idx:
                others = y[idx[idx != i]]
                hit += int(np.bincount(others).argmax() == y[i]); tot += 1
        ceiling = hit / tot if tot else float("nan")
        agree = []
        for _, gp in g.groupby("prompt_id"):
            v = gp["top_brand"].to_numpy()
            if len(v) >= 2:
                agree.append(np.mean([v[i] == v[j] for i in range(len(v)) for j in range(i + 1, len(v))]))
        repeat = float(np.mean(agree)) if agree else float("nan")
        rows.append(dict(model=model, answers=len(g), first_place_classes=ncl, guess_by_category=base, tree_depth3=t3, tree_depth5=t5, xgboost=full, ceiling_prompt_usual_answer=ceiling, repeats_itself_same_prompt=repeat))
        for f in factors:                                           # retrain without one factor; the drop in accuracy is that factor's importance
            keep = [i for i, c in enumerate(X_all.columns) if not c.startswith(f + "_")]
            imp_rows.append(dict(model=model, factor=f, accuracy_loss=full - run_xgb(keep)))
        tree = DecisionTreeClassifier(max_depth=3, random_state=SEED).fit(X, y)
        rules.append(f"==== {model} ====  (surrogate: depth-3 decision tree; classes = first-place brand)\n"
                     f"fidelity on unseen prompts {t3:.0%}; guessing the category's usual brand {base:.0%}; its own other answers to the same prompt predict it {ceiling:.0%}; the model gives the same first brand on a repeated question {repeat:.0%} of the time\n"
                     f"classes: {', '.join(f'{i}={c}' for i, c in enumerate(classes))}\n" + export_text(tree, feature_names=list(X_all.columns), show_weights=False) + "\n")
    res = pd.DataFrame(rows).sort_values("xgboost", ascending=False)
    res.to_csv(out / "c2_surrogate_fidelity.csv", index=False)
    imp = pd.DataFrame(imp_rows)
    imp.pivot(index="model", columns="factor", values="accuracy_loss").loc[res["model"]].to_csv(out / "c2_surrogate_factor_importance.csv")
    (out / "c2_surrogate_rules.txt").write_text("\n".join(rules), encoding="utf-8")

    style.setup()
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1.25, 1]})
    fig.subplots_adjust(wspace=0.5, top=0.82)
    r = res.sort_values("xgboost"); y_ = np.arange(len(r))
    a.scatter(r["guess_by_category"], y_, s=40, marker="x", color=style.INK2, label="guess: category's usual brand", zorder=3)
    a.scatter(r["tree_depth3"], y_, s=55, color=style.CAT[0], edgecolor=style.SURF, linewidth=1.2, label="readable tree (depth 3)", zorder=3)
    a.scatter(r["xgboost"], y_, s=55, color=style.CAT[1], edgecolor=style.SURF, linewidth=1.2, label="XGBoost", zorder=3)
    a.scatter(r["ceiling_prompt_usual_answer"], y_, s=70, marker="|", color=style.CAT[2], linewidth=2.4, label="ceiling: its own other answers to the same prompt", zorder=2)
    a.set_yticks(y_); a.set_yticklabels(r["model"]); a.grid(axis="y", visible=False)
    a.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a.set_xlabel("how often it predicts the model's first-place brand on unseen prompts"); a.legend(loc="upper left", fontsize=8, framealpha=0.9)
    a.set_title("How well prompt factors alone explain what each model puts first", fontsize=10)
    pv = imp.pivot(index="model", columns="factor", values="accuracy_loss").loc[r["model"]][factors].iloc[::-1]     # same top-to-bottom order as the left panel
    im = b.imshow(pv.to_numpy() * 100, cmap=_cmap(), aspect="auto", vmin=0, vmax=35)          # the category column is far larger than the rest and would hide them, so the scale stops at 35 points
    b.set_xticks(range(len(factors))); b.set_xticklabels(factors, rotation=35, ha="right", fontsize=8.5); b.set_yticks(range(len(pv))); b.set_yticklabels(pv.index, fontsize=8)
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            v = pv.iat[i, j] * 100
            if abs(v) >= 0.5:
                b.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7, color="white" if v > 21 else style.INK2)
    b.set_title("Which factor each model leans on (accuracy points lost without it; paraphrase = noise level)", fontsize=9.5)
    fig.suptitle("Surrogate models: explaining each LLM's first pick from the prompt alone", x=0.01, y=0.98, ha="left", fontsize=12, fontweight="bold")
    style.save(fig, out / "c2_surrogate.png")
    return {"fidelity": res.set_index("model")[["guess_by_category", "tree_depth3", "xgboost", "ceiling_prompt_usual_answer", "repeats_itself_same_prompt"]].round(3).to_dict("index"),
            "mean": res[["guess_by_category", "tree_depth3", "tree_depth5", "xgboost", "ceiling_prompt_usual_answer", "repeats_itself_same_prompt"]].mean().round(3).to_dict(),
            "factor_importance_mean": imp.groupby("factor")["accuracy_loss"].mean().round(4).to_dict()}


ALL = {"c1": c1_fingerprint, "c2": c2_surrogate}
