"""Architecture and design diagrams for the README, the design document and the write-up. Run: python -m src.diagrams"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent.parent / "docs" / "images"
INK, INK2, BG = "#1f2328", "#57606a", "#fcfcfb"
TONE = {"collect": ("#e4f3fc", "#2a8fd6"), "clean": ("#e1f8f0", "#12b185"), "analyse": ("#dff6f8", "#0899a8"), "plain": ("#f1f5f7", "#8b9ba5")}


def _canvas(w, h, size):
    fig, ax = plt.subplots(figsize=size)
    fig.patch.set_facecolor(BG)
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title, lines=(), tone="plain", size=10.5, lsize=8.4):
    fill, edge = TONE[tone]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc=fill, ec=edge, lw=1.6))
    ax.text(x + w / 2, y + h - 1.5, title, ha="center", va="top", fontsize=size, fontweight="bold", color=INK)
    for i, ln in enumerate(lines):
        ax.text(x + w / 2, y + h - 4.5 - i * 2.5, ln, ha="center", va="top", fontsize=lsize, color=INK2)


def arrow(ax, x1, y1, x2, y2, color=INK2, rad=0.0, lw=1.6):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13, color=color, lw=lw, connectionstyle=f"arc3,rad={rad}"))


def save(fig, name):
    fig.savefig(OUT / name, dpi=170, bbox_inches="tight", facecolor=BG, pad_inches=0.3)
    plt.close(fig)


def pipeline():
    fig, ax = _canvas(160, 60, (16.5, 6.2))
    ax.text(1, 58.5, "How the audit works, end to end", fontsize=14, fontweight="bold", color=INK, va="top")
    ax.text(1, 54.6, "Ask many models the same questions, turn the answers into one clean table of brands, check the brands are real, then measure.", fontsize=9.5, color=INK2, va="top")
    stages = [
        ("1  Questions", ["648 prompts:", "3 categories x 4 stages", "x 3 personas x 3 places", "x 2 framings x 3 wordings"], "collect"),
        ("2  Ask 14 models", ["3 on a laptop (Ollama)", "7 on free Kaggle GPUs", "4 through cloud APIs", "~1,080 answers each"], "collect"),
        ("3  Store safely", ["one database per channel", "answer ID = fingerprint", "of the question asked", "saved one answer at a time"], "clean"),
        ("4  Read and match", ["repair broken JSON", "merge name variants", "(4 matching layers)", "to 3,188 brands"], "clean"),
        ("5  Check, measure", ["real, renamed or gone?", "(site, Wikidata, web", "search, hand checks)", "then statistics and ML"], "analyse"),
        ("6  Share", ["data tables, charts,", "one results summary,", "design notes,", "a write-up"], "analyse"),
    ]
    w, gap, x0, y0, h = 23, 3.8, 1, 24, 21
    for i, (t, ls, tone) in enumerate(stages):
        x = x0 + i * (w + gap)
        box(ax, x, y0, w, h, t, ls, tone)
        if i:
            arrow(ax, x - gap + 0.3, y0 + h / 2, x - 0.3, y0 + h / 2)
    for lbl, tone, i in (("collect", "collect", 0), ("clean", "clean", 2), ("analyse and share", "analyse", 4)):
        ax.text(x0 + i * (w + gap), 47.4, lbl.upper(), fontsize=8.6, fontweight="bold", color=TONE[tone][1])
    xs = x0 + 1 * (w + gap)
    for j, (nm, n) in enumerate((("Laptop", "3 models"), ("Kaggle", "7 models"), ("Cloud", "4 models"))):
        bx = xs - 2 + j * 9.4
        box(ax, bx, 6, 8.6, 10, nm, [n], "plain", size=9, lsize=8)
        arrow(ax, bx + 4.3, 16.4, xs + w / 2 + (j - 1) * 6, y0 - 0.2, color="#8b949e", lw=1.2)
    ax.text(xs + 11.5, 1.6, "three channels run in parallel, one database each, merged by answer ID", fontsize=8.4, ha="center", color=INK2)
    save(fig, "architecture.png")


def resolution():
    fig, ax = _canvas(160, 80, (16.5, 8.2))
    ax.text(1, 78.5, "Turning 70,552 brand mentions into 3,188 brands, and checking each one", fontsize=14, fontweight="bold", color=INK, va="top")
    ax.text(1, 74.6, "Models write one brand many ways (Shopify, Shopify Inc., shopify.com, Shopify Plus). Four layers merge them; four checks say what each brand is.", fontsize=9.3, color=INK2, va="top")
    ax.text(1, 69, "A  MATCHING: which names are the same brand?", fontsize=10.5, fontweight="bold", color=TONE["clean"][1])
    layers = [("1  Clean the name", ["ignore case and punctuation,", "drop Inc / Ltd / LLC"]), ("2  Group by website", ["same site = same brand;", "shared or placeholder sites", "are split by name instead"]),
              ("3  Same name, same site", ["join spellings that share", "both; ignore spacing", "(CommerceLayer = Commerce Layer)"]), ("4  Suggested merges", ["near-duplicates and product-of-", "company pairs go to a review", "queue; a person decides"])]
    w, gap = 35, 5.4
    for i, (t, ls) in enumerate(layers):
        x = 1 + i * (w + gap)
        box(ax, x, 53, w, 12.5, t, ls, "clean", size=10)
        if i:
            arrow(ax, x - gap + 0.3, 59, x - 0.3, 59)
    ax.text(1, 49.4, "70,552 mentions  ->  3,201 distinct brands  ->  3,188 after 37 reviewed merges", fontsize=9.4, color=INK, fontweight="bold")
    ax.text(1, 43, "B  VERIFYING: is it real, renamed or gone?", fontsize=10.5, fontweight="bold", color=TONE["analyse"][1])
    checks = [("1  Website check", ["does the site load and", "say the brand's name?"]), ("2  Public records", ["Wikidata and App Store, accepted", "only if the official website", "matches the brand's"]),
              ("3  Blind web search", ["search the name with no hint", "of the expected answer,", "then compare"]), ("4  Human decision", ["the researcher decides", "what is left and can", "override any earlier step"])]
    for i, (t, ls) in enumerate(checks):
        x = 1 + i * (w + gap)
        box(ax, x, 27, w, 12.5, t, ls, "analyse", size=10)
        if i:
            arrow(ax, x - gap + 0.3, 33, x - 0.3, 33)
    ax.text(1, 21.6, "RESULT: what the 70,552 mentions point to", fontsize=10.5, fontweight="bold", color=INK)
    parts = [("real, active", 67186, "#2a8fd6"), ("could not be verified", 1585, "#8b9ba5"), ("shut down or renamed", 1015, "#0f766e"), ("site unreadable, probably real", 663, "#9ed8f5"),
             ("other business, same name", 91, "#6ee7b7"), ("not real", 12, "#0b2a3a")]
    total = sum(p[1] for p in parts)
    x = 1
    for nm, n, col in parts:
        ww = 158 * n / total
        ax.add_patch(plt.Rectangle((x, 12), ww, 6, fc=col, ec="none"))
        if n == parts[0][1]:
            ax.text(x + ww / 2, 15, f"real, active  {n / total:.1%}", ha="center", va="center", color="white", fontsize=9.5, fontweight="bold")
        x += ww
    xx = 1
    for nm, n, col in parts[1:]:
        label = f"{nm}  {n / total:.1%}" if n / total >= 0.001 else f"{nm}  ({n} mentions)"
        ax.add_patch(plt.Rectangle((xx, 6.3), 1.5, 1.8, fc=col, ec="none"))
        ax.text(xx + 2.3, 7.2, label, fontsize=8.4, color=INK2, va="center")
        xx += 2.3 + len(label) * 0.78 + 3.2
    save(fig, "brand_matching.png")


def datamodel():
    fig, ax = _canvas(160, 66, (16.5, 6.9))
    ax.text(1, 64.5, "How the data fits together", fontsize=14, fontweight="bold", color=INK, va="top")
    ax.text(1, 60.6, "Raw answers are never edited. Everything after them can be rebuilt from them in seconds.", fontsize=9.3, color=INK2, va="top")
    w, gap = 22, 4.4
    cx = lambda i: 1 + i * (w + gap)
    ax.text(1, 54.4, "COLLECTED, THEN CLEANED", fontsize=8.6, fontweight="bold", color=TONE["collect"][1])
    row1 = [("prompts", ["648 questions", "with their factors"], "collect"), ("calls", ["15,120 planned answers", "one ID each"], "collect"), ("responses", ["raw text exactly", "as the model wrote it"], "collect"),
            ("mentions", ["70,552 brand mentions", "rank, reason, website"], "clean"), ("brands", ["3,201 distinct brands", "name and website"], "clean"), ("brand_final", ["3,188 merged brands,", "each with a status"], "clean")]
    for i, (t, ls, tone) in enumerate(row1):
        box(ax, cx(i), 38, w, 13, t, ls, tone, size=10.5)
        if i:
            arrow(ax, cx(i) - gap + 0.3, 44.5, cx(i) - 0.3, 44.5)
    ax.text(1, 31.2, "EVIDENCE ABOUT BRANDS, AND WHAT IS BUILT FROM IT", fontsize=8.6, fontweight="bold", color=TONE["analyse"][1])
    row2 = [("brand_currency", ["do the top 80 still exist", "under this name?"], "analyse"), ("brand_enrich", ["Wikidata facts,", "Wikipedia pageviews"], "analyse"), ("brand_webfacts", ["web-search facts:", "founded, staff, owner"], "analyse"),
            ("brand_incumbent", ["incumbent or challenger", "from four criteria"], "analyse"), ("outputs", ["data files, analysis", "tables and charts"], "plain"), ("brand_research", ["checks and decisions,", "and who made each"], "analyse")]
    for i, (t, ls, tone) in enumerate(row2):
        box(ax, cx(i), 14, w, 13, t, ls, tone, size=10)
    arrow(ax, cx(2) + w + 0.3, 20.5, cx(3) - 0.3, 20.5)                      # webfacts -> incumbent
    arrow(ax, cx(1) + w - 3, 27.7, cx(3) + 3, 27.7, rad=-0.35)               # enrich -> incumbent (over the top of webfacts)
    arrow(ax, cx(3) + w + 0.3, 20.5, cx(4) - 0.3, 20.5)                      # incumbent -> outputs
    arrow(ax, cx(5) + w / 2, 27.7, cx(5) + w / 2, 37.4)                      # research decides the status in brand_final
    arrow(ax, cx(5) + 3, 37.6, cx(4) + w - 3, 27.7, color="#8b949e", lw=1.2)  # brand_final -> outputs
    ax.text(cx(5) + w / 2 + 1.2, 32.4, "decides status", fontsize=7.8, color=INK2)
    ax.text(1, 8.2, "A mistake in matching or a new decision costs seconds: the tables after the raw answers are rebuilt, nothing is re-asked.", fontsize=8.8, color=INK2)
    ax.text(1, 4.6, "Decisions made by the researcher override automatic checks; each brand's status is the best evidence available.", fontsize=8.8, color=INK2)
    save(fig, "data_model.png")


def social():
    """1200x630 share card used by link previews (Open Graph / Twitter)."""
    fig = plt.figure(figsize=(12, 6.3), dpi=100)
    fig.patch.set_facecolor("#e7f4f8")
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 120); ax.set_ylim(0, 63); ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 0), 120, 63, fc="#e7f4f8", ec="none"))
    ax.add_patch(plt.Rectangle((0, 0), 3, 63, fc="#16808f", ec="none"))
    ax.text(9, 54, "AI RECOMMENDATION AUDIT", fontsize=15, fontweight="bold", color="#16808f", va="top")
    ax.text(9, 47, "Who do AI assistants\nreally recommend?", fontsize=44, fontweight="bold", color="#12343b", va="top", linespacing=1.12)
    ax.text(9, 22.5, "14 models  |  15,104 answers  |  70,552 brand mentions", fontsize=17, color="#4b6b70", va="top")
    for i, (big, small) in enumerate((("82%", "of CRM mentions go to 10 brands"), ("8-11%", "go to retired products"), ("71%", "of answers traced to their model"))):
        x = 9 + i * 36
        ax.add_patch(FancyBboxPatch((x, 5), 33, 13, boxstyle="round,pad=0.2,rounding_size=1.4", fc="white", ec="#c3dde3", lw=1.4))
        ax.text(x + 2.2, 15.6, big, fontsize=27, fontweight="bold", color="#16808f", va="top")
        ax.text(x + 2.2, 8.6, small, fontsize=11.5, color="#4b6b70", va="top")
    fig.savefig(OUT / "social.png", dpi=100, facecolor="#e7f4f8")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    pipeline(); resolution(); datamodel(); social()
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))
