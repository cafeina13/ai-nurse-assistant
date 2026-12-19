"""Draws the paper's figures into docs/paper/figures/ (PNG, 400 dpi, one column wide).

    uv run --with matplotlib python docs/paper/figures.py            # pipeline and trade-off
    uv run --with playwright python docs/paper/figures.py --board    # the demo board, in Edge

The trade-off chart is drawn from the saved records in experiments/, never from typed-in numbers.
The board needs the demo server running (uv run uvicorn backend.app:app --port 8000); it plays the
synthetic shift and photographs the board when all three urgencies wait on it.
"""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
EXPERIMENTS = HERE.parent.parent / "experiments"
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
WIDTH = 3.5  # inches: one column


def pipeline(plt) -> None:
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    fig, ax = plt.subplots(figsize=(WIDTH, 3.9))
    ax.set_xlim(-1, 101), ax.axis("off")

    def box(x, y, w, h, title, detail="", fill="#ffffff", edge=INK, style="-"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6", fc=fill, ec=edge,
                                    lw=0.8, ls=style))
        cy = y + h / 2
        ax.text(x + w / 2, cy + (2.0 if detail else 0), title, ha="center", va="center", fontsize=7.0, color=INK,
                fontweight="bold")
        if detail:
            ax.text(x + w / 2, cy - 2.3, detail, ha="center", va="center", fontsize=6.4, color=INK)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=7, lw=0.8, color=INK,
                                     shrinkA=0, shrinkB=0))

    light, warm = "#e8f1fc", "#fdeee6"
    box(0, 97, 74, 9.5, "Request", "“annem nefes alamıyor” (mum cannot breathe)")
    steps = [("Fold text", "lower case, Turkish letters to ASCII", "#ffffff", "-"),
             ("Classifier", "TF-IDF or BERTurk: cell and confidence", light, "-"),
             ("Protocol", "59 facts, 47 lines: may raise to critical", warm, "-"),
             ("Safety rules", "51 red-flag phrases: may raise to critical", warm, "-"),
             ("Flags", "ring, silent on top, or “not sure: check”", "#ffffff", "-"),
             ("Negation veto (final engine only)", "BERTurk and status model: may lower to soon", light, "--"),
             ("Patient context", "cannot walk alone: toilet help becomes soon", "#ffffff", "-")]
    top, h, gap = 97, 9.5, 4
    for i, (title, detail, fill, style) in enumerate(steps):
        y = top - (i + 1) * (h + gap)
        arrow(37, y + h + gap, 37, y + h)
        box(0, y, 74, h, title, detail, fill, style=style)
    last = top - len(steps) * (h + gap)
    arrow(37, last, 37, last - gap)
    box(0, last - gap - h, 74, h, "Nurse board", "urgency first, then waiting time")
    y = last - gap - h
    # what each layer adds to the reason line
    ax.text(88.5, 101.7, "Reason shown\nto the nurse", ha="center", va="center", fontsize=6.6, color=MUTED, style="italic")
    for i, text in ((1, "model %100"), (2, "protokol: nefes\n+ yapamama"), (3, "kural: nefes\nalamı- (stem)")):
        cy = top - (i + 1) * (h + gap) + h / 2
        ax.plot([74, 77], [cy, cy], color=MUTED, lw=0.6, ls=":")
        ax.text(78, cy, text, ha="left", va="center", fontsize=6.2, color=INK)
    ax.set_ylim(y - 1, 107.5)
    fig.savefig(OUT / "pipeline.png", dpi=400, bbox_inches="tight", pad_inches=0.02)


def tradeoff(plt) -> None:
    post = json.loads(next(iter(sorted(EXPERIMENTS.glob("posthoc_*.json"), reverse=True))).read_text(encoding="utf-8"))
    stats = json.loads((EXPERIMENTS / "stats_20261216.json").read_text(encoding="utf-8"))
    opponents = {"test/fresh_v2": json.loads((EXPERIMENTS / "opponents_paired_20261216.json").read_text(encoding="utf-8")),
                 "test/fresh_v3": json.loads((EXPERIMENTS / "opponents_fresh3_20261216.json").read_text(encoding="utf-8"))}
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.7), sharey=True)
    for ax, bank, title in zip(axes, opponents, ("Second set (n = 420)", "Third set (n = 624)")):
        ax.add_patch(plt.Rectangle((0, 95), 5, 6, color="#f0f0f0", lw=0, zorder=0))
        ax.text(0.35, 100.2, "target", fontsize=6, color=MUTED, va="center")
        pts = [(100 * r[bank]["false_critical"], 100 * r[bank]["recall"]) for r in post["cutoff_curve"]]
        curve, = ax.plot(*zip(*pts), color=BLUE, lw=1.3, marker="o", ms=2.2, zorder=3, label="Final engine, lower cutoffs")
        frozen, = ax.plot(*pts[0], color=BLUE, marker="o", ms=7, mec="white", mew=0.8, ls="", zorder=5, label="Final engine, as frozen")
        for row, (x, y) in zip(post["cutoff_curve"], pts):
            if row["cut"] in (0.2, 0.1, 0.05):
                ax.annotate(str(row["cut"]), (x, y), xytext=(2.5, -7), textcoords="offset points", fontsize=5.8, color=MUTED)
        f = stats["TF-IDF hybrid"][bank]
        first, = ax.plot(100 * f["false_critical"]["rate"], 100 * f["critical_recall"]["rate"], color=AQUA, marker="s", ms=6,
                         mec="white", mew=0.8, ls="", zorder=4, label="First engine")
        handles = [frozen, curve, first]
        for key, marker, label in (("Llama 3.1 8B few-shot", "^", "Llama 3.1 8B, few-shot"),
                                   ("Turkish Llama 8B (Cosmos) few-shot", "D", "Turkish Llama 8B, few-shot")):
            r = opponents[bank][key][bank]
            h, = ax.plot(100 * r["false_critical"]["rate"], 100 * r["critical_recall"]["rate"], color=ORANGE, marker=marker,
                         ms=6.5 if marker == "^" else 5, mec="white", mew=0.8, ls="", zorder=4, label=label)
            handles.append(h)
        ax.set_title(title, fontsize=7.5, color=INK, pad=4)
        ax.set_xlim(0, 20.5), ax.set_ylim(76, 101)
        ax.set_xticks([0, 5, 10, 15, 20]), ax.set_yticks([80, 85, 90, 95, 100])
        ax.grid(color=GRID, lw=0.5), ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#b5b5b5")
        ax.tick_params(labelsize=6.8, colors=MUTED, length=0)
    axes[0].set_ylabel("Critical recall (%)", fontsize=7.2, color=INK)
    fig.supxlabel("False criticals (% of non-critical requests)", fontsize=7.2, color=INK, y=0.215)
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=6.5, frameon=False, handlelength=1.6,
               columnspacing=1.2, borderaxespad=0)
    fig.subplots_adjust(left=0.115, right=0.985, top=0.93, bottom=0.33, wspace=0.12)
    fig.savefig(OUT / "tradeoff.png", dpi=400)


def board(url: str) -> None:
    """Plays the shift with a scripted nurse (criticals answered after 10 minutes, the rest after 40)
    and stops at the first moment when a critical, a soon and a routine request all wait."""
    from datetime import datetime

    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge")
        page = browser.new_page(viewport={"width": 760, "height": 800}, device_scale_factor=3)
        page.goto(f"{url}/board")
        page.select_option("#speed", "600")
        page.click("#replay")
        while True:
            page.wait_for_timeout(250)
            state = page.request.get(f"{url}/api/state").json()
            cards, now = state["cards"], datetime.fromisoformat(state["now"])
            if {c["urgency"] for c in cards} == {"critical", "soon", "routine"} and len(cards) >= 4:
                break
            if state["replay"] == "finished":
                raise SystemExit("the shift ended before all three urgencies waited together")
            for c in cards:
                limit = 10 if c["urgency"] == "critical" else 40
                if (now - datetime.fromisoformat(c["created_at"])).total_seconds() > limit * 60:
                    page.request.post(f"{url}/api/requests/{c['id']}/complete",
                                      data={"nurse_id": state["nurses"][0]["id"], "really_critical": True})
        page.click("#replay")  # the same button pauses a running shift
        page.wait_for_timeout(800)
        cards = page.locator(".card")
        last = cards.nth(min(cards.count(), 5) - 1).bounding_box()
        page.screenshot(path=str(OUT / "board.png"), clip={"x": 0, "y": 0, "width": 760, "height": last["y"] + last["height"] + 8})
        browser.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--board", action="store_true", help="only photograph the demo board")
    parser.add_argument("--url", default="http://localhost:8000")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.board:
        board(args.url)
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    pipeline(plt)
    tradeoff(plt)


if __name__ == "__main__":
    main()
