"""Figures 1 to 5 of the version 1.2 paper, written to paper/figures_v1.2/.

Run:   python benchmark/v1_2/make_figures.py                      all figures, from tracked files alone
       python benchmark/v1_2/make_figures.py --only 3             one figure
       python benchmark/v1_2/make_figures.py --refresh-timelines  first recompute the points of Figure 5

Reads: results/v1_1/results_test.json (Figures 1, 2 and 4), results/v1_1/results_holdout.json (Figure 4),
       results/v1_2/breakdowns.json (Figure 3) and results/v1_2/figure5_timelines.json (Figure 5).
Only --refresh-timelines needs the prediction archive and the state tables (locations in common.py). It
averages the four seeds of each track's selected Dust2 model at full scale and writes the JSON file.

One meaning per colour and marker in every figure:
  Deep Sets         blue, circle, solid line          aggregate model   plum, circle, solid line
  Set Transformer   orange, square, dashed line
  black             the gap between the two selected models (test period: filled circle and solid line,
                    later matches: open diamond and dashed line)
  grey              the same gap against earlier aggregate models (open for those of version 1.0, refitted for version 1.1)
The blue, orange and plum differ by at least 11 (OKLab x 100) for protan and deutan readers, and marker shape,
fill and line style separate the series in greyscale.

The files are PNG at 400 dpi. GitHub shows PNG and SVG, but build_pdf.py reads the size of each figure with Pillow,
which does not open SVG, and an SVG that embeds the Palatino font would republish the font. Every canvas is 17 cm wide
and the PDF scales it to its 16 cm text block, so all figures are printed at 0.94 of the point sizes below: the smallest
lettering, 8.5 pt, is printed at 8 pt (exponents are smaller). The published files are set in Palatino Linotype. Without
a Palatino face the script uses DejaVu Serif, which comes with matplotlib, at 0.89 of the size, because its letters are
wider. Its smallest lettering is 7.6 pt on the 17 cm canvas and would be printed at 7.1 pt in the PDF. If a text is
smaller than MIN_PT, leaves the canvas, or touches or overlaps another, the script names it, writes no figure and exits
with an error.
"""
from __future__ import annotations

import argparse
import io
import itertools
import json
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.text import Text
from matplotlib.ticker import MultipleLocator
from PIL import Image

ROOT = Path(os.environ.get("CS2RB_ROOT", Path(__file__).resolve().parents[2]))
FIG = ROOT / "paper" / "figures_v1.2"
TIMELINES = ROOT / "results" / "v1_2" / "figure5_timelines.json"

CM = 1 / 2.54
WIDTH, DPI = 17.0 * CM, 400
BLUE, ORANGE, PLUM = "#1757ac", "#e0601f", "#a02468"
INK, GREY, SOFT, GRID = "#191919", "#7a7a7a", "#555555", "#e3e3e3"
DASH = (0, (4, 1.6))
FACES = ("Palatino Linotype", "TeX Gyre Pagella", "Palatino", "P052", "Book Antiqua")

for _d in ("/usr/share/texmf/fonts/opentype/public/tex-gyre", "/usr/share/fonts/opentype/tex-gyre"):
    for _f in sorted(Path(_d).glob("texgyrepagella-*.otf")):
        font_manager.fontManager.addfont(str(_f))
_have = {f.name for f in font_manager.fontManager.ttflist}
FACE = next((n for n in FACES if n in _have), "DejaVu Serif")
FALLBACK = FACE not in FACES
# 8 pt is 7.5 pt after the PDF scales the canvas to 16 cm. The fallback keeps 7.5 pt at the 17 cm canvas width only.
ZOOM, MIN_PT = (0.89, 7.5) if FALLBACK else (1, 8.0)


def pt(size: float) -> float:
    """A type size given for Palatino, reduced when the wider fallback face is used."""
    return size * ZOOM


plt.rcParams.update({
    "font.family": FACE, "font.size": pt(9), "axes.titlesize": pt(9.5), "axes.titleweight": "bold", "axes.labelsize": pt(9),
    "xtick.labelsize": pt(8.5), "ytick.labelsize": pt(8.5), "legend.fontsize": pt(8.5), "legend.frameon": False,
    "text.color": INK, "axes.labelcolor": INK, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "axes.edgecolor": "#bdbdbd", "xtick.color": "#bdbdbd", "ytick.color": "#bdbdbd", "axes.linewidth": 0.7,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 3, "ytick.major.size": 3,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "axes.unicode_minus": True, "figure.dpi": DPI, "figure.facecolor": "white",
    "mathtext.fontset": "custom", "mathtext.rm": FACE, "mathtext.it": FACE + ":italic", "mathtext.bf": FACE + ":bold",
})
UNIT = r"log loss, $\mathrm{\times\,10^{-3}}$"
PLATE = dict(facecolor="white", edgecolor="none", pad=0.6)          # keeps grid lines out of the lettering
SCALES = (("s0.2", 20), ("s0.5", 50), ("s1", 100))

STYLE = {
    "Deep Sets": dict(color=BLUE, marker="o", ls="-"),
    "Set Transformer": dict(color=ORANGE, marker="s", ls=DASH),
    "aggregate": dict(color=PLUM, marker="o", ls="-"),
    "selected": dict(color=INK, marker="o", ls="-"),
    "holdout": dict(color=INK, marker="D", ls=DASH, hollow=True),
    "version 1.0": dict(color=GREY, marker="o", ls=(0, (1.2, 1.4)), hollow=True),
    "with height": dict(color=GREY, marker="o", ls="-"),
}


def mark(style: dict, ms: float = 5.6, lw: float = 1.5) -> dict:
    """Matplotlib line properties of one series. Square and diamond are drawn smaller so that all markers look equal."""
    s = dict(style)
    hollow = s.pop("hollow", False)
    size = ms * {"o": 1.0, "s": 0.9, "D": 0.86}[s["marker"]]
    return dict(s, lw=lw, ms=size, mfc="white" if hollow else s["color"], mec=s["color"], mew=1.2)


def load(*parts) -> dict:
    return json.loads(ROOT.joinpath("results", *parts).read_text(encoding="utf-8"))


def signed(x: float, digits: int = 2) -> str:
    return f"{x:+.{digits}f}".replace("-", "\u2212")


def series(ax, rows: dict, style: dict, label: str, dx: float = 0.0, z: int = 3):
    """Point estimates at the three training scales, joined by a line, with 95% intervals."""
    x = [v + dx for _, v in SCALES]
    r = [rows[k] for k, _ in SCALES]
    p = mark(style)
    ax.vlines(x, [q["lo"] for q in r], [q["hi"] for q in r], color=p["color"], lw=1.1, zorder=z)
    ax.plot(x, [q["point"] for q in r], label=label, zorder=z + 0.1, **p)


def scale_axis(ax):
    ax.axhline(0, color=SOFT, lw=0.9, zorder=1)
    ax.set_xticks([v for _, v in SCALES], [str(v) for _, v in SCALES])
    ax.set_xlim(10, 110)
    ax.grid(axis="x", visible=False)


def row(ax, y: float, r: dict, style: dict):
    p = mark(style, ms=5.4)
    ax.hlines(y, r["lo"], r["hi"], color=p["color"], lw=1.3, zorder=2)
    ax.plot(r["point"], y, zorder=3, **p)


def figure1(T: dict):
    """The full-scale gap as the aggregate models are corrected."""
    rows = [("Version 1.0\naggregate models", "version 1.0", T["v10_refit_selected"]["s1"], T["nuke_steps"]["v1.0 selected aggregate"]),
            ("With height\nfeatures added", "with height", T["v10_height_selected"]["s1"], T["nuke_steps"]["same family plus height"]),
            ("With height features\nand tuning", "selected", T["selected"]["s1"], T["nuke_steps"]["v1.1 selected aggregate"])]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 5.6 * CM), sharex=True, sharey=True, layout="constrained")
    for ax, col, title in ((axes[0], 2, "(a) Seven maps pooled"), (axes[1], 3, "(b) Nuke")):
        for i, rw in enumerate(rows):
            row(ax, -i, rw[col], STYLE[rw[1]])
            ax.annotate(signed(rw[col]["point"]), (rw[col]["point"], -i), xytext=(0, 5), textcoords="offset points",
                        ha="center", va="bottom", fontsize=pt(8.5), bbox=PLATE)
        ax.axvline(0, color=SOFT, lw=0.9, zorder=1)
        ax.set_yticks([-i for i in range(len(rows))], [rw[0] for rw in rows])
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-2.45, 0.62)
        ax.set_xlim(-7, 1)
        ax.xaxis.set_major_locator(MultipleLocator(2))
        ax.grid(axis="y", visible=False)
        ax.set_title(title)
    fig.supxlabel(f"Gap at 100% of the training matches, selected set model minus aggregate model (test {UNIT})", fontsize=pt(9))
    return fig


def figure2(T: dict):
    """The gap against the share of training matches."""
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 8.4 * CM), sharey=True)
    for ax, agg, title in ((axes[0], "xgboost", "(a) Against tuned\nXGBoost"), (axes[1], "mlp", "(b) Against tuned\nMLP")):
        series(ax, T["fixed"][f"deepsets-{agg}"], STYLE["Deep Sets"], "Deep Sets", dx=-1.6)
        series(ax, T["fixed"][f"settransformer-{agg}"], STYLE["Set Transformer"], "Set Transformer", dx=1.6)
        ax.set_title(title)
    series(axes[2], T["v10_refit_selected"], STYLE["version 1.0"], "Version 1.0 aggregate models", dx=-1.6, z=2)
    series(axes[2], T["selected"], STYLE["selected"], "Corrected aggregate models", dx=1.6)
    axes[2].set_title("(c) Selected set model\nagainst selected\naggregate model" if FALLBACK else "(c) Selected set model against\nselected aggregate model")
    for ax in axes:
        scale_axis(ax)
    axes[0].set_ylabel(f"Set model minus aggregate model\n(test {UNIT})")
    axes[0].set_ylim(-3.75, 0.6)
    axes[0].yaxis.set_major_locator(MultipleLocator(1))
    fig.subplots_adjust(left=0.105, right=0.995, top=0.85 if FALLBACK else 0.88, bottom=0.275, wspace=0.09)
    a, b, c = (ax.get_position() for ax in axes)
    fig.text((a.x0 + c.x1) / 2, 0.17, "Share of training matches (%)", ha="center", va="center", fontsize=pt(9))
    for ax, x in ((axes[0], (a.x0 + b.x1) / 2), (axes[2], (c.x0 + c.x1) / 2)):
        fig.legend(*ax.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(x, 0.115), ncols=2 if ax is axes[0] else 1,
                   handlelength=2.3, handletextpad=0.5, columnspacing=1.8, labelspacing=0.3, borderpad=0, borderaxespad=0)
    return fig


HEADINGS = {"Economy (freeze-end equipment)": "Economy (freeze-end equipment, $)"}
ROW_NAMES = {"unknown": "equipment unknown"}


def figure3(B: dict):
    """The full-scale gap by game situation, with equipment stored as zero for both sides treated as unknown."""
    slices = {k: r for k, r in B["test"]["breakdown"]["selected"].items() if r["share_of_states"] >= 0.005}
    overall = B["test"]["overall"]["selected"]["point"]
    xmin, xmax, step = -7.4, 7.4, 0.43
    ys, names, shares, heads, y, last = [], [], [], [], 0.0, None
    for key in slices:
        dim, name = key.split("|")
        if dim != last:
            y -= 0.35 if last else 0
            heads.append((y, HEADINGS.get(dim, dim)))
            y, last = y - 1, dim
        ys.append(y)
        names.append(re.sub(r"(?<=\d)-(?=\d)", "\u2013", ROW_NAMES.get(name, name)))
        shares.append(f"{slices[key]['share_of_states']:.1%}")
        y -= 1
    top, bottom = 2.25, y + 0.35
    height = (top - bottom) * step * CM + 1.65 * CM
    fig, ax = plt.subplots(figsize=(WIDTH, height))
    fig.subplots_adjust(left=0.42, right=0.985, top=0.995, bottom=1.6 * CM / height)
    side = ax.get_yaxis_transform()
    for yy, head in heads:
        ax.text(-0.115, yy, head, transform=side, ha="right", va="center_baseline", fontsize=pt(9), fontweight="bold")
    for yy, name, share, r in zip(ys, names, shares, slices.values()):
        ax.text(-0.115, yy, name, transform=side, ha="right", va="center_baseline", fontsize=pt(8.5))
        ax.text(-0.015, yy, share, transform=side, ha="right", va="center_baseline", fontsize=pt(8.5), color=SOFT)
        if r["lo"] > xmax:                     # beyond the axis: give the numbers instead of stretching the scale
            ax.annotate("", xy=(xmax, yy), xytext=(xmax - 1.0, yy), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.3, shrinkA=0, shrinkB=0))
            ax.text(xmax - 1.2, yy, f"{signed(r['point'], 1)} [{signed(r['lo'], 1)}, {signed(r['hi'], 1)}]", ha="right", va="center_baseline", fontsize=pt(8.5), bbox=PLATE)
        else:
            row(ax, yy, r, STYLE["selected"])
    ax.text(-0.015, 1.45, "Share of\nstates", transform=side, ha="right", va="center", fontsize=pt(8.5), color=SOFT, linespacing=1.0)
    ax.axvline(0, color=SOFT, lw=0.9, zorder=1)
    ax.axvline(overall, color=GREY, lw=1.1, ls=DASH, zorder=1)
    ax.text(overall - 0.2, 1.45, f"all states {signed(overall)}", ha="right", va="center", fontsize=pt(8.5), color=SOFT, bbox=PLATE)
    ax.set_yticks([])
    ax.set_ylim(bottom, top)
    ax.set_xlim(xmin, xmax)
    ax.set_xticks(range(-6, 7, 2))
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(f"Selected set model minus selected aggregate model\nat 100% of the training matches (test {UNIT})")
    return fig


def figure4(T: dict, H: dict):
    """The selected gap on the test period and on the later matches, on the six maps they share."""
    fig, ax = plt.subplots(figsize=(WIDTH, 7.4 * CM))
    fig.subplots_adjust(left=0.105, right=0.995, top=0.98, bottom=0.24)
    series(ax, T["selected_six_holdout_maps"], STYLE["selected"], "Test period", dx=-1.1)
    series(ax, H["C1_C2_selected"], STYLE["holdout"], "Later matches (holdout)", dx=1.1)
    scale_axis(ax)
    ax.set_ylim(-2.6, 0.3)
    ax.yaxis.set_major_locator(MultipleLocator(0.5))
    ax.set_xlabel("Share of training matches (%)", labelpad=5)
    ax.set_ylabel(f"Set model minus aggregate model\n({UNIT})")
    a = ax.get_position()
    fig.legend(loc="lower center", bbox_to_anchor=((a.x0 + a.x1) / 2, 0.015), ncols=2, handlelength=2.8, columnspacing=2.4, borderpad=0, borderaxespad=0)
    return fig


def figure5(F: dict):
    """Two held-out rounds as forecast by the selected models."""
    rounds = F["rounds"]
    ends = [r["seconds"][-1] for r in rounds]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 7.6 * CM), sharey=True, gridspec_kw=dict(width_ratios=[e + 9 for e in ends]))
    fig.subplots_adjust(left=0.085, right=0.99, top=0.925, bottom=0.245, wspace=0.07)
    names = {"set": f"Set model ({F['models']['set']})", "aggregate": f"Aggregate model ({F['models']['aggregate']})"}
    styles = {"set": STYLE[F["models"]["set"]], "aggregate": STYLE["aggregate"]}
    for ax, r, tag, end in zip(axes, rounds, "ab", ends):
        t = r["seconds"]
        for track in ("aggregate", "set"):
            ax.plot(t, r[f"p_{track}"], label=names[track], zorder=3, **mark(styles[track], ms=5.4 if track == "aggregate" else 3.8, lw=1.3))
        plant = next((s for s, planted in zip(t, r["planted"]) if planted), None)
        if plant is not None:
            ax.axvline(plant, color=SOFT, lw=0.9, zorder=1)
            ax.text(plant - 1.5, 0.9, "bomb planted", ha="right", va="center", fontsize=pt(8.5), color=SOFT)
        previous = None
        for s, ct, tt, pa, ps in zip(t, r["ct_alive"], r["t_alive"], r["p_aggregate"], r["p_set"]):
            if (ct, tt) != previous:
                after = plant is not None and s >= plant
                ax.annotate(f"{ct}v{tt}", (s, max(pa, ps)), xytext=(3 if after else 0, 5), textcoords="offset points",
                            ha="left" if after else "center", va="bottom", fontsize=pt(8.5))
            previous = (ct, tt)
        ax.set_xlim(-5, end + 4)
        ax.set_xticks(range(0, int(end) + 1, 20))
        ax.set_ylim(-0.04, 1.12)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_title(f"({tag}) Round {r['round_num']}, {r['winner']} won")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Forecast probability of a CT win")
    a, b = (ax.get_position() for ax in axes)
    fig.text((a.x0 + b.x1) / 2, 0.125, "Time since freeze end (s)", ha="center", va="center", fontsize=pt(9))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=((a.x0 + b.x1) / 2, 0.015), ncols=2,
               handlelength=2.8, columnspacing=2.4, borderpad=0, borderaxespad=0)
    return fig


def refresh_timelines() -> Path:
    """Recomputes the points of Figure 5: four-seed mean forecasts of the selected Dust2 models at full scale."""
    import numpy as np
    import pandas as pd
    import common as C
    m, names = "de_dust2", {"deepsets": "Deep Sets", "settransformer": "Set Transformer", "xgboost": "XGBoost", "mlp": "MLP"}
    examples = [e for e in load("secondary", "timeline_examples.json")["examples"] if e["map"] == m][:2]
    chosen = next(r for r in C.reported("test")["models"] if r["map"] == m and r["scale"] == 1.0)
    fa, fs = chosen["selected_aggregate"], chosen["selected_set"]
    keys = pd.read_parquet(C.P.FITS / f"keys_test_{m}.parquet")[C.S.KEY]
    pa = np.mean([C.S.load_fit(C.P.FITS, f"{m}__s1__{fa}__height__tuned__seed{s}.npz")["p_test"] for s in C.SEEDS], axis=0)
    ps = []
    for s in C.SEEDS:
        f = pd.read_parquet(C.P.RUNS / "v1_full" / "jobs" / f"{m}__s1__seed{s}__{fs}" / "test_predictions.parquet")
        assert (f[C.S.KEY].to_numpy() == keys.to_numpy()).all(), ("row order", m, s, fs)
        ps.append(f.probability.to_numpy())
    columns = ["elapsed_s", "ct_alive", "t_alive", "planted"]
    states = keys.merge(pd.read_parquet(C.P.STATES / f"{m}.parquet", columns=C.S.KEY + columns), on=C.S.KEY, how="left", validate="one_to_one")
    states = states.assign(pa=pa, ps=np.mean(ps, axis=0))
    rounds = []
    for e in examples:
        r = states[(states.demo_id == e["demo_id"]) & (states.round_num == e["round_num"])].sort_values("tick")
        assert len(r) and r[columns].notna().all().all(), e
        rounds.append(dict(map=m, demo_id=e["demo_id"], round_num=e["round_num"], winner="CT" if e["label_ct"] else "T", win_reason=e["win_reason"],
                           seconds=r.elapsed_s.round(3).tolist(), ct_alive=r.ct_alive.astype(int).tolist(), t_alive=r.t_alive.astype(int).tolist(),
                           planted=(r.planted > 0.5).tolist(), p_aggregate=r.pa.round(6).tolist(), p_set=r.ps.round(6).tolist()))
    note = ("The points of Figure 5, written by benchmark/v1_2/make_figures.py --refresh-timelines. Each probability that CT wins is the mean of the "
            "four seeds of the model that its track selects on Dust2 at 100% of the training matches, rounded to six decimals. The rounds are the two "
            "Dust2 examples of results/secondary/timeline_examples.json.")
    return C.write(TIMELINES.stem, dict(note=note, models={"set": names[fs], "aggregate": names[fa]}, rounds=rounds))


def text_faults(fig, name: str) -> list[str]:
    """Every text that is too small, leaves the canvas, or comes within 2 pt of another text on its line or overlaps it."""
    fig.canvas.draw()
    unused = {lab for ax in fig.axes for axis in (ax.xaxis, ax.yaxis) for tick in axis.get_major_ticks()
              if not min(axis.get_view_interval()) <= tick.get_loc() <= max(axis.get_view_interval()) for lab in (tick.label1, tick.label2)}
    items = [(t.get_text(), t.get_fontsize(), t.get_window_extent()) for t in fig.findobj(Text)
             if t.get_visible() and t.get_text().strip() and t not in unused]
    clear = 2 * fig.dpi / 72
    faults = [f"{s!r} is set at {size:g} pt" for s, size, _ in items if size < MIN_PT]
    faults += [f"{s!r} leaves the canvas" for s, _, b in items if b.x0 < 0 or b.y0 < 0 or b.x1 > fig.bbox.x1 or b.y1 > fig.bbox.y1]
    faults += [f"{s!r} touches {u!r}" for (s, _, b), (u, _, d) in itertools.combinations(items, 2)
               if min(b.x1, d.x1) - max(b.x0, d.x0) > -clear and min(b.y1, d.y1) - max(b.y0, d.y0) > 0]
    return [f"{name}: {fault}" for fault in faults]


def render(fig) -> Image.Image:
    raw = io.BytesIO()
    fig.savefig(raw, format="png", dpi=DPI)
    plt.close(fig)
    return Image.open(raw).convert("RGB")          # no alpha channel and no text chunks


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", type=int, choices=range(1, 6), help="draw one figure")
    ap.add_argument("--refresh-timelines", action="store_true", help="recompute results/v1_2/figure5_timelines.json from the prediction archive")
    args = ap.parse_args()
    if args.refresh_timelines:
        print("written", refresh_timelines().relative_to(ROOT).as_posix())
    test, holdout = (load("v1_1", f"results_{split}.json") for split in ("test", "holdout"))
    draw = {1: ("figure1_steps", lambda: figure1(test)),
            2: ("figure2_scaling", lambda: figure2(test)),
            3: ("figure3_breakdown", lambda: figure3(load("v1_2", "breakdowns.json"))),
            4: ("figure4_holdout", lambda: figure4(test, holdout)),
            5: ("figure5_timelines", lambda: figure5(load("v1_2", "figure5_timelines.json")))}
    images, faults = {}, []
    for k, (name, make) in draw.items():
        if args.only in (None, k):
            fig = make()
            faults += text_faults(fig, name)
            images[name] = render(fig)
    if faults:                                     # all or nothing: the tracked files stay as they are
        raise SystemExit("\n".join(faults + [f"no figure written: the lettering does not fit in {FACE}"]))
    FIG.mkdir(parents=True, exist_ok=True)
    for name, image in images.items():
        image.save(FIG / f"{name}.png", dpi=(DPI, DPI), optimize=True)
    print(f"figures written to {FIG.relative_to(ROOT).as_posix()}, set in {FACE}")


if __name__ == "__main__":
    main()
