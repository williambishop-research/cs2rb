"""Figures for CS2RB v1.1, drawn from results_test.json and results_holdout.json.

Colours: Deep Sets blue, Set Transformer orange (validated pair), the selected pair in near-black,
reference values in grey. Intervals are the total 95% intervals (match bootstrap plus seed variation).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

sys.path.insert(0, str(Path(__file__).parent))
import paths as P  # noqa: E402
from score_v11 import HOLDOUT_MAPS, MAPS, NAMES, SEEDS, load_fit  # noqa: E402

FIG = P.FIGURES
BLUE, ORANGE, INK, MUTED, GRID, REF = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6", "#9c9c9c"
for _d in (Path("/usr/share/texmf/fonts/opentype/public/tex-gyre"), Path("/usr/share/fonts/opentype/tex-gyre")):
    if _d.exists():
        for f in _d.glob("texgyrepagella-*.otf"):
            font_manager.fontManager.addfont(str(f))
_have = {f.name for f in font_manager.fontManager.ttflist}
FACE = next((n for n in ("TeX Gyre Pagella", "Palatino Linotype", "Palatino", "Book Antiqua") if n in _have), "DejaVu Serif")  # a Palatino face where one is installed
plt.rcParams.update({
    "font.family": FACE, "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 200,
    "savefig.dpi": 200, "savefig.bbox": "tight", "axes.titlesize": 10.5, "axes.titleweight": "bold", "legend.frameon": False,
    "axes.unicode_minus": True, "mathtext.fontset": "custom", "mathtext.rm": FACE,
    "mathtext.it": FACE + ":italic", "mathtext.bf": FACE + ":bold",
})
YLAB = "Set model minus aggregate model\n(test log loss × $\\mathrm{10^{-3}}$)"
XS = [20, 50, 100]
KEYS = ["s0.2", "s0.5", "s1"]


def series(ax, rows, colour, label, dx=0.0, marker="o", open_marker=False, z=3):
    y = [rows[k]["point"] for k in KEYS]
    lo = [rows[k]["point"] - rows[k]["lo"] for k in KEYS]
    hi = [rows[k]["hi"] - rows[k]["point"] for k in KEYS]
    x = [v + dx for v in XS]
    ax.errorbar(x, y, yerr=[lo, hi], color=colour, lw=2, marker=marker, ms=7, capsize=0, elinewidth=1.4,
                mfc="white" if open_marker else colour, mec=colour, mew=1.6 if open_marker else 0, label=label, zorder=z,
                solid_capstyle="round")


def zero(ax, horizontal=True):
    (ax.axhline if horizontal else ax.axvline)(0, color=MUTED, lw=1.0, zorder=1)


def fig_scaling(T):
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.5), sharey=True)
    for ax, agg, title in ((axes[0], "xgboost", "Against tuned XGBoost"), (axes[1], "mlp", "Against tuned MLP")):
        series(ax, T["fixed"][f"deepsets-{agg}"], BLUE, "Deep Sets", dx=-1.5)
        series(ax, T["fixed"][f"settransformer-{agg}"], ORANGE, "Set Transformer", dx=1.5)
        ax.set_title(title)
    series(axes[2], T["v10_refit_selected"], REF, "v1.0 aggregate models", dx=-1.5, open_marker=True, z=2)
    series(axes[2], T["selected"], INK, "v1.1 aggregate models", dx=1.5)
    axes[2].set_title("Selected set model against\nselected aggregate model")
    for ax in axes:
        zero(ax)
        ax.set_xticks(XS, [f"{v}%" for v in XS])
        ax.set_xlim(8, 112)
        ax.set_xlabel("Share of training matches")
        ax.grid(axis="x", visible=False)
        ax.legend(loc="lower right", fontsize=8.5, handlelength=1.6)
    axes[0].set_ylabel(YLAB)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(FIG / "figure2_scaling.png")
    plt.close(fig)


def dotrow(ax, y, r, colour=BLUE, label=True):
    ax.plot([r["lo"], r["hi"]], [y, y], color=colour, lw=1.6, solid_capstyle="round", zorder=2)
    ax.plot([r["point"]], [y], "o", color=colour, ms=7.5, mec="white", mew=1.5, zorder=3)
    if label:
        ax.annotate(f"{r['point']:+.2f}".replace("-", "−"), (r["lo"], y), xytext=(-6, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=9, color=INK)


def fig_steps(T):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 2.5), sharey=True)
    labels = ["v1.0 aggregate models", "Same models with\nheight features", "v1.1: height features\nand tuning"]
    pooled = [T["v10_refit_selected"]["s1"], T["v10_height_selected"]["s1"], T["selected"]["s1"]]
    nuke = [T["nuke_steps"][k] for k in ("v1.0 selected aggregate", "same family plus height", "v1.1 selected aggregate")]
    for ax, rows, title in ((axes[0], pooled, "Seven maps pooled"), (axes[1], nuke, "Nuke")):
        for i, r in enumerate(rows):
            dotrow(ax, len(rows) - 1 - i, r)
        zero(ax, horizontal=False)
        ax.set_yticks(range(len(rows)), labels[::-1])
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Selected set model minus aggregate model at 100% (× $\\mathrm{10^{-3}}$)")
        lo = min(r["lo"] for r in rows)
        ax.set_xlim(lo - 1.2 if lo < -3 else lo - 0.7, 0.6)
    axes[0].tick_params(axis="y", colors=INK)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(FIG / "figure1_steps.png")
    plt.close(fig)


def fig_breakdown(T):
    rows = [(k, r) for k, r in T["breakdown"].items() if r["share_of_states"] >= 0.005]
    dims = []
    for k, _ in rows:
        d = k.split("|")[0]
        if d not in dims:
            dims.append(d)
    xmin, xmax = -7.5, 6.8
    fig, ax = plt.subplots(figsize=(7.4, 0.27 * (len(rows) + len(dims)) + 1.0))
    y, ticks, labels = 0, [], []
    for d in dims:
        ax.text(-0.01, y, d, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=9.5, fontweight="bold", color=INK)
        y -= 1
        for k, r in rows:
            if k.split("|")[0] != d:
                continue
            if r["lo"] > xmax:                       # off the scale: say so instead of stretching the axis
                ax.annotate("", xy=(xmax - 0.05, y), xytext=(xmax - 1.5, y), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.6))
                ax.text(xmax - 1.7, y, f"off scale: {r['point']:+.1f} ({r['lo']:+.1f} to {r['hi']:+.1f})".replace("-", "\u2212"),
                        ha="right", va="center", fontsize=8.5, color=INK)
            else:
                dotrow(ax, y, r, label=False)
            ticks.append(y)
            labels.append(re.sub(r'(?<=\d)-(?=\d)', chr(8211), k.split('|')[1]) + f"  [{r['share_of_states']:.1%}]")
            y -= 1
        y -= 0.4
    overall = T["selected"]["s1"]["point"]
    ax.axvline(overall, color=REF, lw=1.2, zorder=1)
    ax.annotate("overall gap", (overall, 0.55), xytext=(-5, 0), textcoords="offset points", ha="right", va="center", fontsize=8.5, color=MUTED)
    zero(ax, horizontal=False)
    ax.set_yticks(ticks, labels, fontsize=9)
    ax.tick_params(axis="y", colors=INK, length=0)
    ax.set_ylim(y + 0.6, 1.2)
    ax.set_xlim(xmin, xmax)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Selected set model minus selected aggregate model at 100% (× $\\mathrm{10^{-3}}$)")
    fig.savefig(FIG / "figure3_breakdown.png")
    plt.close(fig)


def fig_holdout(T, H):
    fig, ax = plt.subplots(figsize=(5.2, 3.5))
    series(ax, T["selected_six_holdout_maps"], BLUE, "Original test period", dx=-1.5)
    series(ax, H["C1_C2_selected"], ORANGE, "Later holdout", dx=1.5)
    zero(ax)
    ax.set_xticks(XS, [f"{v}%" for v in XS])
    ax.set_xlim(8, 112)
    ax.set_xlabel("Share of training matches")
    ax.set_ylabel(YLAB)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower right", fontsize=9)
    fig.savefig(FIG / "figure4_holdout.png")
    plt.close(fig)


def fig_timelines(T, out, runs, repo, states):
    ex = json.loads((repo / "results" / "secondary" / "timeline_examples.json").read_text())["examples"]
    ex = [e for e in ex if e["map"] == "de_dust2"][:2]
    m = "de_dust2"
    keys = pd.read_parquet(out / f"keys_test_{m}.parquet")
    models = {(r["map"], r["scale"]): r for r in T["models"]}
    fa, fs = models[(m, 1.0)]["selected_aggregate"], models[(m, 1.0)]["selected_set"]
    pa = np.mean([load_fit(out, f"{m}__s1__{fa}__height__tuned__seed{s}.npz")["p_test"] for s in SEEDS], axis=0)
    key_cols = ["demo_id", "match_id", "round_num", "tick"]
    ref_keys = keys[key_cols].to_numpy()
    ps_list = []
    for s in SEEDS:
        f = pd.read_parquet(runs / "v1_full" / "jobs" / f"{m}__s1__seed{s}__{fs}" / "test_predictions.parquet")
        if not (f[key_cols].to_numpy() == ref_keys).all():
            raise ValueError(f"row order differs: {m}__s1__seed{s}__{fs}")
        ps_list.append(f.probability.to_numpy())
    ps = np.mean(ps_list, axis=0)
    cols = pd.read_parquet(states / f"{m}.parquet", columns=key_cols + ["elapsed_s", "ct_alive", "t_alive", "planted"])
    cols = keys.merge(cols, on=key_cols, how="left", validate="one_to_one")
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.4), sharey=True)
    for ax, e in zip(axes, ex):
        mk = ((cols.demo_id == e["demo_id"]) & (cols.round_num == e["round_num"])).to_numpy()
        c = cols[mk]
        t = c.elapsed_s.to_numpy()
        ax.plot(t, pa[mk], color=BLUE, lw=2, marker="o", ms=5, label="Aggregate model", zorder=3)
        ax.plot(t, ps[mk], color=ORANGE, lw=2, marker="o", ms=5, label="Set model", zorder=3)
        pl = c.planted.to_numpy() > 0.5
        plant_t = float(t[pl][0]) if pl.any() else None
        prev = None
        for ti, a, b, p1, p2 in zip(t, c.ct_alive.astype(int), c.t_alive.astype(int), pa[mk], ps[mk]):
            if (a, b) != prev:
                dx = 12 if (plant_t is not None and abs(ti - plant_t) < 3.0) else 0
                ax.annotate(f"{a}v{b}", (ti, max(p1, p2)), xytext=(dx, 7), textcoords="offset points", ha="center", fontsize=8, color=MUTED)
                prev = (a, b)
        if pl.any():
            ax.axvline(plant_t, color=REF, lw=1.2, zorder=1)
            ax.text(plant_t, 1.0, "plant", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8.5, color=MUTED)
        ax.set_ylim(-0.03, 1.04)
        ax.set_xlabel("Seconds since freeze end")
        ax.set_title(f"Round {e['round_num']} ({'CT' if e['label_ct'] else 'T'} won)", pad=14)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Forecast probability that CT wins")
    axes[1].legend(loc="lower left", fontsize=9)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(FIG / "figure5_timelines.png")
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    T = json.loads((P.RESULTS / "results_test.json").read_text())
    fig_scaling(T)
    fig_steps(T)
    fig_breakdown(T)
    hp = P.RESULTS / "results_holdout.json"
    if hp.exists():
        fig_holdout(T, json.loads(hp.read_text()))
    fig_timelines(T, P.FITS, P.RUNS, P.ROOT, P.STATES)
    print("figures written to", FIG)
