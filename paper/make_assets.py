"""Generate every table and figure of the CS2RB version 1.0 paper from released result files.

  python paper/make_assets.py            # rewrites marked blocks in paper/CS2RB_v1.0.md, writes paper/figures/*.png

Inputs (all in the repository):
  data/dataset_manifest.json, data/matches.parquet, data/splits.parquet
  results/evaluation/results.json, results/evaluation/selection.json
  results/secondary/{tail_trim_sensitivity,ensembles_full_scale,timeline_examples,training_diagnostics}.json
Tables are written between <!-- NAME:start --> / <!-- NAME:end --> markers, so
rerunning is idempotent and no number in a table is typed by hand.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MAPS = ["de_dust2", "de_mirage", "de_inferno", "de_ancient", "de_nuke", "de_anubis", "de_overpass"]
NAME = {m: m[3:].capitalize() for m in MAPS}
FAM = {"xgboost": "XGBoost", "mlp": "MLP", "deepsets": "Deep Sets", "settransformer": "Set Transformer"}
PAIRS = [("deepsets", "xgboost"), ("settransformer", "xgboost"), ("deepsets", "mlp"), ("settransformer", "mlp")]
MINUS = "−"


def signed(x, scale=1000, digits=2):
    v = x * scale
    s = f"{abs(v):.{digits}f}"
    if round(v, digits) == 0:
        return s
    return ("+" if v > 0 else MINUS) + s


def ci(row, scale=1000, digits=2):
    return f"{signed(row['point'], scale, digits)} [{signed(row['lo95'], scale, digits)}, {signed(row['hi95'], scale, digits)}]"


def ll(x):
    return f"{x:.4f}"


def put(text, name, body):
    pat = re.compile(rf"(<!-- {name}:start -->\n).*?(<!-- {name}:end -->)", re.S)
    if not pat.search(text):
        raise SystemExit(f"marker {name} missing")
    return pat.sub(lambda m: m.group(1) + body.rstrip() + "\n" + m.group(2), text)


def table(header, rows, align=None):
    align = align or ["---"] + ["---:"] * (len(header) - 1)
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--paper", type=Path, default=ROOT / "paper" / "CS2RB_v1.0.md")
    ap.add_argument("--figures", type=Path, default=ROOT / "paper" / "figures")
    args = ap.parse_args()
    ev = json.loads((args.results / "evaluation" / "results.json").read_text())
    sel = json.loads((args.results / "evaluation" / "selection.json").read_text())
    sec = args.results / "secondary"
    tail = json.loads((sec / "tail_trim_sensitivity.json").read_text())
    ens = json.loads((sec / "ensembles_full_scale.json").read_text())
    tl = json.loads((sec / "timeline_examples.json").read_text())
    diag = json.loads((sec / "training_diagnostics.json").read_text())
    man = json.loads((args.data / "dataset_manifest.json").read_text())
    maps = [m for m in MAPS if any(r["map"] == m for r in ev["model_table"])]
    scales = sorted({r["scale"] for r in ev["model_table"]})
    mt = {(r["map"], r["scale"], r["model"]): r for r in ev["model_table"]}
    con = ev["contrasts"]

    def contrast(m, comparison, estimand, scale=None, rows=con):
        for r in rows:
            if r.get("map") == m and r.get("comparison") == comparison and r.get("estimand") == estimand and \
                    (estimand != "gap" or abs(r["scale"] - scale) < 1e-9):
                return r
        raise KeyError((m, comparison, estimand, scale))

    text = args.paper.read_text(encoding="utf-8")

    # Table 1: corpus
    meta = pd.read_parquet(args.data / "matches.parquet")
    meta["datetime_utc"] = pd.to_datetime(meta.datetime_utc)
    sp = pd.read_parquet(args.data / "splits.parquet").merge(meta, on=["map_name", "match_id"])
    rows = []
    for m in MAPS:
        pm = man["per_map"][m]
        c = sp[sp.map_name == m].partition.value_counts()
        t = sp[(sp.map_name == m) & (sp.partition == "test")].datetime_utc
        rows.append([NAME[m], f"{pm['recordings']:,}", f"{pm['rounds']:,}", f"{pm['states']:,}",
                     f"{c['train']:,} / {c['validation']:,} / {c['test']:,}",
                     f"{t.min().day} {t.min():%b} – {t.max().day} {t.max():%b}"])
    tot = man["totals"]
    rows.append(["Total", f"{tot['recordings']:,}", f"{tot['rounds']:,}", f"{tot['states']:,}", "", ""])
    text = put(text, "TABLE1", table(["Map", "Recordings", "Rounds", "States", "Train / val. / test matches", "Test period (2026)"], rows))

    # Appendix A: splits
    rows = []
    for m in MAPS:
        d = sp[sp.map_name == m]
        rows.append([NAME[m]] + [f"{d[d.partition == p].datetime_utc.min():%Y-%m-%d} to {d[d.partition == p].datetime_utc.max():%Y-%m-%d}"
                                 for p in ("train", "validation", "test")])
    text = put(text, "SPLITS", "**Table A1. Date range of each partition (UTC), by map.**\n\n" +
               table(["Map", "Train", "Validation", "Test"], rows, ["---", "---", "---", "---"]))

    # Table 2: full-scale test loss
    full = max(scales)
    rows = []
    for m in maps:
        ch = sel["choices"][f"{m}__s{full:g}"]
        cells = []
        for f in FAM:
            r = mt[(m, full, f)]
            mark = "*" if f in ch.values() else ""
            cells.append(f"{ll(r['test_mean_individual_log_loss'])} ± {r['optimization_sd_sample']:.4f}{mark}")
        rows.append([NAME[m]] + cells)
    text = put(text, "TABLE2", "**Table 2. Full-scale test log loss** (mean of four seeds ± seed SD). "
               "An asterisk marks the model each track selects on validation loss.\n\n" +
               table(["Map"] + list(FAM.values()), rows))

    # Table 3: selected-pair gaps with CIs
    rows = []
    for m in maps + ["pooled_seven_maps"]:
        g = [contrast(m, "validation_selected_tracks", "gap", s) for s in scales]
        e = contrast(m, "validation_selected_tracks", "endpoint_change")
        label = "Pooled" if m == "pooled_seven_maps" else NAME[m]
        rows.append([f"**{label}**" if label == "Pooled" else label] + [ci(x) for x in g] + [ci(e)])
    hdr = ["Map"] + [f"Gap at {int(s * 100)}%" for s in scales] + ["Change, 20% → 100%"]
    text = put(text, "TABLE3", "**Table 3. Set model minus aggregate model, test log loss × 10⁻³** (95% match-bootstrap interval), "
               "for the validation-selected pair in each cell. Negative gaps favour the set model; a positive change means the set model's advantage narrowed.\n\n" +
               table(hdr, rows))

    # Appendix B: complete per-cell table + fixed-pair pooled contrasts
    rows = []
    for m in maps:
        for s in scales:
            ch = sel["choices"][f"{m}__s{s:g}"]
            rows.append([NAME[m], f"{int(s * 100)}%"] + [
                f"{ll(mt[(m, s, f)]['test_mean_individual_log_loss'])} ± {mt[(m, s, f)]['optimization_sd_sample']:.4f}{'*' if f in ch.values() else ''}"
                for f in FAM])
    b1 = "**Table B1. Test log loss for every map, scale and model** (mean of four seeds ± seed SD; * = validation-selected within its track).\n\n" + \
        table(["Map", "Scale"] + list(FAM.values()), rows)
    rows = []
    for t, a in PAIRS:
        comp = f"{t}_minus_{a}"
        rows.append([f"{FAM[t]} − {FAM[a]}".replace("−", MINUS)] +
                    [ci(contrast("pooled_seven_maps", comp, "gap", s)) for s in scales] +
                    [ci(contrast("pooled_seven_maps", comp, "endpoint_change"))])
    b2 = "**Table B2. Pooled seven-map gaps for each fixed pair**, test log loss × 10⁻³ (95% interval).\n\n" + table(["Pair"] + hdr[1:], rows)
    rows = []
    for m in maps:
        for t, a in PAIRS:
            comp = f"{t}_minus_{a}"
            rows.append([NAME[m], f"{FAM[t]} − {FAM[a]}".replace("−", MINUS)] +
                        [ci(contrast(m, comp, "gap", s)) for s in scales] + [ci(contrast(m, comp, "endpoint_change"))])
    b3 = "**Table B3. Per-map gaps for each fixed pair**, test log loss × 10⁻³ (95% interval).\n\n" + table(["Map", "Pair"] + hdr[1:], rows)
    rw = ev["round_weighted_pooled_sensitivity"]
    rows = []
    for comp in ["validation_selected_tracks"] + [f"{t}_minus_{a}" for t, a in PAIRS]:
        g = [next(r for r in rw if r["comparison"] == comp and r["estimand"] == "gap" and abs(r["scale"] - s) < 1e-9) for s in scales]
        e = next(r for r in rw if r["comparison"] == comp and r["estimand"] == "endpoint_change")
        label = "Validation-selected" if comp == "validation_selected_tracks" else \
            f"{FAM[comp.split('_minus_')[0]]} − {FAM[comp.split('_minus_')[1]]}".replace("−", MINUS)
        rows.append([label] + [ci(x) for x in g] + [ci(e)])
    b4 = "**Table B4. Round-weighted pooled gaps** (each round weighted equally), × 10⁻³ (95% interval).\n\n" + table(["Pair"] + hdr[1:], rows)
    d = pd.DataFrame(diag["summary"])
    rows = [[FAM[r.model], int(r.fits), f"{r.median_epochs:g}", int(r.max_epochs), int(r.cap_hits), f"{r.total_hours:.1f}"] for r in d.itertuples()]
    b5 = ("**Table B5. Training diagnostics** (all 336 fits; epochs are boosting rounds for XGBoost; "
          "fit time is summed wall-clock time, each fit using four CPU threads).\n\n") + \
        table(["Model", "Fits", "Median epochs", "Max epochs", "Cap reached", "Fit time (h)"], rows)
    text = put(text, "APPENDIXB", "\n\n".join([b1, b2, b3, b4, b5]))

    # Table 4: full-scale ensembles
    rows = []
    for m in maps:
        for role in ("aggregate", "tokens"):
            r = next(x for x in ens["rows"] if x["map"] == m and x["role"] == role)
            rows.append([NAME[m] if role == "aggregate" else "", FAM[r["family"]], ll(r["test_ensemble_log_loss"]),
                         ll(r["test_mean_individual_log_loss"]), f"{r['test_brier']:.4f}", f"{r['test_ece10']:.4f}", f"{r['test_auc']:.3f}"])
    text = put(text, "TABLE4", "**Table 4. Full-scale four-seed ensembles** of each track's validation-selected model: test log loss, "
               "mean individual-fit log loss, Brier score, 10-bin expected calibration error (ECE) and AUC.\n\n" +
               table(["Map", "Model", "Ensemble LL", "Individual LL", "Brier", "ECE", "AUC"], rows))

    # Figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Cambria", "DejaVu Serif"], "font.size": 8.5,
                         "axes.spines.top": False, "axes.spines.right": False})
    args.figures.mkdir(parents=True, exist_ok=True)
    colors = {("deepsets", "xgboost"): "#1f5f8b", ("settransformer", "xgboost"): "#6aa5d6",
              ("deepsets", "mlp"): "#b5542a", ("settransformer", "mlp"): "#e59a6c"}
    panels = maps + ["pooled_seven_maps"]
    ncol = 4
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.0, 1.95 * nrow + 0.4), sharex=True)
    axes = np.atleast_2d(axes)
    xs = [s * 100 for s in scales]
    for ax, m in zip(axes.flat, panels):
        ax.axhline(0, color="#888888", lw=0.7)
        for k, (t, a) in enumerate(PAIRS):
            comp = f"{t}_minus_{a}"
            pts = [contrast(m, comp, "gap", s) for s in scales]
            y = [p["point"] * 1000 for p in pts]
            lo = [(p["point"] - p["lo95"]) * 1000 for p in pts]
            hi = [(p["hi95"] - p["point"]) * 1000 for p in pts]
            off = (k - 1.5) * 1.6
            ax.errorbar([x + off for x in xs], y, yerr=[lo, hi], color=colors[(t, a)], marker="o", ms=2.6, lw=1.0,
                        elinewidth=0.6, capsize=0, label=f"{FAM[t]} − {FAM[a]}".replace("−", MINUS))
        ax.set_title("Pooled (7 maps)" if m == "pooled_seven_maps" else NAME[m], fontsize=9,
                     fontweight="bold" if m == "pooled_seven_maps" else "normal")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{int(x)}%" for x in xs])
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("Gap (× 10⁻³ log loss)")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(args.figures / "figure1_scaling.png", dpi=300)
    plt.close(fig)
    text = put(text, "FIGURE1", "![Figure 1](figures/figure1_scaling.png)\n\n**Figure 1. Set-model minus aggregate-model test log loss "
               "(× 10⁻³) against the share of training matches**, for each fixed pair, by map and pooled. Points are means over four seeds; "
               "bars are 95% match-bootstrap intervals. Below zero favours the set model. Points are offset horizontally for legibility.")

    # one-panel pooled version for the conference abstract
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    ax.axhline(0, color="#888888", lw=0.7)
    for k, (t, a) in enumerate(PAIRS):
        comp = f"{t}_minus_{a}"
        pts = [contrast("pooled_seven_maps", comp, "gap", s) for s in scales]
        y = [p["point"] * 1000 for p in pts]
        err = [[(p["point"] - p["lo95"]) * 1000 for p in pts], [(p["hi95"] - p["point"]) * 1000 for p in pts]]
        ax.errorbar([x + (k - 1.5) * 1.6 for x in xs], y, yerr=err, color=colors[(t, a)], marker="o", ms=3, lw=1.1,
                    elinewidth=0.7, capsize=0, label=f"{FAM[t]} − {FAM[a]}".replace("−", MINUS))
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{int(x)}%" for x in xs])
    ax.set_xlabel("Share of training matches")
    ax.set_ylabel("Gap (× 10⁻³ log loss)")
    ax.legend(frameon=False, fontsize=6.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(args.figures / "abstract_pooled.png", dpi=300)
    plt.close(fig)

    ex = [e for e in tl["examples"] if e["map"] == maps[0]]
    fig, axes = plt.subplots(1, len(ex), figsize=(7.0, 2.3), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, e in zip(axes, ex):
        s = pd.DataFrame(e["states"])
        ax.plot(s.elapsed_s, s.p_aggregate, color="#b5542a", marker="o", ms=2.5, lw=1.1, label=f"{FAM[e['aggregate_family']]} (aggregate)")
        ax.plot(s.elapsed_s, s.p_tokens, color="#1f5f8b", marker="s", ms=2.5, lw=1.1, label=f"{FAM[e['token_family']]} (players)")
        prev, k = None, 0
        for _, r in s.iterrows():
            lab = f"{int(r.ct_alive)}v{int(r.t_alive)}"
            if lab != prev:
                ax.annotate(lab, (r.elapsed_s, 0.03 + 0.07 * (k % 2)), fontsize=6, ha="center", color="#555555")
                k += 1
            prev = lab
        if (s.planted == 1).any():
            ax.axvline(s.loc[s.planted == 1, "elapsed_s"].min(), color="#999999", ls="--", lw=0.8)
        who = "CT" if e["label_ct"] == 1 else "T"
        how = {"ct_killed": "CTs eliminated", "t_killed": "Ts eliminated", "bomb_exploded": "bomb exploded",
               "bomb_defused": "bomb defused", "time_ran_out": "time ran out"}.get(e["win_reason"], e["win_reason"])
        ax.set_title(f"{NAME[e['map']]} test round: {who} won ({how})", fontsize=8.5)
        ax.set_xlabel("Seconds since freeze end")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("P(CT wins round)")
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(args.figures / "figure2_timelines.png", dpi=300)
    plt.close(fig)
    text = put(text, "FIGURE2", "![Figure 2](figures/figure2_timelines.png)\n\n**Figure 2. Two held-out rounds** chosen by a fixed rule "
               "(seed 42; one with a plant, one without), with the full-scale four-seed ensembles of each track's validation-selected model. "
               "Labels show players alive (CT v T); the dashed line marks the first state after the plant.")
    # Breakdown by game situation (benchmark/breakdown.py)
    bd_path = args.results / "breakdown" / "breakdown.json"
    if bd_path.exists():
        bd = json.loads(bd_path.read_text())
        dims = [("phase", "Bomb phase"), ("players", "Players alive (CT v T)"), ("alive_total", "Total players alive"),
                ("elapsed", "Time since freeze end"), ("economy", "Economy (freeze-end equipment)")]
        rows = []
        for key, title in dims:
            for i, r in enumerate([x for x in bd["slices"] if x["dimension"] == key]):
                rows.append([title if i == 0 else "", r["slice"],
                             f"{r['states']:,}", f"{r['state_share'] * 100:.1f}%", ci({"point": r["gap"], "lo95": r["lo95"], "hi95": r["hi95"]}),
                             (lambda v: "0%" if round(v) == 0 else f"{MINUS if v < 0 else ''}{abs(v):.0f}%")(r['share_of_total_advantage'] * 100)])
        b6 = ("**Table B6. Full-scale gap by game situation**, validation-selected pair, all seven maps pooled "
              "(test log loss × 10⁻³, 95% match-bootstrap interval; last column: share of the total pooled advantage). "
              "Slices were fixed before any sliced result was computed; the one-player slice was not anticipated and is reported as found.\n\n") + \
            table(["Dimension", "Slice", "States", "Share", "Gap", "Share of advantage"], rows,
                  ["---", "---", "---:", "---:", "---:", "---:"])
        rows = [[f"≥ {int(r['threshold'] * 100)} points", f"{r['states']:,} ({r['state_share'] * 100:.1f}%)",
                 f"{r['ensemble_ll_set']:.4f}", f"{r['ensemble_ll_aggregate']:.4f}",
                 ci({"point": r["ensemble_ll_difference"], "lo95": r["lo95"], "hi95": r["hi95"]}),
                 f"{r['set_closer_share'] * 100:.1f}% [{r['set_closer_lo95'] * 100:.1f}, {r['set_closer_hi95'] * 100:.1f}]"]
                for r in bd["disagreement"]]
        b7 = ("**Table B7. States where the two full-scale ensembles disagree**: ensemble log loss of each model on those states, "
              "their difference (× 10⁻³, 95% interval) and the share of those states where the set model's probability is closer to the outcome.\n\n") + \
            table(["Disagreement", "States", "Set model LL", "Aggregate LL", "Difference", "Set model closer"], rows)
        text = put(text, "BREAKDOWN_TABLES", b6 + "\n\n" + b7)
        shown = [(title, r) for key, title in dims for r in bd["slices"] if r["dimension"] == key and r["state_share"] >= 0.005]
        fig, ax = plt.subplots(figsize=(6.2, 0.17 * len(shown) + 1.2))
        ypos, labels, y = [], [], 0
        last = None
        for title, r in shown:
            if title != last:
                y += 0.6
                ax.text(-0.02, y, title, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7.5, fontweight="bold")
                y += 1
                last = title
            XMAX = 4.0
            if r["lo95"] * 1000 > XMAX:            # off-scale slice: arrow at the edge + its value
                ax.annotate(f"{r['gap'] * 1000:+.1f} [{r['lo95'] * 1000:+.1f}, {r['hi95'] * 1000:+.1f}]".replace("-", MINUS),
                            xy=(XMAX, y), xytext=(XMAX - 3.6, y), fontsize=6.5, va="center", color="#1f5f8b",
                            arrowprops=dict(arrowstyle="->", color="#1f5f8b", lw=0.9))
            else:
                ax.errorbar(r["gap"] * 1000, y, xerr=[[(r["gap"] - r["lo95"]) * 1000], [(r["hi95"] - r["gap"]) * 1000]],
                            fmt="o", color="#1f5f8b", ms=3, elinewidth=0.9, capsize=0)
            ypos.append(y)
            labels.append(f"{r['slice']}  ({r['state_share'] * 100:.0f}%)")
            y += 1
        ax.axvline(0, color="#888888", lw=0.7)
        ax.axvline(bd["overall"]["gap"] * 1000, color="#b5542a", lw=0.8, ls="--")
        ax.set_yticks(ypos)
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_ylim(y, 0)
        ax.set_xlim(-8.0, 4.0)
        ax.set_xlabel("Set model minus aggregate model, test log loss × 10⁻³ (95% interval)")
        ax.tick_params(axis="y", length=0)
        fig.tight_layout()
        fig.subplots_adjust(left=0.42)
        fig.savefig(args.figures / "figure3_breakdown.png", dpi=300)
        plt.close(fig)
        text = put(text, "FIGURE3", "![Figure 3](figures/figure3_breakdown.png)\n\n**Figure 3. Full-scale gap by game situation** "
                   "(validation-selected pair, seven maps pooled; slice share of test states in brackets). The dashed line is the overall "
                   "gap. Slices overlap and describe one test period; slices under 0.5% of states are in Table B6 only.")
    # Out-of-time holdout (benchmark/holdout_eval.py)
    ho_path = args.results / "holdout" / "holdout_results.json"
    if ho_path.exists():
        ho = json.loads(ho_path.read_text())
        HO = [m for m in MAPS if m != "de_overpass"]

        def hget(key, m, comp, est, s=None):
            return contrast(m, comp, est, s, rows=ho[key])
        comps = [("validation_selected_tracks", "Validation-selected")] + \
                [(f"{t}_minus_{a}", f"{FAM[t]} − {FAM[a]}".replace("−", MINUS)) for t, a in PAIRS]
        rows = []
        for comp, lab in comps:
            rows.append([lab] + [ci(hget("holdout_contrasts", "pooled_six_maps", comp, "gap", s)) for s in (0.2, 1.0)] +
                        [ci(hget("holdout_contrasts", "pooled_six_maps", comp, "endpoint_change")),
                         ci(hget("test_period_same_six_maps", "pooled_six_maps", comp, "gap", 1.0)),
                         ci(hget("test_period_same_six_maps", "pooled_six_maps", comp, "endpoint_change"))])
        text = put(text, "TABLE5", "**Table 5. Out-of-time holdout** (matches played 19 August – 25 September 2026; six maps pooled), "
                   "set model minus aggregate model, test log loss × 10⁻³ (95% match-bootstrap interval), beside the same six maps' "
                   "original test period. Same fitted models and validation-selected pairs.\n\n" +
                   table(["Pair", "Holdout, 20%", "Holdout, 100%", "Holdout change", "Test period, 100%", "Test period change"], rows))
        rows = []
        mtab = {(r["map"], r["scale"], r["model"]): r for r in ho["holdout_model_table"]}
        for m in HO:
            g = hget("holdout_contrasts", m, "validation_selected_tracks", "gap", 1.0)
            c = hget("holdout_contrasts", m, "validation_selected_tracks", "endpoint_change")
            rows.append([NAME[m]] + [ll(mtab[(m, 1.0, f)]["mean_log_loss"]) for f in FAM] + [ci(g), ci(c)])
        b8 = ("**Table B8. Holdout results by map**: full-scale test log loss of each model (mean of four seeds) and the "
              "validation-selected gap at 100% and its change from 20% (× 10⁻³, 95% interval).\n\n") + \
            table(["Map"] + list(FAM.values()) + ["Selected gap, 100%", "Selected change"], rows)
        rw = [ci(hget("holdout_round_weighted", "pooled_six_maps", "validation_selected_tracks", "gap", 1.0)),
              ci(hget("holdout_round_weighted", "pooled_six_maps", "validation_selected_tracks", "endpoint_change"))]
        tt = [ci(hget("holdout_tail_trim", "pooled_six_maps", "validation_selected_tracks", "gap", 1.0)),
              ci(hget("holdout_tail_trim", "pooled_six_maps", "validation_selected_tracks", "endpoint_change"))]
        b9 = ("**Table B9. Holdout sensitivity**, validation-selected pair, six maps pooled (× 10⁻³, 95% interval).\n\n" +
              table(["Version", "Gap at 100%", "Change, 20% → 100%"],
                    [["Round-weighted"] + rw, ["Last 10 s of each round removed"] + tt]))
        text = put(text, "HOLDOUT_TABLES", b8 + "\n\n" + b9)
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
        for ax, (key, pool, title) in zip(axes, [("test_period_same_six_maps", "pooled_six_maps", "Original test period (six maps)"),
                                                 ("holdout_contrasts", "pooled_six_maps", "Holdout, 19 Aug – 25 Sep 2026")]):
            ax.axhline(0, color="#888888", lw=0.7)
            for k, (t, a) in enumerate(PAIRS):
                pts = [hget(key, pool, f"{t}_minus_{a}", "gap", s) for s in scales]
                ax.errorbar([x + (k - 1.5) * 1.6 for x in xs], [p["point"] * 1000 for p in pts],
                            yerr=[[(p["point"] - p["lo95"]) * 1000 for p in pts], [(p["hi95"] - p["point"]) * 1000 for p in pts]],
                            color=colors[(t, a)], marker="o", ms=2.8, lw=1.0, elinewidth=0.6, capsize=0,
                            label=f"{FAM[t]} − {FAM[a]}".replace("−", MINUS))
            ax.set_title(title, fontsize=8.5)
            ax.set_xticks(xs)
            ax.set_xticklabels([f"{int(x)}%" for x in xs])
            ax.set_xlabel("Share of training matches")
        axes[0].set_ylabel("Gap (× 10⁻³ log loss)")
        axes[1].legend(frameon=False, fontsize=6.5, loc="lower right")
        fig.tight_layout()
        fig.savefig(args.figures / "figure4_holdout.png", dpi=300)
        plt.close(fig)
        text = put(text, "FIGURE4", "![Figure 4](figures/figure4_holdout.png)\n\n**Figure 4. The same models on the original test "
                   "period and on the later holdout** (six maps pooled): set-model minus aggregate-model test log loss (× 10⁻³) by share "
                   "of training matches, four-seed means with 95% match-bootstrap intervals.")
    # Tuned baselines and spatial ablation (benchmark/robustness_eval.py)
    rb_path = args.results / "robustness" / "robustness_results.json"
    if rb_path.exists():
        rb = json.loads(rb_path.read_text())
        tb = {r["contrast"]: r for r in rb["tuned_baselines"]["pooled"]}
        sa = {r["contrast"]: r for r in rb["spatial_ablation"]["pooled"]}
        rows = [["Selected set model − better tuned aggregate model", "100%", ci(tb["selected_set_minus_better_tuned"])],
                ["Selected set model − tuned XGBoost", "100%", ci(tb["selected_set_minus_tuned_xgboost"])],
                ["Selected set model − tuned MLP", "100%", ci(tb["selected_set_minus_tuned_mlp"])],
                ["Deep Sets − Deep Sets without player space", "20%", ci(sa["deepsets_full_minus_nospace_s0.2"])],
                ["Deep Sets − Deep Sets without player space", "100%", ci(sa["deepsets_full_minus_nospace_s1"])],
                ["Set Transformer − Set Transformer without player space", "20%", ci(sa["settransformer_full_minus_nospace_s0.2"])],
                ["Set Transformer − Set Transformer without player space", "100%", ci(sa["settransformer_full_minus_nospace_s1"])],
                ["Deep Sets without player space − MLP", "100%", ci(sa["deepsets_nospace_minus_mlp_s1"])],
                ["Set Transformer without player space − MLP", "100%", ci(sa["settransformer_nospace_minus_mlp_s1"])]]
        rows = [[r[0].replace("−", MINUS)] + r[1:] for r in rows]
        text = put(text, "TABLE6", "**Table 6. Pre-registered robustness checks**, seven maps pooled, test log loss difference × 10⁻³ "
                   "(95% match-bootstrap interval). \"Without player space\": the same architecture with every player token's position, "
                   "view direction and velocity set to zero (side, health and alive flag kept).\n\n" +
                   table(["Comparison", "Scale", "Difference"], rows, ["---", "---:", "---:"]))
        rows = []
        for r in rb["tuned_baselines"]["per_map"]:
            cx, cm = r["chosen_configs"]["xgboost"], r["chosen_configs"]["mlp"]
            rows.append([NAME[r["map"]],
                         f"{ll(r['untuned_test_ll']['xgboost'])} → {ll(r['tuned_test_ll']['xgboost'])}",
                         f"depth {cx['max_depth']}, lr {cx['learning_rate']}, mcw {cx['min_child_weight']}",
                         f"{ll(r['untuned_test_ll']['mlp'])} → {ll(r['tuned_test_ll']['mlp'])}",
                         f"{'×'.join(str(h) for h in cm['hidden'])}, α {cm['alpha']:g}",
                         FAM[r["better_tuned"]]])
        b10 = ("**Table B10. Tuned aggregate baselines by map**: test log loss before → after tuning (mean of four seeds), the "
               "configuration chosen on validation loss, and the tuned family with the lower validation loss.\n\n" +
               table(["Map", "XGBoost", "XGBoost chosen", "MLP", "MLP chosen", "Better tuned"], rows,
                     ["---", "---:", "---", "---:", "---", "---"]))
        text = put(text, "ROBUSTNESS_TABLES", b10)
    args.paper.write_text(text, encoding="utf-8")
    print("assets written")


if __name__ == "__main__":
    main()
