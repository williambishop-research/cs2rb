"""Pooled results for the review controls (all seven maps).

Usage: python summary.py OUT_DIR ARCHIVED_RUNS_DIR REPO_DIR [RESULTS_JSON]

Names used below
  XGB base        published XGBoost settings, the 28 published features (refit here)
  XGB +height     + each side's mean / min / max height of living players
  XGB +health     + each side's five health values, sorted
  XGB +both       + both
  XGB tuned       the paper's tuned XGBoost at 100% (archived predictions, 28 features)
  XGB tuned +both the paper's tuned settings on the extended features (fit here)
  XGB tuned20     XGBoost tuned here on validation loss at 20% (grid extended to depth 3 and 4)
  XGB tuned20 (paper grid)  the same, restricted to the paper's own grid (depth 5, 7, 9)
  MLP             archived MLP (28 features); MLP +both: same MLP on the extended features
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import MAPS, Store, report  # noqa: E402

out, arch, repo = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
dest = Path(sys.argv[4]) if len(sys.argv) > 4 else None
st = Store(out, arch, repo)
sel = json.loads((repo / "results" / "evaluation" / "selection.json").read_text())["choices"]


def get(fn, *a, **k):
    try:
        return fn(*a, **k)
    except FileNotFoundError:
        return None


D = {}       # D[m][name] = (loss matrix states x seeds, mean validation loss or None)
for m in MAPS:
    d = {}
    for s, lab in ((1.0, "100"), (0.2, "20")):
        for v, nm in (("base", "XGB base"), ("z", "XGB +height"), ("hp", "XGB +health"), ("hpz", "XGB +both")):
            d[f"{nm}@{lab}"] = get(st.new, m, s, "xgboost", v)
        d[f"MLP +both@{lab}"] = get(st.new, m, s, "mlp", "hpz")
        d[f"MLP +height@{lab}"] = get(st.new, m, s, "mlp", "z")
        for fam, nm in (("deepsets", "Deep Sets"), ("settransformer", "Set Transformer"), ("mlp", "MLP")):
            d[f"{nm}@{lab}"] = get(st.archived, m, s, fam)
        d[f"Selected set@{lab}"] = d[{"deepsets": "Deep Sets", "settransformer": "Set Transformer"}[sel[f"{m}__s{s:g}"]["tokens"]] + f"@{lab}"]
    d["XGB tuned@100"] = get(st.archived_tuned, m, "xgboost")
    d["XGB tuned +both@100"] = get(st.new, m, 1.0, "xgboost", "hpz", "__tuned")
    d["XGB tuned +height@100"] = get(st.new, m, 1.0, "xgboost", "z", "__tuned")
    d["XGB tuned20 +height@20"] = get(st.new, m, 0.2, "xgboost", "z", "__tuned20")
    d["XGB tuned20@20"] = get(st.new, m, 0.2, "xgboost", "base", "__tuned20")
    d["XGB tuned20 +both@20"] = get(st.new, m, 0.2, "xgboost", "hpz", "__tuned20")
    d["XGB tuned20 (paper grid)@20"] = get(st.new, m, 0.2, "xgboost", "base", "__tuned20same")
    d["XGB wide@100"] = get(st.new, m, 1.0, "xgboost", "base", "__wide")
    d["XGB wide +both@100"] = get(st.new, m, 1.0, "xgboost", "hpz", "__wide")
    D[m] = d


def pick(m, names):
    """Validation-selected aggregate among candidates (lowest mean validation loss)."""
    cands = [(D[m][n][1], n) for n in names if D[m].get(n) is not None and D[m][n][1] is not None]
    return min(cands)[1] if len(cands) == len(names) else None


def contrast(m, spec):
    """spec: (a, b) -> loss(a) - loss(b); names may be lists (validation-selected among them);
    a 4-tuple (a100, b100, a20, b20) gives the change from 20% to 100%."""
    def one(a, b):
        if isinstance(b, dict):      # hold the paper's selected aggregate family fixed
            b = b[sel[f"{m}__s{b['_scale']}"]["aggregate"]]
        b = pick(m, b) if isinstance(b, (list, tuple)) else b
        if b is None or D[m].get(a) is None or D[m].get(b) is None:
            return None
        return D[m][a][0] - D[m][b][0]
    if len(spec) == 2:
        return one(*spec)
    hi, lo = one(spec[0], spec[1]), one(spec[2], spec[3])
    return None if hi is None or lo is None else hi - lo


def table(title, specs, maps=MAPS):
    names, parts, ok = [n for n, _ in specs], [], [True] * len(specs)
    per_map = {}
    for m in maps:
        cols = [contrast(m, s) for _, s in specs]
        per_map[m] = cols
        for i, c in enumerate(cols):
            ok[i] &= c is not None
    keep = [i for i, o in enumerate(ok) if o]
    if not keep:
        print(f"\n{title}\n  (inputs not available yet)")
        return None
    for m in maps:
        parts.append((st.key(m).match_id.to_numpy(), np.stack([per_map[m][i] for i in keep], axis=1)))
    return report(title, [names[i] for i in keep], parts)


results = []
SETS = ("Set Transformer", "Deep Sets")

results.append(table("A. What the extra team-level features do to XGBoost at 100% (pooled, x1e-3; negative = better)",
                     [("XGB +height - XGB base", ("XGB +height@100", "XGB base@100")),
                      ("XGB +health - XGB base", ("XGB +health@100", "XGB base@100")),
                      ("XGB +both   - XGB base", ("XGB +both@100", "XGB base@100")),
                      ("MLP +height - MLP", ("MLP +height@100", "MLP@100")),
                      ("MLP +both   - MLP", ("MLP +both@100", "MLP@100")),
                      ("XGB tuned +height - XGB tuned", ("XGB tuned +height@100", "XGB tuned@100")),
                      ("XGB tuned +both - XGB tuned", ("XGB tuned +both@100", "XGB tuned@100"))]))
for m in MAPS:
    results.append(table(f"A. per map: {m}",
                         [("XGB +height - XGB base", ("XGB +height@100", "XGB base@100")),
                          ("XGB +health - XGB base", ("XGB +health@100", "XGB base@100")),
                          ("XGB +both   - XGB base", ("XGB +both@100", "XGB base@100")),
                          ("MLP +height - MLP", ("MLP +height@100", "MLP@100")),
                          ("MLP +both   - MLP", ("MLP +both@100", "MLP@100")),
                          ("XGB tuned +height - XGB tuned", ("XGB tuned +height@100", "XGB tuned@100")),
                          ("Selected set - XGB base", ("Selected set@100", "XGB base@100")),
                          ("Selected set - XGB +height", ("Selected set@100", "XGB +height@100")),
                          ("Selected set - XGB tuned", ("Selected set@100", "XGB tuned@100")),
                          ("Selected set - XGB tuned +height", ("Selected set@100", "XGB tuned +height@100")),
                          ("Selected set - MLP", ("Selected set@100", "MLP@100")),
                          ("Selected set - MLP +height", ("Selected set@100", "MLP +height@100"))], maps=[m]))

gap100 = []
for s in SETS:
    for agg in ("XGB base", "XGB +height", "XGB +both", "XGB tuned", "XGB tuned +height", "XGB tuned +both", "MLP", "MLP +height", "MLP +both"):
        gap100.append((f"{s} - {agg}", (f"{s}@100", f"{agg}@100")))
results.append(table("B. Set model minus aggregate model at 100%, fixed pairs (pooled seven maps)", gap100))
results.append(table("B. Same, six maps without Nuke", gap100, maps=[m for m in MAPS if m != "de_nuke"]))

selspec = [("Paper's selected pair, families as published  [paper: -1.74]", ("Selected set@100", {"_scale": "1", "xgboost": "XGB base@100", "mlp": "MLP@100"})),
           ("Same families, + height features", ("Selected set@100", {"_scale": "1", "xgboost": "XGB +height@100", "mlp": "MLP +height@100"})),
           ("Selected set - XGB tuned  [paper: -1.46]", ("Selected set@100", "XGB tuned@100")),
           ("Selected set - XGB tuned +height", ("Selected set@100", "XGB tuned +height@100")),
           ("Selected set - XGB tuned +both", ("Selected set@100", "XGB tuned +both@100")),
           ("Selected set - validation-selected of {XGB tuned +height, MLP +height}", ("Selected set@100", ["XGB tuned +height@100", "MLP +height@100"]))]
results.append(table("C. Validation-selected pair at 100% (pooled seven maps)", selspec))
results.append(table("C. Same, six maps without Nuke", selspec, maps=[m for m in MAPS if m != "de_nuke"]))

gap20 = []
for s in SETS:
    for agg in ("XGB base", "XGB +height", "XGB tuned20 (paper grid)", "XGB tuned20", "XGB tuned20 +height", "XGB tuned20 +both", "MLP", "MLP +height", "MLP +both"):
        gap20.append((f"{s} - {agg}", (f"{s}@20", f"{agg}@20")))
gap20.append(("Selected set - XGB tuned20 +height", ("Selected set@20", "XGB tuned20 +height@20")))
gap20.append(("Selected set - MLP +height  (paper's 20% pair with height)", ("Selected set@20", "MLP +height@20")))
gap20.append(("Selected set - validation-selected of {XGB tuned20 +height, MLP +height}", ("Selected set@20", ["XGB tuned20 +height@20", "MLP +height@20"])))
results.append(table("D. Set model minus aggregate model at 20% (pooled seven maps)", gap20))
results.append(table("D. Same, six maps without Nuke", gap20, maps=[m for m in MAPS if m != "de_nuke"]))
results.append(table("D. Tuning effect on XGBoost at 20% (pooled)",
                     [("XGB tuned20 (paper grid) - XGB base", ("XGB tuned20 (paper grid)@20", "XGB base@20")),
                      ("XGB tuned20 - XGB base", ("XGB tuned20@20", "XGB base@20")),
                      ("XGB tuned20 +height - XGB base", ("XGB tuned20 +height@20", "XGB base@20")),
                      ("XGB tuned20 +both - XGB base", ("XGB tuned20 +both@20", "XGB base@20")),
                      ("XGB +both - XGB base", ("XGB +both@20", "XGB base@20")),
                      ("XGB +height - XGB base", ("XGB +height@20", "XGB base@20")),
                      ("XGB +health - XGB base", ("XGB +health@20", "XGB base@20"))]))

chg = []
for s in SETS:
    chg += [(f"{s} - XGB base: change 20% to 100%  [paper: +3.3]", (f"{s}@100", "XGB base@100", f"{s}@20", "XGB base@20")),
            (f"{s} - XGB tuned at each scale, paper's grid at both", (f"{s}@100", "XGB tuned@100", f"{s}@20", "XGB tuned20 (paper grid)@20")),
            (f"{s} - XGB tuned at each scale, 20% grid extended to depth 3", (f"{s}@100", "XGB tuned@100", f"{s}@20", "XGB tuned20@20")),
            (f"{s} - XGB tuned at each scale, +height", (f"{s}@100", "XGB tuned +height@100", f"{s}@20", "XGB tuned20 +height@20")),
            (f"{s} - MLP +height", (f"{s}@100", "MLP +height@100", f"{s}@20", "MLP +height@20"))]
chg += [("Selected set - XGB tuned +height at each scale",
         ("Selected set@100", "XGB tuned +height@100", "Selected set@20", "XGB tuned20 +height@20")),
        ("Selected set - validation-selected of {XGB tuned +height, MLP +height} at each scale",
         ("Selected set@100", ["XGB tuned +height@100", "MLP +height@100"], "Selected set@20", ["XGB tuned20 +height@20", "MLP +height@20"]))]
results.append(table("E. Change in the gap from 20% to 100% (positive = set-model advantage narrowed; pooled seven maps)", chg))
results.append(table("E. Same, six maps without Nuke", chg, maps=[m for m in MAPS if m != "de_nuke"]))

wide = [("XGB wide - XGB tuned (100%)", ("XGB wide@100", "XGB tuned@100")),
        ("Selected set - XGB wide", ("Selected set@100", "XGB wide@100")),
        ("Selected set - XGB wide +both", ("Selected set@100", "XGB wide +both@100"))]
results.append(table("F. Wider XGBoost search at 100% (depth 3 and 4 added)", wide))

print("\nValidation-selected aggregate per map")
for m in MAPS:
    print(f"  {m:12s} paper 100%: {sel[m + '__s1']['aggregate']} | best effort 100%: {pick(m, ['XGB tuned +height@100', 'MLP +height@100'])} | paper 20%: {sel[m + '__s0.2']['aggregate']} | best effort 20%: {pick(m, ['XGB tuned20 +height@20', 'MLP +height@20'])}")
print("\nFour-seed mean test log loss")
for m in MAPS:
    row = {k: round(float(v[0].mean()), 4) for k, v in D[m].items() if v is not None and not k.startswith("Selected")}
    print(f"  {m}: {row}")
if dest:
    dest.write_text(json.dumps({"tables": [r for r in results if r],
                                "mean_test_log_loss": {m: {k: float(v[0].mean()) for k, v in D[m].items() if v is not None} for m in MAPS}}, indent=1))
