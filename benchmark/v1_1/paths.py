"""Locations used by the CS2RB v1.1 scripts.

Everything is relative to the repository root, the folder that holds data/, data_holdout/,
runs/, results/, benchmark/ and paper/. By default the root is found from this file's own
position (benchmark/v1_1/paths.py). Set CS2RB_ROOT to point somewhere else.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("CS2RB_ROOT", Path(__file__).resolve().parents[2]))
V11 = ROOT / "benchmark" / "v1_1"
_DEFAULT_FITS = ROOT / "runs" / "v1_1_fits"
if not _DEFAULT_FITS.exists() and (ROOT / "analyses" / "v1_1" / "fits").exists():
    _DEFAULT_FITS = ROOT / "analyses" / "v1_1" / "fits"
FITS = Path(os.environ.get("CS2RB_V11_FITS", _DEFAULT_FITS))          # predictions of the 504 aggregate fits
RESULTS = ROOT / "results" / "v1_1"                                   # results_test.json, results_holdout.json
SOURCE = ROOT / "paper" / "source"                                    # text, values and references of the paper
_DEFAULT_CACHE = ROOT / "runs" / "v1_1_cache"
if not _DEFAULT_CACHE.exists() and (ROOT / "analyses" / "v1_1" / "_archived_predictions_cache").exists():
    _DEFAULT_CACHE = ROOT / "analyses" / "v1_1" / "_archived_predictions_cache"
CACHE = Path(os.environ.get("CS2RB_V11_CACHE", _DEFAULT_CACHE))       # packed v1.0 set-model predictions
RUNS = ROOT / "runs"                                                  # the archived v1.0 runs
STATES = ROOT / "data" / "states"
HOLDOUT_STATES = ROOT / "data_holdout" / "states"
PAPER = ROOT / "paper"
FIGURES = PAPER / "figures_v1.2"
PAPER_MD = PAPER / "CS2RB.md"
DRAFT = PAPER_MD                                                      # alias kept for script compatibility
