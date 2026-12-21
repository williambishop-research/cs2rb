#!/bin/bash
# Refits the whole aggregate track of v1.1: the tuning searches and 504 fits.
# About five core-hours with one thread per fit. Results go to runs/v1_1_fits_rerun, so any
# fits already in runs/v1_1_fits are kept. To score a rerun, set CS2RB_V11_FITS to that folder.
# XGBoost fits are not bit-identical across platforms, so a rerun on Windows will differ from the
# Linux fits reported in the paper in the fourth decimal place of individual losses.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
F="python $HERE/fit_v11.py --threads 1"
for fam in xgboost mlp; do
  $F --family $fam --what tuned                        # search on validation loss (seed 7), then four seeds of the chosen settings, 34 features
  $F --family $fam --what published                    # v1.0 settings on the 34 features
  $F --family $fam --what published --features base    # v1.0 settings on the 28 released features (the v1.0 models, refitted)
done
