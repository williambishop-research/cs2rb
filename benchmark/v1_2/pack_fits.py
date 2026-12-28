"""Packs the predictions of the version 1.1 and version 1.2 fits into two zip archives.

Added in version 1.2. The scoring scripts need the probabilities of every fit, and version 1.1 released
only the losses. This script puts the probabilities into two files for the data archive, next to the
four of version 1.0, so that the results can be computed again without refitting a model.
  cs2rb_v1.1_fits.zip  the 504 aggregate fits of version 1.1 (42 zip files) and the 13 key files with
                       the scored states and their labels
  cs2rb_v1.2_fits.zip  the fits behind the checks in results/v1_2: the folders nospace, mlp_order,
                       second_system and reference_models of runs/v1_2_fits
Both are unpacked inside runs/, which gives runs/v1_1_fits and runs/v1_2_fits. The scripts look there
if CS2RB_V11_FITS and CS2RB_V12_FITS are not set. Each archive also holds a README.txt and the SHA-256
of every file.

Only files that a script reads are packed. Their names come from the scripts that write or read them.
A missing file stops the run before anything is written, and any other file in the two folders is left
out and named on the screen. The same files always give the same archive, byte for byte: names are
sorted, dates and file attributes are fixed, and nothing is compressed, because the result of a
compression depends on the library. Most of the files are compressed already.

Usage: python benchmark/v1_2/pack_fits.py FOLDER
Writes the two archives to FOLDER, in place of earlier ones, reads every file back, compares it with
the original and checks the arrays of every fit. File names, sizes and SHA-256 go to
results/v1_2/fit_archives.json.
Needs the fits of both versions (CS2RB_V11_FITS, CS2RB_V12_FITS) and the tracked files in data/ and
data_holdout/. About half a minute, under 0.5 GB of memory and 1.3 GB of disk space.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import common as C
import no_space as N
import refit_mlp_order as O
import refit_second_system as R
from common import A

REPOSITORY = "https://github.com/williambishop-research/cs2rb"
SUMS, README = "SHA256SUMS.txt", "README.txt"
VARIANTS = ["base__published", "height__published", "height__tuned"]        # features and settings of the version 1.1 fits

README_V11 = """\
CS2RB version 1.1: predictions of the 504 aggregate fits
========================================================

This archive holds the predictions of every XGBoost and MLP fit of version 1.1 of CS2RB, the
Counter-Strike 2 Round Benchmark. The results in results/v1_1/ were computed from these files and the
set-model predictions of version 1.0. Version 1.2 uses the same files unchanged.

Unpacking
---------
Unpack the archive inside the folder runs/ of the repository ({repository}):

    unzip cs2rb_v1.1_fits.zip -d runs
    cd runs/v1_1_fits && sha256sum -c SHA256SUMS.txt

This gives runs/v1_1_fits/, where the scripts look for the files. If the folder is kept somewhere else,
set the environment variable CS2RB_V11_FITS to its location. Leave the 42 inner zip files packed. The
scripts read them as they are.

Files
-----
keys_test_<map>.parquet (7 files), keys_holdout_<map>.parquet (6 files)
    One row for every scored state: demo_id, match_id, round_num, tick and label_ct, which is 1 if CT
    won the round. Overpass has no holdout matches.
<map>__s<scale>__<family>.zip (42 files)
    Twelve fits of one map, training scale and model family, named
    <map>__s<scale>__<family>__<features>__<settings>__seed<seed>.npz
    scale      0.2, 0.5 or 1, the share of the training matches
    family     xgboost or mlp
    features   base (the 28 released aggregate features) or height (the same and six height summaries)
    settings   published (those of version 1.0) or tuned (chosen on the validation loss for each map
               and scale). The tuned fits all have the 34 height features.
    seed       7, 123, 2024 or 31337

Arrays of a fit
---------------
p_test     float32, one value per state of the test period: the probability that CT wins the round,
           in the row order of keys_test_<map>.parquet
p_holdout  the same for the holdout, in the row order of keys_holdout_<map>.parquet. The Overpass fits
           do not have this array.
meta       JSON text: the settings (cfg), the mean validation and test loss (val_ll, test_ll), the
           boosting rounds or epochs of the model that was kept (iterations), the training states and
           matches, and the time in seconds

The probabilities cover the test period and the holdout. The archive holds no probabilities for the
validation matches and no trained models. The choice between XGBoost and the MLP needs only the mean
validation loss, which is in meta.

Number of states, the length of the arrays:

{table}

Reading a fit in Python, from inside the folder:

    import io, json, zipfile
    import numpy as np, pandas as pd
    keys = pd.read_parquet("keys_test_de_nuke.parquet")
    with zipfile.ZipFile("de_nuke__s1__mlp.zip") as z:
        fit = np.load(io.BytesIO(z.read("de_nuke__s1__mlp__height__tuned__seed7.npz")))
    p = fit["p_test"]                                    # one probability for each row of keys
    settings = json.loads(str(fit["meta"]))["cfg"]

Scripts that read the files
---------------------------
benchmark/v1_1/score_v11.py reads them for analyse_v11.py, posthoc_plant_flag.py and the scripts in
benchmark/v1_2. benchmark/v1_1/verify_headline.py has a reader of its own. The gaps between set models
and aggregate models also need the set-model predictions of version 1.0 (cs2rb_v1_predictions.zip and
cs2rb_v1_checks_runs.zip, both unpacked inside runs/). Before the first scoring run,
benchmark/v1_1/pack_archived_predictions.py packs part of them into runs/v1_1_cache.
benchmark/v1_1/README.md lists the commands.

Origin
------
benchmark/v1_1/fit_v11.py made the fits on Linux with Python 3.13, xgboost 3.1.2, scikit-learn 1.9.1
and one thread per fit. A refit on another system can give a slightly different model.

Licence
-------
CC BY 4.0, https://creativecommons.org/licenses/by/4.0/. Please cite the paper and the archive
(CITATION.cff in the repository). The files hold no player names, SteamIDs or team names.
"""

README_V12 = """\
CS2RB version 1.2: predictions of the additional fits
=====================================================

This archive holds the predictions of the fits that version 1.2 of CS2RB, the Counter-Strike 2 Round
Benchmark, added for the checks in results/v1_2/. The checks were made after the holdout results were
known, and no reported fit was replaced. The reported aggregate fits are in cs2rb_v1.1_fits.zip.

Unpacking
---------
Unpack the archive inside the folder runs/ of the repository ({repository}):

    unzip cs2rb_v1.2_fits.zip -d runs
    cd runs/v1_2_fits && sha256sum -c SHA256SUMS.txt

This gives runs/v1_2_fits/, where the scripts look for the files. If the folder is kept somewhere else,
set the environment variable CS2RB_V12_FITS to its location.

Folders
-------
The scripts named here are in benchmark/v1_2/ of the repository. In the file names, s0.2, s0.5 and s1
stand for the share of the training matches, and the seeds are 7, 123, 2024 and 31337.

nospace/ ({nospace} fits)
    Set models without player space, at 100% of the training matches.
    <kind>_<family>_<map>_<seed>.npz
    nosp    position, view direction and velocity of every player set to zero. Both set families on the
            six holdout maps
    nospH   the same with the six height summaries as additional inputs. Deep Sets on all seven maps and
            the Set Transformer on Nuke
    refit_nospace.py makes the fits. no_space.py, breakdowns.py and mlp_order.py read them.

mlp_order/ ({mlp_order} fits and {searches} search logs)
    The MLP track of version 1.1 fitted again, to test whether the order of its minibatches matters.
    <set>/<map>__s<scale>__mlp__<features>__<settings>__seed<seed>.npz, named as in version 1.1
    new_order                     a new order in every epoch, with the search repeated, at 20%, 50% and
                                  100%, and the version 1.0 settings on 28 and 34 features.
                                  search__<map>__s<scale>.jsonl lists the six settings of each search
                                  with their validation loss
    new_order_draw2               a second draw of the orders at the settings that new_order chose
    new_order_reported_settings   a new order in every epoch at the settings reported in version 1.1
    same_order_local              the order rule and the settings of version 1.1
    The last three hold fits at 20% and 100%.
    refit_mlp_order.py makes the fits. mlp_order.py, ensemble_seeds.py and second_system.py read them.

second_system/ ({second_system} fits)
    The selected aggregate models of version 1.1 at 20% and 100%, refitted on a second system with the
    reported settings and seeds.
    <set>/<map>__s<scale>__<family>__t<threads>__seed<seed>.npz, and <map>__<family>__<seed>.npz for the
    fits of set a at 100%
    a   the inputs of version 1.1 and one thread per fit
    b   one thread per fit and inputs standardised with slightly different means and standard
        deviations. It also holds XGBoost on Anubis at 20% with one and with two threads
    c   the inputs of set a and two threads per fit
    refit_second_system.py makes the fits. second_system.py reads them.

reference_models/ ({reference_models} files, one for each map)
    Four simple models without a seed, at 20% and 100% of the training matches: constant,
    win_rate_table, logistic_regression and logistic_regression_man_count. The arrays are named
    p_<period>__<model>__s<scale>, with test or holdout for the period.
    "reference_models.py fit" makes the files and "reference_models.py score" reads them. Without either
    word the script does both and replaces the files.

The scripts also read cs2rb_v1.1_fits.zip and, for the set models, cs2rb_v1_predictions.zip and
cs2rb_v1_checks_runs.zip, all unpacked inside runs/. Before the first run,
benchmark/v1_1/pack_archived_predictions.py packs part of the set-model predictions into
runs/v1_1_cache (benchmark/v1_1/README.md lists the commands). The docstring of each script lists
what it needs.

Arrays
------
p_test     float32, one value per state of the test period: the probability that CT wins the round,
           in the row order of keys_test_<map>.parquet in cs2rb_v1.1_fits.zip
p_holdout  the same for the holdout, in the row order of keys_holdout_<map>.parquet. Overpass has no
           holdout matches, so the array is absent or empty there.
p_val      the same for the validation matches, in the order of their rows in data/states/<map>.parquet.
           Only the fits in nospace/ have this array.
meta       JSON text. In mlp_order/ it holds the settings and mean losses of the fit, under the names of
           version 1.1. In nospace/ it holds the mean losses, and the docstring of refit_nospace.py
           explains the names. In reference_models/ it holds the library versions, the size of each
           training set and what was fitted.
val, it    in second_system/ in place of meta: the mean validation loss, and the boosting rounds or
           epochs of the model that was kept. {without_it} fits of set b do not have the second.

The probabilities cover the test period and the holdout, and in nospace/ the validation matches as well.
The archive holds no trained models.

Number of states, the length of the arrays:

{table}

Origin
------
The fits were made on Windows with Python 3.13, numpy 2.3.5, scikit-learn 1.8.0, xgboost 3.1.2 and torch
2.13.0. The docstrings of the scripts give the number of threads, which has to be the same for an
identical refit.

Licence
-------
CC BY 4.0, https://creativecommons.org/licenses/by/4.0/. Please cite the paper and the archive
(CITATION.cff in the repository). The files hold no player names, SteamIDs or team names.
"""


# ---------------------------------------------------------------- what belongs in the archives
def inner_fits():
    """The 42 zip files of version 1.1 and the twelve fits that each of them holds."""
    return {f"{m}__s{scale:g}__{family}.zip": [f"{m}__s{scale:g}__{family}__{v}__seed{s}.npz" for v in VARIANTS for s in C.SEEDS]
            for m in C.MAPS for scale in A.SCALES for family in A.AGGS}


def v11_files():
    return [f"keys_{split}_{m}.parquet" for split, maps in C.SPLIT_MAPS.items() for m in maps] + list(inner_fits())


def v12_files():
    nospace = [("nosp", f, m) for f in A.SETS for m in C.HOLDOUT_MAPS] + [("nospH", f, m) for f, maps in N.HEIGHT_REFITS.items() for m in maps]
    files = [f"nospace/{kind}_{family}_{m}_{s}.npz" for kind, family, m in nospace for s in C.SEEDS]
    for name, scales in O.SCALES.items():
        variants = VARIANTS if name == "new_order" else ["height__tuned"]
        files += [f"mlp_order/{name}/{m}__s{scale:g}__mlp__{v}__seed{s}.npz" for m in C.MAPS for scale in scales for v in variants for s in C.SEEDS]
    files += [f"mlp_order/new_order/search__{m}__s{scale:g}.jsonl" for m in C.MAPS for scale in O.SCALES["new_order"]]
    files += [f"second_system/{name}/{R.file_name(name, *cell, s)}" for name in ("a", "b", "c") for cell in R.cells(name) for s in C.SEEDS]
    return files + [f"reference_models/{m}.npz" for m in C.MAPS]


def states_per_map():
    """The number of states of every map in each partition, from the tracked round tables. The key files must agree."""
    counts = {}
    for split, folder in (("corpus", "data"), ("holdout", "data_holdout")):
        rounds = pd.read_parquet(C.P.ROOT / folder / "rounds.parquet", columns=["map_name", "match_id", "v1_states"])
        if split == "corpus":
            rounds = rounds.merge(pd.read_parquet(C.P.ROOT / "data" / "splits.parquet"), on=["map_name", "match_id"], validate="many_to_one")
        else:
            rounds["partition"] = split
        for (m, partition), n in rounds.groupby(["map_name", "partition"]).v1_states.sum().items():
            counts[m, partition] = int(n)
    assert all(counts[m, split] == len(A.D.keys(split, m)) for split, maps in C.SPLIT_MAPS.items() for m in maps)
    return counts


def table(counts, partitions):
    """The states of every map and in total, as a text table for the README."""
    names = [*C.MAPS, "all maps"]
    counts = counts | {("all maps", p): sum(counts.get((m, p), 0) for m in C.MAPS) for p in partitions}
    lines = ["    map        " + "".join(f"{p:>14}" for p in partitions)]
    return "\n".join(lines + [f"    {m:<11}" + "".join(f"{counts.get((m, p), 0):>14,}" for p in partitions) for m in names])


# ---------------------------------------------------------------- writing
def sha256(data):
    return hashlib.sha256(data).hexdigest()


def pack(path, folder, source, files, readme):
    """One archive with the files of `source` under `folder`. It has no dates or attributes of this machine."""
    texts = {README: readme.encode("ascii")}
    sums = {f: sha256((source / f).read_bytes()) for f in files} | {README: sha256(texts[README])}
    texts[SUMS] = "".join(f"{sums[f]}  {f}\n" for f in sorted(sums)).encode("ascii")
    part = path.with_suffix(".part")
    with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED) as z:
        for f in sorted([*files, *texts]):
            info = zipfile.ZipInfo(f"{folder}/{f}", (1980, 1, 1, 0, 0, 0))
            info.create_system, info.external_attr = 3, 0o100644 << 16            # an ordinary file, on every system
            z.writestr(info, texts[f] if f in texts else (source / f).read_bytes())
    os.replace(part, path)


def require(source, files):
    missing = [f for f in files if not (source / f).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(files)} files are missing in {source}, for example {missing[0]}")


def left_out(source, files):
    """Files of the source folder that no script reads, such as those of a rerun. They are not packed."""
    return sorted({f.relative_to(source).as_posix() for f in source.rglob("*") if f.is_file()} - {*files, README, SUMS})


# ---------------------------------------------------------------- reading back
def partition_of(array):
    """The partition that an array such as p_test, p_val or p_holdout__constant__s1 covers."""
    name = array.split("__")[0].removeprefix("p_")
    return "validation" if name == "val" else name


def check_fit(fit, m, counts, expected, where):
    """The probabilities of one file: every expected partition, single precision, between 0 and 1, one value per state."""
    arrays = [k for k in fit.files if k.startswith("p_")]
    assert {partition_of(k) for k in arrays if fit[k].size} == {p for p in expected if (m, p) in counts}, where
    for k in arrays:
        p = fit[k]
        assert p.dtype == np.float32 and p.shape == (counts.get((m, partition_of(k)), 0),) and ((p >= 0) & (p <= 1)).all(), (where, k)


def map_of(name):
    return next(m for m in C.MAPS if m in name)


def read_back(path, folder, source, files, counts):
    """Every file of the archive against its original and its listed SHA-256, and the arrays of every fit. Returns the
    number of members and of fits."""
    fits, inner = 0, inner_fits()
    with zipfile.ZipFile(path) as z:
        assert z.namelist() == sorted(f"{folder}/{f}" for f in [*files, README, SUMS])
        sums = dict(line.split("  ")[::-1] for line in z.read(f"{folder}/{SUMS}").decode("ascii").splitlines())
        assert set(sums) == {*files, README}
        for f in [README, *files]:
            data = z.read(f"{folder}/{f}")
            assert sha256(data) == sums[f] and (f == README or data == (source / f).read_bytes()), f
            if f in inner:
                with zipfile.ZipFile(io.BytesIO(data)) as archive:
                    assert sorted(archive.namelist()) == sorted(inner[f]), f
                    for name in inner[f]:
                        check_fit(np.load(io.BytesIO(archive.read(name))), map_of(name), counts, ["test", "holdout"], name)
                fits += len(inner[f])
            elif f.endswith(".npz"):
                expected = ["test", "holdout", "validation"] if f.startswith("nospace/") else ["test", "holdout"]
                check_fit(np.load(io.BytesIO(data)), map_of(f), counts, expected, f)
                fits += not f.startswith("reference_models/")
        return len(z.namelist()), fits


def build(path, folder, source, files, readme, counts):
    pack(path, folder, source, files, readme)
    members, fits = read_back(path, folder, source, files, counts)
    other = left_out(source, files)
    print(path.name, "read back and equal to the originals. Left out:", ", ".join(other) or "nothing")
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": digest, "members": members, "fits": fits,
            "unpack_inside": "runs", "gives": f"runs/{folder}"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, help="where to write the two archives")
    folder = ap.parse_args().folder
    folder.mkdir(parents=True, exist_ok=True)
    v11, v12 = v11_files(), v12_files()
    require(C.P.FITS, v11)
    require(C.FITS12, v12)
    counts = states_per_map()

    def number(prefix, suffix=".npz"):
        return sum(f.startswith(prefix) and f.endswith(suffix) for f in v12)

    def has_iterations(f):
        with np.load(C.FITS12 / f) as z:
            return "it" in z.files

    readme_v12 = README_V12.format(
        repository=REPOSITORY, table=table(counts, ["test", "holdout", "validation"]), searches=number("mlp_order/", ".jsonl"),
        without_it=sum(not has_iterations(f) for f in v12 if f.startswith("second_system/")),
        **{k: number(f"{k}/") for k in ("nospace", "mlp_order", "second_system", "reference_models")})
    readme_v11 = README_V11.format(repository=REPOSITORY, table=table(counts, ["test", "holdout"]))
    archives = [
        build(folder / "cs2rb_v1.1_fits.zip", "v1_1_fits", C.P.FITS, v11, readme_v11, counts),
        build(folder / "cs2rb_v1.2_fits.zip", "v1_2_fits", C.FITS12, v12, readme_v12, counts)]
    print("written", C.write("fit_archives", {
        "what": "The two archives that pack_fits.py makes: the predictions of the aggregate fits of version 1.1, and those of the additional fits "
                "that results/v1_2 depends on. members counts the files in an archive, with its README.txt and SHA256SUMS.txt. fits does not count "
                "the seven files of the reference models. Unpack each archive inside the folder unpack_inside, which gives the folder under gives.",
        "archives": archives}).name)


if __name__ == "__main__":
    main()
