"""Number formats, names and small helpers for the paper, shared by build_paper.py and the modules in paper/source/values/.

An estimate is a dictionary with "point", "lo" and "hi", as the result files store it.
"""
from __future__ import annotations

MINUS = "−"
MAPS = ["de_dust2", "de_mirage", "de_inferno", "de_ancient", "de_nuke", "de_anubis", "de_overpass"]
HOLDOUT_MAPS = [m for m in MAPS if m != "de_overpass"]
NAMES = {"de_dust2": "Dust2", "de_mirage": "Mirage", "de_inferno": "Inferno", "de_ancient": "Ancient",
         "de_nuke": "Nuke", "de_anubis": "Anubis", "de_overpass": "Overpass"}
FAMILIES = {"xgboost": "XGBoost", "mlp": "MLP", "deepsets": "Deep Sets", "settransformer": "Set Transformer"}
WORDS = ["none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]


# ------------------------------------------------------------------ numbers

def signed(v, digits=2):
    """+0.45, −0.98 and 0.00."""
    text = f"{abs(v):.{digits}f}"
    if float(text) == 0:
        return text
    return ("+" if v > 0 else MINUS) + text


def plain(v, digits=2):
    """0.45 and −0.98, a minus sign but no plus sign."""
    return signed(v, digits).lstrip("+")


def magnitude(v, digits=2):
    """0.45 and 0.98, the sign is dropped."""
    return f"{abs(v):.{digits}f}"


def count(v, digits=0):
    """1,192,077"""
    return f"{v:,.{digits}f}".replace("-", MINUS)


def percent(share, digits=1):
    """3.4% for the share 0.034."""
    return plain(share * 100, digits) + "%"


def word(n):
    """The number as a word up to nine, from ten on as digits."""
    return WORDS[n] if n < len(WORDS) else str(n)


def listing(items):
    """a, b and c"""
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


# ------------------------------------------------------------------ estimates with intervals

def estimate(r, digits=2):
    """−0.98 [−1.86, −0.11]"""
    return f"{signed(r['point'], digits)} [{signed(r['lo'], digits)}, {signed(r['hi'], digits)}]"


def interval(r, digits=2):
    """−1.86 to −0.11"""
    return f"{signed(r['lo'], digits)} to {signed(r['hi'], digits)}"


def advantage_interval(r, digits=2):
    """0.11 to 1.86, the interval of a gap with its sign turned, as an advantage of the set model."""
    return f"{plain(-r['hi'], digits)} to {plain(-r['lo'], digits)}"


def advantage(r, digits=2):
    """0.98 (0.11 to 1.86)"""
    return f"{plain(-r['point'], digits)} ({advantage_interval(r, digits)})"


def percent_interval(r, digits=1):
    """46.4 to 52.2%"""
    return f"{plain(r['lo'] * 100, digits)} to {percent(r['hi'], digits)}"


def scaled(r, factor=1e3):
    """The same estimate in other units, for example from log loss to 10⁻³ log loss."""
    return {k: r[k] * factor for k in ("point", "lo", "hi")}


def excludes_zero(r):
    return r["hi"] < 0 or r["lo"] > 0


# ------------------------------------------------------------------ tables

def table(header, align, rows):
    """A Markdown table. `align` has one letter per column: l (left) or r (right)."""
    assert len(align) == len(header) and all(len(row) == len(header) for row in rows), f"a row of the table {header} has the wrong length"
    line = lambda cells: "| " + " | ".join(cells) + " |"
    return "\n".join([line(header), "|" + "|".join({"l": "---", "r": "---:"}[a] for a in align) + "|"] + [line(r) for r in rows])


def models_by_cell(result):
    """The rows of the "models" list of a result file, by map and training scale: models[("de_nuke", 1.0)]."""
    return {(r["map"], r["scale"]): r for r in result["models"]}
