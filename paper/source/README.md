# Source of the paper

`paper/CS2RB.md` is generated from this folder and is never edited by hand. The build puts every result into the text
from a result file and stops if something does not fit.

| Path | Content |
|---|---|
| `sections/*.md` | The whole text, joined in the order of the file names. No running text is in Python, only the labels of the tables. |
| `values/*.py` | The numbers that need a calculation, the tables, and the checks behind the wording. |
| `references.json` | The reference list, one entry per key. |
| `history/` | `paragraphs_before_holdout.py`, the version 1.1 paragraphs as they stood before its holdout was scored. A record that the build does not read. |

| Module | Sections |
|---|---|
| `dataset.py` | 3, Appendices A and E |
| `design.py` | 4, Appendices C and D |
| `results_a.py` | 5.1 to 5.4, Tables B1 to B5, B11 and B12 |
| `results_b.py` | 5.5 to 5.7, 6, Tables B6 to B10 and B13 |
| `framing.py` | Front matter, 1, 2, 7, 8 and back matter |

## Tokens

| Token | Prints | For |
|---|---|---|
| `{{g:T/selected/s1}}` | −0.98 [−1.86, −0.11] | an estimate with its interval |
| `{{p:T/selected/s1}}` | −0.98 | the estimate, or a plain number, with its sign |
| `{{a:T/selected/s1}}` | 0.98 | the same without the sign |
| `{{i:T/selected/s1}}` | −1.86 to −0.11 | the interval |
| `{{ai:T/selected/s1}}` | 0.98 (0.11 to 1.86) | a gap as an advantage of the set model, all signs turned |
| `{{n:T/counts/test_states}}` | 711,651 | a count |
| `{{pc:T/disagreement/0.10/share}}` | 3.4% | a share as a percentage |
| `{{pci:T/disagreement/0.10/set_closer}}` | 47.6 to 50.2% | the interval of a share |
| `{{x:depth_at_20}}` | 3 on every map | a named value from `values/` |
| `{{t:scaling}}` | Table 4 | a table from `values/`. `{{t:references}}` is the reference list |
| `[@xenopoulos2020]`, `[@zaheer2017, @lee2019]` | [1], [8, 9] | citations, numbered by first appearance |

`#` sets the digits: `{{g:T/selected/s1#3}}` prints −0.984 [−1.855, −0.113]. Without it, `n` prints none, `pc` and `pci`
print one and the others two.

A path starts with the file and then follows the keys. An item of a list is given by its position, from 0.

| Start | File |
|---|---|
| `T/` `H/` `X/` | `results/v1_1/`: `results_test.json`, `results_holdout.json`, `posthoc_plant_flag.json` |
| `C/<name>/` | `results/v1_2/<name>.json` |
| `V/` `E/` | the version 1.0 results: `results/evaluation/results.json`, `results/eligibility_audit.json` |
| `D/<name>/` `D/holdout/<name>/` | `data/<name>.json`, `data_holdout/<name>.json` |

A slash inside a key is written `\/`, for example `{{g:C/mlp_order/interval_changes/repeated/holdout/which/situations\/gaps\/Total players alive|1/repeated}}`.

`<!-- A comment -->` in a section file does not reach the paper. Braces are for tokens and `@` is for citations, so any other
brace or `@key` in the text is a problem. So are words in square brackets that are not a link, such as a citation without its `@`.

## Modules

Each module defines three functions. `R` holds the result files under the letters above, for example
`R.C["exclusions"]["test"]`. `R.fits` has the rows of `results/v1_1/fits.csv` and `R.read("path.json")` reads any other file.

```python
def values(R):                    # named values, as text
    return {"last10_share": percent(R.T["sensitivity"]["last_10s_removed_share"])}

def tables(R):                    # tables, as Markdown
    return {"example": table(["Map", "Gap"], "lr", [["Nuke", estimate(R.T["per_map_selected"]["de_nuke"]["s1"])]])}

def checks(R):                    # what the wording claims, with the section
    yield R.T["selected"]["s1"]["hi"] < 0, "5.1: the interval excludes zero"
```

A name is defined in one module only and can be used in every section. The formats are in `benchmark/v1_2/paper_format.py`.

## Build

```
python benchmark/v1_2/build_paper.py                            write paper/CS2RB.md, only if there is no problem
python benchmark/v1_2/build_paper.py --out draft/CS2RB.md       write a draft to another file, also with problems
python benchmark/v1_2/build_paper.py --problems --show 05a      every problem and warning in files with 05a in their name
python benchmark/v1_2/build_paper.py --check                    compare the build with paper/CS2RB.md
python benchmark/v1_2/build_paper.py --words                    words of prose per section
```

In a draft, a token that cannot be filled is shown as `[[token]]`. `--out paper/CS2RB.md` is the normal build, so it is refused
while there are problems.

**Problems** stop the build: a token or citation that is mistyped or cannot be filled, a name defined twice, a reference that is
not cited, a check that fails, a result file that is not strict JSON, and the style rules (no semicolons, em dashes, contractions
or double spaces, and the phrases listed under `STYLE` in the script). **Warnings** do not: a value or table that is not used, a
missing figure file, and numbers typed by hand. Such a number is right only if it is a design constant or comes from a cited source.

The list of numbers typed by hand leaves out `10⁻³`, "95% interval", dates, years from 2010 to 2029, and references to tables,
figures, sections and versions. Only a plural refers to several, as in "Tables 4 and 5". The training scales 20%, 50% and 100% are
left out where the words around them show that a scale is meant, as in "at 20%" and "50% of the matches".
