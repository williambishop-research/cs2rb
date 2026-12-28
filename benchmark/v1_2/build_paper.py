"""Build paper/CS2RB.md from the source in paper/source/ and the result files, so that no result in the text is typed by hand.

  python benchmark/v1_2/build_paper.py                 write paper/CS2RB.md, only if there is no problem
  python benchmark/v1_2/build_paper.py --out PATH      write a draft to another file, also if there are problems. A token
                                                       that cannot be filled is then shown as [[token]]
  python benchmark/v1_2/build_paper.py --problems      list every problem and every warning, write nothing
  python benchmark/v1_2/build_paper.py --check         compare the build with paper/CS2RB.md, write nothing
  python benchmark/v1_2/build_paper.py --words         words of prose per section, write nothing

  --show 05a,results_a     list only what concerns files whose name contains one of these texts, and count the rest
  --source PATH            use another copy of paper/source
  --references-as-listed   number the references in the order of references.json instead of by first appearance

Only the standard library is needed. The state tables and the predictions are not read. The exit code is 1 if there is a
problem or, with --check, a difference. paper/source/README.md explains the source and the tokens.
"""
from __future__ import annotations

import argparse
import csv
import difflib
import importlib.util
import itertools
import json
import os
import re
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_format as F  # noqa: E402

sys.dont_write_bytecode = True                     # no __pycache__ in paper/source/values
ROOT = Path(os.environ.get("CS2RB_ROOT", Path(__file__).resolve().parents[2]))
PAPER = ROOT / "paper" / "CS2RB.md"


class SourceError(Exception):
    """A mistake in the source or in a result file, with a message for its author."""


class Report:
    """Collects all problems and warnings, so that one run shows every one of them."""

    def __init__(self):
        self.problems, self.warnings = [], []      # (file, line or None, text)

    def problem(self, file, line, text):
        self.problems.append((file, line, text))

    def warn(self, file, line, text):
        self.warnings.append((file, line, text))

    def show(self, only, with_warnings):
        """Print the problems and, if wanted, the warnings. `only` limits the list to files whose name contains one of these texts."""
        modules_first = lambda r: (not r[0].endswith(".py"), r[0], r[1] or 0)      # a broken module causes problems in the sections
        for title, rows, full in (("warning", self.warnings, with_warnings), ("problem", self.problems, True)):
            listed = [r for r in sorted(rows, key=modules_first) if full and (not only or any(o in r[0] for o in only))]
            for file, line, text in listed:
                print(f"{title}: {file}{f':{line}' if line else ''}: {text}")
            rest = len(rows) - len(listed)
            if rest:
                print(f"{rest} {'more ' if listed else ''}{title}{'s' if rest > 1 else ''} not listed" + ("" if full else " (see them with --problems)"))


# ------------------------------------------------------------------ result files

def read_json(path: Path, nan_is_missing=False):
    """Strict JSON: NaN, infinity and a key given twice are errors. With nan_is_missing, NaN is read as None."""
    name = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.name

    def constant(text):
        if nan_is_missing and text == "NaN":
            return None
        raise SourceError(f"{name} contains {text}, which is not valid JSON")

    def unique(pairs):
        keys = [k for k, _ in pairs]
        twice = {k for k in keys if keys.count(k) > 1} if len(set(keys)) < len(keys) else ()
        if twice:
            raise SourceError(f"{name} gives the key {sorted(twice)[0]!r} twice")
        return dict(pairs)

    try:
        return json.loads(path.read_text(encoding="utf-8"), parse_constant=constant, object_pairs_hook=unique)
    except FileNotFoundError:
        near = {p.stem for p in path.parent.glob("*" + path.suffix)}
        raise SourceError(f"there is no file {name}{hint(path.stem, near)}") from None
    except json.JSONDecodeError as e:
        raise SourceError(f"{name} is not valid JSON ({e})") from None


class Folder(dict):
    """The JSON files of a folder by file name without .json. Each file is read when it is first used."""

    def __init__(self, path: Path):
        super().__init__()
        self.path = path

    def __missing__(self, stem):
        self[stem] = read_json(self.path / f"{stem}.json")
        return self[stem]


class Results:
    """The result files, for the tokens and for the modules in paper/source/values/."""

    def __init__(self):
        v11 = ROOT / "results" / "v1_1"
        self.T = read_json(v11 / "results_test.json", nan_is_missing=True)      # the one file with NaN: a slice too small for an interval
        self.H = read_json(v11 / "results_holdout.json")
        self.X = read_json(v11 / "posthoc_plant_flag.json")
        self.V = read_json(ROOT / "results" / "evaluation" / "results.json")
        self.E = read_json(ROOT / "results" / "eligibility_audit.json")
        self.C = Folder(ROOT / "results" / "v1_2")
        self.D = Folder(ROOT / "data")
        self.D["holdout"] = Folder(ROOT / "data_holdout")
        with (v11 / "fits.csv").open(encoding="utf-8", newline="") as f:
            self.fits = list(csv.DictReader(f))                                  # one row per aggregate fit of version 1.1

    def read(self, path):
        """Any other JSON file of the repository, for example R.read("results/holdout/holdout_results.json")."""
        return read_json(ROOT / path)

    def at(self, path):
        """The node at a path such as H/C1_C2_selected/s1. A slash inside a key is written as \\/ ."""
        root, *parts = [p.replace("\\/", "/") for p in re.split(r"(?<!\\)/", path)]
        if root not in ("T", "H", "V", "X", "E", "C", "D"):
            raise SourceError(f"a path starts with T, H, V, X, E, C or D, not with {root!r}")
        node, done = getattr(self, root), root
        for part in parts:
            try:
                node = node[int(part)] if isinstance(node, list) else node[part]
            except (KeyError, IndexError, ValueError, TypeError):
                keys = {k.replace("/", "\\/") for k in node} if isinstance(node, dict) else None       # as they are written in a token
                raise SourceError(f"{done} has no '{part}'{hint(part, keys)}") from None
            done += "/" + part
        return node


def hint(name, there):
    """What there is instead: every name if they are few, otherwise the ones most like the name asked for."""
    names = sorted(str(k) for k in there) if isinstance(there, (dict, set)) else []
    if not names:
        return ""
    shown = names if len(names) <= 12 else difflib.get_close_matches(name, names, 5, 0.4) or names[:5]
    return ". There is: " + ", ".join(f"'{n}'" for n in shown) + (" ..." if len(shown) < len(names) else "")


# ------------------------------------------------------------------ the modules in paper/source/values/

def error_line(path: Path, error):
    """The last line of a module that an exception passed through."""
    if isinstance(error, SyntaxError):
        return error.lineno
    lines = [f.lineno for f in traceback.extract_tb(error.__traceback__) if Path(f.filename).name == path.name]
    return lines[-1] if lines else None


def run_modules(folder: Path, R: Results, report: Report):
    """The named values and tables of all modules, with the file that defines each. Runs the checks behind the wording."""
    values, tables, defined_in, n_checks = {}, {"references": ""}, {("table", "references"): "the build"}, 0
    for path in sorted(folder.glob("*.py")):
        file = path.name
        try:
            spec = importlib.util.spec_from_file_location(f"paper_values_{path.stem}", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        except Exception as e:
            report.problem(file, error_line(path, e), f"cannot be loaded: {type(e).__name__}: {e}")
            continue
        for function, kind, store in (("values", "named value", values), ("tables", "table", tables)):
            try:
                new = getattr(module, function)(R)
            except Exception as e:
                report.problem(file, error_line(path, e), f"{function}(R) failed: {type(e).__name__}: {e}")
                continue
            for name, text in new.items():
                if (kind, name) in defined_in:
                    report.problem(file, None, f"the {kind} {name!r} is already defined in {defined_in[kind, name]}")
                elif not isinstance(text, str):
                    report.problem(file, None, f"the {kind} {name!r} is {type(text).__name__}, not text")
                else:
                    store[name], defined_in[kind, name] = text, file
                    for complaint in style_problems(text):
                        report.problem(file, None, f"{kind} {name!r}: {complaint}")
                    if any(mistyped(text)):
                        report.problem(file, None, f"the {kind} {name!r} holds a token or a citation, which are only filled in section files")
        try:
            for holds, claim in module.checks(R):
                n_checks += 1
                if not holds:
                    report.problem(file, None, f"the results no longer support this wording: {claim}")
        except Exception as e:
            report.problem(file, error_line(path, e), f"checks(R) failed: {type(e).__name__}: {e}")
    return values, tables, defined_in, n_checks


# ------------------------------------------------------------------ tokens

TOKEN = re.compile(r"\{\{([a-z]+):([^{}]+)\}\}")
DIGITS = re.compile(r"#(\d+)$")
OF_A_NUMBER = {"p": (F.signed, 2), "a": (F.magnitude, 2), "n": (F.count, 0), "pc": (F.percent, 1)}         # format and default digits
OF_AN_INTERVAL = {"g": (F.estimate, 2), "ai": (F.advantage, 2), "i": (F.interval, 2), "pci": (F.percent_interval, 1)}
FORMATS = {**OF_A_NUMBER, **OF_AN_INTERVAL}


def is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def token_text(kind, arg, R, values, tables):
    for own, store, name in (("x", values, "named value"), ("t", tables, "table")):
        if kind == own:
            if arg not in store:
                raise SourceError(f"there is no {name} {arg!r}{hint(arg, store)}")
            return store[arg]
    if kind not in FORMATS:
        raise SourceError(f"there is no token {kind!r}, only x, t, {', '.join(FORMATS)}")
    form, digits = FORMATS[kind]
    wanted = DIGITS.search(arg)
    if wanted:
        arg, digits = arg[:wanted.start()], int(wanted.group(1))
    node = R.at(arg)
    if kind in OF_AN_INTERVAL:
        if not (isinstance(node, dict) and all(k in node for k in ("point", "lo", "hi"))):
            raise SourceError(f"{arg} is not an estimate with an interval{hint('', node)}")
        if not all(is_number(node[k]) for k in ("point", "lo", "hi")):
            raise SourceError(f"{arg} has no interval in the result file")
        return form(node, digits)
    number = node.get("point") if isinstance(node, dict) else node
    if not is_number(number):
        raise SourceError(f"{arg} is not a number{hint('', node)}")
    if kind == "n" and not wanted and number != int(number):
        raise SourceError(f"{arg} is {number}, not a whole number. Give the digits with #, as in #1")
    return form(number, digits)


def fill(file, text, report, R, values, tables, used):
    def token(match):
        kind, arg = match.groups()
        used.add((kind, arg))
        try:
            return token_text(kind, arg, R, values, tables)
        except SourceError as e:
            report.problem(file, line_of(text, match.start()), f"{match.group(0)}: {e}")
            return f"[[{kind}:{arg}]]"

    return TOKEN.sub(token, text)


def line_of(text, position):
    return text.count("\n", 0, position) + 1


# ------------------------------------------------------------------ citations

CITATION = re.compile(r"\[(@[\w-]+(?:, @[\w-]+)*)\]")


def cite(sections, references, report, as_listed=False):
    """Replace [@key] and [@key, @key] by numbers, in the order of first appearance. Returns the sections and the reference list."""
    number = {key: n for n, key in enumerate(references, 1)} if as_listed else {}
    cited = set()

    def replace(file, text, match):
        keys = match.group(1).replace("@", "").split(", ")
        if len(set(keys)) < len(keys):
            report.problem(file, line_of(text, match.start()), f"{match.group(0)} gives a key twice")
        for key in keys:
            if key not in references:
                report.problem(file, line_of(text, match.start()), f"[@{key}]: references.json has no {key!r}{hint(key, references)}")
                return match.group(0).replace("[@", "[[@") + "]"
            number.setdefault(key, len(number) + 1)
        cited.update(keys)
        return "[" + ", ".join(str(n) for n in sorted(number[key] for key in keys)) + "]"

    out = [(file, CITATION.sub(lambda m: replace(file, text, m), text)) for file, text in sections]
    for key in references:
        if key not in cited:
            report.problem("references.json", None, f"{key!r} is not cited")
    listed = sorted(cited, key=number.get)
    return out, "\n\n".join(f"[{number[key]}] {references[key]}" for key in listed)


# ------------------------------------------------------------------ mistyped tokens and citations

LIKE_A_TOKEN = re.compile(rf"\{{+\S*|\}}+|\b(?:x|t|{'|'.join(FORMATS)}):\w\S*")      # braces, or g:T/... without them
LIKE_A_CITATION = re.compile("|".join((
    r"@\w[\w-]*",
    r"\[\s*(?!X\b)[^\W\d][^\[\]:]*\](?!\()",     # words in square brackets, such as [awpy]. Not a link, and not tokens [X, X]
    r"\b[a-z]+(?:19|20)\d\d\w*",                # a key with a year, such as xenopoulos2022esta, also without brackets
)))
NOT_PROSE = re.compile(r"https?://[^\s)\]]+|`[^`]*`")                               # links and code


def mistyped(line):
    """What looks like a token or a citation in a line without its valid ones. It would be printed as it stands."""
    for match in LIKE_A_TOKEN.finditer(line):
        yield f"\"{context(line, match)}\": a token is written {{{{kind:name}}}}, and braces are for tokens only"
    text = NOT_PROSE.sub("X", line)
    for match in LIKE_A_CITATION.finditer(text):
        yield f"\"{context(text, match)}\": a citation is written [@key] or [@key, @key]"


# ------------------------------------------------------------------ style

NO_DIFFERENCE = "write that no difference is detected, with the interval"
STYLE = [(re.compile(pattern, re.I), complaint) for pattern, complaint in (
    (r";", "semicolon"),
    (r"—", "em dash"),
    (r"\b(?:\w+n['’]t|\w+['’](?:re|ve|ll|d|m)|(?:it|that|there|here|what|who|let|he|she)['’]s)\b", "contraction"),
    (r"\blevel with\b", NO_DIFFERENCE),
    (r"(?<!\bor )\bequal to\b", NO_DIFFERENCE),
    (r"\bma(?:kes?|de|king) no difference\b", NO_DIFFERENCE),
    (r"\bplayer space\b", "the term is player positions"),
    (r"(?<!\bnot )\bindicat\w+ (?:of |that )?(?:an? |the )?(?:\w+ ){0,3}narrow\w*", "the interval of the change does not indicate a narrowing"),
    (r"\bis not [^.,]+, (?:it|they|this|that) (?:is|are)\b", "say what it is, without the contrast"),
)]


def style_problems(line):
    text = NOT_PROSE.sub("X", line)
    for pattern, complaint in STYLE:
        for match in pattern.finditer(text):
            yield f"{match.group(0)!r} in \"{context(text, match)}\": {complaint}"
    if not text.startswith("|"):
        for match in re.finditer(r"(?<=\S)  +(?=\S)", text):
            yield f"double space in \"{context(text, match)}\""


def context(text, match, width=25):
    return text[max(0, match.start() - width):match.end() + width].replace("\n", " ")


# Numbers that are part of the wording and are not listed as typed by hand. Only a plural has a list after it: in "Tables 4 and 5" the 5
# is a table, in "In Table 4, 0.98" the 0.98 is a result.
def listed(item):
    span = f"{item}(?: to {item})?"
    return f"{span}(?:(?:, {span})*,? and {span})?"


END = r"\b(?!%|[.,]\d| ×)"                     # the number ends here, and is not a percentage or a loss
TABLE, SECTION, VERSION = rf"[A-E]?\d{{1,2}}[a-z]?{END}", rf"\d(?:\.\d)?{END}", rf"\d\.\d{END}"
SCALE = r"(?:20|50|100)%"
NOT_OF_STATES = r"(?! of (?!(?:the )?(?:training )?matches))"                # "50% of the states" is a result, not a training scale
NOT_A_COUNT = r"(?! (?:\w+ )?(?:matches|rounds|states|recordings|players|fits)\b)"
WORDING = re.compile("|".join((
    rf"\b(?:Table|Figure) {TABLE}|\b(?:Tables|Figures) {listed(TABLE)}",
    rf"\bSection {SECTION}|\bSections {listed(SECTION)}",
    rf"\b[Vv]ersion {VERSION}|\b[Vv]ersions {listed(VERSION)}",
    r"\b10(?=[⁻⁰¹²³⁴⁵⁶⁷⁸⁹])",                                                                    # × 10⁻³
    rf"\b(?:[Aa]t|[Bb]etween|[Ff]rom)(?: the)? {SCALE}(?:(?:,| and| to) {SCALE})*{NOT_OF_STATES}",
    rf"\b{SCALE}(?:(?:,| and| to) {SCALE})+{NOT_OF_STATES}",                                    # 20%, 50% and 100%
    rf"\b{SCALE}(?= (?:scale|of (?:the )?(?:training )?matches)\b)",
    r"\b95%(?= (?:\S+ )?(?:intervals?|level)\b)",
    r"\b\d{1,2} (?:January|February|March|April|May|June|July|August|September|October|November|December)\b",
    rf"\b20[12]\d\b(?![-.,]\d|%){NOT_A_COUNT}",                                                # years
)))
NUMBER = re.compile(r"\d{4}-\d\d-\d\d|(?<![\w.,])[−+≥]?\d+(?:,\d+)*(?:\.\d+)*%?")


def typed_numbers(line):
    text = NOT_PROSE.sub("X", line)
    wording = [match.span() for match in WORDING.finditer(text)]
    return [n.group(0) for n in NUMBER.finditer(text) if not any(start <= n.start() and n.end() <= end for start, end in wording)]


GONE = "\x00"                                # stands for each line of a comment, so that the line numbers stay right until the sections are joined
WITHIN_LINE = re.compile(rf"[ \t]+{GONE}(?=[ \t]|$)|{GONE}", re.M)     # one of the two blanks around a comment goes with it


def read_source(source: Path, report: Report):
    """The section files in the order of their names, without comments, checked for style and for numbers typed by hand."""
    sections = []
    for path in sorted((source / "sections").glob("*.md"), key=lambda p: p.name):
        text = path.read_text(encoding="utf-8-sig")
        text = re.sub(r"<!--.*?-->", lambda m: "\n".join(GONE for _ in m.group(0).split("\n")), text, flags=re.S)
        if "<!--" in text or "-->" in text:
            report.problem(path.name, line_of(text, re.search("<!--|-->", text).start()), "a comment is not closed or not opened")
        for n, line in enumerate(text.split("\n"), 1):
            words = CITATION.sub("X", TOKEN.sub("X", WITHIN_LINE.sub("", line)))
            for complaint in (*mistyped(words), *style_problems(words)):
                report.problem(path.name, n, complaint)
            figure = re.match(r"!\[.*\]\((.+)\)", line)
            if figure and not (PAPER.parent / figure.group(1)).exists():
                report.warn(path.name, n, f"there is no file {figure.group(1)} beside the paper")
            if not words.startswith(("#", "![")):
                typed = typed_numbers(words)
                if typed:
                    report.warn(path.name, n, f"typed by hand: {'  '.join(typed)}")
        sections.append((path.name, text))
    if not sections:
        raise SourceError(f"there are no section files in {source}")
    return sections


def join(sections):
    """One text, with one empty line between blocks and without the comments."""
    text = "\n\n".join(text for _, text in sections)
    text = re.sub(rf"^[ \t]*{GONE}[ \t]*\n", "", text, flags=re.M)      # a comment on lines of its own
    text = WITHIN_LINE.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"


# ------------------------------------------------------------------ the build

def build(source: Path, as_listed=False):
    report = Report()
    R = Results()
    sections = read_source(source, report)
    values, tables, defined_in, n_checks = run_modules(source / "values", R, report)
    references = read_json(source / "references.json")
    for key, entry in references.items():
        for complaint in (*mistyped(entry), *style_problems(entry)):
            report.problem("references.json", None, f"{key!r}: {complaint}")
    sections, tables["references"] = cite(sections, references, report, as_listed)
    used = set()
    text = join([(file, fill(file, text, report, R, values, tables, used)) for file, text in sections])
    for (kind, name), file in defined_in.items():
        if ("x" if kind == "named value" else "t", name) not in used:
            report.warn(file, None, f"the {kind} {name!r} is never used")
    return text, report, n_checks


def prose_words(text):
    """Words of running text by section: no headings, tables, figures or captions."""
    counts, section = {}, "Title and note"
    for line in text.split("\n"):
        if line.startswith(("## ", "### ")):
            section = line.lstrip("# ")
            counts[section] = 0
        elif line and not line.startswith(("# ", "|", "![", "**Table", "**Figure")):
            counts[section] = counts.get(section, 0) + len(line.split())
    return counts


def print_words(text):
    counts = prose_words(text)
    numbered = {s: n for s, n in counts.items() if s[0] in "12345678"}
    for section, n in counts.items():
        if re.match(r"\d ", section):                                    # a chapter: its own text and that of its sections
            n = sum(k for s, k in numbered.items() if s[0] == section[0])
        print(f"{'   ' if re.match('[0-9][.]', section) else ''}{section}: {n:,}")
    print(f"Sections 1 to 8 together: {sum(numbered.values()):,}")


def print_differences(built, tracked, limit=20):
    """The changed lines, each from just before its first difference."""
    old, new, pairs = tracked.split("\n"), built.split("\n"), []
    for op, i, i_end, j, j_end in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if op != "equal":
            pairs += itertools.zip_longest(range(i, i_end), range(j, j_end))
    print(f"{len(pairs)} lines differ from {PAPER.name}" + (f", the first {limit} are:" if len(pairs) > limit else ":"))
    for i, j in pairs[:limit]:
        a, b = "" if i is None else old[i], "" if j is None else new[j]
        start = max(0, len(os.path.commonprefix([a, b])) - 30)
        for name, number, line in ((PAPER.name, i, a), ("the build", j, b)):
            print(f"  {name}, line {number + 1}: {line[start:start + 90]!r}" if number is not None else f"  {name}: no such line")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Build the paper. The top of this file and paper/source/README.md explain the options.")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--out", type=Path, metavar="PATH")
    for name in ("--problems", "--check", "--words"):
        mode.add_argument(name, action="store_true")
    ap.add_argument("--show", default="", metavar="TEXT,...")
    ap.add_argument("--source", type=Path, default=ROOT / "paper" / "source", metavar="PATH")
    ap.add_argument("--references-as-listed", action="store_true")
    args = ap.parse_args()

    try:
        text, report, n_checks = build(args.source, args.references_as_listed)
    except SourceError as e:
        raise SystemExit(f"problem: {e}")
    if args.words:
        print_words(text)
        return 0
    report.show([part.strip() for part in args.show.split(",") if part.strip()], with_warnings=args.problems)
    print(f"{len(report.problems)} problems, {len(report.warnings)} warnings, {n_checks} checks of the wording")
    failed = bool(report.problems)
    if args.check:
        tracked = PAPER.read_text(encoding="utf-8")
        if text == tracked:
            print(f"the build is identical to {PAPER.name}")
        else:
            print_differences(text, tracked)
            failed = True
    elif not args.problems:
        out = args.out or PAPER
        if failed and out.resolve() == PAPER.resolve():
            print(f"{PAPER.name} is not written. Correct the problems, or write a draft to another file with --out PATH")
        else:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(text.encode("utf-8"))
            print(f"written: {out}, {len(text.split()):,} words")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
