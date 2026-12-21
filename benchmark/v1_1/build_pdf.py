"""Render the CS2RB v1.1 paper (Markdown) to PDF with pandoc and XeLaTeX, set in TeX Gyre Pagella (a Palatino face).

  python benchmark/v1_1/build_pdf.py [SRC.md OUT.pdf]     (defaults: paper/CS2RB.md and paper/CS2RB.pdf)

Needs pandoc, XeLaTeX and the TeX Gyre Pagella font (TeX Live: texlive-xetex and tex-gyre).

The Markdown file is left as it is. This script adapts a temporary copy for pandoc: Unicode superscripts become
pandoc superscripts, intervals are kept on one line, and each table's separator row is widened in proportion to
its column contents so that pandoc allots sensible column widths. Each figure is set in one unbreakable box with
its caption, and enough space is reserved before each table caption for the caption and its table (for a long
table, the first rows).
"""
from __future__ import annotations

import math
import re
import subprocess
import sys
from pathlib import Path

SUP = {"⁻": "−", "¹": "1", "²": "2", "³": "3", "⁴": "4", "⁵": "5", "⁶": "6", "⁰": "0"}
SUP_RUN = re.compile("[" + "".join(SUP) + "]+")
HEADER = r"""
\usepackage{etoolbox}
\AtBeginEnvironment{longtable}{\footnotesize}
\usepackage{booktabs}
\setlength{\tabcolsep}{3pt}
\renewcommand{\arraystretch}{1.08}
\usepackage{needspace}
\usepackage{caption}
\usepackage{microtype}
\setlength{\emergencystretch}{2em}
\usepackage{titlesec}
\titleformat{\section}{\Large\bfseries}{}{0pt}{}
\titleformat{\subsection}{\large\bfseries}{}{0pt}{}
\titleformat{\subsubsection}{\normalsize\bfseries}{}{0pt}{}
\usepackage{float}
\floatplacement{figure}{H}
\widowpenalty=10000
\clubpenalty=10000
"""
LINE_CHARS = 96           # characters on one line of body text, rounded down
TABLE_CHARS = 112         # the same for the smaller type of the tables
FIGURE_WIDTH = {"Figure 4": "60%"}     # share of the line width, where the image's own size would set its lettering larger than the other figures'
KEEP_ROWS = 16            # tables up to this many rows stay on one page, longer ones keep their first rows with the caption


def widen_tables(lines):
    out, i = [], 0
    while i < len(lines):
        if lines[i].startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:|-]+\|\s*$", lines[i + 1]):
            j = i
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in lines[i:j]]
            sep = rows[1]
            body = [r for k, r in enumerate(rows) if k != 1]
            n = len(sep)
            widths = [max(len(re.sub(r"[*`]", "", r[c])) if c < len(r) else 0 for r in body) for c in range(n)]
            widths = [min(max(w, 5), 30 if c == 0 else 40) for c, w in enumerate(widths)]
            new_sep = []
            for c in range(n):
                dashes = "-" * widths[c]
                left, right = sep[c].startswith(":"), sep[c].endswith(":")
                new_sep.append((":" if left else "") + dashes + (":" if right else ""))
            out.append(lines[i])
            out.append("|" + "|".join(new_sep) + "|")
            out.extend(lines[i + 2:j])
            i = j
        else:
            out.append(lines[i])
            i += 1
    return out


def raw(tex):
    return ["```{=latex}", tex, "```"]


def bind_figures(lines):
    """Sets every image and the caption paragraph that follows it in one minipage, which cannot break across pages."""
    out, i, bound = [], 0, 0
    while i < len(lines):
        mo = re.match(r"^!\[(Figure \d+)\]\(", lines[i])
        if mo:
            j = i + 1
            while not lines[j].strip():
                j += 1
            if not lines[j].startswith(f"**{mo.group(1)}."):
                raise SystemExit(f"{mo.group(1)}: the paragraph after the image is not its caption")
            width = f"{{width={FIGURE_WIDTH[mo.group(1)]}}}" if mo.group(1) in FIGURE_WIDTH else ""
            out += raw(r"\par\noindent\begin{minipage}{\linewidth}\setlength{\parskip}{6pt}") + ["", lines[i] + width, "", lines[j], ""]
            out += raw(r"\end{minipage}\par\vspace{6pt}")
            i, bound = j + 1, bound + 1
        else:
            out.append(lines[i])
            i += 1
    if bound != sum(ln.startswith("**Figure ") for ln in lines):
        raise SystemExit("a figure caption has no image before it")
    return out


def guard_tables(lines):
    """Reserves space before every table caption, so that a caption never stands apart from its table."""
    out = []
    for i, ln in enumerate(lines):
        if re.match(r"^\*\*Table [A-Z]?\d+\.", ln):
            j = i + 1
            while not lines[j].strip():
                j += 1
            if not lines[j].startswith("|"):
                raise SystemExit(f"no table after: {ln[:60]}")
            k = j
            while k < len(lines) and lines[k].startswith("|"):
                k += 1
            rows = [[c.strip() for c in r.strip().strip("|").split("|")] for r in lines[j:k]]
            dashes = [len(c) for c in rows[1]]
            chars = [max(TABLE_CHARS * d / sum(dashes), 4) for d in dashes]
            height = [max(math.ceil(len(re.sub(r"[*`^]", "", c)) / w) for c, w in zip(r, chars)) for r in rows[:1] + rows[2:]]
            keep = height if len(height) - 1 <= KEEP_ROWS else height[:6]
            need = math.ceil(len(ln) / LINE_CHARS) + 2 + math.ceil(0.95 * sum(keep))
            out += raw(rf"\Needspace{{{need}\baselineskip}}") + [""]
        out.append(ln)
    return out


def main():
    if len(sys.argv) >= 3:
        src, dest = Path(sys.argv[1]), Path(sys.argv[2])
    else:
        sys.path.insert(0, str(Path(__file__).parent))
        import paths as P
        src, dest = P.PAPER_MD, P.PAPER_MD.with_suffix(".pdf")
    text = src.read_text(encoding="utf-8")
    text = SUP_RUN.sub(lambda m: "^" + "".join(SUP[ch] for ch in m.group(0)) + "^", text)
    text = re.sub(r"<!--.*?-->\n?", "", text)
    nb = "\u00a0"
    text = re.sub(r"([\u2212+]?\d+\.\d+) \[([^\]|]+)\]", lambda m: m.group(1) + nb + "[" + m.group(2).replace(" ", nb) + "]", text)
    text = re.sub(r"(\d) \u00b1 (\d)", lambda m: m.group(1) + nb + "\u00b1" + nb + m.group(2), text)
    text = re.sub(r"(\d\.\d{4}) \u2192 (\d\.\d{4})", lambda m: m.group(1) + nb + "\u2192" + nb + m.group(2), text)
    # Keep the Appendix A heading with Table A1, and the Appendix D table, which has no caption, on one page
    text = re.sub(r"(?m)^(## Appendix A\.)", r"\\Needspace{14\\baselineskip}\n\n\1", text)
    text = re.sub(r"(?m)^(## Appendix D\.)", r"\\Needspace{26\\baselineskip}\n\n\1", text)
    lines = bind_figures(guard_tables(widen_tables(text.split("\n"))))
    # the first heading is the title: give it to pandoc as metadata so it is typeset as a title
    title = lines[0].lstrip("# ").strip()
    body = "\n".join(lines[1:])
    tmp = dest.with_suffix(".pandoc.md")
    tmp.write_text(body, encoding="utf-8")
    hdr = dest.with_suffix(".header.tex")
    hdr.write_text(HEADER)
    cmd = ["pandoc", str(tmp), "-o", str(dest), "--pdf-engine=xelatex", "-f", "markdown+pipe_tables+superscript-implicit_figures",
           "--resource-path", str(src.parent), "-M", f"title={title}", "-V", "mainfont=TeX Gyre Pagella", "-V", "monofont=DejaVu Sans Mono",
           "-V", "monofontoptions=Scale=0.85", "-V", "geometry:margin=0.9in", "-V", "fontsize=10pt", "-V", "colorlinks=true",
           "-V", "linkcolor=black", "-V", "urlcolor=[HTML]{1b64be}", "-V", "papersize=a4", "-H", str(hdr), "--columns=10"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    sys.stderr.write(r.stderr[-3000:])
    tmp.unlink(missing_ok=True)
    hdr.unlink(missing_ok=True)
    if r.returncode:
        raise SystemExit(r.returncode)
    print("written", dest)


if __name__ == "__main__":
    main()
