"""Typeset the CS2RB paper (Markdown) as a tagged A4 PDF, with a Chromium browser as the typesetting engine.

  python benchmark/v1_2/build_pdf.py [SRC.md OUT.pdf]     (defaults: paper/CS2RB.md and paper/CS2RB.pdf)
      --browser PATH      Edge, Chrome or Chromium (default: the first one found, or the CS2RB_BROWSER variable)
      --date YYYY-MM-DD   creation date written into the file (default: SOURCE_DATE_EPOCH, else today)
      --unlisted          print the long words that hyphenation.txt does not list, and stop
      --html FILE         also keep the page that the browser prints

Needs markdown-it-py, pypdf and Pillow, and the Palatino Linotype or TeX Gyre Pagella font. Nothing is downloaded. The
browser runs with a profile folder of its own, cs2rb-pdf-* in the system's temporary folder (about 10 MB, one for each output
path). It is kept for the next run and can be deleted. The exit code is 1 if the finished file fails a check: page plan,
headings at the foot of a page, title, author, language, tags, table rows, reading order, ligatures, alternative texts,
links, local paths, and anything too wide for the text. Version 1.1 was set with pandoc and XeLaTeX.

How it works. The Markdown file is read as it is and never changed. This script turns it into one HTML page with the
paper's style sheet and a small layout program, a headless browser prints that page, and pypdf writes the document
properties and bookmarks, takes the text in the page margins, rules and repeated column heads out of the tagged text, and
changes the text layer so that a search for "fi" also finds the ligature. The layout program does what a browser does not do
by itself:

1. Line breaking. Each paragraph is broken as a whole (Knuth and Plass, 1981, the method of TeX), so that the word
   spacing is even over the paragraph. Words are divided only at the points listed in hyphenation.txt. The references are
   set without justification, because a DOI cannot be divided well.
2. Tables. Column widths are computed so that a table has as few lines as possible, and an asterisk after a number does not
   move it. A row with text in its first cell only is set as a name for the rows below it, across the table. A first column
   that names three or more rows on average is set in the same way if that gives the better balance of lines, type size
   and column spacing.
3. Tables and figures that do not fit on a page. The text that follows moves up to fill the page, as with floats in TeX,
   within a few paragraphs of the place in the source and never out of the section, and the notes to a table stay between
   it and the next one. A long table is divided between two groups of rows if it has short groups, and a line in the top
   margin says which table continues. Every page break that is not inside a paragraph is set by this plan, and the finished
   file is compared with it.

The same source, fonts, browser version and date give the same file, byte for byte.
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import html
import io
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import unicodedata
from pathlib import Path

from markdown_it import MarkdownIt
from PIL import Image
from pypdf import PdfReader, PdfWriter
from pypdf.generic import ArrayObject, ByteStringObject, DictionaryObject, NameObject, NullObject, StreamObject, TextStringObject

ROOT = Path(__file__).resolve().parents[2]
AUTHOR = "William Bishop"
SUBJECT = "Counter-Strike 2 round-win prediction benchmark"
KEYWORDS = "Counter-Strike 2, win probability, round-win prediction, set models, benchmark dataset"
LANG = "en-AU"
PDF_VERSION = "%PDF-1.7"

# page geometry: the text block is 160 mm wide and 52 lines high, and all leading is in whole CSS pixels (3/4 pt)
MM = 96 / 25.4            # CSS pixels in a millimetre
PAGE_W, PAGE_H = 210, 297
SIDE, TOP = 25, 24
LINE, LINES = 18, 52
TEXT_W, TEXT_H = PAGE_W - 2 * SIDE, (LINE * LINES + 0.95) / MM   # every height is a whole number of pixels, so the rest is room for descenders
BOTTOM = round(PAGE_H - TOP - TEXT_H, 3)
LONG_TABLE = 16           # a table with more rows than this may continue on the next page

BROWSERS = [
    "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", "C:/Program Files/Microsoft/Edge/Application/msedge.exe",
    "C:/Program Files/Google/Chrome/Application/chrome.exe", "C:/Program Files (x86)/Google/Chrome/Application/chrome.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    "google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "microsoft-edge", "microsoft-edge-stable", "chrome", "msedge"]

CSS = r"""
@font-face { font-family: "Paper Symbols"; src: local("TeX Gyre Pagella"), local("Cambria"), local("STIX Two Text"), local("DejaVu Serif");
  unicode-range: U+2190-21FF; }
@page { size: A4; margin: %(top)smm %(side)smm %(bottom)smm;
  @bottom-center { content: counter(page); font: 9.5pt "Palatino Linotype", "TeX Gyre Pagella", Palatino, serif; padding-top: 1mm; }
  @top-left { content: counter(page, continued); font: italic 9.2pt/16px "Palatino Linotype", "TeX Gyre Pagella", Palatino, serif; vertical-align: bottom; padding-bottom: 5px; } }
* { box-sizing: border-box; }
html { font: 10.2pt/18px "Palatino Linotype", "TeX Gyre Pagella", Palatino, "Paper Symbols", serif; color: #000;
  text-rendering: geometricPrecision; font-kerning: normal; font-variant-ligatures: common-ligatures; hyphens: manual; }
body { margin: 0; width: %(width)smm; }
main { width: %(width)smm; }
p, h1, h2, h3, h4, ul, ol, li, figure, figcaption, table, header, pre { margin: 0; padding: 0; }
p, li { orphans: 2; widows: 2; }
sup { font-size: 0.72em; line-height: 0; vertical-align: 0.42em; }
code, pre { font-family: Consolas, "DejaVu Sans Mono", Menlo, monospace; font-size: 0.9em; line-height: 0; }
pre { line-height: 16px; margin-top: 8px; white-space: pre-wrap; break-inside: avoid; }
pre + p { margin-top: 8px; }
a { color: inherit; text-decoration: none; }
a[href^="http"] { color: #1a4f8b; }

.j { text-align: justify; word-spacing: -0.05em; }
.ind { text-indent: 1.5em; }
.fill { display: inline-block; height: 0; }

header { text-align: center; padding-top: 19px; }
h1 { font-size: 18.5pt; line-height: 32px; font-weight: 400; text-wrap: balance; }
header .author { font-size: 12pt; line-height: 22px; margin-top: 17px; }
header .affil { font-size: 10.2pt; line-height: 18px; margin-top: 1px; font-style: italic; }
header .meta { font-size: 9pt; line-height: 17px; margin-top: 12px; }
header .note { font-size: 9pt; line-height: 16px; margin: 11px 14mm 0; text-wrap: balance; }

h2 { font-size: 13.2pt; line-height: 22px; font-weight: 700; margin-top: 26px; break-after: avoid; }
h3 { font-size: 10.8pt; line-height: 18px; font-weight: 700; margin-top: 18px; break-after: avoid; }
h4 { font-size: 10.2pt; line-height: 18px; font-weight: 700; font-style: italic; margin-top: 13px; break-after: avoid; }
h2 .no { margin-right: 0.55em; } h3 .no { margin-right: 0.5em; }
h2 + p, h2 + ul, h2 + ol { margin-top: 8px; } h3 + p, h3 + ul, h3 + ol, h4 + p { margin-top: 5px; } h2 + h3 { margin-top: 9px; }

h2.abs { font-size: 10.2pt; line-height: 18px; text-align: center; margin-top: 24px; }
p.abs { font-size: 9.5pt; line-height: 17px; margin-left: 9mm; margin-right: 9mm; }
h2.abs + p.abs { margin-top: 5px; }

ul, ol { padding-left: 1.7em; margin-top: 5px; }
@counter-style paper { system: extends decimal; suffix: ".\2002"; }
ul { list-style-type: "\2022\2002"; } ol { list-style-type: paper; }
li { margin-top: 2px; } li:first-child { margin-top: 0; break-after: avoid; } li:last-child { break-before: avoid; }
ul + p, ol + p { margin-top: 5px; }
.lead { break-after: avoid; }
.newpage { break-before: page !important; margin-top: 0 !important; }
tr.newpage:not(.gs) > * { padding-top: 4px; }

p.ref { font-size: 9.5pt; line-height: 16px; margin-top: 5px; padding-left: 2.1em; text-indent: -2.1em; }
h2 + p.ref { margin-top: 8px; }
p.ref .lab { display: inline-block; width: 2.1em; text-indent: 0; white-space: pre; }

.float { margin-top: 18px; }
.float + p, .float + ul, .float + ol { margin-top: 18px; }
.float + .float { margin-top: 25px; }
h2 + .float, h3 + .float { margin-top: 10px; }
.float.solid { break-inside: avoid; }
figure img { display: block; margin: 0 auto; object-fit: contain; }
figcaption, caption { font-size: 9.2pt; line-height: 16px; text-align: left; }
figcaption { margin-top: 9px; }
caption { contain: inline-size; padding-bottom: 6px; caption-side: top; break-inside: avoid; break-after: avoid; }

table { border-collapse: collapse; font-size: 8.7pt; line-height: 15px; table-layout: fixed; }
table.natural { table-layout: auto; width: max-content; }
table.small { font-size: 8.2pt; }
table.natural.narrow { width: 1px; } table.natural.narrow td, table.natural.narrow tbody th { white-space: normal; }
table.natural th, table.natural td { white-space: nowrap; padding-left: 0; padding-right: 0; }
table.whole th, table.whole td { white-space: nowrap; }
thead { display: table-header-group; }
tbody { border-bottom: 1px solid #000; }
thead { border-top: 1px solid #000; }
/* the rule under the column heads; with "position" the heads would come after all other text of the page in the file */
thead tr > *::after { content: ""; display: block; height: 1px; margin: 4px calc(-1 * var(--gap, 0px)) -1px 0; background: #000; transform: scaleY(0.6); }
tr { break-inside: avoid; }
th, td { font-weight: 400; text-align: left; vertical-align: top; padding: 1px 0; }
thead tr > * { vertical-align: bottom; padding-top: 4px; padding-bottom: 0; }
tbody tr:first-child > * { padding-top: 4px; }
tbody tr:last-child > * { padding-bottom: 4px; }
.r { text-align: right; } .c { text-align: center; }
.st { display: inline-block; width: 0; } .one { white-space: nowrap; }
tr.gs > * { padding-top: 6px; }
table.roomy tbody tr:not(:first-child) > * { padding-top: 5px; }
tr.gh > th { font-weight: 700; } table tbody tr.gh:not(:first-child, .newpage) > th { padding-top: 9px; }
"""

JS = r"""
"use strict";
const HYPH = new Map(DATA.hyphens.map(w => [w.replace(/-/g, ""), w.split("-").map(s => s.length)]));
const STRETCH = 0.15, SHRINK = 0.05, EPS = 0.35;
const report = {lines: 0, hyphens: 0, loose: [], overfull: [], floats: {}, gaps: [], pages: 0, moved: [], continued: [], tables: [], wide: []};
const width = el => el.getBoundingClientRect().width;

// ---------------------------------------------------------------- line breaking
function breakLines(el) {
  const style = getComputedStyle(el), em = parseFloat(style.fontSize);
  const box = el.getBoundingClientRect();
  const left = box.left + parseFloat(style.paddingLeft), right = box.right - parseFloat(style.paddingRight);
  el.style.whiteSpace = "nowrap"; el.style.textAlign = "left";
  const nodes = [], walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
  let full = "";
  while (walker.nextNode()) {
    const node = walker.currentNode;
    if (node.parentElement.closest(".lab") || !node.data) continue;
    const link = node.parentElement.closest("a");
    nodes.push({node, start: full.length, code: !!node.parentElement.closest("code"),
                url: !!link && /^(https?:|doi:|arXiv:)/.test(link.textContent)});
    full += node.data;
  }
  if (!nodes.length) { el.style.whiteSpace = ""; el.style.textAlign = ""; return; }
  const range = document.createRange();
  const rect = (n, i) => { range.setStart(n, i); range.setEnd(n, i + 1); const q = range.getClientRects(); return q[q.length - 1]; };
  const first = rect(nodes[0].node, 0).left, lastNode = nodes[nodes.length - 1].node;
  const start = el.querySelector(".lab") ? el.querySelector(".lab").getBoundingClientRect().left : first;
  const end = rect(lastNode, lastNode.data.length - 1).right;

  const soft = new Map();                                   // places where a break is allowed but not wanted
  const discourage = (re, cost) => { for (const m of full.matchAll(re)) for (let k = 0; k < m[0].length; k++)
    if (m[0][k] === " ") soft.set(m.index + k, Math.max(cost, soft.get(m.index + k) || 0)); };
  discourage(/\([^()]{0,14}\d%? to [−+]?\d[\d.,%]*\)/g, 400);
  discourage(/\d%? to [−+]?\d/g, 150);
  discourage(/[\d%] [a-z]/g, 25);
  discourage(/(^| )(a|A) /g, 25);

  const hyphenWidths = new Map();
  const hyphenWidth = parent => {
    const key = getComputedStyle(parent).font;
    if (!hyphenWidths.has(key)) {
      const probe = document.createElement("span"); probe.textContent = "-"; probe.style.cssText = "position: absolute; text-indent: 0";
      parent.appendChild(probe); hyphenWidths.set(key, width(probe)); probe.remove();
    }
    return hyphenWidths.get(key);
  };

  // candidates: x of the end of the line before the break, x of the start of the next line, spaces up to there
  const bp = [{type: "start", next: start, nsNext: 0}];
  let spaces = 0;
  for (const item of nodes) {
    const {node, start: base, code, url} = item, s = node.data, points = new Map();
    if (!code && !url) for (const m of s.matchAll(/[A-Za-z]+/g)) {
      const word = m[0], a = m.index, b = a + word.length;
      if (word.length < 6 || !/^[A-Za-z][a-z]+$/.test(word)) continue;
      if (/[-\w]/.test(full[base + a - 1] || " ") || /[-\w]/.test(full[base + b] || " ")) continue;
      const parts = HYPH.get(word.toLowerCase());
      if (parts) for (let k = 0, at = a; k < parts.length - 1; k++) { at += parts[k]; points.set(at, at - a < 3 || b - at < 4 || full[base + b] === "\u00a0"); }
    }
    for (let i = 0; i < s.length; i++) {
      const ch = s[i], g = base + i;
      if (points.has(i)) {
        const x = rect(node, i).left;
        bp.push({type: "hyphen", node, at: i, end: x + hyphenWidth(node.parentElement), next: x, ns: spaces, nsNext: spaces, pen: points.get(i) ? 110 : 55});
      }
      if (ch === " " || ch === "\n") {
        const q = rect(node, i);
        spaces++;
        if (g === 0 || g === full.length - 1) continue;
        bp.push({type: "space", node, at: i + 1, end: q.left, next: q.right, ns: spaces - 1, nsNext: spaces, pen: soft.get(g) || 0});
      } else if (ch === "\u00a0") spaces++;
      else if (g + 1 < full.length && g > 0) {
        const before = full[g - 1], after = full[g + 1];
        const compound = ch === "-" && !code && !url && /[A-Za-z]/.test(before) && /[A-Za-z]/.test(after) && /[A-Za-z]{2}-$/.test(full.slice(Math.max(0, g - 2), g + 1));
        const slash = ch === "/" && after !== "/" && before !== ":" && /[\w.]/.test(after) && (code || url || /[A-Za-z]{3}\/[A-Za-z]{3}/.test(full.slice(g - 3, g + 4)));
        if (compound || slash) {
          const x = rect(node, i).right;
          bp.push({type: "free", node, at: i + 1, end: x, next: x, ns: spaces, nsNext: spaces, pen: compound ? 60 : 120});
        }
      }
    }
  }
  bp.push({type: "end", end, ns: spaces, pen: 0});

  // the best sequence of breaks over the whole paragraph
  const N = bp.length, best = Array.from({length: N}, () => []);
  best[0] = [{cost: 0, fit: 1, prev: null, i: 0}];
  const ratioOf = (a, b, final) => {
    const room = right - (a === 0 ? start : left), w = bp[b].end - bp[a].next, n = bp[b].ns - bp[a].nsNext;
    const spare = room - w - n * SHRINK * em;
    if (room - w < EPS) return null;
    if (final) return spare >= 0 ? 0 : spare / (n * SHRINK * em);
    if (!n) return 50;
    return spare >= 0 ? spare / (n * STRETCH * em) : spare / (n * SHRINK * em);
  };
  for (let b = 1; b < N; b++) {
    const final = b === N - 1, found = [];
    for (let a = b - 1; a >= 0; a--) {
      const r = ratioOf(a, b, final);
      if (r === null) { if (a < b - 1 || best[a].length === 0) break; }
      const bad = r === null ? 1e5 : Math.min(100 * Math.abs(r) ** 3, 2e4);
      const fit = r === null || r > 1 ? 3 : r > 0.5 ? 2 : r < -0.5 ? 0 : 1;
      for (const s of best[a]) {
        let cost = (10 + bad) ** 2 + bp[b].pen ** 2;
        if (Math.abs(fit - s.fit) > 1) cost += 5000;
        if (bp[a].type === "hyphen" && (bp[b].type === "hyphen" || final)) cost += 20000;
        if (final && a > 0 && bp[b].end - bp[a].next < 0.07 * (right - left)) cost += 30000;
        found.push({cost: s.cost + cost, fit, prev: s, i: b, r});
      }
      if (r === null) break;
    }
    for (const fit of [0, 1, 2, 3]) {
      const c = found.filter(s => s.fit === fit).sort((p, q) => p.cost - q.cost)[0];
      if (c) best[b].push(c);
    }
  }
  let state = best[N - 1].sort((p, q) => p.cost - q.cost)[0];
  const chain = [];
  for (; state; state = state.prev) chain.unshift(state);

  report.lines += chain.length - 1;
  const tail = chain[chain.length - 1], from = tail.prev.i;
  for (const s of chain.slice(1)) {
    if (bp[s.i].type === "hyphen") report.hyphens++;
    const words = () => full.slice(0, 40) + " | line " + chain.indexOf(s);
    if (s.r === null) report.overfull.push(words());
    else if (s.r > 1.2) report.loose.push([Math.round(100 * (0.25 + STRETCH * s.r)) / 100, words()]);
  }
  const room = right - (from === 0 ? start : left);
  const natural = bp[N - 1].end - bp[from].next + (bp[N - 1].ns - bp[from].nsNext) * SHRINK * em;
  for (const s of chain.slice(1, -1).reverse()) {
    const p = bp[s.i], after = p.node.splitText(p.at);
    if (p.type === "hyphen") p.node.data += "-";
    after.parentNode.insertBefore(document.createElement("br"), after);
  }
  if (natural < room) {
    const fill = document.createElement("span");
    fill.className = "fill"; fill.style.width = (room - natural - 0.05) + "px";
    el.appendChild(fill);
  }
  el.style.textAlign = "justify"; el.style.textAlignLast = "justify";
}

// ---------------------------------------------------------------- tables
// Column widths: every column as wide as its cells and the rest of the width between the columns. If that is too wide, first
// the column heads go on two or three lines, then the type becomes slightly smaller, and only then the text columns wrap. The
// widths, the type size and the setting of a first column that names groups are then those with which the table has fewest lines.
function setTable(t, W) {
  let head = [...t.tHead.rows[0].cells], rows = [...t.tBodies[0].rows], n = head.length;
  const called = t.parentElement.id ? t.parentElement.id.replace("tab-", "Table ") : "the table with the columns " + head.map(th => th.textContent).join(", ");
  const cap = t.querySelector("caption > div"), isName = r => r.classList.contains("gh");      // a row that names the rows below it
  const star = t.classList.contains("star") ? 6 : 0, sum = v => v.reduce((p, q) => p + q, 0);
  t.classList.add("natural");
  if (cap) cap.parentElement.style.display = "none";
  const range = document.createRange();
  const wordsOf = th => {                                         // left and right edge of each word of a column head
    const out = [], walker = document.createTreeWalker(th, NodeFilter.SHOW_TEXT);
    while (walker.nextNode()) for (const m of walker.currentNode.data.matchAll(/[^ \n]+/g)) {
      range.setStart(walker.currentNode, m.index); range.setEnd(walker.currentNode, m.index + m[0].length);
      const q = range.getBoundingClientRect();
      out.push({node: walker.currentNode, at: m.index, x: q.left, end: q.right});
    }
    return out;
  };
  const linesAt = (words, w) => { let k = 1, x = words.length ? words[0].x : 0; for (const v of words) if (v.end - x > w + 0.1) { k++; x = v.x; } return k; };
  const headWidth = (words, k) => {                               // the least width that needs no more than k lines
    const all = []; words.forEach((p, i) => words.slice(i).forEach(q => all.push(q.end - p.x)));
    const least = Math.max(0, ...words.map(p => p.end - p.x));
    return Math.min(...all.filter(w => w >= least - 0.1 && linesAt(words, w) <= k), 1e4);
  };
  let words, cells, cols = null, gap = 0;
  const full = rows.find(r => r.cells.length === n);
  const cellWidths = () => { t.tHead.style.display = "none"; const w = [...full.cells].map(c => Math.ceil(width(c)) + 1); t.tHead.style.display = ""; return w; };
  const measure = () => { cells = cellWidths(); words = head.map(wordsOf); };
  const fit = (k, least) => {
    const w = cells.map((c, i) => Math.max(c, words[i].length ? Math.ceil(headWidth(words[i], k)) + 1 : 0)), g = Math.floor((W - star - sum(w)) / (n - 1));
    if (g >= least) { cols = w; gap = Math.min(g, 34); }
    return g >= least;
  };
  measure();
  if (!(fit(1, 18) || fit(2, 14) || fit(3, 12))) {
    t.classList.add("small"); measure();
    if (!(fit(2, 12) || fit(3, 11) || fit(4, 10))) {
      for (const code of t.tBodies[0].querySelectorAll("code")) code.innerHTML = code.innerHTML.replace(/\/(?=\w)/g, "$&<wbr>");
      const names = rows.filter(r => r.cells.length === n), groups = names.length > 1 && !rows.some(isName) && names.length * 3 <= rows.length;
      let found = null;
      for (const small of [false, true]) {
        t.classList.toggle("small", small); measure();
        t.classList.add("narrow"); const longest = cellWidths(); t.classList.remove("narrow");     // the longest word of every column
        const text = head.map(th => !th.classList.contains("r") && !th.classList.contains("c"));
        const high = cells.map((c, i) => Math.max(c, Math.ceil(headWidth(words[i], 1)) + 1));
        const body = rows.filter(r => !isName(r)).map(r => [...r.cells].map((c, k) => ({i: k + n - r.cells.length, rows: c.rowSpan, words: wordsOf(c), known: []})));
        const low = cells.map((c, i) => Math.max(text[i] ? longest[i] : c, Math.ceil(headWidth(words[i], 3)) + 1));
        for (const from of groups ? [0, 1] : [0]) for (const least of [14, 12, 11]) {
          const room = W - star - least * (n - 1 - from);
          const w = fewestLines(low, high, room, from, c => {     // the lines of the table with these widths, and as a second aim those of its cells
            let total = Math.max(...words.slice(from).map((v, i) => linesAt(v, c[i + from] - 0.5))), all = 0, span = 0, over = 0;
            for (const r of body) {
              let most = 1;
              for (const p of r) if (p.i >= from) {
                const k = p.known[c[p.i]] ||= linesAt(p.words, c[p.i] - 0.5);
                all += p.rows > 1 ? 10 * k : k;
                if (p.rows > 1) { span = p.rows; over = k; } else most = Math.max(most, k);
              }
              total += most; over -= most;
              if (span && !--span) total += Math.max(0, over);
            }
            return total + 0.02 * all;
          });
          const lines = w.lines + (from ? names.length : 0), cost = lines + (small ? 2 + 0.06 * lines : 0) + (14 - least) * (0.3 + 0.007 * lines) + (w.fits ? 0 : 1e4);
          if (!found || cost < found.cost) found = {cost, small, from, gap: least, cols: w.cols.slice(from)};
        }
      }
      t.classList.toggle("small", found.small); measure();
      ({cols, gap} = found);
      if (found.from) {                                           // the first column becomes rows of its own, each above the rows that it names
        for (const r of names) {
          const row = document.createElement("tr"), name = r.cells[0];
          row.className = "gh"; r.classList.remove("gs"); r.before(row); row.appendChild(name);
          name.removeAttribute("rowspan"); name.colSpan = n - 1;
        }
        head[0].remove(); head = head.slice(1); words = words.slice(1); cells = cells.slice(1); rows = [...t.tBodies[0].rows]; n--;
      }
    }
  }
  let total = sum(cols) + gap * (n - 1) + star;
  if (total > W + 0.5) report.wide.push(called);
  else if (total > 0.6 * W) { gap += (W - total) / (n - 1); total = W; }
  const group = document.createElement("colgroup");
  cols.forEach((w, i) => { const c = document.createElement("col"); c.style.width = w + (i < n - 1 ? gap : star) + "px"; group.appendChild(c); });
  t.insertBefore(group, t.tHead);
  head.forEach((th, i) => {                                       // the lines of the column heads
    const v = words[i]; if (v.length < 2) return;
    const w = headWidth(v, linesAt(v, cols[i])), cut = [];
    let x = v[0].x;
    for (const p of v) if (p.end - x > w + 0.1) { cut.push(p); x = p.x; }
    for (const p of cut.reverse()) { const rest = p.at ? p.node.splitText(p.at) : p.node; rest.parentNode.insertBefore(document.createElement("br"), rest); }
  });
  for (const r of [t.tHead.rows[0], ...rows]) if (!isName(r)) [...r.cells].forEach((c, k) => {
    const i = k + n - r.cells.length;                             // a row below a group name has one cell less
    const space = i < n - 1 ? gap : star;
    if (space) { c.style.paddingRight = space + "px"; c.style.setProperty("--gap", space + "px"); }
    if (r.parentElement !== t.tHead && cells[i] > cols[i]) c.style.whiteSpace = "normal";
  });
  t.classList.remove("natural"); t.classList.add("whole");
  t.style.width = total + "px";
  if (cap) { cap.parentElement.style.display = ""; cap.style.width = W + "px"; }
  const wrapped = rows.filter(r => r.getBoundingClientRect().height > 30).length;
  if (wrapped > 0.45 * rows.length) t.classList.add("roomy");
  report.tables.push({name: called, rows: rows.length + 1, columns: n, gap: Math.round(gap), small: t.classList.contains("small"), wrapped});
}

// Column widths between the least and the greatest useful ones that together fill the room and give the fewest lines. Starts from
// equal widths and moves width from one column to another, each time by the step that saves most.
function fewestLines(low, high, room, from, count) {
  const n = low.length, sum = v => v.slice(from).reduce((p, q) => p + q, 0);
  let cols = [...low], limit = Math.max(...high);
  const fits = sum(low) <= room;
  if (fits) do cols = high.map((h, i) => Math.min(h, Math.max(low[i], limit))); while (sum(cols) > room && limit--);
  let lines = count(cols);
  for (let next = cols; next;) {
    cols = next; next = null;
    for (let i = from; i < n; i++) for (let j = from; j < n; j++) if (i !== j)
      for (let d = Math.min(cols[i] - low[i], high[j] - cols[j]); d > 0; d--) {
        const c = [...cols]; c[i] -= d; c[j] += d;
        const v = count(c);
        if (v < lines - 1e-6) { lines = v; next = c; }
      }
  }
  for (let i = from; i < n; i++)                                  // width that saves no line goes between the columns
    for (; cols[i] > low[i]; cols[i]--) { const c = [...cols]; c[i]--; if (count(c) > lines + 1e-6) break; }
  return {cols, lines, fits};
}

// ---------------------------------------------------------------- pages
// Follows the browser's own page breaking, to decide where in the text each table and figure goes.
function placeFloats(main) {
  const H = DATA.height, TOL = 0.5, LINE = DATA.line, h = el => el.getBoundingClientRect().height;
  const mt = el => parseFloat(getComputedStyle(el).marginTop);
  const T = [], F = [];
  let hard = 0;
  for (const el of [...main.children]) {
    const isFloat = el.classList.contains("float");
    const b = {el, h: h(el), mt: mt(el), id: el.id, isFloat, head: /^H[2-4]$/.test(el.tagName), top: el.tagName === "H2"};
    if (el.matches("p")) { b.lh = parseFloat(getComputedStyle(el).lineHeight); b.n = Math.round(b.h / b.lh); b.lead = el.classList.contains("lead"); }
    b.notes = /^Notes\sto\sTable\s/.test(el.textContent);         // they stay between their own table and the next one
    if (el.matches("ul, ol")) b.items = [...el.children].map((li, k) => h(li) + (k ? mt(li) : 0));
    if (isFloat && b.h > H && el.querySelector("table")) { el.classList.remove("solid"); el.querySelector("table").classList.add("long"); }    // few rows, many lines
    const table = isFloat && el.querySelector("table.long");
    if (table) {
      const rows = [...table.tBodies[0].rows].map(h);
      b.head0 = b.h - rows.reduce((p, q) => p + q, 0); b.again = h(table.tHead); b.rows = rows;
      const all = [...table.tBodies[0].rows], names = all.map((r, k) => r.classList.contains("gh") ? k : -1).filter(k => k >= 0), apart = table.querySelector("tr.gs");
      const whole = k => {                                        // a short group stays whole, so that its rows are not without their name
        const from = names.filter(g => g <= k).pop(), to = names.find(g => g > k);
        return from !== undefined && from < k && (from === k - 1 || rows.slice(from, to).reduce((p, q) => p + q, 0) < H / 5);
      };
      b.starts = all.map((r, k) => k > 2 && k < rows.length - 2 && (!apart || r.classList.contains("gs")) && !whole(k));
    }
    if (isFloat) { b.at = T.length; b.section = hard; F.push(b); } else { if (b.top) hard++; b.section = hard; T.push(b); }
  }
  // the margins of the style sheet that depend on the neighbour
  const FLOAT = 18, FLOATS = 25, FLOAT_HEAD = 10;
  for (const f of F) {
    f.mention = T.findIndex(b => b.el.querySelector && b.el.querySelector('a[href="#' + f.id + '"]'));
    f.plain = f.at > 0 && T[f.at - 1].head;                       // directly under a heading in the source
  }
  const upTo = (b, k) => { let j = k + 1; while (j < b.rows.length && !b.starts[j]) j++; return j; };   // rows k to j stay together
  const block = (b, k) => b.rows.slice(k, upTo(b, k)).reduce((p, q) => p + q, 0);
  const least = i => {                                            // height that must follow a heading on the same page
    const b = T[i]; if (!b) return 0;
    const under = b.head && F.find(f => f.at === i + 1 && f.plain);
    if (under) return b.h + FLOAT_HEAD + (under.rows && under.h > H / 3 ? under.head0 + block(under, 0) : under.h);
    if (b.head) return b.h + (T[i + 1] ? T[i + 1].mt : 0) + least(i + 1);
    if (b.items) return b.items.length < 4 ? b.h : b.items[0] + b.items[1];
    if (b.n) return b.n < 4 ? b.h + (b.lead ? T[i + 1].mt + least(i + 1) : 0) : 2 * b.lh;
    return b.h;
  };
  const room = s => H - s.y;
  const turn = (s, left) => { const g = left / LINE; return {pg: s.pg + 1, y: 0, cost: s.cost + (g > 1.3 ? g * g / 2.5 : 0), gaps: [...s.gaps, Math.round(g * 10) / 10]}; };
  function put(s, b, i) {
    let m = s.y === 0 ? 0 : b.isFloat ? (s.last === "float" ? FLOATS : s.last === "head" ? FLOAT_HEAD : FLOAT) : s.last === "float" && !b.head ? FLOAT : b.mt;
    let o = {pg: s.pg, y: s.y, cost: s.cost, gaps: s.gaps, at: s.pg}, force = [], later = [];
    const next = el => { o = {...turn(o, room(o)), at: s.pg + 1}; m = 0; force.push(el || b.el); };
    if (b.head) {
      if (m + least(i) > room(o) + TOL) next();
      o.y += m + b.h; o.at = o.pg;
    } else if (b.n) {
      const follow = b.lead ? T[i + 1].mt + least(i + 1) : 0;
      let n = b.n;
      if (m + n * b.lh + follow <= room(o) + TOL) o.y += m + n * b.lh;
      else {
        let a = Math.min(Math.floor((room(o) - m + TOL) / b.lh), n - 2);
        if (n >= 4 && a >= 2) { const left = room(o) - m - a * b.lh; o = {...turn(o, left), at: s.pg}; o.y = (n - a) * b.lh; }
        else { next(); o.y = n * b.lh; }
        while (o.y > H) { o = {...turn(o, 0), at: o.at, y: o.y - H}; }
      }
    } else if (b.items) {
      let k = 0;
      for (; k < b.items.length; k++) {
        const tied = k === 0 || k === b.items.length - 2 ? (b.items[k + 1] || 0) : 0;
        if (m + b.items[k] + tied > room(o) + TOL && o.y > 0) { const a = o.at; next(k ? b.el.children[k] : b.el); if (k) o.at = a; }
        o.y += m + b.items[k]; m = 0;
      }
    } else if (b.rows) {
      if (m + b.h <= room(o) + TOL) o.y += m + b.h;
      else {
        if (m + b.head0 + block(b, 0) > room(o) + TOL && o.y > 0) next();
        const at = o.pg; let y = o.y + m + b.head0;
        for (let k = 0; k < b.rows.length; k++) {
          if (y + ((k === 0 || b.starts[k]) && k ? block(b, k) : b.rows[k]) > H + TOL) {
            o.y = y; o = {...turn(o, H - y)}; const row = b.el.querySelector("tbody").rows[k];
            y = b.again + (row.matches(".gs, .gh, .roomy *") ? 0 : 3); o.cost += b.h > H ? 0 : 40; force.push(row); later.push(o.pg);
          }
          y += b.rows[k];
        }
        o.y = y; o.at = at;
      }
    } else {
      if (m + b.h > room(o) + TOL && o.y > 0) next();
      o.y += m + b.h; o.at = o.pg;
    }
    o.force = force; o.later = later;                              // the pages that start with a further part of a table
    o.last = b.isFloat ? "float" : b.head ? "head" : "text";
    return o;
  }
  const UP = 5, DOWN = 5, KEEP = 60, layers = new Map();
  const add = (t, f, s) => { const k = t * 1000 + f; if (!layers.has(k)) layers.set(k, []); layers.get(k).push(s); };
  add(0, 0, {pg: 1, y: 0, cost: 0, gaps: [], last: "", prev: null});
  let finals = [];
  for (let t = 0; t <= T.length; t++) for (let f = 0; f <= F.length; f++) {
    let states = layers.get(t * 1000 + f); if (!states) continue;
    states.sort((p, q) => p.cost - q.cost);
    const seen = new Set();
    states = states.filter(s => { const k = s.pg + ":" + Math.round(s.y) + s.last; if (seen.has(k)) return false; seen.add(k); return true; }).slice(0, KEEP);
    if (t === T.length && f === F.length) { finals = states; continue; }
    for (const s of states) {
      if (t < T.length) {
        const g = F[f];
        const allowed = (!g || t < g.at || (!g.plain && t + 1 - g.at <= DOWN && T[t].section === g.section)) && !(T[t].notes && g && t >= g.at);
        if (allowed) { const o = put(s, T[t], t); o.prev = s; o.block = T[t]; add(t + 1, f, o); }
      }
      if (f < F.length) {
        const g = F[f], d = t - g.at;
        const under = t > 0 && T[t - 1].head;
        const sectionHere = t > 0 ? T[t - 1].section : 0;
        if (d >= -UP && d <= DOWN && !T.slice(t, g.at).some(b => b.notes) && sectionHere === g.section && (g.plain ? d === 0 : !under) && !(t > 0 && T[t - 1].lead)) {
          const o = put(s, g, t);
          o.cost += 3 * Math.abs(d) + (d ? 3 : 0);
          for (let k = Math.min(t, g.at); k < Math.max(t, g.at); k++) if (T[k].head) o.cost += 30;
          if (g.mention >= 0 && t <= g.mention) o.cost += 14 + 6 * (g.mention - t);
          o.prev = s; o.block = g; o.shift = d; add(t, f + 1, o);
        }
      }
    }
  }
  finals.sort((p, q) => p.cost - q.cost);
  const order = [], heads = Array(finals[0].pg).fill('""');
  for (let s = finals[0]; s && s.block; s = s.prev) order.unshift(s);
  for (const s of order) {
    main.appendChild(s.block.el);
    for (const el of s.force) el.classList.add("newpage");
    const name = /^Table\s\w+/.exec(s.block.el.textContent);
    for (const page of s.later) if (name) { heads[page - 1] = JSON.stringify(name[0] + ", continued"); report.continued.push([page, name[0]]); }
    if (s.block.isFloat && s.block.id) { report.floats[s.block.id] = s.at; if (s.shift) report.moved.push([s.block.id, s.shift]); }
  }
  // the line "Table B1, continued" in the top margin: a way to count pages that writes the line on those pages and nothing on the others
  document.head.appendChild(document.createElement("style")).textContent = `@counter-style continued { system: fixed; symbols: ${heads.join(" ")}; }`;
  report.pages = finals[0].pg; report.gaps = finals[0].gaps;
}

try {
  const main = document.querySelector("main"), W = width(main);
  for (const t of document.querySelectorAll("table")) setTable(t, W);
  for (const el of document.querySelectorAll(".j")) breakLines(el);
  const edge = main.getBoundingClientRect().right + 1;
  for (const el of main.querySelectorAll("p, li, pre, img, h1, h2, h3, h4")) if (el.getBoundingClientRect().right > edge || el.scrollWidth > el.clientWidth + 1 && el.matches("pre, h1, h2, h3, h4"))
    report.wide.push(el.textContent.slice(0, 40) || el.alt.slice(0, 40));
  placeFloats(main);
  document.title = "REPORT" + JSON.stringify(report);
} catch (e) { document.title = "FAILED " + e.stack; }
"""


# ------------------------------------------------------------------ text

NB = "\u00a0"
NUM = r"[−+]?\d[\d,.]*%?"
SUP = str.maketrans("⁻⁺⁰¹²³⁴⁵⁶⁷⁸⁹", "−+0123456789")
SUP_RUN = re.compile("[⁻⁺⁰¹²³⁴⁵⁶⁷⁸⁹]+")
MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
LABEL = r"(?:[A-E]?\d+(?:\.\d+)*|[A-E](?!\w))"
JOIN = r"(?:, and |, | and | to |–)"
XREF = re.compile(rf"\b(Tables?|Figures?|Sections?|Appendix|Appendices){NB}({LABEL}(?:{JOIN}{LABEL})*)")
CITE = re.compile(rf"\[(\d{{1,3}}(?:(?:,[ {NB}]|–)\d{{1,3}})*)\]")


def bind(s):
    """Non-breaking spaces where a line must not end."""
    s = re.sub(rf"({NUM}) \[([^\]|\[]*\d[^\]|\[]*)\]", lambda m: m.group(1) + NB + "[" + m.group(2).replace(" ", NB) + "]", s)
    s = re.sub(r"\[([−+]?\d[^\]\[]*, [^\]\[]*\d)\]", lambda m: m.group(0).replace(" ", NB), s)       # an interval without its estimate
    s = re.sub(rf"\(({NUM}) to ({NUM})\)", rf"(\1{NB}to{NB}\2)", s)                                  # an interval in round brackets
    s = re.sub(r" ?× (?=10[⁻⁺⁰¹²³⁴⁵⁶⁷⁸⁹])", lambda m: (NB if m.group(0)[0] == " " else "") + "×" + NB, s)
    s = re.sub(r"(?<=[\d⁻⁰¹²³⁴⁵⁶⁷⁸⁹%]) ([±→×−]) (?=[−+]?[\d.])", NB + r"\1" + NB, s)
    s = re.sub(r" − (?=[A-Za-z])", " −" + NB, s)                                                     # a difference is divided before its minus sign
    s = re.sub(r"(?<=\d) (?=(?:s|ms|Hz|GB|MB|pt|h)\b)", NB, s)
    s = re.sub(r"\b(Tables?|Figures?|Sections?|Appendix|Appendices|[Vv]ersions?|seed|depth) (?=[A-E]?\d|[A-E]\b)", r"\1" + NB, s)
    s = re.sub(rf"(?<!\d)(\d{{1,2}}) (?=(?:{MONTHS})\b)", r"\1" + NB, s)
    s = re.sub(r"(?<=[\w.]) (?=\[\d{1,3}(?:(?:, |–)\d{1,3})*\])", NB, s)                                 # a citation stays with its word
    s = re.sub(r"\b([A-Z]\.) (?=[A-Z])", r"\1" + NB, s)                                               # initials
    s = re.sub(r"\bet al\.", "et" + NB + "al.", s)
    return s


class Paper:
    """Reads the Markdown file and writes the body of the HTML page."""

    def __init__(self, text, folder):
        self.folder, self.warnings, self.alts = folder, [], []
        text = re.sub(r"<!--.*?-->\n?", "", text, flags=re.S)
        self.words = text
        md = MarkdownIt("commonmark", {"html": False, "typographer": True}).enable(["table", "smartquotes"])
        self.tokens = md.parse(text)
        self.ids = self.find_targets(text)
        self.scale = self.figure_scale()
        self.title, self.headings = "", []

    # ---- targets of cross-references

    @staticmethod
    def find_targets(text):
        ids = {f"tab-{m}" for m in re.findall(r"(?m)^\*\*Table ([A-Z]?\d+)\.", text)}
        ids |= {f"fig-{m}" for m in re.findall(r"(?m)^\*\*Figure ([A-Z]?\d+)\.", text)}
        ids |= {f"sec-{m}" for m in re.findall(r"(?m)^#{2,4} (\d+(?:\.\d+)*)\.? ", text)}
        ids |= {f"app-{m}" for m in re.findall(r"(?m)^#{2,4} Appendix ([A-Z])\b", text)}
        ids |= {f"sec-{m}" for m in re.findall(r"(?m)^#{2,4} ([A-Z]\.\d+)\.? ", text)}
        refs = text.split("\n## References", 1)
        if len(refs) == 2:
            ids |= {f"ref-{m}" for m in re.findall(r"(?m)^\[(\d+)\] ", refs[1])}
        return ids

    def link(self, m):
        kind = {"T": "tab", "F": "fig", "S": "sec", "A": "app"}[m.group(1)[0]]
        first = True

        def one(k):
            nonlocal first
            target = f"{kind}-{k.group(0)}"
            if kind == "app" and target not in self.ids:
                target = f"sec-{k.group(0)}"
            known, was_first, first = target in self.ids, first, False
            if known:
                return f'<a href="#{target}">{k.group(0)}</a>'
            if was_first:
                self.warnings.append(f"no target for the reference '{m.group(1)} {k.group(0)}'")
            return k.group(0)
        body = re.sub(LABEL, one, m.group(2))
        single = re.fullmatch(rf'<a href="(#[^"]+)">({LABEL})</a>', body)
        return f'<a href="{single.group(1)}">{m.group(1)}{NB}{single.group(2)}</a>' if single else f"{m.group(1)}{NB}{body}"

    def cite(self, m):
        numbers = re.findall(r"\d+", m.group(1))
        if not all(f"ref-{n}" in self.ids for n in numbers):
            return m.group(0)
        return "[" + re.sub(r"\d+", lambda n: f'<a href="#ref-{n.group(0)}">{n.group(0)}</a>', m.group(1)).replace(", ", "," + NB) + "]"

    # ---- inline text

    def text(self, s, links=True):
        s = html.escape(bind(s), quote=False)
        if links:
            s = CITE.sub(self.cite, XREF.sub(self.link, s))
        return SUP_RUN.sub(lambda m: f"<sup>{m.group(0).translate(SUP)}</sup>", s)

    def inline(self, children, links=True):
        out, closers = [], []
        for t in children:
            if t.type == "text":
                out.append(self.text(t.content, links and not closers))
            elif t.type in ("softbreak", "hardbreak"):
                out.append(" ")
            elif t.type == "code_inline":
                out.append(f"<code>{html.escape(t.content, quote=False)}</code>")
            elif t.type in ("strong_open", "em_open", "strong_close", "em_close"):
                out.append("<" + ("/" if t.type.endswith("close") else "") + t.tag + ">")
            elif t.type == "link_open":
                href = str(t.attrGet("href"))
                external = re.match(r"(https?|mailto):", href)
                if not external:
                    self.warnings.append(f"relative link set as plain text: {href}")
                out.append(f'<a href="{html.escape(href)}">' if external else "")
                closers.append("</a>" if external else "")
            elif t.type == "link_close":
                out.append(closers.pop())
            else:
                raise SystemExit(f"build_pdf.py cannot set this Markdown element inside a paragraph: {t.type}")
        return "".join(out)

    # ---- figures

    def images(self):
        for t in self.tokens:
            if t.type == "inline":
                for c in t.children:
                    if c.type == "image":
                        yield c

    def figure_size(self, path):
        if not path.is_file():
            raise SystemExit(f"the figure {path.name} is not in {path.parent.name}")
        with Image.open(path) as im:
            dpi = im.info.get("dpi", (96, 96))[0]
            return im.width / dpi * 96, im.height / dpi * 96

    def figure_scale(self):
        """One scale for all figures, so that their lettering has one size: the widest figure fills the text width."""
        widths = [self.figure_size(self.folder / c.attrGet("src"))[0] for c in self.images()]
        return min(1.0, TEXT_W * MM / max(widths)) if widths else 1.0

    def figure(self, image, caption):
        path = self.folder / image.attrGet("src")
        label = re.match(r"\*\*Figure ([A-Z]?\d+)\.", caption.content)
        if not label:
            raise SystemExit(f"the paragraph after {path.name} is not its caption")
        name = f"Figure {label.group(1)}"
        alt = image.content.strip()
        if not alt.startswith(name):
            raise SystemExit(f"{path.name}: the alternative text must start with '{name}'")
        if len(alt) < len(name) + 12:
            alt = re.sub(r"[*`]", "", caption.content)
            self.warnings.append(f"{name} has no alternative text in the source, its caption is used")
        self.alts.append(alt)
        w, h = (v * self.scale for v in self.figure_size(path))
        kind = {"jpg": "jpeg", "svg": "svg+xml"}.get(path.suffix[1:].lower(), path.suffix[1:].lower())
        data = base64.b64encode(path.read_bytes()).decode()
        return (f'<figure class="float solid" id="fig-{label.group(1)}"><img alt="{html.escape(alt)}" style="width:{w:.3f}px;height:{round(h)}px" '
                f'src="data:image/{kind};base64,{data}"><figcaption class="j">{self.inline(caption.children)}</figcaption></figure>')

    # ---- tables

    def table(self, i, caption):
        rows, align, row = [], [], None
        while self.tokens[i].type != "table_close":
            t = self.tokens[i]
            if t.type == "tr_open":
                row = []
            elif t.type in ("th_open", "td_open"):
                if t.type == "th_open":
                    style = str(t.attrGet("style") or "")
                    align.append("r" if "right" in style else "c" if "center" in style else "")
                row.append(self.tokens[i + 1])
            elif t.type == "tr_close":
                rows.append(row)
            i += 1
        head, body = rows[0], rows[1:]

        def cell(c, col, scope="", rows=1):
            content = re.sub(r"\d[\d,.]*–\d[\d,.]*", r'<span class="one">\g<0></span>', self.inline(c.children))    # a range stays on one line
            content = re.sub(rf"(?:\({NUM}, )?{NUM} to {NUM}", lambda m: m.group(0).replace(" ", NB), content)         # and so does "0.29 to 1.73"
            if scope != "col" and align[col] and re.search(r"[\d.)\]]\*$", content):
                content = content[:-1] + '<span class="st">*</span>'
            tag = "th" if scope and content else "td"
            return (f"<{tag}" + (f' scope="{scope}"' if tag == "th" else "") + (f' rowspan="{rows}"' if rows > 1 else "")
                    + (f' class="{align[col]}"' if align[col] else "") + f">{content or NB}</{tag}>")   # the browser gives a cell without text no tag

        first = [r[0].content.strip() for r in body]
        starts = [k for k in range(len(body)) if k == 0 or (first[k] and first[k] != first[k - 1])]
        grouped = 1 < len(starts) < len(body)
        shared = len(starts) < len(body) or not all(first)     # the first column does not name every row by itself, so the second one names them too
        long = len(body) > LONG_TABLE
        content = ""
        for k, r in enumerate(body):
            if len(r) > 1 and first[k] and not any(c.content.strip() for c in r[1:]) and any(first[k + 1:k + 2]):     # a row that names the rows below it
                content += f'<tr class="gh"><th scope="rowgroup" colspan="{len(head)}">{self.inline(r[0].children)}</th></tr>'
                continue
            cells = [cell(c, j, "row" if shared and j == 1 else "") for j, c in enumerate(r) if j]
            if first[k] or not k:                          # a name in the first column holds for the rows below it that have none
                rest = next((j for j in range(k + 1, len(body)) if first[j]), len(body)) - k
                cells.insert(0, cell(r[0], 0, "rowgroup" if rest > 1 else "row", rest))
            content += ('<tr class="gs">' if grouped and k and k in starts else "<tr>") + "".join(cells) + "</tr>"
        classes = " ".join(c for c, on in (("star", 'class="st"' in content), ("long", long)) if on)
        label = re.match(r"\*\*Table ([A-Z]?\d+)\.", caption.content) if caption else None
        cap = f'<caption><div class="j">{self.inline(caption.children)}</div></caption>' if caption else ""
        return i, (f'<div class="float{"" if long else " solid"}"' + (f' id="tab-{label.group(1)}"' if label else "") + f'><table class="{classes}">{cap}'
                   f'<thead><tr>{"".join(cell(c, j, "col") for j, c in enumerate(head))}</tr></thead><tbody>{content}</tbody></table></div>')

    # ---- title block

    def front(self, paragraphs):
        out = [f"<h1>{self.text(self.title, links=False)}</h1>"]
        for k, p in enumerate(paragraphs):
            content = self.inline(p.children)
            parts = content.split(" · ")
            if k == 0:
                name = re.sub(r"</?strong>", "", parts[0])
                out.append(f'<p class="author">{name}</p>' + "".join(f'<p class="affil">{a}</p>' for a in parts[1:]))
            elif k == 1 and len(parts) > 1:
                plain = " · ".join(a for a in parts if 'href="http' not in a)
                lines = [plain] * bool(plain) + [a for a in parts if 'href="http' in a]
                out.append(f'<p class="meta">{"<br>".join(lines)}</p>')
            else:
                out.append(f'<p class="note">{content}</p>')
        return "<header>" + "".join(out) + "</header>"

    # ---- the whole document

    def heading(self, level, token):
        s = token.content
        self.headings.append(html.unescape(re.sub(r"<[^>]+>", "", self.text(s, links=False))).replace(NB, " "))
        number = re.match(r"(\d+(?:\.\d+)*|[A-Z]\.\d+)\.? (.+)", s)
        appendix = re.match(r"Appendix ([A-Z])\b", s)
        tag = f"h{level}"
        if s == "Abstract":
            return f'<h2 class="abs">{s}</h2>'
        if number:
            return f'<{tag} id="sec-{number.group(1)}"><span class="no">{number.group(1)}</span> {self.text(number.group(2), links=False)}</{tag}>'
        return f"<{tag}" + (f' id="app-{appendix.group(1)}"' if appendix else "") + f">{self.inline(token.children, links=False)}</{tag}>"

    def body(self):
        toks, out, front = self.tokens, [], []
        i, section, after_heading, open_front = 0, "", False, False
        while i < len(toks):
            t = toks[i]
            if t.type == "heading_open":
                level, token = int(t.tag[1]), toks[i + 1]
                if level == 1:
                    self.title, open_front = token.content, True
                else:
                    if open_front:
                        out.append(self.front(front))
                        open_front = False
                    if level == 2:
                        section = token.content
                    out.append(self.heading(level, token))
                after_heading = True
                i += 3
            elif t.type == "paragraph_open":
                p = toks[i + 1]
                nxt = toks[i + 3] if i + 3 < len(toks) else None
                if open_front:
                    front.append(p)
                elif [c.type for c in p.children if c.type != "text" or c.content.strip()] == ["image"]:
                    out.append(self.figure(next(c for c in p.children if c.type == "image"), toks[i + 4]))
                    i += 3
                elif nxt and nxt.type == "table_open" and p.content.startswith("**Table "):
                    end, table = self.table(i + 3, p)
                    out.append(table)
                    after_heading = False
                    i = end + 1
                    continue
                elif re.match(r"\*\*(Table|Figure) [A-Z]?\d+\.", p.content):
                    raise SystemExit(f"a caption without its table or figure: {p.content[:60]}")
                elif section == "References" and re.match(r"\[\d+\] ", p.content):
                    n = re.match(r"\[(\d+)\] ", p.content).group(1)
                    content = self.inline(p.children, links=False).split("] ", 1)[1]
                    content = re.sub(r">[^<>]{1,40}</a>", lambda m: m.group(0).replace(" ", NB), content)     # a short link stays on one line
                    out.append(f'<p class="ref" id="ref-{n}"><span class="lab">[{n}] </span>{content}</p>')
                else:
                    cls = "j" + (" abs" if section == "Abstract" else "") + ("" if after_heading else " ind")
                    if nxt and nxt.type in ("bullet_list_open", "ordered_list_open"):
                        cls += " lead"
                    out.append(f'<p class="{cls}">{self.inline(p.children)}</p>')
                    after_heading = False
                i += 3
            elif t.type in ("bullet_list_open", "ordered_list_open"):
                tag, items, item, depth = t.tag, [], [], t.level
                while not (toks[i].type.endswith("list_close") and toks[i].level == depth):
                    if toks[i].type == "list_item_open":
                        item = []
                    elif toks[i].type == "inline":
                        item.append(self.inline(toks[i].children))
                    elif toks[i].type == "list_item_close":
                        items.append(f'<li class="j">{" ".join(item)}</li>')
                    i += 1
                out.append(f"<{tag}>{''.join(items)}</{tag}>")
                i += 1
            elif t.type == "table_open":
                end, table = self.table(i, None)
                out.append(table)
                i = end + 1
            elif t.type in ("fence", "code_block"):
                out.append(f"<pre>{html.escape(t.content.rstrip())}</pre>")
                i += 1
            elif t.type == "hr":
                i += 1
            else:
                raise SystemExit(f"build_pdf.py cannot set this Markdown element: {t.type}")
        return "\n".join(out)


def hyphen_list():
    lines = (Path(__file__).with_name("hyphenation.txt")).read_text(encoding="utf-8").split("\n")
    return " ".join(ln for ln in lines if not ln.startswith("#")).split()


def unlisted(text):
    known = {w.replace("-", "") for w in hyphen_list()}
    text = re.sub(r"`[^`]*`|\]\([^)]*\)|https?://\S+", " ", text)
    words = {w.lower() for w in re.findall(r"(?<![\w-])[A-Za-z][a-z]{7,}(?![\w-])", text)}
    return sorted(words - known)


# ------------------------------------------------------------------ browser

def find_browser(given):
    for name in [given] if given else [os.environ.get("CS2RB_BROWSER", ""), *BROWSERS]:
        if name and Path(name).is_file():
            return name
        if name and shutil.which(name):
            return shutil.which(name)
    raise SystemExit("no Chromium browser found: give one with --browser")


def print_page(browser, page, dest, timeout):
    """Prints with a profile folder of its own. The folder is in the system's temporary folder and is reused by the next run."""
    work = Path(tempfile.gettempdir()) / ("cs2rb-pdf-" + hashlib.sha256(str(dest).lower().encode()).hexdigest()[:10])
    work.mkdir(exist_ok=True)
    source, printed = work / "paper.html", work / "paper.pdf"
    source.write_text(page, encoding="utf-8")
    printed.unlink(missing_ok=True)
    cmd = [browser, "--headless", "--disable-gpu", "--no-first-run", "--no-default-browser-check", "--disable-extensions", "--disable-sync",
           "--disable-background-networking", "--disable-component-update", "--disable-default-apps", "--mute-audio",
           "--proxy-server=127.0.0.1:9", "--force-device-scale-factor=1", "--font-render-hinting=none",
           f"--user-data-dir={work / 'profile'}", "--no-pdf-header-footer", "--export-tagged-pdf", "--generate-pdf-document-outline",
           f"--print-to-pdf={printed}", source.as_uri()]
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        cmd.insert(1, "--no-sandbox")
    with subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE) as p:
        try:
            _, err = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            p.kill()                                       # only the browser that was started here
            raise SystemExit(f"the browser did not finish within {timeout} s")
    if not printed.exists():
        raise SystemExit("the browser wrote no PDF:\n" + err.decode(errors="replace")[-1500:])
    return printed.read_bytes()


# ------------------------------------------------------------------ PDF

def finish(raw, title, headings, when):
    """Writes the document properties and corrects the tags and the text layer. Nothing that is printed changes."""
    writer = PdfWriter(clone_from=io.BytesIO(raw))
    stamp = when.strftime("D:%Y%m%d%H%M%SZ")
    info = {"/Title": title, "/Author": AUTHOR, "/Subject": SUBJECT, "/Keywords": KEYWORDS, "/Creator": "CS2RB build_pdf.py",
            "/Producer": "Skia/PDF (Chromium) and pypdf", "/CreationDate": stamp, "/ModDate": stamp}
    writer.metadata = info
    root = writer._root_object
    if "/StructTreeRoot" not in root:
        raise SystemExit("the browser wrote a file without tags")
    root[NameObject("/Lang")] = TextStringObject(LANG)
    iso, e = when.strftime("%Y-%m-%dT%H:%M:%SZ"), html.escape
    xmp = StreamObject()
    xmp[NameObject("/Type")], xmp[NameObject("/Subtype")] = NameObject("/Metadata"), NameObject("/XML")
    xmp.set_data(f"""<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about=""
 xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmlns:pdf="http://ns.adobe.com/pdf/1.3/">
<dc:format>application/pdf</dc:format>
<dc:title><rdf:Alt><rdf:li xml:lang="x-default">{e(title)}</rdf:li></rdf:Alt></dc:title>
<dc:creator><rdf:Seq><rdf:li>{e(AUTHOR)}</rdf:li></rdf:Seq></dc:creator>
<dc:description><rdf:Alt><rdf:li xml:lang="x-default">{e(SUBJECT)}</rdf:li></rdf:Alt></dc:description>
<dc:language><rdf:Bag><rdf:li>{LANG}</rdf:li></rdf:Bag></dc:language>
<pdf:Keywords>{e(KEYWORDS)}</pdf:Keywords><pdf:Producer>{e(info["/Producer"])}</pdf:Producer>
<xmp:CreatorTool>{e(info["/Creator"])}</xmp:CreatorTool><xmp:CreateDate>{iso}</xmp:CreateDate><xmp:ModifyDate>{iso}</xmp:ModifyDate>
</rdf:Description></rdf:RDF></x:xmpmeta>
<?xpacket end="r"?>""".encode())
    root[NameObject("/Metadata")] = writer._add_object(xmp)
    for node in elements(root["/StructTreeRoot"]):         # the browser tags a figure with its caption as a second figure
        if node.get("/S") == "/Figure" and "/Alt" not in node:
            node[NameObject("/S")] = NameObject("/Div")
        if node.get("/S") == "/Table":                     # and the caption of a table as text without a meaning
            first = next((k for k in kids(node) if isinstance(k, DictionaryObject)), {})
            if first.get("/S") == "/NonStruct":
                first[NameObject("/S")] = NameObject("/Caption")
    set_apart(writer, root["/StructTreeRoot"])
    for font in fonts(writer):
        if "/ToUnicode" in font:
            cmap = font["/ToUnicode"].get_object()
            cmap.set_data(plain_letters(cmap.get_data().decode("latin-1")).encode("latin-1"))
    bookmarks = list(outline(root))
    if len(bookmarks) != len(headings) + 1:
        raise SystemExit(f"{len(bookmarks)} bookmarks in the file, but {len(headings) + 1} headings in the text")
    for bookmark, text in zip(bookmarks, [title, *headings]):    # the browser drops some spaces and repeats some words here
        bookmark[NameObject("/Title")] = TextStringObject(text)
    key = hashlib.sha256(raw_without_dates(raw) + stamp.encode()).digest()[:16]
    writer._ID = ArrayObject([ByteStringObject(key), ByteStringObject(key)])
    writer.pdf_header = PDF_VERSION
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def fonts(pdf):
    """Every font of a file once."""
    found = [f.get_object() for p in pdf.pages for f in p["/Resources"].get("/Font", {}).values()]
    return list({id(f): f for f in found}.values())


def plain_letters(cmap):
    """Copied text gets the letters f and i for the ligature "fi", in place of the single character U+FB01. Same for ff, fl, ffi, ffl."""
    ligatures, single = range(0xFB00, 0xFB07), []

    def spelt(code, char):
        letters = unicodedata.normalize("NFKC", chr(char)) if char in ligatures else chr(char)
        single.append(f"<{code}> <{letters.encode('utf-16-be').hex().upper()}>")

    def block(m):
        keep = []
        for line in m.group(2).strip().split("\n"):
            code = re.findall(r"<([0-9A-Fa-f]+)>", line)
            first, last, char = code[0], code[-2], int(code[-1], 16)
            chars = range(char, char + int(last, 16) - int(first, 16) + 1)
            if "[" in line or not set(chars) & set(ligatures):
                keep.append(line)
                continue
            for k, c in enumerate(chars):                  # one range of the browser may hold fi, fl and other characters
                spelt(f"{int(first, 16) + k:0{len(first)}X}", c)
        return f"{len(keep)} begin{m.group(1)}\n" + "\n".join(keep) + f"\nend{m.group(1)}\n" if keep else ""

    cmap = re.sub(r"\d+ begin(bfchar|bfrange)\n(.*?)end\1\n", block, cmap, flags=re.S)
    extra = f"{len(single)} beginbfchar\n" + "\n".join(single) + "\nendbfchar\n" if single else ""
    return cmap.replace("endcmap", extra + "endcmap", 1)


def steady_ids(raw):
    """The browser numbers its tags from a start that can differ between two runs. Here they count from 1. Every length stays the same."""
    below = min((int(n) for n in re.findall(rb"\(node(\d{8})\)", raw)), default=1) - 1
    return re.sub(rb"\(node(\d{8})\)", lambda m: b"(node%08d)" % (int(m.group(1)) - below), raw)


def raw_without_dates(raw):
    return re.sub(rb"/(CreationDate|ModDate) ?\([^)]*\)", b"", raw)


def outline(node):
    """The bookmarks in the order of the text."""
    item = node.get("/Outlines", node).get("/First")
    while item is not None:
        yield item.get_object()
        yield from outline(item.get_object())
        item = item.get_object().get("/Next")


def kids(node):
    """The parts of an element of the tag tree: other elements, links, or marks, which name a marked part of a page."""
    k = node["/K"].get_object() if "/K" in node else []
    return [x.get_object() for x in (k if isinstance(k, list) else [k])]


def tree(node):
    """Everything below an element in the order of the text, as pairs of an element and one of its parts."""
    for kid in kids(node):
        yield node, kid
        if isinstance(kid, DictionaryObject) and "/S" in kid:
            yield from tree(kid)


def elements(node):
    return [kid for _, kid in tree(node) if isinstance(kid, DictionaryObject) and "/S" in kid]


def mark(node, kid):
    """The page (object number) and the number of a mark. None if the part of the element is not a mark."""
    if isinstance(kid, int):
        return node.raw_get("/Pg").idnum, int(kid)
    return ((kid if "/Pg" in kid else node).raw_get("/Pg").idnum, int(kid["/MCID"])) if "/MCID" in kid else None


def marks(node):
    return [m for m in (mark(*pair) for pair in tree(node)) if m]


def tagged_rows(table):
    """For each row of a tagged table the number of columns that its cells fill, and whether it has a header cell of its own. A cell
    over several rows fills a column in each of them."""
    rows, above = [], []                                   # above: for each cell from the rows above, how many rows it still fills
    for row in (e for e in elements(table) if e["/S"] == "/TR"):
        cells = [(c["/S"] == "/TH", {k: v for a in c.get("/A", []) for k, v in a.get_object().items()}) for c in kids(row)
                 if isinstance(c, DictionaryObject) and c.get("/S") in ("/TH", "/TD")]
        rows.append((sum(int(a.get("/ColSpan", 1)) for _, a in cells) + len(above), any(header for header, _ in cells)))
        above = [n - 1 for n in above + [int(a.get("/RowSpan", 1)) for _, a in cells] if n > 1]
    return rows


def set_apart(writer, top):
    """Turns the text in the page margins, rules and the column heads repeated on a later page into artifacts, which are not part
    of the tagged text. Marks without content go as well: at the foot of some pages the browser writes marks for text of the next page."""
    again = set()
    for cell in elements(top):
        if cell["/S"] == "/TH" and any(a.get_object().get("/Scope") == "/Column" for a in cell.get("/A", [])):
            found = marks(cell)
            again |= {m for m in found if m[0] != found[0][0]}
    gone, listed = set(), top["/ParentTree"]["/Nums"]
    owners = dict(zip(listed[::2], listed[1::2]))
    for page in writer.pages:
        key, stream = page.indirect_reference.idnum, page["/Contents"].get_object()
        content, numbers = artifacts(stream.get_data(), {n for p, n in again if p == key})
        stream.set_data(content)
        for n in numbers:
            gone.add((key, n))
            owners[page["/StructParents"]].get_object()[n] = NullObject()
    for node in elements(top):
        parts = node["/K"].get_object() if "/K" in node else []
        parts = parts if isinstance(parts, list) else [parts]
        left = [k for k in parts if mark(node, k.get_object()) not in gone]
        if len(left) < len(parts):
            node[NameObject("/K")] = ArrayObject(left)


def artifacts(content, again):
    """The new content of a page and the numbers of the marks that are gone. The browser writes one operator on a line."""
    paging, rule = b"/Artifact <</Type /Pagination>> BDC", b"/Artifact <</Type /Layout>> BDC"
    empty = rb"/Span ?<</ActualText ?(?:<[0-9A-Fa-f]*>|\([^()]*\)) ?>> ?BDC\nEMC\n"
    out, gone, depth, start, name, drawn = [], set(), 0, None, None, False
    for line in re.sub(empty, b"", content).split(b"\n"):
        operator = b"BDC" if line.endswith(b"BDC") else line.rsplit(b" ", 1)[-1]
        if operator in (b"BDC", b"BMC"):
            number = re.match(rb"/\w+ ?<</MCID (\d+)", line)
            if number:
                start, name, drawn = len(out), int(number[1]), False
            depth += 1
            out.append(line)
        elif operator == b"EMC":
            depth -= 1
            out.append(line)
            if not depth and start is not None:
                if name in again or not drawn:
                    out[start] = paging if name in again else rule
                    gone.add(name)
                start = None
        elif depth:
            drawn = drawn or operator in (b"Tj", b"TJ", b"Do")
            out.append(line)
        elif operator == b"BT":                            # text outside all marks is in the margin of the page
            out += [paging, line]
        elif operator == b"ET":
            out += [line, b"EMC"]
        else:                                              # and an object outside all marks is a rule under a column head
            out += [rule, line, b"EMC"] if operator == b"Do" else [line]
    return b"\n".join(out), gone


def drawn_parts(reader):
    """The marks with text and all marks with text, images or rules, and the pages on which something is drawn outside the marks."""
    text, parts, outside = set(), set(), set()
    shows = {b"Tj", b"TJ", b"'", b'"'}
    paints = shows | {b"Do", b"f", b"F", b"f*", b"B", b"B*", b"b", b"b*", b"S", b"s", b"sh", b"INLINE IMAGE"}
    for number, page in enumerate(reader.pages, 1):
        key, stack = page.indirect_reference.idnum, []
        for operands, operator in page.get_contents().operations:
            if operator in (b"BDC", b"BMC"):
                properties = operands[1] if len(operands) > 1 else {}
                stack.append("artifact" if operands[0] == "/Artifact" else (key, int(properties["/MCID"])) if "/MCID" in properties else None)
            elif operator == b"EMC":
                stack.pop()
            elif operator in paints:
                owner = next((m for m in stack if m), None)
                if owner is None:
                    outside.add(number)
                elif owner != "artifact":
                    parts.add(owner)
                    text |= {owner} if operator in shows else set()
    return text, parts, sorted(outside)


def check(data, report, title, paper):
    """Compares the finished file with the plan of the layout program. Returns the problems found."""
    r, bad = PdfReader(io.BytesIO(data)), []
    bad += [f"wider than the text, so that the browser makes every page smaller: {w}" for w in report["wide"]]
    bad += [f"a line that cannot be broken: {w}" for w in report["overfull"]]
    root = r.trailer["/Root"]
    if not data.startswith(PDF_VERSION.encode()):
        bad.append(f"the file header is {data[:8]!r}")
    printed = "".join("".join(p.extract_text().split()) for p in r.pages)
    ligatures = set(re.findall("[\ufb00-\ufb06]", printed))
    if ligatures:
        bad.append(f"copied text has the ligature characters {', '.join(f'U+{ord(c):04X}' for c in sorted(ligatures))}")
    where = {p.indirect_reference.idnum: n for n, p in enumerate(r.pages, 1)}
    text, parts, outside = drawn_parts(r)
    order, tags = marks(root["/StructTreeRoot"]), elements(root["/StructTreeRoot"])
    if outside:
        bad.append(f"something without a tag is on pages {outside}")
    if sorted(order) != sorted(parts):
        bad.append("the tags do not name every marked part of the pages once")
    last, wrong = {}, set()
    for page, n in order:                                  # programs that ignore the tags read the text in the order of the file
        if (page, n) in text:
            wrong |= {where[page]} if n < last.get(page, 0) else set()
            last[page] = n
    if wrong or not text:
        bad.append(f"the text is not in reading order on pages {sorted(wrong)}")
    tagged = [tagged_rows(t) for t in tags if t["/S"] == "/Table"]
    if [len(n) for n in tagged] != [t["rows"] for t in report["tables"]]:
        bad.append(f"{sum(t['rows'] for t in report['tables'])} rows in {len(report['tables'])} tables, but {sum(map(len, tagged))} in {len(tagged)} in the tags")
    for t, rows in zip(report["tables"], tagged):
        full, named = sum(n == t["columns"] for n, _ in rows), sum(header for _, header in rows)
        if full < len(rows):
            bad.append(f"{t['name']} has {t['columns']} columns, but {full} of its {len(rows)} rows have as many in the tags")
        if named < len(rows):
            bad.append(f"{t['name']} has {len(rows)} rows, but only {named} of them have a header cell of their own in the tags")
    heads = {m: k for k, h in enumerate(t for t in tags if re.fullmatch("/H[1-4]", t["/S"])) for m in marks(h)}
    for m, following in zip(order, order[1:]):
        if m in heads and heads[m] != heads.get(following) and m[0] != following[0]:
            bad.append(f"the heading '{[title, *paper.headings][heads[m]]}' is alone at the foot of page {where[m[0]]}")
    if len(r.pages) != report["pages"]:
        bad.append(f"{len(r.pages)} pages printed, {report['pages']} planned")
    for page, name in report["continued"]:
        if "".join(f"{name}, continued".split()) not in "".join("".join(p.extract_text().split()) for p in r.pages[page - 1:page]):
            bad.append(f"page {page} does not say that {name} continues there")
    dests = root.get("/Dests", DictionaryObject()).get_object()
    for name, page in report["floats"].items():
        d = dests.get("/" + name)
        if d is not None and where[d.get_object()[0].idnum] != page:
            bad.append(f"{name} printed on page {where[d.get_object()[0].idnum]}, planned for page {page}")
    if r.metadata.title != title or r.metadata.author != AUTHOR or root.get("/Lang") != LANG or not root.get("/MarkInfo", {}).get("/Marked"):
        bad.append("title, author, language or tags are missing")
    alts = [t["/Alt"] for t in tags if t["/S"] == "/Figure" and "/Alt" in t]
    if sorted(alts) != sorted(paper.alts) or any(t["/S"] == "/Figure" and "/Alt" not in t for t in tags):
        bad.append(f"{len(paper.alts)} figures, but {len(alts)} alternative texts in the file")
    links = [a["/A"]["/URI"] for p in r.pages for a in map(lambda x: x.get_object(), p.get("/Annots", [])) if "/A" in a and "/URI" in a["/A"]]
    bad += [f"unexpected link {u}" for u in links if not re.match(r"(https?|mailto):", u)]
    path, plain = r"file:/|[A-Z]:[\\/]Users|/home/|/Users/", data + root["/Metadata"].get_object().get_data()
    drive = r"|(?<![A-Za-z])[A-Za-z]:[\\/]"                # not the colon of a web address, which follows more than one letter
    # the text of the pages is compressed in the file, and it is without spaces in printed, where "in c:/" would look like a web address
    if re.search(path.encode(), plain) or re.search(path + r"|[A-Z]:[\\/]", printed) or re.search(path + drive, paper.words):
        bad.append("a local path is in the file")
    names = {str(f["/BaseFont"]).split("+")[-1].lstrip("/") for f in fonts(r)}
    return bad, sorted(names), len(tags), len(links)


def main():
    logging.getLogger("pypdf").setLevel(logging.ERROR)     # it remarks on a count in the browser's file that has no effect
    ap = argparse.ArgumentParser(description="Typeset the CS2RB paper as a tagged PDF.")
    ap.add_argument("src", nargs="?", type=Path, default=ROOT / "paper" / "CS2RB.md")
    ap.add_argument("out", nargs="?", type=Path)
    ap.add_argument("--browser")
    ap.add_argument("--date")
    ap.add_argument("--html", type=Path)
    ap.add_argument("--unlisted", action="store_true")
    ap.add_argument("--timeout", type=int, default=180)
    a = ap.parse_args()
    src, dest = a.src.resolve(), (a.out or a.src.with_suffix(".pdf")).resolve()
    text = src.read_text(encoding="utf-8")
    if a.unlisted:
        print(" ".join(unlisted(text)))
        return
    if a.date:
        when = dt.datetime.fromisoformat(a.date).replace(tzinfo=dt.timezone.utc)
    elif os.environ.get("SOURCE_DATE_EPOCH"):
        when = dt.datetime.fromtimestamp(int(os.environ["SOURCE_DATE_EPOCH"]), dt.timezone.utc)
    else:
        when = dt.datetime.combine(dt.datetime.now(dt.timezone.utc).date(), dt.time(), dt.timezone.utc)

    paper = Paper(text, src.parent)
    body = paper.body()
    data = json.dumps({"hyphens": hyphen_list(), "height": LINE * LINES, "line": LINE}, ensure_ascii=False)
    css = CSS % {"top": TOP, "side": SIDE, "bottom": BOTTOM, "width": TEXT_W}
    page = (f'<!DOCTYPE html>\n<html lang="{LANG}"><head><meta charset="utf-8"><title>{html.escape(paper.title)}</title><style>{css}</style></head>\n'
            f"<body><main>\n{body}\n</main>\n<script>const DATA = {data};\n{JS}</script></body></html>\n")
    if a.html:
        a.html.write_text(page, encoding="utf-8")
    raw = print_page(find_browser(a.browser), page, dest, a.timeout)
    message = str(PdfReader(io.BytesIO(raw)).metadata.title)
    if not message.startswith("REPORT"):
        raise SystemExit("the layout program failed: " + message)
    report = json.loads(message[6:])
    done = finish(steady_ids(raw), paper.title, paper.headings, when)
    dest.write_bytes(done)

    bad, fonts, tags, links = check(done, report, paper.title, paper)
    print(f"written {dest.name}: {report['pages']} pages, {len(done) / 1e6:.2f} MB, {tags} structure tags, {links} web links, fonts {', '.join(fonts)}")
    print(f"  {report['lines']} lines of text, {report['hyphens']} divided words, {len(report['loose'])} loose lines, {len(report['overfull'])} overfull lines")
    print("  empty lines at the foot of each page:", " ".join(f"{g:.0f}" for g in report["gaps"]))
    for name, shift in report["moved"]:
        print(f"  {name} moved {abs(shift)} paragraphs {'down' if shift > 0 else 'up'}")
    for space, line in sorted(report["loose"], reverse=True)[:8]:
        print(f"  loose line, word space {space} em: {line}")
    if not any(re.match("Palatino|TeXGyrePagella", f) for f in fonts):
        print("  note: this system has neither Palatino Linotype nor TeX Gyre Pagella, another font was used")
    for w in dict.fromkeys(paper.warnings):
        print("  note:", w)
    for b in bad:
        print("  PROBLEM:", b)
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
