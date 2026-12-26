#!/usr/bin/env bash
# Builds paper.pdf and supplement.pdf (cross-referenced with xr-hyper). Run from anywhere.
cd "$(dirname "$0")"
python3 build.py || { echo "build.py FAILED"; exit 1; }
b=$(mktemp -d /tmp/v2build.XXXX)
mkdir -p "$b"
run() { pdflatex -interaction=nonstopmode -halt-on-error -output-directory="$b" "$1.tex" >"$b/$1.log" 2>&1 || { echo "LaTeX FAILED for $1 (see $b/$1.log)"; exit 1; }; }
bib() { (cd "$b" && BIBINPUTS="$OLDPWD:" BSTINPUTS="$OLDPWD:" bibtex "$1" >"bib_$1.log" 2>&1) || true; }
run paper; run supplement; bib paper; bib supplement
for i in 1 2 3; do run paper; run supplement; done
if grep -q "undefined" "$b/paper.log" "$b/supplement.log"; then echo "UNDEFINED references or citations; PDFs not promoted (see $b)"; grep -h "undefined" "$b/paper.log" "$b/supplement.log" | sort -u | head; exit 1; fi
cp "$b/paper.pdf" "$b/supplement.pdf" .
# xr needs the other document's .aux next to the tex
echo "logs: $b"
grep -E "^!|undefined|multiply" "$b/paper.log" "$b/supplement.log" | head -20
pdfinfo paper.pdf | grep Pages; pdfinfo supplement.pdf | grep Pages
