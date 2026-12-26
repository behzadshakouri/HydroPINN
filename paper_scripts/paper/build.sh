#!/usr/bin/env bash
# Builds paper.pdf and supplement.pdf (cross-referenced with xr-hyper). Run from anywhere.
cd "$(dirname "$0")"
python3 build.py
b=$(mktemp -d /tmp/v2build.XXXX)
mkdir -p "$b"
run() { pdflatex -interaction=nonstopmode -output-directory="$b" "$1.tex" >"$b/$1.log" 2>&1 || true; }
bib() { (cd "$b" && BIBINPUTS="$OLDPWD:" BSTINPUTS="$OLDPWD:" bibtex "$1" >"bib_$1.log" 2>&1) || true; }
run paper; run supplement; bib paper; bib supplement
for i in 1 2 3; do run paper; run supplement; done
cp "$b/paper.pdf" "$b/supplement.pdf" .
# xr needs the other document's .aux next to the tex
echo "logs: $b"
grep -E "^!|undefined|multiply" "$b/paper.log" "$b/supplement.log" | head -20
pdfinfo paper.pdf | grep Pages; pdfinfo supplement.pdf | grep Pages
