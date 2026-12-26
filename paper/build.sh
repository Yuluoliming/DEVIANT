#!/bin/sh
# Compile main.tex: pdflatex, bibtex, pdflatex, pdflatex. Usage: sh build.sh   (in paper/)
P="pdflatex -interaction=nonstopmode -halt-on-error main.tex"
$P > /dev/null; bibtex main | tail -1; $P > /dev/null; $P > /dev/null; $P | grep "Output written"
