#!/bin/sh
# Compile main.tex: pdflatex, bibtex, pdflatex x3. Usage (in paper_ml4ps/; needs ../paper/numbers.tex, references.bib and the .bst):
#   sh build.sh         main.pdf, with \anonymousfalse as set in main.tex
#   sh build.sh anon    main_anon.pdf, the anonymous version for double-blind review
if [ "$1" = "anon" ]; then
  J=main_anon; P="pdflatex -interaction=nonstopmode -halt-on-error -jobname=main_anon \def\buildanonymous{1}\input{main.tex}"
else
  J=main; P="pdflatex -interaction=nonstopmode -halt-on-error main.tex"
fi
$P > /dev/null; bibtex $J | tail -1; $P > /dev/null; $P > /dev/null; $P | grep "Output written"
