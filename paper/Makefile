PDFLATEX ?= /Library/TeX/texbin/pdflatex
BIBTEX ?= /Library/TeX/texbin/bibtex

.PHONY: all clean

all: main.pdf

main.pdf: main.tex references.bib
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error main.tex
	$(BIBTEX) main
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error main.tex
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error main.tex

clean:
	rm -f main.aux main.bbl main.blg main.log main.out
