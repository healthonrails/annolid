TARBALL = ../arxiv_submission_annolid_fastpose.tar.gz

.PHONY: all pdf bundle clean

all: pdf bundle

pdf: main.tex arxiv.sty references.bib
	pdflatex -interaction=nonstopmode -halt-on-error main.tex
	bibtex main
	pdflatex -interaction=nonstopmode -halt-on-error main.tex
	pdflatex -interaction=nonstopmode -halt-on-error main.tex
	pdflatex -interaction=nonstopmode -halt-on-error main.tex

bundle: pdf
	python3 ../../../scripts/paper_kit.py package-arxiv . --output $(TARBALL)

clean:
	rm -f main.aux main.blg main.log main.out main.toc main.fls main.fdb_latexmk
