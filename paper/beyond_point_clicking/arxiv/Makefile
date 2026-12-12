TARBALL = ../arxiv_submission_pose_is_not_all_you_need.tar.gz

.PHONY: all pdf bbl bundle verify clean

all: pdf bundle

pdf: main.tex arxiv.sty references.bib
	pdflatex -interaction=nonstopmode -halt-on-error main.tex
	bibtex main
	pdflatex -interaction=nonstopmode -halt-on-error main.tex
	pdflatex -interaction=nonstopmode -halt-on-error main.tex
	pdflatex -interaction=nonstopmode -halt-on-error main.tex

bbl: pdf

bundle: bbl
	COPYFILE_DISABLE=1 tar -czf $(TARBALL) \
		main.tex \
		arxiv.sty \
		references.bib \
		main.bbl \
		figures/fig1_phase_diagram_and_architecture.pdf \
		figures/fig2_coordinate_bottleneck_oft54_mars.pdf \
		figures/fig3_calms21_social_ethogram_and_poisoning.pdf \
		figures/fig4_mars_pose_bootstrap_and_downstream.pdf \
		figures/fig5_thinking_tokens_and_negative_results.pdf \
		figures/fig6_conformal_abstention_and_calibration.pdf

clean:
	rm -f main.aux main.blg main.log main.out main.toc main.fls main.fdb_latexmk
