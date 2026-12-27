# Makefile for LaTeX paper compilation

# Main targets
all: main supplementary

main: main.tex
	pdflatex main.tex
	pdflatex main.tex

supplementary: supplementary.tex
	pdflatex supplementary.tex
	pdflatex supplementary.tex

# With bibliography (if using bibtex)
main-bib: main.tex
	pdflatex main.tex
	bibtex main
	pdflatex main.tex
	pdflatex main.tex

# Clean auxiliary files
clean:
	rm -f *.aux *.log *.out *.toc *.bbl *.blg *.nav *.snm *.vrb *.fls *.fdb_latexmk *.synctex.gz

# Clean all including PDFs
cleanall: clean
	rm -f main.pdf supplementary.pdf

# Setup figures directory
setup-figures:
	mkdir -p figures/01_data_exploration
	mkdir -p figures/02_model_eval
	mkdir -p figures/04_model_comparison
	mkdir -p figures/05_heatwave_comparison
	mkdir -p figures/06_causal_inference
	@echo "Copy figures from ../notebooks/figures/ to ./figures/"

# Copy figures from notebooks
copy-figures:
	cp -r ../notebooks/figures/* figures/

# View PDFs (adjust viewer for your system)
view-main: main
	xdg-open main.pdf 2>/dev/null || open main.pdf 2>/dev/null || echo "Please open main.pdf manually"

view-supplementary: supplementary
	xdg-open supplementary.pdf 2>/dev/null || open supplementary.pdf 2>/dev/null || echo "Please open supplementary.pdf manually"

# Help
help:
	@echo "Available targets:"
	@echo "  all              - Build main paper and supplementary materials"
	@echo "  main             - Build main paper (main.pdf)"
	@echo "  supplementary    - Build supplementary materials (supplementary.pdf)"
	@echo "  main-bib         - Build main paper with bibliography"
	@echo "  clean            - Remove auxiliary files"
	@echo "  cleanall         - Remove auxiliary files and PDFs"
	@echo "  setup-figures    - Create figures directory structure"
	@echo "  copy-figures     - Copy figures from notebooks directory"
	@echo "  view-main        - Open main.pdf"
	@echo "  view-supplementary - Open supplementary.pdf"
	@echo "  help             - Show this help message"

.PHONY: all main supplementary main-bib clean cleanall setup-figures copy-figures view-main view-supplementary help

