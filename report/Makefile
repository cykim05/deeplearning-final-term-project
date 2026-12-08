# make        → build/main.pdf, 그리고 build/$(ID).pdf로 복사 (제출 파일 이름 = 학번.pdf)
ID ?= $(shell sed -n 's/.*\\newcommand{\\studentid}{\([0-9]*\)}.*/\1/p' main.tex)
all:
	latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
	cp build/main.pdf build/$(ID).pdf
tectonic:
	mkdir -p build && tectonic -o build main.tex && cp build/main.pdf build/$(ID).pdf
clean:
	rm -rf build
