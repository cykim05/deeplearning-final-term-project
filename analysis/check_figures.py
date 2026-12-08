"""그림과 보고서 PDF가 어느 PDF 렌더러에서도 제대로 보이는지 확인한다.

- pdffonts: 모든 글꼴이 내장(emb=yes)이고, Type 3 글꼴이나 OpenType으로 감싼 CFF 글꼴("CID Type 0C (OT)", MuPDF에서 깨짐)이
  없고, pdffonts가 경고(글꼴 형식 불일치)를 내지 않는지. TeX가 넣는 일반 CFF 글꼴("CID Type 0C")은 정상이다.
- pymupdf와 poppler(pdftoppm) 두 렌더러로 첫 쪽을 PNG로 그린다 (results/figures/render_check/).
  보고서는 표·그림 참조가 많은 쪽(연구 질문 표가 있는 쪽)도 그려 링크 표시를 눈으로 확인한다
- pymupdf로 뽑은 글자에 대체 문자(U+FFFD)가 없는지

    python analysis/check_figures.py [PDF ...]   (기본: report/figures/*.pdf, report/build/main.pdf)
"""
import subprocess
import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "figures" / "render_check"
BAD_TYPES = ("Type 3", "(OT)")


def check(pdf: Path) -> list[str]:
    problems = []
    r = subprocess.run(["pdffonts", str(pdf)], capture_output=True, text=True)
    if r.stderr.strip():
        problems.append(f"pdffonts 경고: {r.stderr.strip()[:200]}")
    for line in r.stdout.splitlines()[2:]:
        if any(t in line for t in BAD_TYPES):
            problems.append(f"피해야 할 글꼴 형식: {line.strip()}")
        cols = line.split()
        if len(cols) >= 5 and "no" in cols[-5:-2]:
            problems.append(f"내장되지 않은 글꼴: {line.strip()}")
    OUT.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(pdf)
    doc[0].get_pixmap(dpi=100).save(OUT / f"{pdf.stem}_mupdf.png")
    for i, page in enumerate(doc):
        if i and "research questions" in page.get_text():
            page.get_pixmap(dpi=100).save(OUT / f"{pdf.stem}_p{i + 1}_mupdf.png")
            subprocess.run(["pdftoppm", "-png", "-r", "100", "-f", str(i + 1), "-l", str(i + 1), "-singlefile", str(pdf),
                            str(OUT / f"{pdf.stem}_p{i + 1}_poppler")], check=True)
    text = "".join(p.get_text() for p in doc)
    if "�" in text:
        problems.append("pymupdf가 뽑은 글자에 대체 문자(U+FFFD)가 있음")
    subprocess.run(["pdftoppm", "-png", "-r", "100", "-f", "1", "-l", "1", "-singlefile", str(pdf), str(OUT / f"{pdf.stem}_poppler")],
                   check=True)
    return problems


def main():
    pdfs = [Path(p).resolve() for p in sys.argv[1:]] or sorted((ROOT / "report" / "figures").glob("*.pdf")) + \
        [p for p in [ROOT / "report" / "build" / "main.pdf"] if p.exists()]
    bad = 0
    for pdf in pdfs:
        problems = check(pdf)
        bad += bool(problems)
        print(f"{'FAIL' if problems else 'ok  '} {pdf.relative_to(ROOT)}" + "".join(f"\n     - {p}" for p in problems))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
