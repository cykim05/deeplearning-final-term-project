"""보고서 요약의 글자 수 (과제 규칙: 1000자 이하). LaTeX 명령과 수식 기호는 빼고 화면에 보이는 글자만 센다.

    python analysis/abstract_length.py
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def visible(tex: str) -> str:
    tex = re.sub(r"(?<!\\)%.*", "", tex)                      # 주석
    tex = re.sub(r"\\(expr|cont)\{\}", lambda m: {"expr": "Expression", "cont": "Content"}[m.group(1)], tex)
    tex = tex.replace("~", " ").replace("\\,", " ")
    tex = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", "", tex)     # 명령 이름
    tex = re.sub(r"[{}$]", "", tex)
    return re.sub(r"\s+", " ", tex).strip()


def main():
    text = visible((ROOT / "report" / "sections" / "abstract.tex").read_text(encoding="utf-8"))
    print(f"{len(text)} characters (limit 1000), {len(text.split())} words")
    return len(text)


if __name__ == "__main__":
    main()
