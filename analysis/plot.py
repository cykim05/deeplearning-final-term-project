"""그림 공통 설정: PDF 벡터, 8pt, 색맹 안전 팔레트(Okabe–Ito).

글꼴: 라틴 글자는 DejaVu Sans, 한글은 TrueType 나눔고딕으로 대체한다. OTF(CFF) CJK 글꼴(Noto Sans CJK)을 PDF에
넣으면 일부 PDF 렌더러(MuPDF 등)에서 글자가 깨지므로 쓰지 않는다. analysis/check_figures.py가 확인한다.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

FIG = Path(__file__).resolve().parent.parent / "report" / "figures"
PNG = Path(__file__).resolve().parent.parent / "results" / "figures"     # README용 (GitHub는 PDF 미리보기가 없다)
COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000"]


KOREAN_TTF = ["/usr/share/fonts/truetype/nanum/NanumGothic.ttf"]


def setup():
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    kr = None
    for path in KOREAN_TTF:
        if Path(path).exists():
            font_manager.fontManager.addfont(path)
            kr = font_manager.FontProperties(fname=path).get_name()
            break
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.prop_cycle": matplotlib.cycler(color=COLORS)})
    plt.rcParams["font.family"] = ["DejaVu Sans"] + ([kr] if kr else [])     # 한글만 나눔고딕으로 대체
    return plt


def save(fig, name, rect=None):
    """rect: tight_layout이 축을 둘 영역 (그림 밖 범례 자리를 남길 때)."""
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=rect)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    PNG.mkdir(parents=True, exist_ok=True)
    fig.savefig(PNG / f"{name}.png", dpi=150, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
