"""그림 공통 설정: PDF 벡터, 8pt, 색맹 안전 팔레트(Okabe–Ito), 한글 글꼴이 있으면 사용."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

FIG = Path(__file__).resolve().parent.parent / "report" / "figures"
COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000"]


def setup():
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    kr = next((n for n in ("Noto Sans CJK KR", "NanumGothic", "Noto Sans KR") if n in names), None)
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.prop_cycle": matplotlib.cycler(color=COLORS)})
    if kr:
        plt.rcParams["font.family"] = [kr, "DejaVu Sans"]
    return plt


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
