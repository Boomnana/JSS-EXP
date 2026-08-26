from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"

BLUE = "#2C7FB8"
SKY = "#7FCDBB"
PURPLE = "#7A5195"
ORANGE = "#D95F0E"
DARK = "#2B2B2B"
MID = "#777777"
LIGHT = "#D9E2E8"
PALE_BLUE = "#EAF3F8"
GRID = "#D8D8D8"


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 7.5,
            "axes.labelsize": 7.8,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 7.0,
            "axes.linewidth": 0.65,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "jss26-analysis",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.035,
        }
    )


def clean_axis(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.55, zorder=0)
    ax.tick_params(length=2.2, width=0.6)


def panel_label(ax: plt.Axes, label: str, x: float = -0.14, y: float = 1.07) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.0,
        fontweight="bold",
        color=DARK,
    )


def save_figure(fig: plt.Figure, name: str) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_metadata = {
        "Title": "",
        "Author": "",
        "Subject": "",
        "Keywords": "",
        "Creator": "",
        "Producer": "",
        "CreationDate": None,
        "ModDate": None,
    }
    svg_metadata = {"Title": "", "Creator": "", "Date": None}
    fig.savefig(OUTPUT_DIR / f"{name}.pdf", format="pdf", metadata=pdf_metadata)
    fig.savefig(OUTPUT_DIR / f"{name}.svg", format="svg", metadata=svg_metadata)
    plt.close(fig)
