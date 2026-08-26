from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from plot_style import BLUE, DARK, GRID, LIGHT, MID, ORANGE, PALE_BLUE, PURPLE, DATA_DIR, apply_style, clean_axis, panel_label, save_figure


ROW_SPECS = [
    ("original", "M1", "linear_trace", "Original M1 · linear"),
    ("original", "M1", "structured_trace", "Original M1 · structured"),
    ("original", "M1", "structured_visual", "Original M1 · structured visual"),
    ("original", "M1", "state_augmented", "Original M1 · state augmented"),
    ("original", "M2", "state_augmented", "Original M2 · state augmented"),
    ("later", "M1", "structured_visual", "Later M1 · structured visual"),
    ("later", "M1", "state_augmented", "Later M1 · state augmented"),
    ("later", "M2", "structured_visual", "Later M2 · structured visual"),
    ("later", "M2", "state_augmented", "Later M2 · state augmented"),
]
TEMPLATES = ["T01", "T02", "T03", "T04"]


def require_columns(frame: pd.DataFrame, columns: set[str]) -> None:
    missing = columns.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")


def truth(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def load_state_b() -> tuple[pd.DataFrame, pd.DataFrame]:
    summary = pd.read_csv(DATA_DIR / "rq3_state_b_switches.csv")
    status = pd.read_csv(DATA_DIR / "rq3_state_b_template_status.csv")
    require_columns(summary, {"collection", "judge", "evidence", "before_after_state_supplied", "valid_pairs", "scheduled_pairs", "required_switches", "unsure_pairs", "invalid_pairs"})
    require_columns(status, {"collection", "judge", "evidence", "template", "status"})
    keys = [(collection, judge, evidence) for collection, judge, evidence, _ in ROW_SPECS]
    if set(zip(summary["collection"], summary["judge"], summary["evidence"])) != set(keys):
        raise ValueError("State B summary inventory differs from the nine displayed condition sets")
    if set(status["status"]) - {"required_switch", "no_switch", "unsure", "invalid"}:
        raise ValueError("Unexpected State B template status")
    if len(status) != len(keys) * len(TEMPLATES):
        raise ValueError("State B template inventory must contain four templates per condition set")
    order_map = {key: index for index, key in enumerate(keys)}
    summary["order"] = [order_map[(row.collection, row.judge, row.evidence)] for row in summary.itertuples(index=False)]
    status["order"] = [order_map[(row.collection, row.judge, row.evidence)] for row in status.itertuples(index=False)]
    template_order = {template: index for index, template in enumerate(TEMPLATES)}
    status["template_order"] = status["template"].map(template_order)
    summary = summary.sort_values("order").reset_index(drop=True)
    status = status.sort_values(["order", "template_order"]).reset_index(drop=True)
    for index, row in summary.iterrows():
        subset = status[status["order"] == index]
        counts = subset["status"].value_counts()
        if int(counts.get("required_switch", 0)) != int(row["required_switches"]):
            raise ValueError("State B switch counts disagree with the template inventory")
        if int(counts.get("unsure", 0)) != int(row["unsure_pairs"]):
            raise ValueError("State B unsure counts disagree with the template inventory")
        if int(counts.get("invalid", 0)) != int(row["invalid_pairs"]):
            raise ValueError("State B invalid counts disagree with the template inventory")
    return summary, status


def load_transitions() -> pd.DataFrame:
    frame = pd.read_csv(DATA_DIR / "rq3_core_transitions.csv")
    require_columns(frame, {"collection", "judge", "scheduled_pairs", "scored_pairs", "remain_correct", "corrected", "regressed", "remain_wrong", "unsure_pairs", "invalid_pairs"})
    order = {("original", "M1"): 0, ("later", "M1"): 1, ("later", "M2"): 2}
    frame["order"] = [order[(row.collection, row.judge)] for row in frame.itertuples(index=False)]
    frame = frame.sort_values("order").reset_index(drop=True)
    inventory = frame[["remain_correct", "corrected", "regressed", "remain_wrong", "unsure_pairs", "invalid_pairs"]].sum(axis=1)
    if not np.array_equal(inventory.astype(int), frame["scheduled_pairs"].astype(int)):
        raise ValueError("Study 3 transition inventory does not close")
    return frame


def load_coverage() -> pd.DataFrame:
    frame = pd.read_csv(DATA_DIR / "rq3_response_coverage.csv")
    require_columns(frame, {"collection", "judge", "evidence", "before_after_state_supplied", "determinate", "unsure", "invalid", "scheduled"})
    order = {
        ("original", "M1", "structured_visual"): 0,
        ("original", "M1", "state_augmented"): 1,
        ("later", "M1", "structured_visual"): 2,
        ("later", "M1", "state_augmented"): 3,
        ("later", "M2", "structured_visual"): 4,
        ("later", "M2", "state_augmented"): 5,
    }
    frame["order"] = [order[(row.collection, row.judge, row.evidence)] for row in frame.itertuples(index=False)]
    frame = frame.sort_values("order").reset_index(drop=True)
    inventory = frame[["determinate", "unsure", "invalid"]].sum(axis=1)
    if not np.array_equal(inventory.astype(int), frame["scheduled"].astype(int)):
        raise ValueError("Study 3 response inventory does not close")
    return frame


def panel_a(ax: plt.Axes, summary: pd.DataFrame, status: pd.DataFrame) -> None:
    y = np.arange(len(summary))[::-1]
    styles = {
        "required_switch": {"marker": "s", "s": 75, "facecolor": BLUE, "edgecolor": BLUE, "linewidth": 0.8},
        "no_switch": {"marker": "s", "s": 75, "facecolor": "white", "edgecolor": DARK, "linewidth": 0.9},
        "unsure": {"marker": "D", "s": 56, "facecolor": "white", "edgecolor": PURPLE, "linewidth": 1.0},
        "invalid": {"marker": "x", "s": 43, "color": MID, "linewidth": 1.25},
    }
    for index, row in summary.iterrows():
        y_value = y[index]
        if truth(row["before_after_state_supplied"]):
            ax.axhspan(y_value - 0.42, y_value + 0.42, color=PALE_BLUE, zorder=-3)
        subset = status[status["order"] == index].sort_values("template_order")
        for template_index, template_row in enumerate(subset.itertuples(index=False)):
            ax.scatter(template_index, y_value, zorder=3, **styles[str(template_row.status)])
        conclusive = int(row["valid_pairs"]) - int(row["unsure_pairs"])
        ax.text(3.55, y_value, f"{int(row['required_switches'])}/{conclusive}", ha="left", va="center", fontsize=7.5, color=BLUE if int(row["required_switches"]) else DARK)
        ax.text(4.68, y_value, "yes" if truth(row["before_after_state_supplied"]) else "no", ha="center", va="center", fontsize=7.5, color=BLUE if truth(row["before_after_state_supplied"]) else MID)
    for separator in (3.5, 1.5):
        ax.axhline(separator, color=GRID, linewidth=0.65, linestyle=(0, (2, 2)), zorder=-1)
    labels = [spec[3] for spec in ROW_SPECS]
    ax.set_xlim(-0.55, 5.15)
    ax.set_ylim(-0.55, len(summary) - 0.45)
    ax.set_xticks(range(4), TEMPLATES)
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", bottom=False, labelbottom=False, top=True, labeltop=True, length=0)
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(False)
    header_y = len(summary) - 0.42
    ax.text(3.55, header_y, "S/C", ha="left", va="bottom", fontsize=7.5, color=MID)
    ax.text(4.76, header_y, "B/A", ha="center", va="bottom", fontsize=7.5, color=MID)
    panel_label(ax, "(a)")
    handles = [
        Line2D([0], [0], marker="s", markerfacecolor=BLUE, markeredgecolor=BLUE, linestyle="None", markersize=5.5, label="required switch"),
        Line2D([0], [0], marker="s", markerfacecolor="white", markeredgecolor=DARK, linestyle="None", markersize=5.5, label="no switch"),
        Line2D([0], [0], marker="D", markerfacecolor="white", markeredgecolor=PURPLE, linestyle="None", markersize=4.8, label="UNSURE pair"),
        Line2D([0], [0], marker="x", color=MID, linestyle="None", markersize=5.5, label="invalid pair"),
    ]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.035, -0.31), ncol=2, frameon=False, columnspacing=0.75, handletextpad=0.35)


def panel_b(ax: plt.Axes, transitions: pd.DataFrame) -> None:
    y = np.array([2.0, 1.0, 0.0])
    labels = ["Original M1", "Later M1", "Later M2"]
    segments = [
        ("remain_correct", "C–C", LIGHT, "", DARK),
        ("corrected", "W–C", BLUE, "///", "white"),
        ("regressed", "C–W", ORANGE, "\\\\", "white"),
        ("remain_wrong", "W–W", MID, "xx", "white"),
        ("unsure_pairs", "UNSURE pair", PURPLE, "--", "white"),
        ("invalid_pairs", "invalid pair", "white", "..", DARK),
    ]
    left = np.zeros(3)
    for column, label, color, hatch, text_color in segments:
        values = transitions[column].astype(int).to_numpy()
        bars = ax.barh(y, values, left=left, height=0.50, color=color, edgecolor=DARK, linewidth=0.55, hatch=hatch, label=label, zorder=2)
        for bar, value, start in zip(bars, values, left):
            if value >= 2:
                ax.text(start + value / 2, bar.get_y() + bar.get_height() / 2, str(value), ha="center", va="center", fontsize=7.5, color=text_color, fontweight="bold" if column in {"corrected", "regressed"} else "normal", zorder=3)
        left += values
    ax.set_xlim(0, 24.4)
    ax.set_ylim(-0.55, 2.55)
    ax.set_xticks([0, 6, 12, 18, 24])
    ax.set_yticks(y, labels)
    ax.set_xlabel("Scheduled pairs ($N=24$ each)")
    clean_axis(ax, "x")
    panel_label(ax, "(b)")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, frameon=False, columnspacing=0.55, handlelength=1.25, handletextpad=0.3)


def panel_c(ax: plt.Axes, coverage: pd.DataFrame) -> None:
    y = np.array([5.0, 4.2, 3.0, 2.2, 1.0, 0.2])
    labels = ["Original M1\nSV [no B/A]", "SA [B/A]", "Later M1\nSV [no B/A]", "SA [B/A]", "Later M2\nSV [no B/A]", "SA [B/A]"]
    segments = [
        ("determinate", "YES/NO", BLUE, "", "white"),
        ("unsure", "UNSURE", PURPLE, "--", "white"),
        ("invalid", "invalid", "white", "..", DARK),
    ]
    left = np.zeros(6)
    for column, label, color, hatch, text_color in segments:
        values = coverage[column].astype(int).to_numpy()
        bars = ax.barh(y, values, left=left, height=0.48, color=color, edgecolor=DARK, linewidth=0.55, hatch=hatch, label=label, zorder=2)
        for bar, value, start in zip(bars, values, left):
            if value >= 2:
                ax.text(start + value / 2, bar.get_y() + bar.get_height() / 2, str(value), ha="center", va="center", fontsize=7.5, color=text_color, zorder=3)
        left += values
    for separator in (3.6, 1.6):
        ax.axhline(separator, color=GRID, linewidth=0.65, linestyle=(0, (2, 2)), zorder=-1)
    ax.set_xlim(0, 24.4)
    ax.set_ylim(-0.35, 5.55)
    ax.set_xticks([0, 6, 12, 18, 24])
    ax.set_yticks(y, labels)
    ax.set_xlabel("Scheduled endpoints ($N=24$ each)")
    clean_axis(ax, "x")
    panel_label(ax, "(c)")
    ax.text(0.99, 1.01, "UNSURE = 0 at every endpoint", transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5, color=PURPLE)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.34), ncol=3, frameon=False, columnspacing=0.7, handlelength=1.2, handletextpad=0.3)


def main() -> None:
    apply_style()
    summary, status = load_state_b()
    transitions = load_transitions()
    coverage = load_coverage()
    fig = plt.figure(figsize=(7.20, 4.08))
    grid = fig.add_gridspec(1, 3, width_ratios=(3.35, 2.05, 2.25), left=0.225, right=0.995, bottom=0.155, top=0.825, wspace=0.68)
    axes = [fig.add_subplot(grid[0, index]) for index in range(3)]
    panel_a(axes[0], summary, status)
    panel_b(axes[1], transitions)
    panel_c(axes[2], coverage)
    save_figure(fig, "figure_rq3")


if __name__ == "__main__":
    main()
