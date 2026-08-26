from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MultipleLocator, PercentFormatter

from plot_style import BLUE, DARK, GRID, LIGHT, MID, ORANGE, PURPLE, DATA_DIR, apply_style, clean_axis, panel_label, save_figure


ROW_LABELS = {
    ("original", "packet_construction"): "Primary: packet construction",
    ("original", "screenshot_availability"): "Primary: screenshot availability",
    ("original", "judge_configuration"): "Primary: requested judge",
    ("primary", "packet_construction"): "Primary: packet construction",
    ("primary", "screenshot_availability"): "Primary: screenshot availability",
    ("primary", "judge_configuration"): "Primary: requested judge",
    ("later_m2", "packet_construction"): "Later M2: packet construction",
    ("later_m2", "screenshot_availability"): "Later M2: screenshot availability",
    ("recurrence", "packet_construction"): "Later M2: packet construction",
    ("recurrence", "screenshot_availability"): "Later M2: screenshot availability",
    ("later", "packet_construction"): "Later M2: packet construction",
    ("later", "screenshot_availability"): "Later M2: screenshot availability",
    ("later", "structured_to_visual"): "Supporting: structured vs visual",
    ("supporting", "structured_to_visual"): "Supporting: structured vs visual",
    ("secondary", "structured_to_visual"): "Supporting: structured vs visual",
    ("supporting", "exact_request_recurrence"): "Exact request: across occasions",
    ("exact_request_recurrence_across_occasion", "same_request_baseline"): "Exact request: across occasions",
    ("across_collection_occasions", "exact_request_recurrence"): "Exact request: across occasions",
}
FRAME_ORDER = ["false_success", "completed", "combined"]
FRAME_ALIASES = {
    "false_success": "false_success",
    "trace_judged_false_success": "false_success",
    "P_ONLY_FS_FRAME": "false_success",
    "completed": "completed",
    "trace_judged_completed": "completed",
    "N_ONLY_COMPLETED_CONTROL_FRAME": "completed",
    "combined": "combined",
    "unhedged_success_combined": "combined",
    "combined_unhedged_success": "combined",
    "P_PLUS_N_UNHEDGED_SUCCESS_FRAME": "combined",
}


def require_columns(frame: pd.DataFrame, columns: set[str]) -> None:
    missing = columns.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")


def load_comparisons() -> pd.DataFrame:
    frame = pd.read_csv(DATA_DIR / "rq2_matched_comparisons.csv")
    require_columns(
        frame,
        {
            "collection",
            "comparison",
            "scheduled_pairs",
            "valid_pairs",
            "invalid_pairs",
            "changed",
            "change_rate",
            "into_yes",
            "out_of_yes",
            "no_yes_boundary_change",
            "net_yes",
            "logical_min",
            "logical_max",
        },
    )
    labels = []
    for row in frame.itertuples(index=False):
        key = (str(row.collection), str(row.comparison))
        if key not in ROW_LABELS:
            raise ValueError(f"Unexpected Study 2 comparison: {key}")
        labels.append(ROW_LABELS[key])
    frame["display_label"] = labels
    order = [
        "Primary: packet construction",
        "Primary: screenshot availability",
        "Primary: requested judge",
        "Later M2: packet construction",
        "Later M2: screenshot availability",
        "Supporting: structured vs visual",
        "Exact request: across occasions",
    ]
    frame["display_label"] = pd.Categorical(frame["display_label"], order, ordered=True)
    frame = frame.sort_values("display_label").reset_index(drop=True)
    if len(frame) != 7:
        raise ValueError("Study 2 comparison inventory must contain seven rows")
    if not np.array_equal(frame["scheduled_pairs"].astype(int), frame["valid_pairs"].astype(int) + frame["invalid_pairs"].astype(int)):
        raise ValueError("Study 2 scheduled-pair inventory does not close")
    if not np.array_equal(frame["net_yes"].astype(int), frame["into_yes"].astype(int) - frame["out_of_yes"].astype(int)):
        raise ValueError("Study 2 net movement is inconsistent")
    if not np.array_equal(frame["changed"].astype(int), frame["into_yes"].astype(int) + frame["out_of_yes"].astype(int) + frame["no_yes_boundary_change"].astype(int)):
        raise ValueError("Study 2 changed-pair inventory does not close")
    return frame


def load_weighted() -> pd.DataFrame:
    frame = pd.read_csv(DATA_DIR / "rq2_weighted_yes_changes.csv")
    require_columns(frame, {"comparison", "frame", "weighted_yes_change", "t95_low", "t95_high"})
    frame["frame_key"] = frame["frame"].astype(str).map(FRAME_ALIASES)
    if frame["frame_key"].isna().any():
        raise ValueError("Unexpected Study 2 frame label")
    expected = {(comparison, frame_key) for comparison in ("packet_construction", "screenshot_availability", "judge_configuration") for frame_key in FRAME_ORDER}
    observed = set(zip(frame["comparison"].astype(str), frame["frame_key"].astype(str)))
    if observed != expected:
        raise ValueError("Study 2 weighted inventory must contain three comparisons by three frames")
    return frame


def add_guides(ax: plt.Axes) -> None:
    for value in (4.18, 1.83, 0.58):
        ax.axhline(value, color=GRID, linewidth=0.55, linestyle=(0, (2, 2)), zorder=0)
    ax.axhspan(-0.45, 0.45, color=LIGHT, alpha=0.55, zorder=-2)


def panel_a(ax: plt.Axes, rows: pd.DataFrame, y: np.ndarray) -> None:
    for index, row in rows.iterrows():
        benchmark = index == len(rows) - 1
        color = MID if benchmark else BLUE
        marker = "D" if benchmark else "o"
        estimate = float(row["change_rate"])
        ax.scatter(estimate, y[index], marker=marker, s=25, facecolor="white", edgecolor=color, linewidth=1.0, zorder=3)
        ax.text(min(estimate + 0.018, 0.525), y[index], f"{int(row['changed'])}/{int(row['valid_pairs'])}", fontsize=6.6, color=color, ha="left", va="center")
    ax.set_xlim(0, 0.55)
    ax.set_ylim(-0.48, 7.15)
    ax.set_yticks(y, rows["display_label"].astype(str).tolist())
    ax.set_xlabel("Verdict-category difference rate")
    ax.xaxis.set_major_locator(MultipleLocator(0.10))
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, 0))
    clean_axis(ax, "x")
    add_guides(ax)
    panel_label(ax, "(a)", -0.16)


def signed_integer(value: int) -> str:
    return f"{value:+d}" if value else "0"


def panel_b(ax: plt.Axes, rows: pd.DataFrame, y: np.ndarray) -> None:
    for index, row in rows.iterrows():
        benchmark = index == len(rows) - 1
        alpha = 0.68 if benchmark else 0.94
        denominator = float(row["valid_pairs"])
        out_share = float(row["out_of_yes"]) / denominator
        into_share = float(row["into_yes"]) / denominator
        neutral = int(row["no_yes_boundary_change"])
        ax.barh(y[index], -out_share, height=0.32, color=ORANGE, edgecolor=DARK, linewidth=0.35, hatch="////", alpha=alpha, zorder=2)
        ax.barh(y[index], into_share, height=0.32, color=BLUE, edgecolor=DARK, linewidth=0.35, alpha=alpha, zorder=2)
        if out_share:
            ax.text(-out_share - 0.006, y[index], str(int(row["out_of_yes"])), fontsize=6.5, color=ORANGE, ha="right", va="center")
        if into_share:
            ax.text(into_share + 0.006, y[index], str(int(row["into_yes"])), fontsize=6.5, color=BLUE, ha="left", va="center")
        if neutral:
            ax.scatter(0, y[index], marker="D", s=17, facecolor="white", edgecolor=MID, linewidth=0.8, zorder=4)
            ax.text(0.008, y[index] + 0.17, str(neutral), fontsize=6.1, color=MID, ha="left", va="center")
        low = int(row["logical_min"])
        high = int(row["logical_max"])
        net = int(row["net_yes"])
        ax.text(0.355, y[index], f"{signed_integer(net)} [{signed_integer(low)},{signed_integer(high)}]", fontsize=5.9, color=MID if benchmark else DARK, ha="left", va="center")
    ax.axvline(0, color=DARK, linewidth=0.7, zorder=1)
    ax.set_xlim(-0.18, 0.54)
    ax.set_ylim(-0.48, 7.15)
    ax.set_xlabel("Share of valid pairs")
    ax.set_xticks([-0.10, 0.0, 0.10, 0.20, 0.30])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{abs(value) * 100:.0f}%"))
    ax.tick_params(axis="y", left=False, labelleft=False)
    clean_axis(ax, "x")
    add_guides(ax)
    ax.axvline(0.325, color=GRID, linewidth=0.6, zorder=1)
    ax.text(0.435, 6.98, "net count\n[logical bound]", fontsize=5.2, color=MID, ha="center", va="bottom", linespacing=0.9)
    panel_label(ax, "(b)", -0.10)


def panel_c(ax: plt.Axes, weighted: pd.DataFrame) -> None:
    comparisons = ["packet_construction", "screenshot_availability", "judge_configuration"]
    labels = ["Packet", "Screenshots", "Judge"]
    centers = np.array([2.45, 1.45, 0.45])
    offsets = {"false_success": 0.20, "completed": 0.0, "combined": -0.20}
    colors = {"false_success": PURPLE, "completed": DARK, "combined": MID}
    markers = {"false_success": "o", "completed": "s", "combined": "D"}
    frame_labels = {"false_success": "FS", "completed": "Completed", "combined": "Combined"}
    for row_index, comparison in enumerate(comparisons):
        for frame_key in FRAME_ORDER:
            match = weighted[(weighted["comparison"] == comparison) & (weighted["frame_key"] == frame_key)]
            row = match.iloc[0]
            estimate = float(row["weighted_yes_change"])
            low = float(row["t95_low"])
            high = float(row["t95_high"])
            y_value = centers[row_index] + offsets[frame_key]
            ax.errorbar(
                estimate,
                y_value,
                xerr=np.array([[estimate - low], [high - estimate]]),
                fmt=markers[frame_key],
                markersize=4.3,
                markerfacecolor="white",
                markeredgewidth=0.95,
                color=colors[frame_key],
                ecolor=colors[frame_key],
                elinewidth=0.95,
                capsize=2.0,
                capthick=0.75,
                zorder=3,
            )
    ax.axvline(0, color=DARK, linewidth=0.7, linestyle=(0, (2, 2)), zorder=1)
    ax.set_xlim(-0.35, 0.35)
    ax.set_ylim(0.02, 2.88)
    ax.set_yticks(centers, labels)
    ax.xaxis.set_major_locator(MultipleLocator(0.20))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value * 100:+.0f}" if abs(value) > 1e-9 else "0"))
    ax.set_xlabel("Design-weighted change in YES rate (pp)")
    clean_axis(ax, "x")
    panel_label(ax, "(c)", -0.15)
    handles = [
        Line2D([0], [0], marker=markers[key], markersize=4.0, markerfacecolor="white", markeredgecolor=colors[key], color=colors[key], linestyle="None", label=frame_labels[key])
        for key in FRAME_ORDER
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 1.12), ncol=3, columnspacing=0.55, handlelength=0.8, handletextpad=0.25, fontsize=6.2)


def main() -> None:
    apply_style()
    comparisons = load_comparisons()
    weighted = load_weighted()
    y = np.array([6.7, 5.8, 4.9, 3.45, 2.55, 1.15, 0.0])
    fig = plt.figure(figsize=(6.84, 3.58))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.22, 1.03, 1.05], wspace=0.37)
    ax_rate = fig.add_subplot(grid[0, 0])
    ax_direction = fig.add_subplot(grid[0, 1], sharey=ax_rate)
    ax_weighted = fig.add_subplot(grid[0, 2])
    panel_a(ax_rate, comparisons, y)
    panel_b(ax_direction, comparisons, y)
    panel_c(ax_weighted, weighted)
    legend_handles = [
        Patch(facecolor=ORANGE, edgecolor=DARK, hatch="////", linewidth=0.4, label="out of YES"),
        Line2D([0], [0], marker="D", markersize=4.2, markerfacecolor="white", markeredgecolor=MID, linestyle="None", label="NO↔UNSURE"),
        Patch(facecolor=BLUE, edgecolor=DARK, linewidth=0.4, label="into YES"),
    ]
    ax_direction.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.52, 1.18), ncol=2, columnspacing=0.65, handlelength=1.05, handletextpad=0.25, fontsize=6.0)
    fig.subplots_adjust(left=0.235, right=0.992, bottom=0.20, top=0.84)
    save_figure(fig, "figure_rq2")


if __name__ == "__main__":
    main()
