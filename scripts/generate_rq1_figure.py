from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from plot_style import BLUE, DARK, LIGHT, MID, PURPLE, SKY, DATA_DIR, apply_style, clean_axis, panel_label, save_figure


GROUP_ORDER = ["trace_judged_false_success", "trace_judged_completed"]
GROUP_LABELS = {
    "trace_judged_false_success": "Trace-judged FS",
    "trace_judged_completed": "Trace-completed",
}
STRATUM_ORDER = ["both_checks_flag", "exactly_one_check_flags", "neither_check_flags", "trace_completed"]
STRATUM_LABELS = {
    "both_checks_flag": "Both checks flag",
    "exactly_one_check_flags": "Exactly one flags",
    "neither_check_flags": "Neither check flags",
    "trace_completed": "Trace-completed",
    "jointly_flagged": "Both checks flag",
    "singly_flagged": "Exactly one flags",
    "jointly_nonflagged": "Neither check flags",
    "reference_negative_comparison": "Trace-completed",
    "trace_judged_completed": "Trace-completed",
}


def require_columns(frame: pd.DataFrame, columns: set[str]) -> None:
    missing = columns.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")


def load_distribution() -> pd.DataFrame:
    frame = pd.read_csv(DATA_DIR / "rq1_alarm_distribution.csv")
    require_columns(frame, {"group", "alarm_count", "records", "total", "proportion"})
    frame = frame[frame["group"].isin(GROUP_ORDER)].copy()
    for group in GROUP_ORDER:
        rows = frame[frame["group"] == group].sort_values("alarm_count")
        if rows["alarm_count"].astype(int).tolist() != list(range(6)):
            raise ValueError(f"Unexpected alarm-count inventory for {group}")
        if int(rows["records"].sum()) != int(rows["total"].iloc[0]):
            raise ValueError(f"Alarm-count inventory does not close for {group}")
    return frame


def load_thresholds() -> pd.DataFrame:
    frame = pd.read_csv(DATA_DIR / "rq1_threshold_sensitivity.csv")
    require_columns(
        frame,
        {
            "threshold",
            "false_success_flagged",
            "completed_flagged",
            "false_success_missed_by_both_checks",
            "false_success_total",
            "completed_total",
        },
    )
    frame = frame.sort_values("threshold").reset_index(drop=True)
    if frame["threshold"].astype(int).tolist() != [1, 2, 3, 4, 5]:
        raise ValueError("Threshold inventory must contain one row for each threshold from one to five")
    return frame


def load_reader_support() -> pd.DataFrame:
    frame = pd.read_csv(DATA_DIR / "rq1_reader_support.csv")
    require_columns(frame, {"stratum", "both_readers_yes", "exactly_one_reader_yes", "neither_reader_yes", "total"})
    frame["display"] = frame["stratum"].map(STRATUM_LABELS)
    if frame["display"].isna().any():
        raise ValueError("Unexpected reader-support stratum")
    display_order = ["Both checks flag", "Exactly one flags", "Neither check flags", "Trace-completed"]
    frame["display"] = pd.Categorical(frame["display"], display_order, ordered=True)
    frame = frame.sort_values("display").reset_index(drop=True)
    totals = frame[["both_readers_yes", "exactly_one_reader_yes", "neither_reader_yes"]].sum(axis=1)
    if not np.array_equal(totals.astype(int), frame["total"].astype(int)):
        raise ValueError("Reader-support inventory does not close")
    return frame


def panel_a(ax: plt.Axes, distribution: pd.DataFrame) -> None:
    x = np.arange(6)
    width = 0.34
    designs = [
        ("trace_judged_false_success", PURPLE, "", -width / 2),
        ("trace_judged_completed", DARK, "///", width / 2),
    ]
    for group, color, hatch, offset in designs:
        rows = distribution[distribution["group"] == group].sort_values("alarm_count")
        counts = rows["records"].astype(int).to_numpy()
        total = int(rows["total"].iloc[0])
        shares = counts / total
        bars = ax.bar(
            x + offset,
            shares,
            width=width,
            color=color if group == "trace_judged_false_success" else "white",
            edgecolor=color,
            hatch=hatch,
            label=f"{GROUP_LABELS[group]} ($n={total}$)",
            zorder=3,
        )
        for index in (0, 5):
            bar = bars[index]
            ax.annotate(
                str(counts[index]),
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=6.8,
                color=color,
            )
    ax.axvline(2.5, color=MID, linewidth=0.75, linestyle=(0, (3, 2)), zorder=2)
    ax.text(2.43, 0.77, "3-of-5\nboundary", ha="right", va="top", fontsize=6.7, color=MID)
    ax.set_xlim(-0.55, 5.55)
    ax.set_ylim(0, 0.80)
    ax.set_xticks(x)
    ax.set_xlabel("Record-level alarm count")
    ax.set_ylabel("Within-group share")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, 0))
    ax.legend(loc="upper center", bbox_to_anchor=(0.52, 1.18), ncol=1, handlelength=1.5)
    clean_axis(ax, "y")
    panel_label(ax, "(a)", -0.18)


def panel_b(ax: plt.Axes, thresholds: pd.DataFrame) -> None:
    x = thresholds["threshold"].astype(int).to_numpy()
    series = [
        ("FS flagged", "false_success_flagged", "false_success_total", PURPLE, "o", "-"),
        ("Trace-completed flagged", "completed_flagged", "completed_total", DARK, "s", (0, (5, 2))),
        ("FS missed by both", "false_success_missed_by_both_checks", "false_success_total", SKY, "^", (0, (2, 2))),
    ]
    offsets = {"FS flagged": 0.0, "Trace-completed flagged": -0.010, "FS missed by both": 0.010}
    for label, count_column, total_column, color, marker, linestyle in series:
        shares = thresholds[count_column].astype(float).to_numpy() / thresholds[total_column].astype(float).to_numpy()
        ax.plot(x, shares, color=color, marker=marker, markerfacecolor="white", markeredgewidth=1.0, linestyle=linestyle, zorder=3)
        ax.text(4.86, shares[-1] + offsets[label], label, fontsize=6.7, color=color, ha="right", va="center")
    ax.axvline(3, color=MID, linewidth=0.75, linestyle=(0, (3, 2)), zorder=2)
    ax.text(3.06, 0.87, "3-of-5", fontsize=6.7, color=MID, ha="left", va="top")
    ax.set_xlim(0.75, 5.45)
    ax.set_ylim(0, 0.90)
    ax.set_xticks(x)
    ax.set_xlabel("Vote threshold ($t$-of-5)")
    ax.set_ylabel("Within-group share")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, 0))
    clean_axis(ax, "y")
    panel_label(ax, "(b)", -0.18)


def panel_c(ax: plt.Axes, readers: pd.DataFrame) -> None:
    y = np.arange(len(readers))
    totals = readers["total"].astype(int).to_numpy()
    parts = [
        ("both_readers_yes", "Both readers", BLUE, "", "white"),
        ("exactly_one_reader_yes", "One reader", SKY, "//", DARK),
        ("neither_reader_yes", "Neither reader", LIGHT, "..", DARK),
    ]
    left = np.zeros(len(readers), dtype=float)
    for column, label, color, hatch, text_color in parts:
        counts = readers[column].astype(int).to_numpy()
        shares = counts / totals
        bars = ax.barh(y, shares, left=left, color=color, edgecolor=DARK, linewidth=0.45, hatch=hatch, height=0.62, label=label, zorder=3)
        for index, (bar, count, share) in enumerate(zip(bars, counts, shares)):
            if share >= 0.075:
                ax.text(left[index] + share / 2, bar.get_y() + bar.get_height() / 2, str(count), ha="center", va="center", fontsize=6.8, color=text_color, zorder=4)
        left += shares
    for index, total in enumerate(totals):
        ax.text(1.015, index, f"$n={total}$", ha="left", va="center", fontsize=6.7, color=MID)
    ax.set_yticks(y, readers["display"].astype(str).tolist())
    ax.invert_yaxis()
    ax.set_xlim(0, 1.13)
    ax.set_xticks([0, 0.5, 1.0])
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, 0))
    ax.set_xlabel("Reader support within stratum")
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 1.17), ncol=3, handlelength=1.25, columnspacing=0.75, handletextpad=0.35, fontsize=6.4)
    clean_axis(ax, "x")
    panel_label(ax, "(c)", -0.33)


def main() -> None:
    apply_style()
    distribution = load_distribution()
    thresholds = load_thresholds()
    readers = load_reader_support()
    fig = plt.figure(figsize=(6.84, 3.10))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.02, 1.02, 1.25], wspace=0.46)
    axes = [fig.add_subplot(grid[0, index]) for index in range(3)]
    panel_a(axes[0], distribution)
    panel_b(axes[1], thresholds)
    panel_c(axes[2], readers)
    fig.subplots_adjust(left=0.072, right=0.988, bottom=0.195, top=0.81)
    save_figure(fig, "figure_rq1")


if __name__ == "__main__":
    main()
