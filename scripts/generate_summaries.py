from __future__ import annotations

import numpy as np
import pandas as pd

from plot_style import DATA_DIR, OUTPUT_DIR


SUMMARY_COLUMNS = ["analysis", "scope", "measure", "numerator", "denominator", "value", "lower", "upper"]


def item(analysis: str, scope: str, measure: str, numerator: float | None = None, denominator: float | None = None, value: float | None = None, lower: float | None = None, upper: float | None = None) -> dict[str, object]:
    return {
        "analysis": analysis,
        "scope": scope,
        "measure": measure,
        "numerator": numerator,
        "denominator": denominator,
        "value": value,
        "lower": lower,
        "upper": upper,
    }


def rq1_summary() -> pd.DataFrame:
    distribution = pd.read_csv(DATA_DIR / "rq1_alarm_distribution.csv")
    thresholds = pd.read_csv(DATA_DIR / "rq1_threshold_sensitivity.csv")
    parser = pd.read_csv(DATA_DIR / "rq1_parser_sensitivity.csv")
    readers = pd.read_csv(DATA_DIR / "rq1_reader_support.csv")
    additional = pd.read_csv(DATA_DIR / "rq1_additional_summaries.csv")
    rows: list[dict[str, object]] = []
    for group, subset in distribution.groupby("group", sort=False):
        total = int(subset["total"].iloc[0])
        for alarm_count, count in zip(subset["alarm_count"], subset["records"]):
            rows.append(item("rq1", str(group), f"alarm_count_{int(alarm_count)}", int(count), total, float(count) / total))
        extreme = int(subset[subset["alarm_count"].isin([0, 5])]["records"].sum())
        rows.append(item("rq1", str(group), "alarm_count_zero_or_five", extreme, total, extreme / total))
    threshold_three = thresholds[thresholds["threshold"] == 3].iloc[0]
    rows.extend(
        [
            item("rq1", "threshold_3", "false_success_unflagged", int(threshold_three["false_success_not_flagged"]), int(threshold_three["false_success_total"]), float(threshold_three["false_success_not_flagged"]) / float(threshold_three["false_success_total"])),
            item("rq1", "threshold_3", "completed_flagged", int(threshold_three["completed_flagged"]), int(threshold_three["completed_total"]), float(threshold_three["completed_flagged"]) / float(threshold_three["completed_total"])),
            item("rq1", "threshold_3", "false_success_missed_by_both_checks", int(threshold_three["false_success_missed_by_both_checks"]), int(threshold_three["false_success_total"]), float(threshold_three["false_success_missed_by_both_checks"]) / float(threshold_three["false_success_total"])),
        ]
    )
    for record in parser.itertuples(index=False):
        rows.extend(
            [
                item("rq1", str(record.analysis), "unflagged", int(record.unflagged_n), int(record.eligible_n), float(record.unflagged_proportion)),
                item("rq1", str(record.analysis), "zero_alarm_among_unflagged", int(record.zero_alarm_n), int(record.unflagged_n), float(record.zero_alarm_among_unflagged)),
                item("rq1", str(record.analysis), "at_most_one_among_unflagged", int(record.at_most_one_alarm_n), int(record.unflagged_n), float(record.at_most_one_among_unflagged)),
            ]
        )
    for record in readers.itertuples(index=False):
        rows.extend(
            [
                item("rq1", str(record.stratum), "both_readers_yes", int(record.both_readers_yes), int(record.total), float(record.both_readers_yes) / float(record.total)),
                item("rq1", str(record.stratum), "exactly_one_reader_yes", int(record.exactly_one_reader_yes), int(record.total), float(record.exactly_one_reader_yes) / float(record.total)),
                item("rq1", str(record.stratum), "neither_reader_yes", int(record.neither_reader_yes), int(record.total), float(record.neither_reader_yes) / float(record.total)),
            ]
        )
    for record in additional.itertuples(index=False):
        rows.append(
            item(
                "rq1",
                "additional_final_summary",
                str(record.metric),
                None if pd.isna(record.numerator) else float(record.numerator),
                None if pd.isna(record.denominator) else float(record.denominator),
                None if pd.isna(record.value) else float(record.value),
                None if pd.isna(record.min_value) else float(record.min_value),
                None if pd.isna(record.max_value) else float(record.max_value),
            )
        )
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def rq2_summary() -> pd.DataFrame:
    comparisons = pd.read_csv(DATA_DIR / "rq2_matched_comparisons.csv")
    weighted = pd.read_csv(DATA_DIR / "rq2_weighted_yes_changes.csv")
    coverage = pd.read_csv(DATA_DIR / "rq2_response_coverage.csv")
    alignment = pd.read_csv(DATA_DIR / "rq2_reader_alignment.csv")
    rows: list[dict[str, object]] = []
    for record in comparisons.itertuples(index=False):
        scope = f"{record.collection}:{record.comparison}"
        rows.extend(
            [
                item("rq2", scope, "verdict_category_changed", int(record.changed), int(record.valid_pairs), float(record.change_rate)),
                item("rq2", scope, "into_yes", int(record.into_yes), int(record.valid_pairs), float(record.into_yes) / float(record.valid_pairs)),
                item("rq2", scope, "out_of_yes", int(record.out_of_yes), int(record.valid_pairs), float(record.out_of_yes) / float(record.valid_pairs)),
                item("rq2", scope, "no_yes_boundary_change", int(record.no_yes_boundary_change), int(record.valid_pairs), float(record.no_yes_boundary_change) / float(record.valid_pairs)),
                item("rq2", scope, "net_yes_count", int(record.net_yes), int(record.scheduled_pairs), float(record.net_yes), int(record.logical_min), int(record.logical_max)),
            ]
        )
    for record in weighted.itertuples(index=False):
        rows.append(item("rq2", f"{record.comparison}:{record.frame}", "design_weighted_yes_change", None, int(record.frame_n), float(record.weighted_yes_change), float(record.t95_low), float(record.t95_high)))
    for record in coverage.itertuples(index=False):
        rows.append(item("rq2", f"{record.comparison}:{record.group}", "valid_pair_coverage", int(record.valid_pairs), int(record.scheduled_pairs), float(record.valid_pairs) / float(record.scheduled_pairs)))
    for record in alignment.itertuples(index=False):
        rows.append(item("rq2", str(record.comparison), "reader_aligned_binary_net_change", int(record.binary_net_change), None, float(record.binary_net_change)))
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def rq3_summary() -> pd.DataFrame:
    agreement = pd.read_csv(DATA_DIR / "rq3_reference_agreement.csv")
    switches = pd.read_csv(DATA_DIR / "rq3_state_b_switches.csv")
    transitions = pd.read_csv(DATA_DIR / "rq3_core_transitions.csv")
    coverage = pd.read_csv(DATA_DIR / "rq3_response_coverage.csv")
    rows: list[dict[str, object]] = []
    for record in agreement.itertuples(index=False):
        scope = f"{record.collection}:{record.judge}:{record.evidence}:{record.criterion}"
        rows.append(item("rq3", scope, "reference_agreement", int(record.agreeing), int(record.valid_determinate), float(record.agreement_rate)))
    for record in switches.itertuples(index=False):
        scope = f"{record.collection}:{record.judge}:{record.evidence}"
        conclusive = int(record.valid_pairs) - int(record.unsure_pairs)
        rows.append(item("rq3", scope, "required_state_b_switch", int(record.required_switches), conclusive, float(record.required_switches) / conclusive if conclusive else np.nan))
    for record in transitions.itertuples(index=False):
        scope = f"{record.collection}:{record.judge}:structured_visual_to_state_augmented"
        rows.extend(
            [
                item("rq3", scope, "remain_correct", int(record.remain_correct), int(record.scheduled_pairs), float(record.remain_correct) / float(record.scheduled_pairs)),
                item("rq3", scope, "corrected", int(record.corrected), int(record.scored_pairs), float(record.corrected) / float(record.scored_pairs)),
                item("rq3", scope, "regressed", int(record.regressed), int(record.scored_pairs), float(record.regressed) / float(record.scored_pairs)),
                item("rq3", scope, "remain_wrong", int(record.remain_wrong), int(record.scheduled_pairs), float(record.remain_wrong) / float(record.scheduled_pairs)),
                item("rq3", scope, "net_correction_count", int(record.net_correction), int(record.scheduled_pairs), float(record.net_correction), int(record.logical_min), int(record.logical_max)),
            ]
        )
    for record in coverage.itertuples(index=False):
        scope = f"{record.collection}:{record.judge}:{record.evidence}"
        rows.extend(
            [
                item("rq3", scope, "determinate_coverage", int(record.determinate), int(record.scheduled), float(record.determinate) / float(record.scheduled)),
                item("rq3", scope, "unsure_coverage", int(record.unsure), int(record.scheduled), float(record.unsure) / float(record.scheduled)),
                item("rq3", scope, "invalid_coverage", int(record.invalid), int(record.scheduled), float(record.invalid) / float(record.scheduled)),
            ]
        )
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rq1_summary().to_csv(OUTPUT_DIR / "rq1_summary.csv", index=False, float_format="%.12g")
    rq2_summary().to_csv(OUTPUT_DIR / "rq2_summary.csv", index=False, float_format="%.12g")
    rq3_summary().to_csv(OUTPUT_DIR / "rq3_summary.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
