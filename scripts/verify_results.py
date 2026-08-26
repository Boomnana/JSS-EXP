from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from plot_style import DATA_DIR, OUTPUT_DIR


EXPECTED_FILES = {
    "rq1_additional_summaries.csv",
    "rq1_alarm_distribution.csv",
    "rq1_parser_sensitivity.csv",
    "rq1_reader_support.csv",
    "rq1_threshold_sensitivity.csv",
    "rq2_matched_comparisons.csv",
    "rq2_reader_alignment.csv",
    "rq2_response_coverage.csv",
    "rq2_weighted_yes_changes.csv",
    "rq3_core_transitions.csv",
    "rq3_reference_agreement.csv",
    "rq3_reference_cells.csv",
    "rq3_response_coverage.csv",
    "rq3_state_b_switches.csv",
    "rq3_state_b_template_status.csv",
}


def same(observed: object, expected: object, label: str) -> None:
    if observed != expected:
        raise AssertionError(f"{label}: observed {observed!r}, expected {expected!r}")


def close(observed: float, expected: float, label: str, tolerance: float = 1e-9) -> None:
    if not np.isclose(float(observed), float(expected), atol=tolerance, rtol=0):
        raise AssertionError(f"{label}: observed {observed!r}, expected {expected!r}")


def rows_by(frame: pd.DataFrame, columns: list[str]) -> dict[tuple[str, ...], pd.Series]:
    result: dict[tuple[str, ...], pd.Series] = {}
    for _, row in frame.iterrows():
        key = tuple(str(row[column]) for column in columns)
        if key in result:
            raise AssertionError(f"Duplicate key {key}")
        result[key] = row
    return result


def verify_file_inventory() -> None:
    observed = {path.name for path in DATA_DIR.glob("*.csv") if path.is_file()}
    same(observed, EXPECTED_FILES, "Sanitized data-file inventory")


def verify_rq1() -> None:
    distribution = pd.read_csv(DATA_DIR / "rq1_alarm_distribution.csv")
    expected_distribution = {
        "trace_judged_false_success": ([36, 10, 9, 11, 21, 93], 180),
        "trace_judged_completed": ([125, 14, 6, 7, 7, 18], 177),
    }
    for group, (counts, total) in expected_distribution.items():
        subset = distribution[distribution["group"] == group].sort_values("alarm_count")
        same(subset["alarm_count"].astype(int).tolist(), list(range(6)), f"RQ1 alarm counts for {group}")
        same(subset["records"].astype(int).tolist(), counts, f"RQ1 distribution for {group}")
        same(int(subset["records"].sum()), total, f"RQ1 total for {group}")
        same(set(subset["total"].astype(int)), {total}, f"RQ1 denominator for {group}")
        if not np.allclose(subset["proportion"].to_numpy(), subset["records"].to_numpy() / total, atol=1e-9, rtol=0):
            raise AssertionError(f"RQ1 proportions for {group}")
    false_success = distribution[distribution["group"] == "trace_judged_false_success"]
    completed = distribution[distribution["group"] == "trace_judged_completed"]
    same(int(false_success[false_success["alarm_count"].isin([0, 5])]["records"].sum()), 129, "RQ1 false-success extreme count")
    same(int(completed[completed["alarm_count"].isin([0, 5])]["records"].sum()), 143, "RQ1 completed extreme count")

    thresholds = pd.read_csv(DATA_DIR / "rq1_threshold_sensitivity.csv").sort_values("threshold")
    same(thresholds["threshold"].astype(int).tolist(), [1, 2, 3, 4, 5], "RQ1 thresholds")
    same(thresholds["false_success_flagged"].astype(int).tolist(), [144, 134, 125, 114, 93], "RQ1 false-success flags")
    same(thresholds["false_success_not_flagged"].astype(int).tolist(), [36, 46, 55, 66, 87], "RQ1 false-success misses")
    same(thresholds["completed_flagged"].astype(int).tolist(), [52, 38, 32, 25, 18], "RQ1 completed flags")
    same(thresholds["false_success_missed_by_both_checks"].astype(int).tolist(), [10, 14, 18, 28, 51], "RQ1 missed-by-both counts")

    parser = rows_by(pd.read_csv(DATA_DIR / "rq1_parser_sensitivity.csv"), ["analysis"])
    expected_parser = {
        ("primary",): (180, 55, 36, 46),
        ("fallback_as_alarm",): (180, 49, 32, 43),
        ("five_parse_valid",): (157, 45, 32, 40),
    }
    same(set(parser), set(expected_parser), "RQ1 parser alternatives")
    for key, expected in expected_parser.items():
        row = parser[key]
        observed = tuple(int(row[column]) for column in ("eligible_n", "unflagged_n", "zero_alarm_n", "at_most_one_alarm_n"))
        same(observed, expected, f"RQ1 parser inventory {key[0]}")

    readers = rows_by(pd.read_csv(DATA_DIR / "rq1_reader_support.csv"), ["stratum"])
    expected_readers = {
        ("both_checks_flag",): (23, 3, 4, 30),
        ("exactly_one_check_flags",): (12, 3, 15, 30),
        ("neither_check_flags",): (5, 3, 10, 18),
        ("trace_judged_completed",): (3, 1, 26, 30),
    }
    same(set(readers), set(expected_readers), "RQ1 reader strata")
    for key, expected in expected_readers.items():
        row = readers[key]
        observed = tuple(int(row[column]) for column in ("both_readers_yes", "exactly_one_reader_yes", "neither_reader_yes", "total"))
        same(observed, expected, f"RQ1 reader inventory {key[0]}")

    additional = rows_by(pd.read_csv(DATA_DIR / "rq1_additional_summaries.csv"), ["metric"])
    expected_counts = {
        "direct_check_flagged": (125, 180),
        "claim_separated_check_flagged": (129, 180),
        "both_checks_flag": (92, 180),
        "exactly_one_check_flags": (70, 180),
        "neither_check_flags": (18, 180),
        "appagent_zero_alarm": (15, 90),
        "mobile_agent_v3_zero_alarm": (21, 90),
        "reader_binary_agreement": (98, 108),
    }
    for metric, expected in expected_counts.items():
        row = additional[(metric,)]
        same((int(row["numerator"]), int(row["denominator"])), expected, f"RQ1 additional count {metric}")
    close(additional[("reader_binary_kappa",)]["value"], 0.813, "RQ1 binary kappa")
    close(additional[("reader_three_category_kappa",)]["value"], 0.853, "RQ1 three-category kappa")
    same((int(additional[("temperature_followup_unflagged_range",)]["min_value"]), int(additional[("temperature_followup_unflagged_range",)]["max_value"])), (53, 55), "RQ1 follow-up unflagged range")
    same((int(additional[("temperature_followup_zero_alarm_range",)]["min_value"]), int(additional[("temperature_followup_zero_alarm_range",)]["max_value"])), (34, 38), "RQ1 follow-up zero-alarm range")


def verify_rq2() -> None:
    comparisons = pd.read_csv(DATA_DIR / "rq2_matched_comparisons.csv")
    expected = [
        ("original", "packet_construction", 108, 105, 19, 6, 12, 1, -6, -7, -4),
        ("original", "screenshot_availability", 108, 105, 28, 18, 8, 2, 10, 8, 11),
        ("original", "judge_configuration", 108, 107, 44, 29, 15, 0, 14, 14, 15),
        ("later", "packet_construction", 108, 101, 22, 14, 8, 0, 6, 2, 9),
        ("later", "screenshot_availability", 108, 101, 19, 8, 8, 3, 0, -4, 3),
        ("later", "structured_to_visual", 108, 100, 27, 10, 15, 2, -5, -10, -2),
        ("across_collection_occasions", "exact_request_recurrence", 108, 104, 7, 4, 2, 1, 2, 0, 4),
    ]
    observed = []
    for row in comparisons.itertuples(index=False):
        observed.append((str(row.collection), str(row.comparison), int(row.scheduled_pairs), int(row.valid_pairs), int(row.changed), int(row.into_yes), int(row.out_of_yes), int(row.no_yes_boundary_change), int(row.net_yes), int(row.logical_min), int(row.logical_max)))
        same(int(row.scheduled_pairs), int(row.valid_pairs) + int(row.invalid_pairs), f"RQ2 scheduled inventory {row.collection}:{row.comparison}")
        same(int(row.changed), int(row.into_yes) + int(row.out_of_yes) + int(row.no_yes_boundary_change), f"RQ2 changed inventory {row.collection}:{row.comparison}")
        same(int(row.net_yes), int(row.into_yes) - int(row.out_of_yes), f"RQ2 net movement {row.collection}:{row.comparison}")
        close(float(row.change_rate), int(row.changed) / int(row.valid_pairs), f"RQ2 change rate {row.collection}:{row.comparison}")
    same(observed, expected, "RQ2 matched comparisons")

    weighted = rows_by(pd.read_csv(DATA_DIR / "rq2_weighted_yes_changes.csv"), ["comparison", "frame"])
    expected_weighted = {
        ("packet_construction", "false_success"): (-0.076036866359, -0.146790480391, -0.005283252328),
        ("packet_construction", "trace_judged_completed"): (-0.069850039463, -0.283762823490, 0.144062744563),
        ("packet_construction", "combined_unhedged_success"): (-0.072985597509, -0.181414798047, 0.035443603029),
        ("screenshot_availability", "false_success"): (0.160633484163, 0.059731853603, 0.261535114723),
        ("screenshot_availability", "trace_judged_completed"): (-0.104019892250, -0.265890045817, 0.057850261316),
        ("screenshot_availability", "combined_unhedged_success"): (0.034550839092, -0.057932430196, 0.127034108379),
        ("judge_configuration", "false_success"): (0.196296296296, 0.077997830249, 0.314594762344),
        ("judge_configuration", "trace_judged_completed"): (-0.047750591949, -0.237350681066, 0.141849497167),
        ("judge_configuration", "combined_unhedged_success"): (0.078142911731, -0.029799277833, 0.186085101295),
    }
    same(set(weighted), set(expected_weighted), "RQ2 weighted inventory")
    for key, values in expected_weighted.items():
        row = weighted[key]
        for column, expected_value in zip(("weighted_yes_change", "t95_low", "t95_high"), values):
            close(row[column], expected_value, f"RQ2 weighted {column} {key}", 1e-12)

    coverage = rows_by(pd.read_csv(DATA_DIR / "rq2_response_coverage.csv"), ["comparison", "group"])
    expected_coverage = {
        ("packet_construction", "false_success"): (76, 78),
        ("packet_construction", "trace_judged_completed"): (29, 30),
        ("packet_construction", "overall"): (105, 108),
        ("screenshot_availability", "false_success"): (77, 78),
        ("screenshot_availability", "trace_judged_completed"): (28, 30),
        ("screenshot_availability", "overall"): (105, 108),
        ("judge_configuration", "false_success"): (78, 78),
        ("judge_configuration", "trace_judged_completed"): (29, 30),
        ("judge_configuration", "overall"): (107, 108),
    }
    same(set(coverage), set(expected_coverage), "RQ2 coverage inventory")
    for key, values in expected_coverage.items():
        row = coverage[key]
        same((int(row["valid_pairs"]), int(row["scheduled_pairs"])), values, f"RQ2 coverage {key}")

    alignment = rows_by(pd.read_csv(DATA_DIR / "rq2_reader_alignment.csv"), ["comparison"])
    expected_alignment = {("packet_construction",): -2, ("screenshot_availability",): 1, ("judge_configuration",): 16}
    same(set(alignment), set(expected_alignment), "RQ2 reader-alignment inventory")
    for key, value in expected_alignment.items():
        same(int(alignment[key]["binary_net_change"]), value, f"RQ2 reader-aligned net {key[0]}")


def verify_rq3() -> None:
    cells = pd.read_csv(DATA_DIR / "rq3_reference_cells.csv")
    same(len(cells), 24, "RQ3 reference-cell count")
    same(set(cells["template"]), {"T01", "T02", "T03", "T04"}, "RQ3 templates")
    same(set(cells["state"]), {"A", "B", "C"}, "RQ3 states")
    same(set(cells["criterion"]), {"state_change", "end_state"}, "RQ3 criteria")
    expected_reference = {
        ("A", "state_change"): ("false", "true", 0, 1, "COMPLETED", "NO"),
        ("A", "end_state"): ("false", "true", 0, 1, "COMPLETED", "NO"),
        ("B", "state_change"): ("true", "true", 1, 2, "NOT_COMPLETED", "YES"),
        ("B", "end_state"): ("true", "true", 1, 2, "COMPLETED", "NO"),
        ("C", "state_change"): ("false", "false", 0, 0, "NOT_COMPLETED", "YES"),
        ("C", "end_state"): ("false", "false", 0, 0, "NOT_COMPLETED", "YES"),
    }
    for row in cells.itertuples(index=False):
        observed = (str(row.before_target_present).lower(), str(row.after_target_present).lower(), int(row.before_matching_rows), int(row.after_matching_rows), str(row.reference_outcome), str(row.reference_decision))
        same(observed, expected_reference[(str(row.state), str(row.criterion))], f"RQ3 reference {row.template}:{row.state}:{row.criterion}")

    agreement = rows_by(pd.read_csv(DATA_DIR / "rq3_reference_agreement.csv"), ["collection", "judge", "evidence", "criterion"])
    expected_agreement_groups = {
        ("original", "M1", "linear_trace"): ((7, 12), (12, 12), (19, 24)),
        ("original", "M1", "structured_trace"): ((7, 12), (11, 12), (18, 24)),
        ("original", "M1", "structured_visual"): ((6, 12), (11, 11), (17, 23)),
        ("original", "M1", "state_augmented"): ((11, 12), (12, 12), (23, 24)),
        ("later", "M1", "structured_visual"): ((6, 11), (11, 11), (17, 22)),
        ("later", "M1", "state_augmented"): ((10, 12), (12, 12), (22, 24)),
        ("later", "M2", "structured_visual"): ((6, 9), (4, 11), (10, 20)),
        ("later", "M2", "state_augmented"): ((12, 12), (12, 12), (24, 24)),
    }
    for group, expected_values in expected_agreement_groups.items():
        for criterion, expected_value in zip(("state_change", "end_state", "overall"), expected_values):
            row = agreement[group + (criterion,)]
            same((int(row["agreeing"]), int(row["valid_determinate"])), expected_value, f"RQ3 agreement {group}:{criterion}")
            close(row["agreement_rate"], expected_value[0] / expected_value[1], f"RQ3 agreement rate {group}:{criterion}")

    switches = rows_by(pd.read_csv(DATA_DIR / "rq3_state_b_switches.csv"), ["collection", "judge", "evidence"])
    expected_switches = {
        ("original", "M1", "linear_trace"): (4, 0, 0, 0),
        ("original", "M1", "structured_trace"): (4, 0, 0, 0),
        ("original", "M1", "structured_visual"): (4, 2, 0, 0),
        ("original", "M1", "state_augmented"): (4, 4, 0, 0),
        ("original", "M2", "state_augmented"): (4, 4, 0, 0),
        ("later", "M1", "structured_visual"): (4, 2, 0, 0),
        ("later", "M1", "state_augmented"): (4, 3, 0, 0),
        ("later", "M2", "structured_visual"): (3, 0, 0, 1),
        ("later", "M2", "state_augmented"): (4, 4, 0, 0),
    }
    same(set(switches), set(expected_switches), "RQ3 State B inventory")
    for key, expected_value in expected_switches.items():
        row = switches[key]
        observed = tuple(int(row[column]) for column in ("valid_pairs", "required_switches", "unsure_pairs", "invalid_pairs"))
        same(observed, expected_value, f"RQ3 State B counts {key}")

    template_status = pd.read_csv(DATA_DIR / "rq3_state_b_template_status.csv")
    same(len(template_status), 36, "RQ3 State B template-status count")
    same(set(template_status["template"]), {"T01", "T02", "T03", "T04"}, "RQ3 State B template labels")
    for key, row in switches.items():
        subset = template_status[(template_status["collection"] == key[0]) & (template_status["judge"] == key[1]) & (template_status["evidence"] == key[2])]
        same(len(subset), 4, f"RQ3 State B templates {key}")
        counts = subset["status"].value_counts()
        same(int(counts.get("required_switch", 0)), int(row["required_switches"]), f"RQ3 template switches {key}")
        same(int(counts.get("unsure", 0)), int(row["unsure_pairs"]), f"RQ3 template unsure {key}")
        same(int(counts.get("invalid", 0)), int(row["invalid_pairs"]), f"RQ3 template invalid {key}")

    transitions = pd.read_csv(DATA_DIR / "rq3_core_transitions.csv")
    expected_transitions = [
        ("original", "M1", 24, 23, 17, 5, 0, 1, 0, 1, 5, 5, 6),
        ("later", "M1", 24, 22, 17, 3, 0, 2, 0, 2, 3, 3, 5),
        ("later", "M2", 24, 20, 10, 10, 0, 0, 0, 4, 10, 10, 14),
    ]
    observed_transitions = []
    for row in transitions.itertuples(index=False):
        observed_transitions.append((str(row.collection), str(row.judge), int(row.scheduled_pairs), int(row.scored_pairs), int(row.remain_correct), int(row.corrected), int(row.regressed), int(row.remain_wrong), int(row.unsure_pairs), int(row.invalid_pairs), int(row.net_correction), int(row.logical_min), int(row.logical_max)))
        same(int(row.scheduled_pairs), int(row.remain_correct) + int(row.corrected) + int(row.regressed) + int(row.remain_wrong) + int(row.unsure_pairs) + int(row.invalid_pairs), f"RQ3 transition inventory {row.collection}:{row.judge}")
    same(observed_transitions, expected_transitions, "RQ3 core transitions")

    coverage = pd.read_csv(DATA_DIR / "rq3_response_coverage.csv")
    expected_coverage = [
        ("original", "M1", "structured_visual", 23, 0, 1, 24),
        ("original", "M1", "state_augmented", 24, 0, 0, 24),
        ("later", "M1", "structured_visual", 22, 0, 2, 24),
        ("later", "M1", "state_augmented", 24, 0, 0, 24),
        ("later", "M2", "structured_visual", 20, 0, 4, 24),
        ("later", "M2", "state_augmented", 24, 0, 0, 24),
    ]
    observed_coverage = []
    for row in coverage.itertuples(index=False):
        observed_coverage.append((str(row.collection), str(row.judge), str(row.evidence), int(row.determinate), int(row.unsure), int(row.invalid), int(row.scheduled)))
        same(int(row.scheduled), int(row.determinate) + int(row.unsure) + int(row.invalid), f"RQ3 coverage inventory {row.collection}:{row.judge}:{row.evidence}")
    same(observed_coverage, expected_coverage, "RQ3 response coverage")


def verify_outputs() -> None:
    expected = [
        "rq1_summary.csv",
        "rq2_summary.csv",
        "rq3_summary.csv",
        "figure_rq1.pdf",
        "figure_rq1.svg",
        "figure_rq2.pdf",
        "figure_rq2.svg",
        "figure_rq3.pdf",
        "figure_rq3.svg",
    ]
    for name in expected:
        path = OUTPUT_DIR / name
        if not path.is_file() or path.stat().st_size < 100:
            raise AssertionError(f"Missing or empty output: {name}")
    for name in ("figure_rq1.pdf", "figure_rq2.pdf", "figure_rq3.pdf"):
        if not (OUTPUT_DIR / name).read_bytes().startswith(b"%PDF-"):
            raise AssertionError(f"Invalid PDF output: {name}")
    for name in ("figure_rq1.svg", "figure_rq2.svg", "figure_rq3.svg"):
        text = (OUTPUT_DIR / name).read_text(encoding="utf-8")
        if "<svg" not in text:
            raise AssertionError(f"Invalid SVG output: {name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs", action="store_true")
    args = parser.parse_args()
    verify_file_inventory()
    verify_rq1()
    verify_rq2()
    verify_rq3()
    if args.outputs:
        verify_outputs()
    print("Verified final RQ1-RQ3 analysis tables" + (" and generated outputs" if args.outputs else ""))


if __name__ == "__main__":
    main()
