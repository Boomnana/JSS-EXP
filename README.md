# Analysis-level reproduction package

This package reproduces the final paper-facing summaries and figures for RQ1--RQ3 from deidentified aggregate tables. It does not rerun hosted-model calls and is not a release of the original execution corpus.

The package contains only paper-facing aggregate counts, fixed-template reference cells, final analysis scripts, and a numerical verifier.

## Contents

- `data/`: sanitized aggregate tables used by the final manuscript.
- `scripts/generate_summaries.py`: writes compact RQ1--RQ3 numerical summaries.
- `scripts/generate_rq1_figure.py`: reproduces the three-panel RQ1 figure.
- `scripts/generate_rq2_figure.py`: reproduces the three-panel RQ2 figure.
- `scripts/generate_rq3_figure.py`: reproduces the three-panel RQ3 figure.
- `scripts/verify_results.py`: checks the paper-facing numerical invariants.
- `scripts/reproduce_all.py`: runs the verifier and all generators.

## Reproduction

Use Python 3.10 or later in the package root.

```text
python -m pip install -r requirements.txt
python scripts/reproduce_all.py
```

The command creates `outputs/` locally. The generated files are intentionally absent from this clean archive.

Expected outputs are:

- `outputs/rq1_summary.csv`
- `outputs/rq2_summary.csv`
- `outputs/rq3_summary.csv`
- `outputs/figure_rq1.pdf` and `outputs/figure_rq1.svg`
- `outputs/figure_rq2.pdf` and `outputs/figure_rq2.svg`
- `outputs/figure_rq3.pdf` and `outputs/figure_rq3.svg`

## Scope of the three analyses

RQ1 summarizes the zero-to-five alarm-count distribution, threshold sensitivity, parser sensitivity, and blinded-reader support. RQ2 summarizes matched verdict changes, movement across the `YES` boundary, logical bounds for incomplete pairs, and design-weighted changes in `YES` rates. RQ3 summarizes criterion-derived reference agreement, required State B criterion switches, structured-visual to state-augmented reference-scored transitions, and response coverage.

The tables describe the fixed archival frame and the fixed controlled templates analyzed in the manuscript. They are not raw observations and do not support alternative record-level analyses or new model calls.
