#!/usr/bin/env python3
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean, stdev

from scipy import stats


REQUIRED_COLUMNS = {"family", "task", "metric", "method", "subject_id", "score"}
FAMILIES = {"intra_subject", "inter_subject", "ablation"}
MODEL_FILE_METRICS = {
    "class_acc": "Accuracy",
    "class_f1": "F1",
    "class_precision": "Precision",
    "class_recall": "Recall",
}


def read_scores(path, scale):
    """Return scores keyed by family, task, metric, method, and evaluation."""
    groups = {}
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        columns = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - columns
        if missing:
            raise ValueError(f"Missing input columns: {', '.join(sorted(missing))}")
        for raw_row in reader:
            row = {name: (raw_row[name] or "").strip() for name in columns}
            if not all(row[name] for name in REQUIRED_COLUMNS):
                raise ValueError(f"Line {reader.line_num}: a required value is empty")
            family = row["family"]
            if family not in FAMILIES:
                raise ValueError(f"Line {reader.line_num}: unknown family {family!r}")
            try:
                score = float(row["score"])
            except ValueError as exc:
                raise ValueError(f"Line {reader.line_num}: score must be numeric") from exc
            if not math.isfinite(score) or not 0 <= score <= scale:
                raise ValueError(f"Line {reader.line_num}: score must be in [0, {scale:g}]")
            group = (family, row["task"], row["metric"])
            evaluation = (row["subject_id"], row.get("seed", ""), row.get("fold", ""))
            method_scores = groups.setdefault(group, {}).setdefault(row["method"], {})
            if evaluation in method_scores:
                raise ValueError(
                    f"Line {reader.line_num}: duplicate score for {group}, "
                    f"{row['method']}, {evaluation}"
                )
            method_scores[evaluation] = score * (100 / scale)
    if not groups:
        raise ValueError("The input CSV contains no scores")
    return groups


def participant_means(scores):
    folds_by_seed = defaultdict(list)
    for (subject, seed, _fold), score in scores.items():
        folds_by_seed[(subject, seed)].append(score)

    seeds_by_participant = defaultdict(list)
    for (subject, _seed), fold_scores in folds_by_seed.items():
        seeds_by_participant[subject].append(fmean(fold_scores))
    return {subject: fmean(seed_scores) for subject, seed_scores in seeds_by_participant.items()}


def paired_summary(reference, comparison, label):
    subjects = sorted(reference)
    n = len(subjects)
    if n < 2:
        raise ValueError(f"{label}: at least two paired participants are required")
    ref_scores = [reference[subject] for subject in subjects]
    cmp_scores = [comparison[subject] for subject in subjects]
    differences = [ref - cmp for ref, cmp in zip(ref_scores, cmp_scores)]
    difference_sd = stdev(differences)
    if difference_sd == 0:
        raise ValueError(f"{label}: paired differences have zero standard deviation")

    t_result = stats.ttest_rel(ref_scores, cmp_scores, alternative="two-sided")
    if not math.isfinite(t_result.statistic) or not math.isfinite(t_result.pvalue):
        raise ValueError(f"{label}: the paired t-test returned a non-finite result")

    mean_difference = fmean(differences)
    ci_multiplier = stats.t.ppf(0.975, df=n - 1) / math.sqrt(n)
    difference_margin = difference_sd * ci_multiplier
    ref_mean, ref_sd = fmean(ref_scores), stdev(ref_scores)
    cmp_mean, cmp_sd = fmean(cmp_scores), stdev(cmp_scores)
    return {
        "n_pairs": n,
        "reference_mean_pct": ref_mean,
        "reference_sd_pct": ref_sd,
        "reference_ci95_low_pct": ref_mean - ref_sd * ci_multiplier,
        "reference_ci95_high_pct": ref_mean + ref_sd * ci_multiplier,
        "comparison_mean_pct": cmp_mean,
        "comparison_sd_pct": cmp_sd,
        "comparison_ci95_low_pct": cmp_mean - cmp_sd * ci_multiplier,
        "comparison_ci95_high_pct": cmp_mean + cmp_sd * ci_multiplier,
        "mean_difference_pp": mean_difference,
        "difference_ci95_low_pp": mean_difference - difference_margin,
        "difference_ci95_high_pp": mean_difference + difference_margin,
        "cohens_dz": mean_difference / difference_sd,
        "t_statistic": t_result.statistic,
        "df": n - 1,
        "p_raw": t_result.pvalue,
    }


def analyze(groups, reference_name):
    results = []
    for (family, task, metric), methods in sorted(groups.items()):
        label = f"{family}/{task}/{metric}"
        if reference_name not in methods or len(methods) < 2:
            raise ValueError(f"{label}: include {reference_name!r} and a comparison method")
        ref_scores = methods[reference_name]
        ref_participants = participant_means(ref_scores)
        for method, scores in sorted(methods.items()):
            if method == reference_name:
                continue
            if ref_scores.keys() != scores.keys():
                missing = sorted(ref_scores.keys() - scores.keys())
                extra = sorted(scores.keys() - ref_scores.keys())
                raise ValueError(
                    f"{label}/{method}: participant/seed/fold keys differ from the reference "
                    f"(missing examples: {missing[:3]}, extra examples: {extra[:3]})"
                )
            summary = paired_summary(ref_participants, participant_means(scores), f"{label}/{method}")
            results.append(
                {
                    "family": family,
                    "task": task,
                    "metric": metric,
                    "reference": reference_name,
                    "comparison": method,
                    **summary,
                }
            )
    return results


def analyze_model_files(
    file_dict, *, task, family, score_scale, reference_name="MAFINet",
    expected_subjects=None, metrics=("class_acc", "class_f1"), output_csv=None,
):
    """Run the paired analysis on one wide CSV or XLSX result file per model."""
    from bh_from_model_files import load_subject_means

    if task not in {"MI", "MA", "WG"} or family not in FAMILIES:
        raise ValueError("Use task MI, MA, or WG and family intra_subject, inter_subject, or ablation")
    scales = {"fraction": 1, "percent": 100}
    if score_scale not in scales:
        raise ValueError("score_scale must be fraction (0–1) or percent (0–100)")
    metrics = tuple(metrics)
    if not metrics or len(set(metrics)) != len(metrics) or set(metrics) - MODEL_FILE_METRICS.keys():
        raise ValueError(f"Choose distinct metrics from {', '.join(MODEL_FILE_METRICS)}")
    if reference_name not in file_dict or len(file_dict) < 2:
        raise ValueError(f"Include {reference_name!r} and at least one comparison method")
    if output_csv is not None and Path(output_csv).resolve() in {
        Path(path).resolve() for path in file_dict.values()
    }:
        raise ValueError("The output CSV must differ from the input result files")

    scale = scales[score_scale]
    groups = {(family, task, MODEL_FILE_METRICS[metric]): {} for metric in metrics}
    for method, path in file_dict.items():
        means = load_subject_means(path, metrics, score_max=scale)
        if expected_subjects is not None and len(means) != expected_subjects:
            raise ValueError(f"{method}: expected {expected_subjects} subjects, got {len(means)}")
        for metric in metrics:
            groups[family, task, MODEL_FILE_METRICS[metric]][method] = {
                (subject, "", ""): score * (100 / scale)
                for subject, score in means[metric].items()
            }

    rows = analyze(groups, reference_name)
    if output_csv is not None:
        with Path(output_csv).open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="CSV of participant-level or fold-level scores")
    parser.add_argument("output", type=Path, help="CSV of unadjusted paired statistics")
    parser.add_argument("--reference", default="MAFINet", help="Reference method name in the CSV")
    parser.add_argument(
        "--score-scale",
        choices=("percent", "fraction"),
        default="percent",
        help="Input scores are on 0–100 (percent) or 0–1 (fraction)",
    )
    args = parser.parse_args()
    scale = 100 if args.score_scale == "percent" else 1
    try:
        if args.input.resolve() == args.output.resolve():
            raise ValueError("Input and output must be different files")
        rows = analyze(read_scores(args.input, scale), args.reference)
        with args.output.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Wrote {len(rows)} paired comparisons to {args.output}")


if __name__ == "__main__":
    main()
