
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


METRICS = {"class_acc": "Accuracy", "class_f1": "F1"}
FAMILY_SIZES = {"intra_subject": 10, "inter_subject": 10, "ablation": 4}


def load_subject_means(path):
    """Return one mean per subject and metric from a CSV or Excel export."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        scores = pd.read_csv(path, dtype={"Subject": "string"})
    elif suffix == ".xlsx":
        scores = pd.read_excel(path, dtype={"Subject": "string"})
    else:
        raise ValueError(f"{path}: expected a CSV or XLSX file")

    required = {"Subject", *METRICS}
    missing = required - set(scores.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}")
    scores["Subject"] = scores["Subject"].str.strip()
    if scores["Subject"].isna().any() or scores["Subject"].eq("").any():
        raise ValueError(f"{path}: missing Subject IDs")
    for metric in METRICS:
        scores[metric] = pd.to_numeric(scores[metric], errors="raise")
        if not np.isfinite(scores[metric].to_numpy(dtype=float)).all():
            raise ValueError(f"{path}: {metric} contains missing or nonfinite scores")
    return scores.groupby("Subject", sort=True)[list(METRICS)].mean()


def calculate_all_metrics_significance(
    file_dict, baseline_name="MAFINet", *, task, family, expected_subjects=None, output_csv=None,
):
    """Run paired t tests and separate BH corrections for Accuracy and F1."""
    if task not in {"MI", "MA", "WG"}:
        raise ValueError("task must be MI, MA, or WG")
    if family not in FAMILY_SIZES:
        raise ValueError(f"family must be one of {', '.join(FAMILY_SIZES)}")
    if baseline_name not in file_dict:
        raise ValueError(f"Missing reference model: {baseline_name}")
    expected_comparisons = FAMILY_SIZES[family]
    if len(file_dict) - 1 != expected_comparisons:
        raise ValueError(f"{family}: expected {expected_comparisons} comparisons")

    subject_means = {
        model_name: load_subject_means(path) for model_name, path in file_dict.items()
    }
    reference = subject_means[baseline_name]
    n_subjects = len(reference)
    if n_subjects < 2 or (expected_subjects is not None and n_subjects != expected_subjects):
        raise ValueError(f"{task}/{family}: unexpected number of participants: {n_subjects}")
    for method, scores in subject_means.items():
        if not scores.index.equals(reference.index):
            missing = reference.index.difference(scores.index).tolist()
            extra = scores.index.difference(reference.index).tolist()
            raise ValueError(f"{method}: Subject IDs differ from {baseline_name} (missing={missing}, extra={extra})")

    rows = []
    for metric, metric_name in METRICS.items():
        comparisons = []
        for method, scores in subject_means.items():
            if method == baseline_name:
                continue
            test = stats.ttest_rel(scores[metric], reference[metric], alternative="two-sided")
            if not np.isfinite(test.statistic) or not np.isfinite(test.pvalue):
                raise ValueError(f"{task}/{family}/{metric_name}/{method}: paired t test is undefined")
            comparisons.append((method, test.statistic, test.pvalue))

        adjusted = stats.false_discovery_control([row[2] for row in comparisons], method="bh")
        for (method, t_stat, p_raw), p_adjusted in zip(comparisons, adjusted):
            significance = "**" if p_adjusted < 0.01 else "*" if p_adjusted < 0.05 else ""
            table_significance = "*" if family == "ablation" and significance else significance
            rows.append({
                "family": family, "task": task, "metric": metric_name,
                "reference": baseline_name, "comparison": method, "n_pairs": n_subjects,
                "t_statistic": t_stat, "p_raw": p_raw, "p_adjusted": p_adjusted,
                "significance": significance, "table_significance": table_significance,
            })

    results = pd.DataFrame(rows)
    if output_csv is not None:
        results.to_csv(output_csv, index=False, encoding="utf-8-sig")
    return results
