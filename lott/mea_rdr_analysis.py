"""Reference-only query diagnostics for the controlled RDR ablation study.

Labels are used solely for diagnostic measurement. No scores are fitted or
re-oriented here. Individual-query rates are not window detection rates.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

from .mea import write_csv, write_json
from .mea_detector import RDR_NAMES

SCALES = ("raw", "official_standardized", "paper_standardized")
QUANTILES = (("q01", 0.01), ("q05", 0.05), ("q25", 0.25), ("median", 0.50),
             ("q75", 0.75), ("q95", 0.95), ("q99", 0.99))


def _number(value):
    return float(value) if np.isfinite(value) else None


def _invalid(values):
    if not len(values):
        return "empty score pool"
    if not np.isfinite(values).all():
        return "non-finite scores"
    return None


def describe(values):
    """Keep counts even if a numerical diagnostic is unavailable."""
    values = np.asarray(values, dtype=float)
    reason = _invalid(values)
    result = {"count": len(values), "finite_count": int(np.isfinite(values).sum()),
              "reason": reason}
    keys = ("mean", "std", "minimum", "maximum", *(key for key, _ in QUANTILES))
    if reason:
        return {**result, **dict.fromkeys(keys)}
    with np.errstate(over="ignore", invalid="ignore"):
        result.update(mean=_number(values.mean()), std=_number(values.std(ddof=0)),
                      minimum=float(values.min()), maximum=float(values.max()))
        result.update({key: _number(np.quantile(values, q)) for key, q in QUANTILES})
    if any(result[key] is None for key in keys):
        result["reason"] = "non-finite descriptive statistic"
    return result


def query_metrics(benign, attack, holdout, alpha=0.05):
    """Directional rank measures and strictly holdout-calibrated operating point."""
    benign, attack, holdout = (np.asarray(x, dtype=float) for x in (benign, attack, holdout))
    if any(x.ndim != 1 for x in (benign, attack, holdout)):
        raise ValueError("query diagnostics require one-dimensional family scores")
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie between zero and one")
    b, a, h = map(describe, (benign, attack, holdout))
    result = {f"{label}_{field}": value for label, summary in
              (("benign", b), ("attack", a), ("holdout", h))
              for field, value in summary.items()}
    total = len(benign) + len(attack)
    result.update(prevalence=len(attack) / total if total else None,
                  ap_no_skill=len(attack) / total if total else None)
    with np.errstate(over="ignore", invalid="ignore"):
        for metric in ("mean", "median"):
            shift = a[metric] - b[metric] if None not in (a[metric], b[metric]) else np.nan
            result[f"{metric}_shift"] = _number(shift)
    result["orientation"] = "attack positive; larger score is more anomalous"
    result["auroc"] = result["ap"] = None
    result["rank_reason"] = _invalid(benign) or _invalid(attack)
    if not result["rank_reason"]:
        labels = np.r_[np.zeros(len(benign), dtype=int), np.ones(len(attack), dtype=int)]
        scores = np.r_[benign, attack]
        # sklearn's ROC AUC uses half credit for ties; average precision sums
        # precision weighted by recall increments, rather than trapezoidal PR AUC.
        result["auroc"] = float(roc_auc_score(labels, scores))
        result["ap"] = float(average_precision_score(labels, scores))
    result["all_evaluation_scores_tied"] = (
        bool(np.all(np.r_[benign, attack] == benign[0])) if not result["rank_reason"] else None)
    result["threshold"] = result["holdout_exceedance"] = result["holdout_rejects"] = None
    result["threshold_reason"] = _invalid(holdout)
    if not result["threshold_reason"]:
        threshold = float(np.quantile(holdout, 1 - alpha, method="higher"))
        result["threshold"] = threshold
        result["holdout_rejects"] = int(np.count_nonzero(holdout > threshold))
        result["holdout_exceedance"] = result["holdout_rejects"] / len(holdout)
    for label, metric, values in (("benign", "fpr", benign), ("attack", "tpr", attack)):
        reason = result["threshold_reason"] or _invalid(values)
        result[f"{metric}_reason"] = reason
        rejects = int(np.count_nonzero(values > result["threshold"])) if not reason else None
        result[f"{label}_rejects"] = rejects
        result[metric] = rejects / len(values) if rejects is not None else None
    return result


def correlations(scores, seed, label):
    """Pearson and Spearman within a single class/seed, with explicit undefined values."""
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 2 or scores.shape[1] != len(RDR_NAMES):
        raise ValueError("correlations require one column per RDR")
    records = []
    for method in ("Pearson", "Spearman"):
        for i, name_i in enumerate(RDR_NAMES):
            for j, name_j in enumerate(RDR_NAMES):
                x, y = scores[:, i], scores[:, j]
                reason = _invalid(x) or _invalid(y)
                if not reason and len(x) < 2:
                    reason = "fewer than two class rows"
                if not reason and (np.all(x == x[0]) or np.all(y == y[0])):
                    reason = "constant score column"
                value = None
                if not reason:
                    if method == "Spearman":
                        x, y = rankdata(x, method="average"), rankdata(y, method="average")
                    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
                        value = _number(np.corrcoef(x, y)[0, 1])
                    if value is None:
                        reason = "non-finite correlation"
                records.append({"seed": int(seed), "label": label, "method": method,
                                "family_x": name_i, "family_y": name_j, "count": len(x),
                                "correlation": value, "reason": reason})
    return records


def _matrix(values, count):
    result = np.asarray(values, dtype=float)
    if result.shape != (count, len(RDR_NAMES)):
        raise ValueError("score matrix does not align with the verified row membership")
    return result


def _inventory(inputs, fitted):
    split = fitted.split
    positions = np.asarray(fitted.test_indices)
    b, a, h = (np.asarray(getattr(split, part))
               for part in ("benign_test", "attack_test", "holdout"))
    expected = np.sort(np.r_[b, a])
    if (positions.dtype.kind not in "iu" or positions.ndim != 1 or
            not np.array_equal(positions, expected) or
            len(np.unique(positions)) != len(positions)):
        raise ValueError("test scores must include each eligible test row exactly once")
    if len(np.unique(h)) != len(h) or np.intersect1d(h, positions).size:
        raise ValueError("holdout rows overlap or repeat")
    for values, label in ((b, "benign"), (a, "attack"), (h, "benign")):
        if (values.dtype.kind not in "iu" or values.ndim != 1 or
                np.any(values < 0) or np.any(values >= len(inputs.rows))):
            raise ValueError("invalid row positions")
        if any(inputs.rows[int(pos)].label != label for pos in values):
            raise ValueError("row label disagrees with verified split")
    labels = np.array([inputs.rows[int(pos)].label for pos in positions], dtype=str)
    raw, official = (_matrix(getattr(fitted, key), len(positions))
                     for key in ("test_raw", "test_standardized"))
    hold_raw, hold_official = (_matrix(getattr(fitted, key), len(h))
                               for key in ("holdout_raw", "holdout_standardized"))
    paper_scale = np.asarray(fitted.paper_scale, dtype=float)
    if (paper_scale.shape != (len(RDR_NAMES),) or not np.isfinite(paper_scale).all()
            or np.any(paper_scale <= 0)):
        raise ValueError("invalid fitted paper standardization scale")
    return (positions, labels, h, (raw, official, official * paper_scale),
            (hold_raw, hold_official, hold_official * paper_scale))


def _score_rows(inputs, seed, positions, scores):
    for i, pos in enumerate(positions):
        row = inputs.rows[int(pos)]
        for j, family in enumerate(RDR_NAMES):
            values = [_number(matrix[i, j]) for matrix in scores]
            yield {"seed": int(seed), "row_position": int(pos), "row_id": row.id,
                   "row_index": row.index, "label": row.label, "family": family,
                   "raw_score": values[0], "standardized_score": values[1],
                   "paper_standardized_score": values[2],
                   "score_reason": "non-finite score" if None in values else None}


def _plot_distributions(tests, labels, seed, path):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11.8, 10.5), layout="constrained")
    axes = fig.subplots(len(RDR_NAMES), len(SCALES), squeeze=False)
    for i, family in enumerate(RDR_NAMES):
        for j, scale in enumerate(SCALES):
            ax = axes[i, j]
            if i == 0:
                ax.set_title(scale.replace("_", " ").title())
            if j == 0:
                ax.set_ylabel(f"{family}\nEmpirical cumulative fraction")
            for label, color in (("benign", "#167398"), ("attack", "#c7602b")):
                values = tests[j][labels == label, i]
                reason = _invalid(values)
                if reason:
                    ax.text(0.05, 0.12 if label == "benign" else 0.25,
                            f"{label}: {reason}", transform=ax.transAxes, fontsize=8)
                    continue
                ordered = np.sort(values)
                ax.step(ordered, np.arange(1, len(ordered) + 1) / len(ordered),
                        where="post", color=color, label=f"{label} (n={len(values):,})")
            ax.set_ylim(-0.02, 1.02)
            ax.grid(alpha=0.2)
            if ax.lines:
                ax.legend(fontsize=7, loc="lower right")
            ax.set_xlabel("Score (higher = anomaly)")
    fig.suptitle(f"Seed {seed} — individual RDR query score distributions\n"
                 "Common score axes by label within each family/scale")
    fig.savefig(path, dpi=140)


def _plot_correlations(records, seed, path):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10, 8), layout="constrained")
    axes = fig.subplots(2, 2)
    for i, label in enumerate(("benign", "attack")):
        for j, method in enumerate(("Pearson", "Spearman")):
            ax = axes[i, j]
            values = {(r["family_x"], r["family_y"]): r["correlation"] for r in records
                      if r["label"] == label and r["method"] == method}
            matrix = np.array([[values[a, b] for b in RDR_NAMES] for a in RDR_NAMES], dtype=float)
            image = ax.imshow(np.ma.masked_invalid(matrix), vmin=-1, vmax=1, cmap="RdBu_r")
            ax.set_xticks(range(len(RDR_NAMES)), RDR_NAMES, rotation=18)
            ax.set_yticks(range(len(RDR_NAMES)), RDR_NAMES)
            ax.set_title(f"{label.title()} — {method}")
            for a in range(len(RDR_NAMES)):
                for b in range(len(RDR_NAMES)):
                    value = matrix[a, b]
                    ax.text(b, a, f"{value:.2f}" if np.isfinite(value) else "N/A",
                            ha="center", va="center", fontsize=10,
                            color="white" if np.isfinite(value) and abs(value) > .65 else "black")
    fig.colorbar(image, ax=axes.ravel().tolist(), shrink=.7, label="Within-class correlation")
    fig.suptitle(f"Seed {seed} — official-standardized RDR correlations")
    fig.savefig(path, dpi=140)


def analyze_seed(inputs, fitted, output):
    """Persist one seed without resampling rows or recomputing fitted scores."""
    positions, labels, holdout_positions, tests, holdout = _inventory(inputs, fitted)
    seed = int(fitted.seed)
    where = Path(output) / f"seed_{seed}"
    where.mkdir(parents=True, exist_ok=False)
    write_csv(where / "query_scores.csv", list(_score_rows(inputs, seed, positions, tests)))
    write_csv(where / "holdout_scores.csv",
              list(_score_rows(inputs, seed, holdout_positions, holdout)))
    metrics = []
    for scale, values, ref in zip(SCALES, tests, holdout):
        for j, family in enumerate(RDR_NAMES):
            metrics.append({"seed": seed, "family": family, "scale": scale,
                            **query_metrics(values[labels == "benign", j],
                                            values[labels == "attack", j],
                                            ref[:, j], inputs.config.alpha)})
    corr = [record for label in ("benign", "attack")
            for record in correlations(tests[1][labels == label], seed, label)]
    inventory = {"seed": seed, "benign_count": int(np.count_nonzero(labels == "benign")),
                 "attack_count": int(np.count_nonzero(labels == "attack")),
                 "unique_test_rows": len(positions), "holdout_rows": len(holdout_positions),
                 "query_score_records": len(positions) * len(RDR_NAMES),
                 "holdout_score_records": len(holdout_positions) * len(RDR_NAMES),
                 "alpha": float(inputs.config.alpha), "threshold_quantile": "higher",
                 "rejection_rule": "strict score > threshold"}
    write_json(where / "inventory.json", inventory)
    write_json(where / "query_metrics.json", metrics)
    write_json(where / "correlations.json", corr)
    write_csv(where / "query_metrics.csv", metrics)
    write_csv(where / "correlations.csv", corr)
    _plot_distributions(tests, labels, seed, where / "score_distributions.png")
    _plot_correlations(corr, seed, where / "correlations.png")
    return metrics


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _seed_summary(records):
    """Descriptive statistics over seeds only, not pooled query records."""
    fields = ("benign_count", "attack_count", "holdout_count", "prevalence", "auroc",
              "ap", "mean_shift", "median_shift", "threshold", "fpr", "tpr",
              "holdout_exceedance", "benign_mean", "attack_mean", "benign_std",
              "attack_std", "benign_rejects", "attack_rejects")
    results = []
    for scale in SCALES:
        for family in RDR_NAMES:
            rows = [r for r in records if (r["scale"], r["family"]) == (scale, family)]
            summary = {"scale": scale, "family": family, "seed_count": len(rows)}
            for field in fields:
                values = [r[field] for r in rows if r[field] is not None]
                summary[f"{field}_n"] = len(values)
                summary[f"{field}_mean"] = _number(np.mean(values)) if values else None
                summary[f"{field}_std"] = _number(np.std(values, ddof=1)) if len(values) > 1 else None
            results.append(summary)
    return results


def _correlation_summary(records):
    results = []
    for label in ("benign", "attack"):
        for method in ("Pearson", "Spearman"):
            for a in RDR_NAMES:
                for b in RDR_NAMES:
                    rows = [r for r in records if
                            (r["label"], r["method"], r["family_x"], r["family_y"]) ==
                            (label, method, a, b)]
                    values = [r["correlation"] for r in rows if r["correlation"] is not None]
                    results.append({"label": label, "method": method,
                                    "family_x": a, "family_y": b, "seed_count": len(rows),
                                    "available_seeds": len(values),
                                    "correlation_mean": _number(np.mean(values)) if values else None,
                                    "correlation_std": _number(np.std(values, ddof=1))
                                    if len(values) > 1 else None})
    return results


def _verify_score_inventory(path, seed, expected_counts):
    """Check the saved long-form rows, not only the manifest's declared totals."""
    rows = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for record in csv.DictReader(stream):
            pos, family = int(record["row_position"]), record["family"]
            identity = (record["row_id"], record["row_index"], record["label"])
            if int(record["seed"]) != seed or family not in RDR_NAMES:
                raise ValueError(f"invalid score identity in {path}")
            previous, families = rows.setdefault(pos, (identity, set()))
            if previous != identity or family in families:
                raise ValueError(f"duplicate or inconsistent score identity in {path}")
            families.add(family)
    counts = dict.fromkeys(expected_counts, 0)
    for identity, families in rows.values():
        if families != set(RDR_NAMES) or identity[2] not in counts:
            raise ValueError(f"incomplete family or label coverage in {path}")
        counts[identity[2]] += 1
    if counts != expected_counts:
        raise ValueError(f"score inventory counts do not match manifest in {path}")
    return set(rows)


def _fmt(value):
    return "N/A" if value is None else f"{value:.4f}"


def summarize_analysis(output, *, expected_seeds=None):
    """Validate per-seed artifact coverage and render the bounded/full query report."""
    output = Path(output)
    seed_dirs = sorted(output.glob("seed_*"), key=lambda p: int(p.name.split("_")[-1]))
    seeds = [int(p.name.split("_")[-1]) for p in seed_dirs]
    if not seeds or (expected_seeds is not None and set(seeds) != set(expected_seeds)):
        raise ValueError("incomplete query-analysis seed coverage")
    files = ["query_metrics.csv", "query_summary.csv", "correlations.csv", "correlation_summary.csv",
             "inventory.json", "REPORT.md"]
    if any((output / name).exists() for name in files):
        raise FileExistsError("query analysis summary output already exists")
    records, corr, inventories = [], [], []
    for seed, where in zip(seeds, seed_dirs):
        rows = _read(where / "query_metrics.json")
        expected = {(seed, family, scale) for family in RDR_NAMES for scale in SCALES}
        if (len(rows) != len(expected) or
                {(r["seed"], r["family"], r["scale"]) for r in rows} != expected):
            raise ValueError(f"incomplete query metrics for seed {seed}")
        seed_corr = _read(where / "correlations.json")
        corr_expected = {(seed, label, method, a, b)
                         for label in ("benign", "attack") for method in ("Pearson", "Spearman")
                         for a in RDR_NAMES for b in RDR_NAMES}
        if (len(seed_corr) != len(corr_expected) or
                {(r["seed"], r["label"], r["method"], r["family_x"], r["family_y"])
                 for r in seed_corr} != corr_expected):
            raise ValueError(f"incomplete correlations for seed {seed}")
        inventory = _read(where / "inventory.json")
        if inventory["seed"] != seed or any(
                r[field] != inventory[field] for r in rows for field in ("benign_count", "attack_count")):
            raise ValueError(f"inventory mismatch for seed {seed}")
        for filename in ("query_scores.csv", "holdout_scores.csv",
                         "score_distributions.png", "correlations.png"):
            if not (where / filename).is_file():
                raise ValueError(f"missing query-analysis artifact for seed {seed}: {filename}")
        test_positions = _verify_score_inventory(where / "query_scores.csv", seed, {
            "benign": inventory["benign_count"], "attack": inventory["attack_count"]})
        holdout_positions = _verify_score_inventory(where / "holdout_scores.csv", seed, {
            "benign": inventory["holdout_rows"]})
        if test_positions & holdout_positions:
            raise ValueError(f"holdout and test score identities overlap for seed {seed}")
        inventories.append(inventory)
        records.extend(rows)
        corr.extend(seed_corr)
    summary = _seed_summary(records)
    write_csv(output / "query_metrics.csv", records)
    write_csv(output / "query_summary.csv", summary)
    write_csv(output / "correlations.csv", corr)
    write_csv(output / "correlation_summary.csv", _correlation_summary(corr))
    write_json(output / "inventory.json", inventories)
    lines = ["# Experiment A — RDR query score distribution analysis", "",
             "These diagnostics score each unique eligible test row once per seed; repeated window "
             "membership does not change its weight. Holdout rows are separate.", "",
             "Attacker is the positive class; higher scores retain the declared anomaly orientation. "
             "AUROC grants half credit for ties. AP (average precision) is the precision weighted by "
             "increments in recall, not trapezoidal PR-AUC; its no-skill reference is the actual "
             "attacker prevalence in the eligible query pools, not a mixed-window fraction.", "",
             "Query thresholds use the higher empirical 95th percentile of the benign reference "
             "holdout in the full experiment (1-alpha on a bounded fixture), with strict score > "
             "threshold. Measured query FPR can differ from 5%. Neither query TPR/FPR nor AUROC "
             "represents window-level extraction detection or intent. No query-level 90%/5% endpoint "
             "is applied.", "",
             "## Descriptive across-seed metrics (official standardization)", "",
             "| Family | AUROC mean | AUROC SD | AP mean | Prevalence | Mean shift | Query FPR | Query TPR |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in summary:
        if r["scale"] == "official_standardized":
            lines.append("| " + " | ".join([r["family"], *(
                _fmt(r[k]) for k in ("auroc_mean", "auroc_std", "ap_mean", "prevalence_mean",
                                    "mean_shift_mean", "fpr_mean", "tpr_mean"))]) + " |")
    lines.extend(["", "Standard deviations across seeds use sample SD (undefined with one seed); "
                  "per-class score SD uses population SD. Raw, official and paper-standardized "
                  "metrics and quantiles are in query_metrics.csv. Positive affine standardization "
                  "does not change declared score direction.", "",
                  "## Per-seed evidence", ""])
    for seed, inv in zip(seeds, inventories):
        lines.extend([f"### Seed {seed}", "",
                      f"Benign={inv['benign_count']:,}; attack={inv['attack_count']:,}; "
                      f"holdout={inv['holdout_rows']:,}.", "",
                      f"- [Distribution ECDF](seed_{seed}/score_distributions.png)",
                      f"- [Within-class Pearson/Spearman matrices](seed_{seed}/correlations.png)",
                      f"- [Metrics and threshold counts](seed_{seed}/query_metrics.csv)",
                      f"- [Test row scores](seed_{seed}/query_scores.csv) and "
                      f"[holdout scores](seed_{seed}/holdout_scores.csv)", "",
                      "| Family | AUROC | AP | Query FPR | Query TPR |",
                      "|---|---:|---:|---:|---:|"])
        for r in records:
            if r["seed"] == seed and r["scale"] == "official_standardized":
                lines.append("| " + " | ".join([r["family"], *(
                    _fmt(r[k]) for k in ("auroc", "ap", "fpr", "tpr"))]) + " |")
        lines.append("")
    lines.extend(["## Interpretation boundaries", "",
                  "AUC below 0.5 and negative class shifts are retained without reversal; no "
                  "automatic RDR selection, tuning or threshold adaptation occurs. Within-class "
                  "correlation is a diagnostic, not proof of redundancy. Marginal distributions do "
                  "not establish window power.", "",
                  "Seeds reuse overlapping finite pools; summaries are descriptive, not independent "
                  "observations. This reference-only traffic is source-overlapping and development-"
                  "exposed; it does not establish independent or unseen-source validation. "
                  "Undefined numerical metrics and correlations carry reasons in the exported files."])
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary

