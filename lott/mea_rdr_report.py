"""Paired, fail-closed reporting for the exploratory RDR study."""
from collections import defaultdict
import csv
import math
from pathlib import Path

import numpy as np

from .mea import per_seed_rates, write_csv, write_json

CONTROLS = {
    "mean-of-sums": "official-lott-unweighted",
    "mean-of-squares": "official-lott-weighted-equal",
    "squared-means": "paper-lottery-equal",
}
CELL = ("seed", "window_size", "condition", "method", "decision")
COMPARABLE = ("seed", "window_size", "condition", "decision")
TOL = 1e-10


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def key(row, fields):
    return tuple(str(row[f]) for f in fields)


def equal_value(a, b, numeric=False):
    if a is None or a == "" or b is None or b == "":
        return (a is None or a == "") and (b is None or b == "")
    if numeric:
        x, y = float(a), float(b)
        return math.isfinite(x) and math.isfinite(y) and math.isclose(x, y, rel_tol=TOL, abs_tol=TOL)
    return str(a) == str(b)


def indexed(rows, fields):
    result = {}
    for row in rows:
        k = key(row, fields)
        if k in result:
            raise ValueError(f"Duplicate record: {k}")
        result[k] = row
    return result


def verify_controls(rows, archived, *, window=False, rates=False):
    """Compare exact identities, metadata, decisions and finite numeric fields."""
    fields = CELL + (("window_id",) if window else ())
    current = []
    for row in rows:
        if row["subset"] != "all-four":
            continue
        if row["method"] != f"all-four:{row['formula']}" or row.get("baseline_method") != CONTROLS[row["formula"]]:
            raise ValueError("Wrong all-four method mapping")
        current.append({**row, "method": CONTROLS[row["formula"]]})
    expected = [r for r in archived if r["method"] in CONTROLS.values()]
    left, right = indexed(current, fields), indexed(expected, fields)
    if left.keys() != right.keys():
        raise ValueError(f"Control coverage mismatch: missing={list(right.keys()-left.keys())[:3]}, extra={list(left.keys()-right.keys())[:3]}")
    exact = ["protocol", "attack_count"]
    numeric = ["requested_fraction", "actual_fraction"]
    if window:
        exact += ["reject", "threshold_rank"]
        numeric += ["statistic", "p_value", "threshold"]
    else:
        exact += ["supported", "reason"]
        if rates:
            exact += ["draws", "rejects", "passed_target"]
            numeric += ["fpr", "tpr"]
    for k, row in left.items():
        for field in exact + numeric:
            if not equal_value(row.get(field), right[k].get(field), field in numeric):
                raise ValueError(f"Control parity mismatch {k} {field}: {row.get(field)!r} vs {right[k].get(field)!r}")
    return len(left)


def summarize_seed(scores, availability, config):
    """Require full window coverage, then compute paired score and decision changes."""
    by_cell = defaultdict(list)
    for row in scores:
        by_cell[key(row, CELL)].append(row)
    status = indexed(availability, CELL)
    if by_cell.keys() - status.keys():
        raise ValueError("Unexpected score cell")
    for k, row in status.items():
        records = by_cell[k]
        ids = [int(r["window_id"]) for r in records]
        expected = list(range(config.test_draws)) if row["supported"] else []
        if sorted(ids) != expected:
            raise ValueError(f"Incomplete or duplicate score coverage: {k}")
    controls = {(key(r, COMPARABLE), r["formula"]): r for r in availability if r["subset"] == "all-four"}
    paired = []
    for row in availability:
        baseline = controls[(key(row, COMPARABLE), row["formula"])]
        left = by_cell[key(row, CELL)]
        right = by_cell[key(baseline, CELL)]
        record = {**row, "comparable_draws": 0, "comparison_reason": None,
                  "score_delta_mean": None, "score_delta_std": None,
                  "reject_gain": None, "reject_loss": None, "reject_delta": None}
        if not left or not right:
            record["comparison_reason"] = row["reason"] or baseline["reason"] or "missing comparable windows"
        else:
            reference = {r["window_id"]: r for r in right}
            if set(reference) != {r["window_id"] for r in left}:
                raise ValueError("Paired window identities differ")
            delta = np.array([r["statistic"] - reference[r["window_id"]]["statistic"] for r in left])
            gain = sum(bool(r["reject"]) and not bool(reference[r["window_id"]]["reject"]) for r in left)
            loss = sum(not bool(r["reject"]) and bool(reference[r["window_id"]]["reject"]) for r in left)
            record.update(comparable_draws=len(left), score_delta_mean=float(delta.mean()),
                          score_delta_std=float(delta.std()), reject_gain=gain, reject_loss=loss,
                          reject_delta=(gain-loss)/len(left))
        paired.append(record)
    rates = per_seed_rates(scores, availability)
    benign = {(r["seed"], r["window_size"], r["method"], r["decision"]): r for r in rates if r["attack_count"] == 0}
    for r in rates:
        b = benign.get((r["seed"], r["window_size"], r["method"], r["decision"]))
        r["fpr_draws"] = b["draws"] if b else 0
        r["fpr_rejects"] = b["rejects"] if b else None
    return rates, paired


def aggregate_rates(rates, seeds):
    buckets = defaultdict(list)
    for r in rates:
        buckets[key(r, CELL[1:])].append(r)
    out = []
    for group in buckets.values():
        if sorted(r["seed"] for r in group) != sorted(seeds):
            raise ValueError("Missing or repeated seed in rate summary")
        first = group[0]
        r = {k: first[k] for k in ("window_size", "condition", "method", "decision", "subset", "formula",
                                  "requested_fraction", "attack_count", "actual_fraction")}
        r.update(supported_seeds=sum(x["supported"] for x in group),
                 passing_seeds=sum(x["passed_target"] is True for x in group),
                 total_seeds=len(seeds), unavailable_reasons="; ".join(sorted({x["reason"] for x in group if x["reason"]})))
        for metric in ("tpr", "fpr"):
            values = [x[metric] for x in group if x[metric] is not None]
            r.update({metric+"_mean": float(np.mean(values)) if values else None,
                      metric+"_std": float(np.std(values)) if values else None,
                      metric+"_seeds": len(values)})
        out.append(r)
    return out


def minimum_windows(rates, seeds):
    groups = defaultdict(list)
    for r in rates:
        if r["condition"] != "0":
            groups[key(r, ("method", "decision", "condition"))].append(r)
    result = []
    for group in groups.values():
        first = group[0]
        for seed in (*seeds, "all"):
            relevant = [r for r in group if seed == "all" or r["seed"] == seed]
            target_count = len(seeds) if seed == "all" else 1
            sizes = sorted({r["window_size"] for r in relevant})
            evaluable, passing = [], []
            for size in sizes:
                at = [r for r in relevant if r["window_size"] == size]
                if len(at) == target_count and all(r["supported"] and r["tpr"] is not None and r["fpr"] is not None for r in at):
                    evaluable.append(size)
                    if all(r["passed_target"] is True for r in at):
                        passing.append(size)
            result.append({**{k: first[k] for k in ("method","decision","subset","formula","condition")},
                           "seed": seed, "minimum_window": min(passing) if passing else None,
                           "status": "reached" if passing else "not reached" if evaluable else "unavailable",
                           "evaluated_sizes": ",".join(map(str, evaluable))})
    return result


def report(output, rates, paired, seeds, verification):
    """Publish only when the runner has completed exact control parity."""
    if verification.get("verified") is not True:
        raise ValueError("Cannot publish controlled report without verification")
    output = Path(output)
    aggregate = aggregate_rates(rates, seeds)
    minima = minimum_windows(rates, seeds)
    write_csv(output / "per_seed.csv", rates)
    write_csv(output / "paired.csv", paired)
    write_csv(output / "aggregate.csv", aggregate)
    write_csv(output / "minimum_windows.csv", minima)
    focus = [r for r in aggregate if r["requested_fraction"] in (0.01, 0.05, 0.1) and 100 <= r["window_size"] <= 500]
    write_csv(output / "sparse_focus.csv", focus)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for formula in CONTROLS:
        fig, axes = plt.subplots(2, 2, figsize=(18, 10), constrained_layout=True)
        for col, decision in enumerate(("pooled-permutation","fixed-benign-percentile")):
            data = [r for r in aggregate if r["formula"] == formula and r["decision"] == decision]
            subsets = sorted({r["subset"] for r in data})
            sizes = sorted({r["window_size"] for r in data})
            conditions = sorted({(r["window_size"],r["condition"]) for r in data if r["condition"] != "0"})
            for ax, metric, cells in [(axes[0,col],"tpr_mean",conditions),(axes[1,col],"fpr_mean",[(s,"0") for s in sizes])]:
                lookup = {(r["subset"],r["window_size"],r["condition"]):r[metric] for r in data}
                matrix = np.array([[np.nan if lookup.get((s,n,c)) is None else lookup[s,n,c] for n,c in cells] for s in subsets])
                im = ax.imshow(matrix, vmin=0, vmax=1 if metric.startswith("tpr") else max(.1,float(np.nanmax(matrix)) if np.isfinite(matrix).any() else .1), aspect="auto")
                ax.set_xticks(range(len(cells)), [f"Q{n}\n{c}" for n,c in cells], rotation=90, fontsize=7)
                ax.set_yticks(range(len(subsets)), subsets)
                ax.set_title(f"{decision}: {metric}")
                fig.colorbar(im, ax=ax)
        fig.savefig(output / f"{formula}.png", dpi=140)
        plt.close(fig)
    sparse = [r for r in paired if r["subset"] != "all-four" and r["requested_fraction"] in (.01,.05,.1)
              and 100 <= r["window_size"] <= 500 and r["reject_delta"] is not None]
    positive = sum(r["reject_delta"] > 0 for r in sparse)
    negative = sum(r["reject_delta"] < 0 for r in sparse)
    reached = [r for r in minima if r["seed"] == "all" and r["status"] == "reached"]
    lines = ["# Verified RDR analysis and ablation", "",
             "Scope: bounded synthetic fixture; not the full benchmark." if verification.get("bounded_fixture") else f"Scope: locked full evaluation against {Path(verification['baseline']).name}.",
             "Window rate variability uses population SD over the available seeds; query summaries use sample SD.",
             f"Control parity: {verification['score_records']:,} archived window records checked.",
             f"Availability: {len(rates):,} cells, {sum(r['supported'] for r in rates):,} supported.",
             f"Window decisions: {sum(r['draws'] for r in rates):,}.", "",
             "## Query-level diagnostics", "See [Experiment A](analysis/REPORT.md) for directional AUROC, AP, prevalence, holdout thresholds and within-class correlations.",
             "These are query-level diagnostics, not extraction-window detection rates.", "",
             "## Window-level results", f"Sparse Q100–500 paired cells: {positive} improved rejection rate, {negative} regressed, {len(sparse)-positive-negative} unchanged. Rejection gains alone need not maintain the FPR target.",
             f"{len(reached)} configuration/condition combinations reached the joint endpoint across all evaluated seeds.",
             "Full data: aggregate.csv, per_seed.csv, paired.csv, minimum_windows.csv, sparse_focus.csv and formula heatmaps. Blank cells are unavailable, not zero.",
             "", "### All-seed minimum effective windows (reached only)",
             "| Subset | Formula | Decision | Condition | Window |", "|---|---|---|---|---:|"]
    lines += [f"| {r['subset']} | {r['formula']} | {r['decision']} | {r['condition']} | {r['minimum_window']} |" for r in reached]
    query = [r for r in read_csv(output / "analysis" / "query_summary.csv") if r["scale"] == "official_standardized"]
    lines += ["", "### Query signal and sparse-window comparison",
              "| Family | Directional AUROC | AP | Prevalence | Mean shift | Query FPR | Query TPR |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    def fmt(x):
        return f"{float(x):.3f}" if x not in (None, "") else "N/A"
    for q in query:
        lines.append("| " + " | ".join([q["family"], *(fmt(q[k]) for k in
                     ("auroc_mean","ap_mean","prevalence_mean","mean_shift_mean","fpr_mean","tpr_mean"))]) + " |")
    baseline = {(r["formula"],r["decision"],r["condition"]):r for r in minima
                if r["subset"]=="all-four" and r["seed"]=="all"}
    changes = []
    for r in minima:
        if r["seed"] != "all" or r["subset"] == "all-four":
            continue
        b = baseline[r["formula"],r["decision"],r["condition"]]
        if r["status"] != "reached":
            if b["status"]=="reached":
                changes.append((r,b,"regressed" if r["status"]=="not reached" else "unavailable"))
        elif b["status"] == "not reached" or (b["status"]=="reached" and r["minimum_window"] < b["minimum_window"]):
            changes.append((r,b,"improved"))
        elif b["status"]=="reached" and r["minimum_window"] > b["minimum_window"]:
            changes.append((r,b,"regressed"))
    lines += ["", "### Joint endpoint changes versus matching all-four controls",
              "| Subset | Formula | Decision | Condition | All-four | Subset | Change |",
              "|---|---|---|---|---:|---:|---|"]
    for r,b,change in changes:
        lines.append(f"| {r['subset']} | {r['formula']} | {r['decision']} | {r['condition']} | {b['minimum_window'] or b['status']} | {r['minimum_window'] or r['status']} | {change} |")
    if not changes:
        lines.append("No reached/not-reached or minimum-window change among comparable all-seed endpoints.")
    correlation = [r for r in read_csv(output / "analysis" / "correlations.csv")
                   if r["family_x"] != r["family_y"] and r["correlation"] != ""]
    if correlation:
        strongest = max(correlation, key=lambda r:abs(float(r["correlation"])))
        lines.append(f"Strongest observed within-class off-diagonal correlation: {strongest['family_x']} / {strongest['family_y']}, {strongest['method']}={float(strongest['correlation']):.3f}, {strongest['label']}, seed {strongest['seed']}. This is descriptive and not evidence of causal redundancy.")
    sparse_improvements = [(r,b) for r,b,c in changes if c == "improved" and r["condition"] in ("0.01","0.05","0.1","minimum-one")]
    directional = [float(q["auroc_mean"]) for q in query if q["auroc_mean"]]
    lines += ["", "## Interpretation and next step",
              "Exploratory evidence (not selection or tuning):"]
    if sparse_improvements:
        lines.append(f"{len(sparse_improvements)} sparse-condition subset contrasts improved the all-seed minimum-window endpoint. Prioritize a controlled redundancy/weighting investigation before changing the statistic.")
    elif directional and max(directional) >= .7:
        lines.append("At least one individual family has directional AUROC >= 0.70 (descriptive heuristic), yet no sparse-condition subset contrast improved the all-seed endpoint. Prioritize a separate sparse-aware aggregation experiment; query signal may be diluted by window averaging, but this is not causal proof.")
    elif directional and min(directional) <= .3:
        lines.append("At least one family exhibits strong separation in the lower-score direction (AUROC <= 0.30, descriptive heuristic). Study signed-score cancellation and two-sided/sparse aggregation separately; do not reverse the operational orientation using these labels.")
    else:
        lines.append("No sparse-condition subset improved the endpoint and no strong directional query signal was identified by the descriptive AUROC heuristic. Prioritize investigation of additional RDR representations or score-tail behavior before tuning weights.")
    lines += [
              "Compare paired changes only within a formula and decision, including FPR. Correlation alone is not proof of redundancy; score magnitude across formulas is not comparable.",
              "A positive marginal removal effect may indicate dilution or cancellation, but it need not imply redundancy or a causal effect. Confirm any hypothesized mechanism in a separate predeclared experiment.",
              "No method is selected or tuned from these results. Source overlap, repeated finite-pool windows and seed reuse, and development exposure preclude independent/unseen-source validation. No claim of matched MMD superiority, individual extraction intent, or stream-level FPR control."]
    (output / "REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return aggregate, minima





