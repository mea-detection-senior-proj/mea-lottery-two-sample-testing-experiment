"""Summarize a completed LOTTERY experiment without reopening its source traffic."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
import os
from pathlib import Path
from statistics import mean, stdev
from urllib.parse import quote

from .mea import UNRESTRICTED_ATTACKER_PROTOCOL, write_csv
from .mea_statistics import FPR_TARGET, TPR_TARGET, passes_target


METHOD_FIELDS = ("protocol", "method", "decision")
CELL_FIELDS = (*METHOD_FIELDS, "condition", "window_size")
AVAILABILITY_FIELDS = (
    *CELL_FIELDS, "seed", "requested_fraction", "attack_count", "actual_fraction",
    "supported", "reason",
)


def _csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _optional(value, converter):
    return None if value in (None, "") else converter(value)


def _identity(row, fields):
    return tuple(row[field] for field in fields)


def _availability(row):
    value = {field: str(row[field]) for field in (*METHOD_FIELDS, "condition")}
    value.update(window_size=int(row["window_size"]), seed=int(row["seed"]))
    for field in ("requested_fraction", "actual_fraction"):
        value[field] = _optional(row[field], float)
    value["attack_count"] = _optional(row["attack_count"], int)
    if str(row["supported"]).lower() not in ("true", "false"):
        raise ValueError("support status must be True or False")
    value["supported"] = str(row["supported"]).lower() == "true"
    value["reason"] = row["reason"] or ""
    if not value["supported"] and not value["reason"]:
        raise ValueError("unsupported report cell must include a reason")
    return value


def _rate(row):
    value = _availability(row)
    value.update(draws=int(row["draws"]), rejects=int(row["rejects"]))
    if not 0 <= value["rejects"] <= value["draws"] or bool(value["draws"]) != value["supported"]:
        raise ValueError("draw/reject counts are inconsistent with availability")
    for name in ("fpr", "tpr"):
        value[name] = _optional(row[name], float)
        if value[name] is not None and not 0 <= value[name] <= 1:
            raise ValueError(f"{name} must lie in [0, 1]")
    if value["supported"]:
        rate_field = "tpr" if value["attack_count"] else "fpr"
        if value[rate_field] != value["rejects"] / value["draws"]:
            raise ValueError(f"{rate_field} does not equal the recorded binomial proportion")
    if (not value["supported"] or value["attack_count"] == 0) and value["tpr"] is not None:
        raise ValueError("TPR requires supported attack windows")
    return value


def _conditionsort(condition):
    return (1, 0) if condition == "minimum-one" else (0, float(condition))


def _summarize_cells(rows, seeds):
    groups = defaultdict(dict)
    for row in rows:
        key = _identity(row, CELL_FIELDS)
        by_seed = groups[key]
        if row["seed"] not in seeds or row["seed"] in by_seed:
            raise ValueError(f"unexpected or duplicate seed in cell {key}")
        by_seed[row["seed"]] = row

    cells = []
    for key, by_seed in sorted(groups.items(), key=lambda pair: (
        pair[0][:3], _conditionsort(pair[0][3]), pair[0][4]
    )):
        cell = dict(zip(CELL_FIELDS, key))
        evidence = tuple(by_seed.values())
        for field in ("requested_fraction", "attack_count", "actual_fraction"):
            choices = {row[field] for row in evidence}
            if len(choices) != 1:
                raise ValueError(f"noncomparable {field} across seeds in cell {key}")
            cell[field] = choices.pop()
        for name in ("fpr", "tpr"):
            values = [row[name] for row in evidence if row[name] is not None]
            cell[f"mean_{name}"] = mean(values) if values else None
            cell[f"sd_{name}"] = stdev(values) if len(values) > 1 else None
            cell[f"{name}_seed_count"] = len(values)
        compared = [row for row in evidence if row["fpr"] is not None and row["tpr"] is not None]
        unavailable = [
            f"seed {seed}: {by_seed[seed]['reason'] or 'unavailable'}"
            if seed in by_seed else f"seed {seed}: missing result"
            for seed in seeds if seed not in by_seed or not by_seed[seed]["supported"]
        ]
        cell.update(
            expected_seed_count=len(seeds),
            supported_seed_count=sum(row["supported"] for row in evidence),
            comparable_seed_count=len(compared),
            passing_seeds=sum(passes_target(row["tpr"], row["fpr"]) for row in compared),
            total_test_draws=sum(row["draws"] for row in evidence),
            unavailable_reasons="; ".join(unavailable),
        )
        cells.append(cell)
    return cells, groups


def _minimum_windows(cells, groups, seeds):
    by_condition = defaultdict(list)
    for cell in cells:
        if cell["condition"] != "0":
            by_condition[_identity(cell, CELL_FIELDS[:-1])].append(cell)
    minimum = []
    for key, designs in by_condition.items():
        context = dict(zip(CELL_FIELDS[:-1], key))
        for seed in (*seeds, "all"):
            compared = []
            passed = []
            unavailable = []
            for cell in designs:
                size = cell["window_size"]
                if seed == "all":
                    comparable = cell["comparable_seed_count"] == len(seeds)
                    meets_target = cell["passing_seeds"] == len(seeds)
                else:
                    result = groups[_identity(cell, CELL_FIELDS)].get(seed)
                    comparable = result is not None and result["fpr"] is not None and result["tpr"] is not None
                    meets_target = comparable and passes_target(result["tpr"], result["fpr"])
                if comparable:
                    compared.append(size)
                    if meets_target:
                        passed.append(size)
                else:
                    unavailable.append(size)
            status = "reached" if passed else ("not_reached" if compared else "unavailable")
            minimum.append({
                **context, "seed": seed, "status": status,
                "minimum_window_size": min(passed) if passed else None,
                "comparable_sizes": ", ".join(map(str, compared)),
                "unavailable_sizes": ", ".join(map(str, unavailable)),
            })
    return minimum


def summarize_rates(rows, seeds):
    """Return cell-level statistics and the smallest observed effective budgets."""
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("a report needs distinct declared seeds")
    cells, groups = _summarize_cells([_rate(row) for row in rows], seeds)
    return cells, _minimum_windows(cells, groups, seeds)


def _condition_label(condition):
    if condition == "minimum-one":
        return "One attacker (varying fraction)"
    return f"{float(condition):.0%} attackers"


def _plot_rates(cells, output):
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    styles = ("-", "--", "-.", ":")
    palette = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00",
               "#56B4E9", "#222222", "#805A3B", "#546E39", "#5E50A1")
    identities = tuple(sorted({_identity(cell, METHOD_FIELDS) for cell in cells}))
    series = tuple(sorted({(protocol, method) for protocol, method, _ in identities}))
    colors = {key: palette[index % len(palette)] for index, key in enumerate(series)}
    rules = tuple(sorted({rule for _, _, rule in identities}))
    dashes = {rule: styles[index % len(styles)] for index, rule in enumerate(rules)}
    sizes = sorted({cell["window_size"] for cell in cells})

    legend = []
    method_counts = {method: sum(item[1] == method for item in series) for _, method in series}
    for protocol, method in series:
        label = method if method_counts[method] == 1 else f"{method} ({protocol})"
        legend.append(Line2D([0], [0], color=colors[protocol, method], label=label))
    for rule in rules:
        legend.append(Line2D([0], [0], color="#303030", linestyle=dashes[rule], label=rule))
    legend.append(Line2D([0], [0], color="#555555", marker="o", markerfacecolor="white",
                         linestyle="None", label="Partial seed coverage"))

    for rate, conditions, filename in (
        ("fpr", ["0"], "measured_fpr.png"),
        ("tpr", sorted({cell["condition"] for cell in cells if cell["condition"] != "0"},
                       key=_conditionsort), "measured_tpr.png"),
    ):
        if not conditions:
            continue
        target = FPR_TARGET if rate == "fpr" else TPR_TARGET
        target_legend = Line2D([0], [0], color="#898989", label=f"{target:.0%} target")
        columns = 2 if len(conditions) > 1 else 1
        rows = math.ceil(len(conditions) / columns)
        height = rows * 3.5 + 1.4
        figure = Figure(figsize=(13, height), layout="constrained")
        grid = figure.add_gridspec(rows + 1, columns, height_ratios=[1] * rows + [.35])
        for offset, condition in enumerate(conditions):
            axes = figure.add_subplot(grid[offset // columns, offset % columns])
            upper = .10 if rate == "fpr" else 1.03
            for protocol, method, decision in identities:
                subset = {
                    cell["window_size"]: cell
                    for cell in cells
                    if _identity(cell, METHOD_FIELDS) == (protocol, method, decision)
                    and cell["condition"] == condition
                }
                values = [subset.get(size, {}).get(f"mean_{rate}") for size in sizes]
                if not any(item is not None for item in values):
                    continue
                color = colors[protocol, method]
                axes.plot(sizes, [math.nan if item is None else item for item in values],
                          color=color, linestyle=dashes[decision], marker="o", markersize=4)
                partial = [
                    (size, cell[f"mean_{rate}"])
                    for size, cell in subset.items()
                    if 0 < cell[f"{rate}_seed_count"] < cell["expected_seed_count"]
                ]
                if partial:
                    xs, ys = zip(*partial)
                    axes.scatter(xs, ys, s=20, edgecolors=color, facecolors="white", zorder=4)
                if rate == "fpr":
                    upper = max(upper, 1.08 * max(value for value in values if value is not None))
            axes.axhline(target, color="#898989", linewidth=1)
            axes.set_ylim(0, min(1.03, upper))
            if sizes[-1] / sizes[0] >= 8:
                axes.set_xscale("log")
            axes.set_xticks(sizes, [str(size) for size in sizes])
            axes.yaxis.set_major_formatter(PercentFormatter(xmax=1))
            axes.set(xlabel="Queries per window", ylabel=f"Mean measured {rate.upper()}",
                     title=_condition_label(condition))
            axes.grid(axis="y", color="#e3e3e3", linewidth=.6)
        key = figure.add_subplot(grid[-1, :])
        key.set_axis_off()
        key.legend(handles=[*legend, target_legend], loc="center", ncol=3, fontsize=8, frameon=False)
        figure.suptitle("Benign-window false-positive rates" if rate == "fpr" else "Attack-window detection rates")
        figure.savefig(output / filename, dpi=160)


def _md_table(headings, rows):
    def table_row(fields):
        return "| " + " | ".join(str(item).replace("|", r"\|") for item in fields) + " |"

    return [table_row(headings), table_row(["---"] * len(headings)), *(table_row(row) for row in rows)]


def _pct(rate):
    return "—" if rate is None else f"{rate:.2%}"


def _rate_label(cell, metric):
    avg, spread = cell[f"mean_{metric}"], cell[f"sd_{metric}"]
    label = _pct(avg) if spread is None else f"{_pct(avg)} ± {spread * 100:.2f} pp"
    return f"{label} (n={cell[f'{metric}_seed_count']})"


def _range_label(values):
    if not values:
        return "—"
    low, high = min(values), max(values)
    return _pct(low) if low == high else f"{_pct(low)} to {_pct(high)}"


def _method_outcomes(cells, fixed, protocol):
    groups = defaultdict(list)
    for cell in cells:
        groups[_identity(cell, METHOD_FIELDS)].append(cell)
    for identity, evidence in groups.items():
        source, method, decision = identity
        observed_fpr = [
            cell["mean_fpr"] for cell in evidence
            if cell["mean_fpr"] is not None and cell["condition"] == "0"
        ]
        attack_tpr = [cell["mean_tpr"] for cell in evidence if cell["mean_tpr"] is not None]
        calibration = [
            row["calibration_exceedance"] for row in fixed
            if source == protocol and decision == "fixed-benign-percentile"
            and row["method"] == method and "calibration_exceedance" in row
        ]
        comparable = sum(cell["comparable_seed_count"] for cell in evidence)
        passed = sum(cell["passing_seeds"] for cell in evidence)
        yield (*identity, _range_label(calibration), _range_label(observed_fpr),
               _range_label(attack_tpr), f"{passed}/{comparable}" if comparable else "—")


def _relative_link(output, path):
    return quote(os.path.relpath(path, output).replace(os.sep, "/"), safe="/.")


def generate_report(run_directory, *, output=None, extra_rates=(), comparison_notes=()):
    """Render descriptive tables and plots from verified experiment output files."""
    run = Path(run_directory)
    output = run / "report" if output is None else Path(output)
    lock = _json(run / "lock.json")
    timing = _json(run / "timing.json")
    settings = lock["settings"]
    rates = _csv(run / "per_seed.csv")
    availability = _csv(run / "availability.csv")
    if [_availability(row) for row in rates] != [_availability(row) for row in availability]:
        raise ValueError("per-seed rates do not match the recorded availability")
    if not rates or any(row["protocol"] != settings["protocol"] for row in rates):
        raise ValueError("LOTTERY rates do not match the declared protocol")

    cells, minimum = summarize_rates([*rates, *extra_rates], settings["seeds"])
    fixed = []
    for seed in settings["seeds"]:
        detector = _json(run / f"seed_{seed}" / "detector.json")
        for size, item in detector.get("fixed_calibration", {}).items():
            for method, detail in item["methods"].items():
                fixed.append({"seed": seed, "window_size": int(size), "method": method, **detail})

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "cells.csv", cells, fields=CELL_FIELDS)
    write_csv(output / "minimum_windows.csv", minimum, fields=(*CELL_FIELDS[:-1], "seed", "status"))
    write_csv(output / "fixed_calibration.csv", fixed, fields=("seed", "window_size", "method"))
    write_csv(output / "timing.csv", [{"seed": seed, **item} for seed, item in timing["seeds"].items()])
    _plot_rates(cells, output)

    coverage = defaultdict(list)
    for cell in cells:
        coverage[cell["protocol"]].append(cell["supported_seed_count"])
    lines = ["# LOTTERY benchmark", ""]
    for protocol, seed_counts in sorted(coverage.items()):
        lines.append(
            f"Protocol `{protocol}` supplied {sum(seed_counts):,} of "
            f"{len(seed_counts) * len(settings['seeds']):,} seed × method × decision × condition cells."
        )
    lines.extend(["", f"Total LOTTERY runtime was {timing['total_seconds']:.2f} seconds.", ""])
    all_seed_minima = [row for row in minimum if row["seed"] == "all"]
    jointly_reached = sum(row["status"] == "reached" for row in all_seed_minima)
    comparable_seed_cells = sum(cell["comparable_seed_count"] for cell in cells)
    passed_seed_cells = sum(cell["passing_seeds"] for cell in cells)
    lines.extend([
        f"{passed_seed_cells} of {comparable_seed_cells} comparable seed cells reached both "
        f"{_pct(TPR_TARGET)} TPR and {_pct(FPR_TARGET)} measured FPR targets. "
        f"{jointly_reached} of {len(all_seed_minima)} method, decision and attack-condition "
        "combinations met both targets at a common evaluated size across all declared seeds.", "",
        "## Design", "",
        f"Seeds {', '.join(map(str, settings['seeds']))} used up to {settings['test_draws']} "
        "test windows per cell with distinct rows within each window. The repeated draws reuse "
        "traffic across windows. The seed mean and sample standard deviation describe this finite "
        "experiment. Available source identifiers cannot establish independent users or campaigns.", "",
        f"The calibration target was {_pct(settings['alpha'])}. Measured FPR comes from held-out "
        "benign windows. Calibration exceedance is computed on benign calibration draws and "
        "shown separately. TPR measures detection of windows containing the stated attacker count. "
        "The results concern development-exposed traffic and do not establish unseen attack-family "
        "performance, source-population error control, or streaming alarm rates.", "",
    ])
    if comparison_notes:
        lines.extend([*comparison_notes, ""])
    if settings["protocol"] == UNRESTRICTED_ATTACKER_PROTOCOL:
        from .mea_coverage import measure_coverage, write_coverage

        attacker_coverage = measure_coverage(run)
        write_coverage(output, attacker_coverage)
        lines.extend([
            "## Unique attacker participation", "",
            "Eligibility is 100% of retained attacker rows, not necessarily observed participation. "
            "Planned participation is the union of retained attacker positions in sampled windows; "
            "evaluated participation includes only windows with an actual saved score from at least "
            "one method and decision. Shared windows and repeatedly sampled rows are counted once "
            "in each union. Repeated finite-pool draws are dependent and cannot establish independent "
            "source-population coverage or detection power.", "",
        ])
        lines.extend(_md_table(
            ("Seed", "Eligible rows", "Planned unique", "Planned fraction", "Evaluated unique", "Evaluated fraction",
             "Never evaluated", "Evaluated / planned windows", "Status"),
            [(item["seed"], item["eligible_attack_rows"], item["planned_unique_attack_rows"],
              _pct(item["planned_fraction"]), item["evaluated_unique_attack_rows"], _pct(item["evaluated_fraction"]),
              item["never_evaluated_attack_rows"], f"{item['evaluated_windows']}/{item['planned_windows']}",
              item["status"]) for item in attacker_coverage["seeds"]],
        ))
        lines.extend([
            "", "See [condition coverage](attacker_coverage_by_condition.csv), "
            "[seed unions](attacker_coverage_by_seed.csv), and [complete coverage evidence](attacker_coverage.json) "
            "including never-evaluated row identities. Unavailable and not-evaluated conditions have no "
            "evaluated fraction; partial evidence is marked separately. The seed union is limited to "
            "evaluated attack-containing conditions.", "",
        ])
    rules = lock.get("decision_rules", {})
    lines.extend(_md_table(
        ("Decision", "Rule"), [(key, value) for key, value in rules.items()]
    ) if rules else [])
    lines.extend(["", "## Methods", ""])
    lines.extend(_md_table(
        ("Method", "Statistic", "Weighting", "Implementation"),
        [(item["name"], item["formula"], item["weighting"], item["upstream"])
         for item in lock["methods"]],
    ))
    lines.extend([
        "",
        "The official unweighted statistic and the weighted equal control use different "
        "formulas. Within a weighted formula the equal, precision and sensitivity variants "
        "share the aggregation and differ in coefficients. Fixed calibration and permutation "
        "use the same fitted statistic and the same held-out windows for each variant.", "",
        "## Calibration and weighting outcomes", "",
        "Ranges for measured FPR and TPR span the available cell means. Calibration exceedance "
        "spans individual seed and size calibrations. The detailed rates below keep each budget "
        "and attacker fraction visible.", "",
    ])
    lines.extend(_md_table(
        ("Protocol", "Method", "Decision", "Calibration exceedance range", "Mean measured FPR range",
         "Mean measured TPR range", "Passing / comparable seed cells"),
        _method_outcomes(cells, fixed, settings["protocol"]),
    ))
    lines.extend([
        "", "## Rates by size and attacker composition", "",
        "Pass counts require both measured rates for a seed at that size. A missing standard "
        "deviation indicates fewer than two available seeds.", "",
    ])
    if any(cell["condition"] == "minimum-one" for cell in cells):
        lines.extend([
            "The minimum-one condition holds attacker count at one, so the realized fraction "
            "changes with window size.", "",
        ])
    lines.extend(_md_table(
        ("Protocol", "Method", "Decision", "Queries", "Condition", "Attackers",
         "Realized fraction", "FPR · mean ± SD", "TPR · mean ± SD", "Passing / comparable seeds"),
        [
            (
                cell["protocol"], cell["method"], cell["decision"], cell["window_size"],
                _condition_label(cell["condition"]), "—" if cell["attack_count"] is None else cell["attack_count"],
                _pct(cell["actual_fraction"]), _rate_label(cell, "fpr"), _rate_label(cell, "tpr"),
                f"{cell['passing_seeds']}/{cell['comparable_seed_count']}" if cell["comparable_seed_count"] else "—",
            )
            for cell in cells
        ],
    ))
    lines.extend(["", "## Reproducibility files", ""])
    for label, path in (
        ("Per-seed rates and denominators", run / "per_seed.csv"),
        ("Unsupported conditions and reasons", run / "availability.csv"),
        ("Cell means, sample standard deviations, and counts", output / "cells.csv"),
        ("Minimum effective sizes and unavailable sizes", output / "minimum_windows.csv"),
        ("Fixed thresholds and calibration exceedance", output / "fixed_calibration.csv"),
        ("Timing by seed", output / "timing.csv"),
        ("Protocol and input lock", run / "lock.json"),
        ("Per-window scores and decisions", run / "scores.csv"),
        ("Measured FPR plot", output / "measured_fpr.png"),
        ("Measured TPR plot", output / "measured_tpr.png"),
    ):
        if path.exists():
            lines.append(f"- [{label}]({_relative_link(output, path)})")
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    print(generate_report(args.run_directory, output=args.output))


if __name__ == "__main__":
    main()
