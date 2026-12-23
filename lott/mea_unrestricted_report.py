"""Verify isolated vs unrestricted LOTTERY attacker evaluation on one aligned bank."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from .mea import (EXPANDED_FRACTIONS, EXPANDED_SIZES, FULL_ATTACKER_PROTOCOL,
                  UNRESTRICTED_ATTACKER_PROTOCOL, Experiment, audit_plan, cell_metadata,
                  digest_array, reference_plan, run_experiment, write_csv, write_json)
from .mea_coverage import measure_coverage
from .mea_data import (FULL_ATTACK_SELECTION, UNRESTRICTED_ATTACK_SELECTION, load_rows)
from .mea_full_pool_report import (ATOL, RTOL, BENIGN_PARTS, PARTS, CORE_SOURCES,
    _require, _numeric_equal, _validate_destinations, _plan, _read_run_rates,
    _comparisons, _aggregate, _key, load_verified_aligned_bank)
from .mea_report import _csv, _json, _md_table, _rate, summarize_rates

LIMITATIONS = (
    "Attack-containing windows are resampled, not a paired mixed-window contrast. "
    "Finite-pool resampling reuses observations across draws; these are not independent "
    "source-population observations. The unrestricted protocol is a source-overlapping, "
    "development-exposed reference-only data-efficiency comparison, not unseen-source "
    "generalization, independent final validation, stream-level false-alarm control, "
    "or a matched Deep Kernel MMD benchmark. More eligible rows do not establish improved test power."
)


def _config(lock):
    return Experiment(**{k: tuple(v) if isinstance(v, list) else v for k, v in lock["settings"].items()})


def _verify_locks(old, new, rows, bank_directory, *, require_frozen=False):
    embeddings, identity = load_verified_aligned_bank(rows, bank_directory)
    _require(not require_frozen or identity.get("embedding_source") == "frozen-encoder",
             "expected a verified frozen BGE encoder bank")
    inputs = {**identity, "aligned_embedding_sha256": digest_array(embeddings),
              "row_manifest_sha256": sha256(json.dumps([asdict(row) for row in rows],
                                                         ensure_ascii=True).encode()).hexdigest()}
    for lock, protocol, policy in ((old, FULL_ATTACKER_PROTOCOL, FULL_ATTACK_SELECTION),
                                  (new, UNRESTRICTED_ATTACKER_PROTOCOL, UNRESTRICTED_ATTACK_SELECTION)):
        _require(lock["settings"]["protocol"] == protocol, f"expected protocol {protocol}")
        _require(lock.get("attacker_selection_policy") == policy, f"wrong selection policy for {protocol}")
        _require(lock["inputs"] == inputs, "current row manifest, encoder or embedding identity differs from run lock")
        for name in CORE_SOURCES:
            actual = sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
            _require(lock["runtime"]["source_sha256"].get(name) == actual, f"core source identity differs: {name}")
    _require({k:v for k,v in old["settings"].items() if k != "protocol"} ==
             {k:v for k,v in new["settings"].items() if k != "protocol"}, "experiment settings differ")
    for key in ("methods", "rdr_geometry", "random_streams", "decision_rules", "research_endpoint", "draw_policy"):
        _require(old[key] == new[key], f"{key} differs")
    for key in ("python", "numpy", "torch", "torch_threads_per_worker", "seed_workers", "platform"):
        _require(key in old["runtime"] and old["runtime"][key] == new["runtime"].get(key), f"runtime {key} differs")
    if require_frozen:
        expected = Experiment(protocol=FULL_ATTACKER_PROTOCOL, sizes=EXPANDED_SIZES,
                              fractions=EXPANDED_FRACTIONS, minimum_one=True)
        _require(_config(old) == expected, "not the locked complete expanded grid")
    return inputs


def _canonical_plan(run, rows, config):
    """Verify actual memberships, design, audit and capacity against current inputs."""
    result = {}
    preflight = _json(run / "preflight.json")
    _require(set(preflight) == {str(s) for s in config.seeds}, "preflight seed set differs")
    for seed, (split, cells) in reference_plan(rows, config).items():
        folder = run / f"seed_{seed}"
        audit = _json(folder / "split_audit.json")
        design = _json(folder / "window_design.json")
        diagnostic = _json(folder / "detector.json")
        _require(audit == split.audit, f"seed {seed}: canonical split/overlap audit differs")
        _require(preflight[str(seed)] == audit_plan(rows, split, cells, config),
                 f"seed {seed}: canonical capacity preflight differs")
        with np.load(folder / "membership.npz", allow_pickle=False) as bank:
            arrays = {key: bank[key] for key in bank.files}
        expected_arrays = {name: getattr(split, name) for name in PARTS}
        expected_design = []
        for idx, cell in enumerate(cells):
            item = {**cell_metadata(seed, cell), "reason": cell.reason}
            if cell.windows is not None:
                key = f"windows_{idx}"
                expected_arrays[key] = cell.windows
                item.update(array=key, sha256=digest_array(cell.windows))
            expected_design.append(item)
        _require(design == expected_design, f"seed {seed}: canonical seeded window design differs")
        _require(set(arrays) == set(expected_arrays), f"seed {seed}: extra or omitted membership arrays")
        for name, expected in expected_arrays.items():
            _require(arrays[name].dtype == expected.dtype and np.array_equal(arrays[name], expected),
                     f"seed {seed}: ordered canonical membership differs: {name}")
        if config.protocol == FULL_ATTACKER_PROTOCOL:
            # Retain the prior strict validator as well as stronger canonical replay.
            _plan(run, seed, config, preflight)
        result[seed] = (split, arrays, {(seed, c["window_size"], c["condition"]): c for c in design}, diagnostic)
    return result


def _verify_expansion(seed, old, new):
    a, old_arrays, old_cells, old_diag = old
    b, new_arrays, new_cells, new_diag = new
    for name in BENIGN_PARTS:
        _require(np.array_equal(old_arrays[name], new_arrays[name]), f"seed {seed}: ordered benign {name} changed")
    _require(_numeric_equal(old_diag, new_diag), f"seed {seed}: reference fit/standardization/weights/threshold diagnostics differ")
    expansion = b.audit["attacker_pool_expansion"]
    overlap = b.audit["cross_label_source_overlap"]
    previous = a.audit["attacker_pool_expansion"]
    additions = [i for item in previous["excluded_linked_groups"] for i in item["attack_rows"]]
    _require(np.array_equal(b.attack_test, np.r_[a.attack_test, additions]), "isolated attacker prefix/additions differ")
    removed = expansion["excluded_attack_rows_by_reason"]
    raw, retained = expansion["raw_attack_rows"], expansion["retained_attack_rows"]
    _require(raw == retained + sum(removed.values()) and retained == len(b.attack_test) and
             expansion["previous_eligible_attack_rows"] == len(a.attack_test) and
             expansion["newly_eligible_attack_rows"] == len(additions) and
             expansion["omitted_retained_attack_rows"] == 0 and
             overlap["reference_linked_attack_rows"] == len(additions) and
             b.audit["benign_group_audit_disjoint"] and b.audit["effective_row_purposes_disjoint"],
             f"seed {seed}: row conservation, allocation or source overlap is inconsistent")
    _require(old_cells.keys() == new_cells.keys(), "design grid keys differ")
    for key, before in old_cells.items():
        after = new_cells[key]
        if before["attack_count"] == 0 or not additions:
            _require(("array" in before) == ("array" in after), "unchanged window capacity differs")
            if "array" in before:
                _require(np.array_equal(old_arrays[before["array"]], new_arrays[after["array"]]),
                         "unchanged window membership/order differs")
    return {"seed": seed, "raw_attack_rows": raw, "retained_attack_rows": retained,
            "legacy_eligible_attack_rows": expansion["legacy_test_attack_rows"],
            "isolated_eligible_attack_rows": len(a.attack_test), "unrestricted_eligible_attack_rows": len(b.attack_test),
            "newly_eligible_attack_rows": len(additions), "omitted_retained_attack_rows": 0,
            "independently_recoverable_attack_rows": expansion["independently_recoverable_attack_rows"],
            "added_benign_linked_attack_rows": expansion["added_benign_linked_attack_rows"],
            "same_label_duplicate_attack_rows": removed["same_label_duplicate"],
            "ambiguous_attack_rows": removed["cross_label_ambiguous"],
            "reference_overlap_groups": overlap["reference_group_count"],
            "mixed_groups": overlap["mixed_group_count"],
            "reference_linked_benign_rows": overlap["reference_linked_benign_rows"],
            "reference_shared_source_ids": overlap["reference_shared_source_id_count"],
            "no_expansion": not additions,
            **{f"unchanged_{name}_rows": len(old_arrays[name]) for name in BENIGN_PARTS}}


def _rename(record):
    """The reusable numerical helpers use legacy/full prefixes; outputs name actual policies."""
    def rename(key):
        return "isolated_" + key[len("legacy_"):] if key.startswith("legacy_") else (
            "unrestricted_" + key[len("full_"):] if key.startswith("full_") else key)
    return {rename(k): v for k, v in record.items()}


def _plot(summary, pools, output):
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter, PercentFormatter
    fig = Figure(figsize=(9,4), layout="constrained")
    ax = fig.subplots()
    x = np.arange(len(pools))
    for offset, prefix, color in ((-.2, "isolated", "#41688e"), (.2, "unrestricted", "#23836e")):
        eligible = [p[f"{prefix}_eligible_attack_rows"] for p in pools]
        evaluated = [p[f"{prefix}_evaluated_unique_attack_rows"] for p in pools]
        ax.bar(x+offset, eligible, width=.36, color=color, alpha=.3, label=f"{prefix}: eligible")
        ax.bar(x+offset, evaluated, width=.36, color=color, label=f"{prefix}: evaluated")
    ax.set_xticks(x,[str(p["seed"]) for p in pools]); ax.set_xlabel("Seed"); ax.set_ylabel("Unique retained attacker rows")
    ax.set_title("Eligibility and actual participation across evaluated conditions"); ax.legend(ncol=2)
    fig.savefig(output / "attacker_coverage.png", dpi=150)
    rows = sorted({(r["window_size"], r["condition"]) for r in summary if r["condition"] != "0"})
    cols = sorted({(r["method"], r["decision"]) for r in summary})
    if rows and cols:
        fig = Figure(figsize=(max(9,len(cols)*.75),max(5,len(rows)*.27)),layout="constrained")
        ax=fig.subplots(); values=np.full((len(rows),len(cols)),np.nan)
        for r in summary:
            if r["condition"] != "0" and r["support_status"] == "mutually_supported" and r["delta_mean_tpr"] is not None:
                values[rows.index((r["window_size"],r["condition"])),cols.index((r["method"],r["decision"]))]=r["delta_mean_tpr"]
        limit=max(.05,np.max(np.abs(values[np.isfinite(values)]),initial=0))
        im=ax.imshow(values,aspect="auto",cmap="RdBu",vmin=-limit,vmax=limit); ax.set_facecolor("#dddddd")
        ax.set_xticks(range(len(cols)),[m.replace("official-lott-","official-").replace("paper-lottery-","paper-")+" / "+("fixed" if d.startswith("fixed") else "pooled") for m,d in cols],rotation=65,ha="right",fontsize=7)
        ax.set_yticks(range(len(rows)),[f"Q{s} / {c}" for s,c in rows],fontsize=7)
        fig.colorbar(im,ax=ax,format=FuncFormatter(lambda value, _ : f"{value*100:+.1f}"),label="TPR change (percentage points)")
        ax.set_title("Common supported conditions: unrestricted minus isolated TPR")
        fig.savefig(output / "tpr_comparison.png",dpi=150)
    fig=Figure(figsize=(10,5),layout="constrained"); ax=fig.subplots()
    for method,decision in cols:
        by_size={r["window_size"]:r["unrestricted_mean_fpr"] for r in summary if r["condition"]=="0" and r["method"]==method and r["decision"]==decision and r["support_status"]=="mutually_supported"}
        if by_size:
            sizes=sorted(by_size); ax.plot(sizes,[by_size[s] if by_size[s] is not None else np.nan for s in sizes],marker=".",label=method.replace("official-lott-","o-").replace("paper-lottery-","p-")+" / "+("fixed" if decision.startswith("fixed") else "pooled"))
    ax.axhline(.05,linestyle=":",color="black"); ax.yaxis.set_major_formatter(PercentFormatter(xmax=1)); ax.set_xlabel("Window size"); ax.set_ylabel("Measured mean benign FPR"); ax.set_title("Verified unchanged benign FPR in both protocols"); ax.legend(fontsize=7,ncol=3)
    fig.savefig(output / "unchanged_fpr.png",dpi=150)


def compare_runs(control, follow_up, *, rows, bank_directory, output=None, require_frozen=False):
    """Write controlled comparison or explicit unverified status; never mutate input runs."""
    control, follow_up = Path(control).resolve(), Path(follow_up).resolve()
    output = Path(output).resolve() if output is not None else follow_up / "comparison"
    if output.exists():
        raise FileExistsError(output)
    control, follow_up, output = _validate_destinations(control, follow_up, output)
    try:
        old_lock, new_lock = (_json(run / "lock.json") for run in (control, follow_up))
        inputs = _verify_locks(old_lock, new_lock, rows, bank_directory, require_frozen=require_frozen)
        configs = [_config(lock) for lock in (old_lock, new_lock)]
        old_plans, new_plans = [_canonical_plan(run, rows, config) for run, config in zip((control, follow_up), configs)]
        seeds = configs[0].seeds
        pools = [_verify_expansion(seed, old_plans[seed], new_plans[seed]) for seed in seeds]
        no_gain = {p["seed"] for p in pools if p["no_expansion"]}
        old, old_scores = _read_run_rates(control, old_lock, old_plans, no_gain)
        new, new_scores = _read_run_rates(follow_up, new_lock, new_plans, no_gain)
        _require(_numeric_equal(old_scores, new_scores), "benign-only or no-gain scores/decisions differ")
        _require(old.keys() == new.keys(), "rate grid differs")
        for key in old:
            _require(old[key]["fpr"] == new[key]["fpr"], "measured benign FPR differs")
            if key[2] == "0":
                _require(all(old[key][f] == new[key][f] for f in ("draws","rejects","supported")), "benign support/counts differ")
        legacy_records = _comparisons(old, new, old_plans, new_plans)
        records = [_rename(r) for r in legacy_records]
        summary = [_rename(r) for r in _aggregate(legacy_records)]
        rates = [*_csv(control / "per_seed.csv"), *_csv(follow_up / "per_seed.csv")]
        cells, minima = summarize_rates(rates, seeds)
        common = {_key(r) for r in records if r["support_status"] == "mutually_supported"}
        common_rates = [row if _key(_rate(row)) in common else {**row, "draws":"0", "rejects":"0", "supported":"False", "tpr":"", "fpr":"", "reason":"not mutually supported"} for row in rates]
        _, common_minima = summarize_rates(common_rates, seeds)
        coverage = {prefix:measure_coverage(run) for prefix,run in (("isolated",control),("unrestricted",follow_up))}
        for pool in pools:
            for prefix,value in coverage.items():
                item = next(r for r in value["seeds"] if r["seed"] == pool["seed"])
                _require(item["eligible_attack_rows"] == pool[f"{prefix}_eligible_attack_rows"], "coverage denominator differs")
                actual = item["evaluated_unique_attack_rows"]
                _require(actual + item["never_evaluated_attack_rows"] == item["eligible_attack_rows"], "coverage conservation differs")
                pool.update({f"{prefix}_{k}":item[k] for k in ("planned_unique_attack_rows","evaluated_unique_attack_rows","evaluated_fraction","never_evaluated_attack_rows")})
        timing = {prefix: _json(run / "timing.json")["total_seconds"] for prefix,run in (("isolated",control),("unrestricted",follow_up))}
    except (ValueError, OSError, KeyError, TypeError, IndexError) as exc:
        output.mkdir(parents=True,exist_ok=False)
        write_json(output / "verification.json", {"controlled":False,"reason":str(exc),"control":str(control),"follow_up":str(follow_up),"fresh_pair_recommended":True,"report_complete":False,"comparison_source_sha256":sha256(Path(__file__).read_bytes()).hexdigest()})
        (output / "REPORT.md").write_text(f"# Unverified comparison\n\n{exc}\n\nNo controlled pool-effect claims are made. Investigate the failed invariant first; if the control cannot be verified, use the fresh-pair fallback with the same verified aligned bank.\n",encoding="utf-8")
        raise ValueError(f"Unverified controlled comparison: {exc}") from exc
    output.mkdir(parents=True,exist_ok=False)
    write_csv(output / "pool_counts.csv",pools)
    write_csv(output / "per_seed_comparison.csv",records)
    write_csv(output / "coverage_and_rates.csv",summary)
    write_csv(output / "protocol_cells.csv",cells)
    write_csv(output / "minimum_windows.csv",minima)
    write_csv(output / "minimum_common_windows.csv",common_minima)
    write_csv(output / "newly_supported.csv",[r for r in records if r["support_status"]=="newly_supported"],fields=tuple(records[0]))
    write_json(output / "attacker_coverage.json",coverage)
    write_csv(output / "attacker_coverage_by_condition.csv",[r for value in coverage.values() for r in value["conditions"]])
    write_csv(output / "attacker_coverage_by_seed.csv",[{k:v for k,v in r.items() if not k.endswith("_positions")} for value in coverage.values() for r in value["seeds"]])
    verification = {"controlled":True,"report_complete":True,"comparison_source_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),"control":str(control),"follow_up":str(follow_up),
        "control_lock_sha256":sha256((control/"lock.json").read_bytes()).hexdigest(),"follow_up_lock_sha256":sha256((follow_up/"lock.json").read_bytes()).hexdigest(),
        "inputs":inputs,"settings":new_lock["settings"],"rtol":RTOL,"atol":ATOL,"canonical_memberships":True,
        "exact_benign_windows":True,"exact_benign_decisions":True,"exact_fpr_counts":True,"reference_diagnostics_verified":True,
        "benign_score_records_verified":sum(k[2]=="0" for k in old_scores),"runtime_seconds":timing}
    _plot(summary,pools,output)
    counts=Counter(r["support_status"] for r in records)
    common_attacks=[r for r in records if r["support_status"]=="mutually_supported" and r["attack_count"] and r["isolated_passed"] is not None and r["unrestricted_passed"] is not None]
    lines=["# LOTTERY unrestricted attacker evaluation — verified before/after comparison", "",
           f"Control: `{FULL_ATTACKER_PROTOCOL}`. Follow-up: `{UNRESTRICTED_ATTACKER_PROTOCOL}`.","",
           "Recomputed ordered input/embedding identities and canonical memberships, source-overlap audits, seeded window designs and capacity preflight agree with each protocol. Reference diagnostics and benign scores agree within absolute/relative tolerance 1e-10; benign score decisions, denominators and reject counts agree exactly.","",LIMITATIONS,"","## Attacker eligibility and actual participation", ""]
    lines+=_md_table(("Seed","Raw","Removed duplicate","Removed ambiguous","Retained","Isolated eligible","Unrestricted eligible","Added linked","Mixed reference groups","Shared reference IDs","Isolated evaluated","Unrestricted evaluated","Unrestricted unused"),
        [tuple(p[k] for k in ("seed","raw_attack_rows","same_label_duplicate_attack_rows","ambiguous_attack_rows","retained_attack_rows","isolated_eligible_attack_rows","unrestricted_eligible_attack_rows","newly_eligible_attack_rows","reference_overlap_groups","reference_shared_source_ids","isolated_evaluated_unique_attack_rows","unrestricted_evaluated_unique_attack_rows","unrestricted_never_evaluated_attack_rows")) for p in pools])
    lines+=["","Cross-label links are allowed only for the unrestricted protocol; effective row purposes and benign source groups remain disjoint. Coverage counts distinct sampled row positions, not independent sources, using each protocol's own eligible retained pool denominator. Per-condition coverage and never-evaluated row IDs are retained in the artifacts.","","## Availability and rates",""]
    lines+=_md_table(("Support status","Seed-method-decision-condition cells"),[(s,counts[s]) for s in ("mutually_supported","newly_supported","still_unavailable","lost_support")])
    lines+=["",f"Common comparable attack cells meeting the joint TPR ≥90% / FPR ≤5% target: {sum(r['isolated_passed'] for r in common_attacks)}/{len(common_attacks)} isolated vs {sum(r['unrestricted_passed'] for r in common_attacks)}/{len(common_attacks)} unrestricted.","",
        "A gain in eligible or actually sampled rows need not add feasible cells. Nonrepresentable and duplicate fractions remain distinct from attack/test and method-specific calibration or holdout limitations. Paper precision/sensitivity weighting requires calibration size strictly greater than window size. Unavailable rates are not zero.","","## Minimum effective evaluated windows (all declared seeds)","", "Each reached size meets both targets for every declared seed at that size. Per-seed and all-seed status distinguishes unavailable (no comparable supported size) from not reached (support exists but no size passed). Full-grid and common-grid endpoints are separate.",""]
    lines+=_md_table(("Protocol","Method","Decision","Condition","Status","Queries"),[(r["protocol"],r["method"],r["decision"],r["condition"],r["status"],r["minimum_window_size"] or "-") for r in minima if r["seed"]=="all"])
    lines += ["", "## Endpoint totals", ""]
    lines += _md_table(("Protocol", "Grid", "Reached", "Not reached", "Unavailable"), [
        (protocol, grid, *(sum(r["protocol"] == protocol and r["seed"] == "all" and r["status"] == status for r in endpoints)
            for status in ("reached", "not_reached", "unavailable")))
        for protocol in (FULL_ATTACKER_PROTOCOL, UNRESTRICTED_ATTACKER_PROTOCOL)
        for grid, endpoints in (("full", minima), ("common", common_minima))
    ])
    lines += ["", "## Evidence", "", "Per-seed TPR/FPR denominators and descriptive means, sample standard deviations (missing for one seed), common-supported TPR differences and passing-seed counts are preserved below; negative and null differences are retained.", ""]
    lines += [f"- [{p.name}]({p.name})" for p in sorted(output.iterdir()) if p.is_file()]
    lines.append("- [verification.json](verification.json)")
    (output / "REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    # Publish successful verification only after every report artifact is written.
    write_json(output / "verification.json", verification)
    return output


def fresh_pair(rows, bank_directory, control, follow_up, output, *, threads=4, workers=3, config=None, require_frozen=True):
    import torch
    control, follow_up, output = _validate_destinations(control, follow_up, output, fresh_pair=True)
    if min(threads,workers)<1:
        raise ValueError("threads and workers must be positive")
    embeddings, identity = load_verified_aligned_bank(rows,bank_directory)
    _require(not require_frozen or identity.get("embedding_source")=="frozen-encoder","expected verified frozen BGE encoder bank")
    config = config or Experiment(protocol=FULL_ATTACKER_PROTOCOL,sizes=EXPANDED_SIZES,fractions=EXPANDED_FRACTIONS,minimum_one=True)
    _require(config.protocol==FULL_ATTACKER_PROTOCOL,"fresh control must be the isolated protocol")
    torch.set_num_threads(threads)
    run_experiment(rows,embeddings,identity,config,control,workers=workers)
    run_experiment(rows,embeddings,identity,replace(config,protocol=UNRESTRICTED_ATTACKER_PROTOCOL),follow_up,workers=workers)
    return compare_runs(control,follow_up,rows=rows,bank_directory=bank_directory,output=output,require_frozen=require_frozen)


def main():
    fresh = len(sys.argv)>1 and sys.argv[1]=="fresh-pair"
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("benign","attack","embedding-bank"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    if fresh:
        for name in ("control","follow-up","output"):
            parser.add_argument(f"--{name}",type=Path,required=True)
        parser.add_argument("--threads",type=int,default=4); parser.add_argument("--workers",type=int,default=3)
        options=parser.parse_args(sys.argv[2:])
        try: _validate_destinations(options.control,options.follow_up,options.output,fresh_pair=True)
        except ValueError as exc: parser.error(str(exc))
    else:
        parser.add_argument("control",type=Path); parser.add_argument("follow_up",type=Path); parser.add_argument("--output",type=Path)
        options=parser.parse_args()
    rows=load_rows(options.benign,options.attack)
    if fresh:
        print(fresh_pair(rows,options.embedding_bank,options.control,options.follow_up,options.output,threads=options.threads,workers=options.workers))
    else:
        print(compare_runs(options.control,options.follow_up,rows=rows,bank_directory=options.embedding_bank,output=options.output,require_frozen=True))


if __name__ == "__main__":
    main()


