"""Query records, verified BGE features, and group-disjoint LOTTERY windows."""
from dataclasses import dataclass, replace
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import numpy as np


BGE_MODEL = "BAAI/bge-small-en-v1.5"
BGE_DIMENSION = 384
COMPARATOR_BGE_SHA256 = "55d82df3eec1e93c6890ed36a0914375e374b7fccfc33e25026cf7393ef4856f"
COMPARATOR_PROTOCOL = "locked-grouped-separate-resampled-80-v1"
REFERENCE_FRACTIONS = (0.4, 0.1, 0.5)
SEED_REFERENCE_SPLIT = 7129
SEED_WINDOWS = 1103
LABELS = ("benign", "attack")
REFERENCE_PARTS = ("train", "calibration", "holdout")
LEGACY_ATTACK_SELECTION = "grouped-80-20-test-only"
FULL_ATTACK_SELECTION = "grouped-80-20-plus-attacker-only-development-groups"
UNRESTRICTED_ATTACK_SELECTION = "all-retained-attacker-rows-regardless-of-source-group"


@dataclass(frozen=True)
class TrafficRow:
    id: str
    index: int
    query: str
    label: str


@dataclass(frozen=True)
class Split:
    train: np.ndarray
    calibration: np.ndarray
    holdout: np.ndarray
    benign_test: np.ndarray
    attack_test: np.ndarray
    audit: dict


@dataclass(frozen=True)
class WindowCell:
    size: int
    condition: str
    requested_fraction: float | None
    attack_count: int | None
    actual_fraction: float | None
    windows: np.ndarray | None
    reason: str | None


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def context_of(text):
    marker = "Can you answer this question briefly:"
    if text.startswith("Given this context:") and marker in text:
        return normalize(text.split(marker, 1)[0])
    return None


def load_rows(benign_path, attack_path):
    """Return benign rows followed by attack rows in original JSONL order."""
    rows = []
    for label, path in zip(LABELS, (benign_path, attack_path)):
        count_before = len(rows)
        with Path(path).open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                location = f"{path}:{line_number}"
                try:
                    row = json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"{location}: invalid JSON") from exc
                if not isinstance(row, dict) or type(row.get("index")) is not int or any(
                    not isinstance(row.get(field), str) or not row[field].strip()
                    for field in ("id", "query")
                ):
                    raise ValueError(f"{location}: expected nonempty string id and query and integer index")
                rows.append(TrafficRow(row["id"].strip(), row["index"], row["query"].strip(), label))
        if len(rows) == count_before:
            raise ValueError(f"Empty {label} query file: {path}")
    return tuple(rows)


def _group_rows(rows):
    """Port the comparator's transitive grouping and within-label deduplication."""
    if not rows or any(row.label not in LABELS for row in rows):
        raise ValueError("Expected query rows labeled benign or attack")
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    texts = [normalize(row.query) for row in rows]
    contexts = [context_of(row.query) if row.label == "attack" else None for row in rows]
    seen = {}
    text_labels = {}
    for i, (row, text, context) in enumerate(zip(rows, texts, contexts)):
        text_labels.setdefault(text, set()).add(row.label)
        keys = [("id", row.id), ("text", text)]
        if context is not None:
            keys.append(("context", context))
        for key in keys:
            if key in seen:
                parent[root(i)] = root(seen[key])
            else:
                seen[key] = i

    ambiguous = {text for text, labels in text_labels.items() if len(labels) > 1}
    groups = {}
    retained = {}
    reasons = {"cross_label_rows_removed": 0, "same_label_duplicates_removed": 0}
    for i, row in enumerate(rows):
        text = texts[i]
        if text in ambiguous:
            reasons["cross_label_rows_removed"] += 1
            continue
        group = groups.setdefault(root(i), [])
        key = (row.label, text)
        if key in retained:
            reasons["same_label_duplicates_removed"] += 1
            continue
        group.append(i)
        retained[key] = i
    return list(groups.values()), retained, texts, contexts, ambiguous, reasons


def split_reference(rows, seed, *, reference_fractions=REFERENCE_FRACTIONS, locked_test=None,
                    full_attacker_pool=False, unrestricted_attacker_pool=False):
    """Shuffle intact groups into 80/20 sides, then target benign row shares within development.

    An optional lock supplies the ordered benign and attack test positions. These must
    equal the test membership reproduced from the grouped 80/20 comparator policy.
    Full-pool evaluation is a separate opt-in: it preserves the original allocation
    before promoting whole attacker-only development groups in allocation order.
    """
    if unrestricted_attacker_pool:
        if full_attacker_pool or locked_test is not None:
            raise ValueError("Unrestricted attacker evaluation is incompatible with full-pool promotion or a locked test partition")
        if tuple(reference_fractions) != REFERENCE_FRACTIONS:
            raise ValueError("Unrestricted attacker evaluation must preserve the 40:10:50 reference allocation")
        isolated = split_reference(rows, seed, reference_fractions=reference_fractions, full_attacker_pool=True)
        return _unrestrict_attacker_pool(rows, isolated)
    if full_attacker_pool and locked_test is not None:
        raise ValueError("Full-pool attacker evaluation is incompatible with a locked test partition")
    fractions = np.asarray(reference_fractions, dtype=float)
    if (
        fractions.shape != (3,) or not np.isfinite(fractions).all()
        or (fractions <= 0).any() or not np.isclose(fractions.sum(), 1, rtol=0, atol=1e-12)
    ):
        raise ValueError("Reference fractions must contain three positive shares summing to one")
    groups, retained, texts, contexts, ambiguous, removals = _group_rows(rows)
    np.random.default_rng(seed).shuffle(groups)
    boundary = 4 * len(groups) // 5
    development, test = groups[:boundary], groups[boundary:]
    rng = np.random.default_rng(np.random.SeedSequence([seed, SEED_REFERENCE_SPLIT]))
    rng.shuffle(development)
    allocations = {part: [] for part in REFERENCE_PARTS}
    counts = {part: 0 for part in REFERENCE_PARTS}
    development_benign = sum(rows[i].label == "benign" for group in development for i in group)
    name_index = 0
    boundaries = np.cumsum(fractions) * development_benign
    assigned = 0
    for group in development:
        while name_index < 2 and assigned >= boundaries[name_index]:
            name_index += 1
        name = REFERENCE_PARTS[name_index]
        allocations[name].append(group)
        n_benign = sum(rows[i].label == "benign" for i in group)
        assigned += n_benign
        counts[name] += n_benign
    allocations["test"] = test

    expansion = None
    if full_attacker_pool:
        legacy_membership = {part: list(members) for part, members in allocations.items()}
        legacy_attack = [i for group in test for i in group if rows[i].label == "attack"]
        promoted, linked = [], []
        for part in REFERENCE_PARTS:
            remaining = []
            for group in allocations[part]:
                attack_rows = [i for i in group if rows[i].label == "attack"]
                if attack_rows and len(attack_rows) == len(group):
                    promoted.append({"from": part, "group": group, "attack_rows": attack_rows})
                else:
                    remaining.append(group)
                    if attack_rows:
                        linked.append({"partition": part, "group": group, "attack_rows": attack_rows,
                                       "reason": "group contains retained benign reference rows"})
            allocations[part] = remaining
        test = [*test, *(item["group"] for item in promoted)]
        allocations["test"] = test
        removed = {
            "cross_label_ambiguous": [i for i, row in enumerate(rows) if texts[i] in ambiguous],
            "same_label_duplicate": [i for i, row in enumerate(rows) if texts[i] not in ambiguous
                                     and retained[(row.label, texts[i])] != i],
        }
        excluded_by_reason = {reason: sum(rows[i].label == "attack" for i in positions)
                              for reason, positions in removed.items()}
        promoted_rows = sum(len(item["attack_rows"]) for item in promoted)
        linked_rows = sum(len(item["attack_rows"]) for item in linked)
        retained_attack = sum(rows[i].label == "attack" for i in retained.values())
        expanded_attack = len(legacy_attack) + promoted_rows
        raw_attack = sum(row.label == "attack" for row in rows)
        if retained_attack != expanded_attack + linked_rows or raw_attack != retained_attack + sum(excluded_by_reason.values()):
            raise ValueError("Attacker promotion did not conserve raw and retained rows")
        expansion = {
            "raw_attack_rows": raw_attack,
            "retained_attack_rows": retained_attack,
            "legacy_test_attack_rows": len(legacy_attack),
            "promoted_attack_rows": promoted_rows,
            "eligible_test_attack_rows": expanded_attack,
            "excluded_linked_attack_rows": linked_rows,
            "excluded_raw_attack_rows": sum(excluded_by_reason.values()),
            "excluded_attack_rows_by_reason": {**excluded_by_reason, "linked_benign_reference": linked_rows},
            "legacy_group_counts": {part: len(members) for part, members in legacy_membership.items()},
            "legacy_group_membership": legacy_membership,
            "promoted_groups": promoted,
            "excluded_linked_groups": linked,
            "removed_raw_row_positions": removed,
            "promoted_group_count": len(promoted),
            "excluded_linked_group_count": len(linked),
            "no_expansion": not promoted,
        }

    def row_positions(members, label):
        return np.array([i for group in members for i in group if rows[i].label == label], dtype=np.int64)

    test_rows = {label: row_positions(test, label) for label in LABELS}
    if locked_test is not None:
        if set(locked_test) != set(LABELS):
            raise ValueError("Locked test partition must declare benign and attack positions")
        for label in LABELS:
            locked = np.asarray(locked_test[label])
            if locked.ndim != 1 or locked.dtype.kind not in "iu" or not np.array_equal(
                np.sort(locked), np.sort(test_rows[label])
            ):
                raise ValueError(f"Locked {label} test partition disagrees with the grouped split")
            test_rows[label] = locked.astype(np.int64)

    # Verify every eligible group and every audited key has a single purpose.
    key_owners = {"id": {}, "normalized_text": {}, "attack_context": {}}
    seen_positions = set()
    membership = {}
    for part, members in allocations.items():
        membership[part] = members
        for group in members:
            for i in group:
                if i in seen_positions:
                    raise ValueError("Query row assigned to both development/reference and test")
                seen_positions.add(i)
                for name, key in zip(key_owners, (rows[i].id, texts[i], contexts[i])):
                    if key is not None and key_owners[name].setdefault(key, part) != part:
                        raise ValueError(f"Grouping key crosses split purposes: {name}")
    if seen_positions != set(retained.values()) or sum(counts.values()) != development_benign:
        raise ValueError("Grouped split did not conserve eligible queries")

    audit = {
        "grouping_policy": "id-text-available-context",
        "recognized_attack_context_rows": sum(context is not None for context in contexts),
        "source_independence": "Only query ID, normalized text and recognized attack context are audited",
        "group_split_seed": seed,
        "reference_split_stream": [seed, SEED_REFERENCE_SPLIT],
        "input_row_counts": {label: sum(row.label == label for row in rows) for label in LABELS},
        "cross_label_unique_texts_removed": len(ambiguous),
        **removals,
        "group_targets": {"development": 0.8, "test": 0.2},
        "reference_targets": dict(zip(REFERENCE_PARTS, fractions.tolist())),
        "group_counts": {part: len(members) for part, members in allocations.items()},
        "total_groups": len(groups),
        "rows": {**counts, "benign_test": len(test_rows["benign"]), "attack_test": len(test_rows["attack"])},
        "eligible_development_benign": development_benign,
        "ignored_development_attack": sum(rows[i].label == "attack"
                                          for part in REFERENCE_PARTS for group in allocations[part] for i in group),
        "group_membership": membership,
        "group_audit_disjoint": True,
        "tested_locked_membership": locked_test is not None,
        "attacker_selection_policy": FULL_ATTACK_SELECTION if full_attacker_pool else LEGACY_ATTACK_SELECTION,
    }
    if expansion is not None:
        audit["attacker_pool_expansion"] = expansion
        if len(test_rows["attack"]) != expansion["eligible_test_attack_rows"] or not np.array_equal(
            test_rows["attack"][:len(legacy_attack)], np.asarray(legacy_attack, dtype=np.int64)
        ):
            raise ValueError("Expanded attacker test order does not preserve original eligibility")
    return Split(
        *(row_positions(allocations[part], "benign") for part in REFERENCE_PARTS),
        test_rows["benign"], test_rows["attack"], audit,
    )


def _unrestrict_attacker_pool(rows, isolated):
    """Retain ordered benign purposes and append linked attacks after the isolated prefix.

    Original source-group provenance remains separate from effective row roles: a
    source group linked via IDs, text or context need not have one effective role.
    """
    old = isolated.audit["attacker_pool_expansion"]
    linked = old["excluded_linked_groups"]
    original = old["legacy_group_membership"]
    additions = [i for item in linked for i in item["attack_rows"]]
    attacks = np.concatenate((isolated.attack_test, np.asarray(additions, dtype=np.int64)))
    parts = {part: getattr(isolated, part).tolist() for part in (*REFERENCE_PARTS, "benign_test")}
    parts["attack_test"] = attacks.tolist()
    all_effective = [i for positions in parts.values() for i in positions]
    retained = {i for groups in original.values() for group in groups for i in group}
    if len(all_effective) != len(set(all_effective)) or set(all_effective) != retained:
        raise ValueError("Unrestricted split did not conserve distinct retained row purposes")
    if any(rows[i].label != ("attack" if part == "attack_test" else "benign")
           for part, positions in parts.items() for i in positions):
        raise ValueError("Unrestricted split assigned traffic to an incorrect label purpose")
    if len(attacks) != old["retained_attack_rows"]:
        raise ValueError("Unrestricted split omitted retained attacker rows")

    overlaps = []
    benign_owner = {i: part for part, positions in parts.items() if part != "attack_test" for i in positions}
    for part, groups in original.items():
        for group in groups:
            benign = [i for i in group if rows[i].label == "benign"]
            attacker = [i for i in group if rows[i].label == "attack"]
            if len({benign_owner[i] for i in benign}) > 1:
                raise ValueError("Unrestricted split changed benign source-group isolation")
            if not benign or not attacker:
                continue
            ids = sorted({rows[i].id for i in benign} & {rows[i].id for i in attacker})
            overlaps.append({
                "original_partition": part, "group": group,
                "benign_rows": benign, "attack_rows": attacker,
                "shared_source_ids": ids,
                "benign_source_ids": sorted({rows[i].id for i in benign}),
                "attacker_source_ids": sorted({rows[i].id for i in attacker}),
                "recognized_attack_context_sha256": sorted({digest(context) for i in attacker
                                                            if (context := context_of(rows[i].query)) is not None}),
            })
    reference_overlaps = [item for item in overlaps if item["original_partition"] != "test"]
    reference_ids = sorted({source_id for item in reference_overlaps for source_id in item["shared_source_ids"]})
    removed_counts = {reason: count for reason, count in old["excluded_attack_rows_by_reason"].items()
                      if reason != "linked_benign_reference"}
    audit = {**isolated.audit}
    audit.pop("attacker_pool_expansion")
    audit.update({
        "attacker_selection_policy": UNRESTRICTED_ATTACK_SELECTION,
        "group_counts": old["legacy_group_counts"],
        "group_membership": original,
        "group_membership_role": "original grouped allocation provenance, not effective row assignments",
        "group_audit_disjoint": not reference_overlaps,
        "benign_group_audit_disjoint": True,
        "effective_row_purposes_disjoint": True,
        "effective_row_membership": parts,
        "ignored_development_attack": 0,
        "rows": {**audit["rows"], "attack_test": len(attacks)},
        "source_independence": "Cross-label source-group overlap is permitted; benign source groups remain isolated. "
                               "Neither grouping nor row disjointness establishes user or campaign independence.",
        "attacker_pool_expansion": {
            "raw_attack_rows": old["raw_attack_rows"],
            "retained_attack_rows": old["retained_attack_rows"],
            "legacy_test_attack_rows": old["legacy_test_attack_rows"],
            "previous_selection_policy": FULL_ATTACK_SELECTION,
            "previous_eligible_attack_rows": len(isolated.attack_test),
            "newly_eligible_attack_rows": len(additions),
            "eligible_test_attack_rows": len(attacks),
            "omitted_retained_attack_rows": 0,
            "independently_recoverable_attack_rows": old["promoted_attack_rows"],
            "added_benign_linked_attack_rows": len(additions),
            "excluded_raw_attack_rows": old["excluded_raw_attack_rows"],
            "excluded_attack_rows_by_reason": removed_counts,
            "removed_raw_row_positions": old["removed_raw_row_positions"],
            "isolated_promoted_groups": old["promoted_groups"],
            "newly_eligible_linked_groups": linked,
            "no_expansion": not additions,
        },
        "cross_label_source_overlap": {
            "groups": overlaps,
            "mixed_group_count": len(overlaps),
            "reference_group_count": len(reference_overlaps),
            "reference_linked_attack_rows": sum(len(item["attack_rows"]) for item in reference_overlaps),
            "reference_linked_benign_rows": sum(len(item["benign_rows"]) for item in reference_overlaps),
            "reference_shared_source_ids": reference_ids,
            "reference_shared_source_id_count": len(reference_ids),
        },
    })
    if audit["cross_label_source_overlap"]["reference_linked_attack_rows"] != len(additions):
        raise ValueError("Unrestricted overlap evidence does not account for added rows")
    return replace(isolated, attack_test=attacks, audit=audit)


def window_conditions(split, size, fractions, *, minimum_one=False):
    """Resolve exact compositions and capacity before sampling any windows."""
    if type(size) is not int or size < 1:
        raise ValueError("Window size must be a positive integer")
    requested = [Fraction(str(fraction)) for fraction in fractions]
    if any(fraction < 0 or fraction > 1 for fraction in requested) or len(set(requested)) != len(requested):
        raise ValueError("Expected distinct requested fractions between zero and one")
    conditions = [
        (f"{float(fraction):.15g}", float(fraction), fraction * size)
        for fraction in requested
    ]
    used_counts = {int(count) for _, _, count in conditions if count.denominator == 1}
    if minimum_one:
        conditions.append(("minimum-one", None, Fraction(1)))

    cells = []
    for name, fraction, expected_count in conditions:
        if expected_count.denominator != 1:
            cells.append(WindowCell(size, name, fraction, None, None, None, "fraction is not exactly representable"))
            continue
        count = int(expected_count)
        if name == "minimum-one" and count in used_counts:
            reason = "duplicate of exact one-attacker condition"
        elif count > len(split.attack_test) or size - count > len(split.benign_test):
            reason = (
                f"test capacity: available benign={len(split.benign_test)}, attack={len(split.attack_test)}"
                f". Required benign={size - count}, attack={count}"
            )
        else:
            reason = None
        cells.append(WindowCell(size, name, fraction, count, count / size, None, reason))
    return tuple(cells)


def draw_windows(split, seed, size, fractions, draws, *, minimum_one=False):
    """Draw exact-count windows, retaining unsupported and duplicate conditions."""
    if type(draws) is not int or draws < 1:
        raise ValueError("Draw count must be a positive integer")
    cells = []
    for condition in window_conditions(split, size, fractions, minimum_one=minimum_one):
        if condition.reason is not None:
            cells.append(condition)
            continue
        count = condition.attack_count
        rng = np.random.default_rng(np.random.SeedSequence([seed, SEED_WINDOWS, size, count]))
        windows = np.empty((draws, size), dtype=np.int64)
        for row in windows:
            row[:size-count] = rng.choice(split.benign_test, size-count, replace=False)
            row[size-count:] = rng.choice(split.attack_test, count, replace=False)
            rng.shuffle(row)
        cells.append(replace(condition, windows=windows))
    return tuple(cells)


def _stable_dataset_hashes(rows):
    return {
        label: digest(json.dumps([
            {"id": row.id, "query": row.query} for row in rows if row.label == label
        ], ensure_ascii=False, sort_keys=True))
        for label in LABELS
    }


def row_fingerprint(rows):
    return digest(json.dumps([
        [row.label, row.id, row.index, row.query] for row in rows
    ], ensure_ascii=False))


def locked_file(protocol_dir, lock, name):
    """Return a protocol member only after checking containment and its digest."""
    protocol_dir = Path(protocol_dir).resolve()
    path = (protocol_dir / name).resolve()
    expected = lock.get("files", {}).get(name)
    if not path.is_relative_to(protocol_dir) or expected is None or sha256_file(path) != expected:
        raise ValueError(f"Locked artifact failed integrity verification: {name}")
    return path


def load_locked_bank(rows, protocol_dir, benign_path=None, attack_path=None):
    """Verify the existing comparator's BGE bank and map raw positions by literal text."""
    protocol_dir = Path(protocol_dir).resolve()
    lock = json.loads((protocol_dir / "lock.json").read_text(encoding="utf-8"))
    identity = lock.pop("lock_id", None)
    if lock.get("status") != "complete" or digest(json.dumps(lock, sort_keys=True)) != identity:
        raise ValueError("Incomplete or modified protocol lock")
    settings = lock.get("settings", {})
    encoder = lock.get("encoder", {})
    if (
        lock.get("protocol") != COMPARATOR_PROTOCOL or settings.get("dataset") != "model_leeching"
        or encoder.get("model") != settings.get("embedding_model")
        or not isinstance(encoder.get("model"), str)
        or encoder["model"].replace("\\", "/").split("/")[-1] != BGE_MODEL.split("/")[-1]
        or encoder.get("local_files_sha256") != COMPARATOR_BGE_SHA256
        or encoder.get("prefix") != "" or settings.get("query_prefix") != ""
        or encoder.get("revision") != settings.get("embedding_revision") or encoder.get("revision") is not None
        or encoder.get("normalize") is not True
    ):
        raise ValueError("Incompatible comparator protocol or frozen BGE encoder identity")
    if settings.get("split_policy") != "grouped-train-test" or settings.get("grouped_train_fraction") != 0.8:
        raise ValueError("Incompatible comparator grouped split")
    if lock.get("data_sha256") != _stable_dataset_hashes(rows):
        raise ValueError("Dataset content or order disagrees with the comparator lock")
    if (benign_path is None) != (attack_path is None):
        raise ValueError("Provide both source file paths or neither")
    raw_hashes = None
    if benign_path is not None:
        if tuple(rows) != load_rows(benign_path, attack_path):
            raise ValueError("Explicit source files disagree with supplied query rows")
        raw_hashes = {label: sha256_file(path) for label, path in zip(LABELS, (benign_path, attack_path))}

    embeddings_path = locked_file(protocol_dir, lock, "embeddings.npy")
    manifest_path = locked_file(protocol_dir, lock, "embedding_manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    text_by_digest = {digest(row.query): row.query for row in rows}
    if (
        not isinstance(manifest, list) or any(not isinstance(value, str) for value in manifest)
        or len(set(manifest)) != len(manifest) or not set(manifest).issubset(text_by_digest)
    ):
        raise ValueError("Embedding manifest contains unknown or duplicate query identities")
    texts = [text_by_digest[key] for key in manifest]
    if texts != sorted(texts):
        raise ValueError("Embedding manifest is not in declared literal-text order")
    encoder_settings = {key: value for key, value in encoder.items() if key != "cache_key"}
    cache_key = hashlib.sha256(json.dumps(encoder_settings, sort_keys=True).encode())
    for text in texts:
        cache_key.update(json.dumps(text, ensure_ascii=False).encode("utf-8") + b"\n")
    if cache_key.hexdigest() != encoder.get("cache_key"):
        raise ValueError("BGE cache key disagrees with encoder and literal-text order")

    bank = np.load(embeddings_path, allow_pickle=False)
    _verify_bge_matrix(bank, len(manifest))
    index_by_digest = {key: i for i, key in enumerate(manifest)}
    row_to_bank = np.array([index_by_digest.get(digest(row.query), -1) for row in rows], dtype=np.int64)
    _, retained, _, _, _, _ = _group_rows(rows)
    if any(row_to_bank[i] == -1 for i in retained.values()):
        raise ValueError("Comparator embedding bank omits an eligible query representative")
    missing = np.flatnonzero(row_to_bank == -1)
    provenance = {
        "embedding_source": "locked-comparator-bank",
        "source_lock_id": identity,
        "protocol": lock["protocol"],
        "encoder": encoder,
        "embedding_sha256": lock["files"]["embeddings.npy"],
        "embedding_manifest_sha256": lock["files"]["embedding_manifest.json"],
        "comparator_data_sha256": lock["data_sha256"],
        "source_file_sha256": raw_hashes,
        "dataset_rows_sha256": row_fingerprint(rows),
        "embedding_bank_rows": len(bank),
        "unrepresented_discarded_rows": len(missing),
    }
    return bank, provenance, row_to_bank


def load_locked_embeddings(rows, protocol_dir, benign_path=None, attack_path=None):
    """Return verified embeddings in traffic-row order for the reference-only runner."""
    bank, provenance, mapping = load_locked_bank(rows, protocol_dir, benign_path, attack_path)
    return align_locked_embeddings(rows, bank, mapping), provenance


def align_locked_embeddings(rows, bank, mapping):
    # Exact matching is required for every eligible representative. A discarded
    # same-text row can use a genuine vector for its canonical normalized text.
    bank_by_text = {normalize(row.query): int(index) for row, index in zip(rows, mapping) if index >= 0}
    mapping = mapping.copy()
    for i in np.flatnonzero(mapping < 0):
        matched = bank_by_text.get(normalize(rows[i].query))
        if matched is None:
            raise ValueError("Comparator bank cannot align a discarded query. Use freshly verified embeddings.")
        mapping[i] = matched
    return bank[mapping]


def _verify_bge_matrix(matrix, row_count):
    if (
        matrix.shape != (row_count, BGE_DIMENSION) or matrix.dtype != np.float32
        or not np.isfinite(matrix).all()
        or not np.allclose(np.linalg.norm(matrix, axis=1), 1, rtol=0, atol=2e-5)
    ):
        raise ValueError("Expected finite row-aligned normalized 384D BGE float32 embeddings")


def _local_model_fingerprint(path):
    result = hashlib.sha256()
    for file in sorted(p for p in path.rglob("*") if p.is_file() and ".cache" not in p.parts):
        result.update(file.relative_to(path).as_posix().encode())
        with file.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                result.update(chunk)
    return result.hexdigest()


def encode_embeddings(rows, *, model_path=None, revision=None, device="cpu", batch_size=64):
    """Encode with the exact local benchmark snapshot or an explicit frozen BGE revision."""
    if model_path is None:
        if not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
            raise ValueError("Supply a verified local BGE snapshot or a 40-digit Hugging Face revision")
        model = BGE_MODEL
        identity = {}
    else:
        path = Path(model_path).resolve()
        if not path.is_dir() or _local_model_fingerprint(path) != COMPARATOR_BGE_SHA256:
            raise ValueError("Local BGE snapshot does not match the benchmark encoder fingerprint")
        if revision is not None:
            raise ValueError("Local BGE snapshots are identified by their files, without a revision")
        model = str(path)
        identity = {"local_files_sha256": COMPARATOR_BGE_SHA256}

    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(model, device=device, revision=revision)
    texts = [row.query for row in rows]
    embeddings = np.asarray(encoder.encode(
        texts, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True,
    ), dtype=np.float32)
    _verify_bge_matrix(embeddings, len(texts))
    return embeddings, {
        "embedding_source": "frozen-encoder",
        "encoder": {**identity, "model": model, "revision": revision, "normalize": True, "prefix": ""},
        "encoding_device": str(device),
        "dataset_rows_sha256": row_fingerprint(rows),
        "embedding_sha256": hashlib.sha256(embeddings.tobytes()).hexdigest(),
    }
