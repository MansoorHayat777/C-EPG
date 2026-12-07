"""Selection on a shared set of eligible (sample, class, score) pairs.

Scores are costs: smaller is preferred.  Ground-truth labels are deliberately
absent from this interface.  IDs must be stable across selector variants.
"""

from __future__ import annotations

from collections import Counter
from time import perf_counter

import numpy as np


def _quota(value, size):
    if 0 < value < 1:
        return min(size, max(1, int(np.ceil(value * size)))) if size else 0
    return min(size, max(0, int(value)))


def select_pseudolabels(candidate_ids, candidate_class_ids, reliability_scores,
                        eligibility_flags, class_budgets, selector_name, seed=0,
                        config=None):
    """Select unique samples, with deterministic score/class/sample tie breaks.

    `class_budgets` maps canonical class IDs to a fraction or absolute quota.
    `target_count` in config applies to the removal controls after independent
    admission.  Input duplicate (id, class) pairs retain their lowest cost.
    """
    started = perf_counter()
    config = config or {}
    ids = np.asarray(candidate_ids, dtype=np.int64).reshape(-1)
    labels = np.asarray(candidate_class_ids, dtype=np.int64).reshape(-1)
    scores = np.asarray(reliability_scores, dtype=np.float64).reshape(-1)
    eligible = np.asarray(eligibility_flags, dtype=bool).reshape(-1)
    if not (len(ids) == len(labels) == len(scores) == len(eligible)):
        raise ValueError("Candidate arrays must have equal lengths")
    if np.any(~np.isfinite(scores[eligible])):
        raise ValueError("Eligible scores must be finite")
    if np.any(ids < 0) or np.any(labels < 1):
        raise ValueError("IDs must be nonnegative and classes positive")
    # Canonicalize repeated pairs independent of input or class loop order.
    pairs = {}
    for sample, label, score, ok in zip(ids, labels, scores, eligible):
        if ok:
            key = (int(sample), int(label))
            pairs[key] = min(float(score), pairs.get(key, np.inf))
    by_class = {int(c): [] for c in class_budgets}
    by_id = {}
    for (sample, label), score in pairs.items():
        by_class.setdefault(label, []).append((sample, label, score))
        by_id.setdefault(sample, []).append((sample, label, score))
    for group in by_class.values():
        group.sort(key=lambda p: (p[2], p[0]))
    conflict_ids = {sample for sample, claims in by_id.items() if len(claims) > 1}
    original_quota = {c: _quota(class_budgets.get(c, 0), len(group))
                      for c, group in by_class.items()}
    admitted = [p for c in sorted(by_class) for p in by_class[c][:original_quota[c]]]
    admitted_counts = Counter(p[0] for p in admitted)
    pre_dedup_conflicts = sum(v > 1 for v in admitted_counts.values())

    def dedup(points, rule="min"):
        chosen = {}
        for p in points:
            sample = p[0]
            if sample not in chosen or ((p[2], p[1]) < (chosen[sample][2], chosen[sample][1])
                                        if rule == "min" else p[1] > chosen[sample][1]):
                chosen[sample] = p
        return chosen

    if selector_name in ("independent", "post_admission_min_score",
                         "post_admission_min_score_refill", "count_matched_score",
                         "random_removal", "conflict_removal_only",
                         "conflict_removal_count_matched", "fixed_ids_independent_labels",
                         "class_count_matched_independent"):
        selected = dedup(admitted, "last" if selector_name == "independent" else "min")
        if selector_name == "post_admission_min_score_refill":
            counts = Counter(p[1] for p in selected.values())
            # Deterministic global offers; refilling is a separate algorithm.
            offers = sorted((p for group in by_class.values() for p in group
                             if p[0] not in selected), key=lambda p: (p[2], p[1], p[0]))
            for p in offers:
                if p[0] not in selected and counts[p[1]] < original_quota[p[1]]:
                    selected[p[0]] = p
                    counts[p[1]] += 1
        if selector_name.startswith("conflict_removal"):
            selected = {i: p for i, p in selected.items() if i not in conflict_ids}
        if selector_name == "fixed_ids_independent_labels":
            target_ids = np.asarray(config.get("target_ids", []), dtype=np.int64)
            if len(np.unique(target_ids)) != len(target_ids) or not set(target_ids).issubset(selected):
                raise ValueError("Fixed IDs must be unique and admitted by independent selection")
            selected = {int(i): selected[int(i)] for i in target_ids}
        if selector_name == "class_count_matched_independent":
            targets = {int(c): int(v) for c, v in config.get('target_class_counts', {}).items()}
            grouped = {c: sorted((p for p in selected.values() if p[1] == c),
                                 key=lambda p: (p[2], p[0])) for c in by_class}
            if any(v < 0 or v > len(grouped.get(c, [])) for c, v in targets.items()):
                raise ValueError('Target per-class count is infeasible in independent pool')
            selected = {p[0]: p for c, target in targets.items() for p in grouped[c][:target]}
        if selector_name in ("count_matched_score", "random_removal",
                             "conflict_removal_count_matched"):
            target = config.get("target_count")
            if target is None or target < 0 or target > len(selected):
                raise ValueError("A feasible target_count is required")
            points = list(selected.values())
            if selector_name == "random_removal":
                rng = np.random.default_rng(seed)
                keep = set(rng.choice(len(points), size=target, replace=False).tolist())
                points = [p for index, p in enumerate(points) if index in keep]
            else:
                # Cross-class scores are treated only as a fixed ranking cost.
                points = sorted(points, key=lambda p: (p[2], p[1], p[0]))[:target]
            selected = {p[0]: p for p in points}
    elif selector_name == "pre_admission_competitive":
        owners = dedup((p for group in by_class.values() for p in group), "min")
        owned = {c: [] for c in by_class}
        for p in owners.values():
            owned[p[1]].append(p)
        selected = {}
        for c, group in owned.items():
            group.sort(key=lambda p: (p[2], p[0]))
            for p in group[:_quota(class_budgets.get(c, 0), len(group))]:
                selected[p[0]] = p
    elif selector_name == "quota_preserving_competitive":
        # Matches the existing globally cheapest available-offer algorithm.
        selected = {}
        counts = Counter()
        pointers = {c: 0 for c in by_class}
        while True:
            offers = []
            for c, group in by_class.items():
                if counts[c] >= original_quota[c]:
                    continue
                pointer = pointers[c]
                while pointer < len(group) and group[pointer][0] in selected:
                    pointer += 1
                pointers[c] = pointer
                if pointer < len(group):
                    offers.append(group[pointer])
            if not offers:
                break
            p = min(offers, key=lambda p: (p[2], p[1], p[0]))
            selected[p[0]] = p
            counts[p[1]] += 1
            pointers[p[1]] += 1
    else:
        raise ValueError(f"Unknown selector: {selector_name}")
    points = sorted(selected.values(), key=lambda p: p[0])
    selected_ids = np.array([p[0] for p in points], dtype=np.int64)
    selected_labels = np.array([p[1] for p in points], dtype=np.int64)
    selected_scores = np.array([p[2] for p in points], dtype=np.float64)
    counts = Counter(selected_labels.tolist())
    return {
        "selected_ids": selected_ids,
        "selected_labels": selected_labels,
        "selected_scores": selected_scores,
        "class_counts": {c: counts[c] for c in sorted(by_class)},
        "candidate_counts": {c: len(by_class[c]) for c in sorted(by_class)},
        "conflict_counts": {
            "eligible_multi_claimed_samples": len(conflict_ids),
            "admitted_multi_claimed_samples": pre_dedup_conflicts,
            "admitted_pairs": len(admitted),
        },
        "runtime_ms": (perf_counter() - started) * 1000,
        "metadata": {"selector": selector_name, "original_quotas": original_quota,
                     "eligible_pairs": len(pairs), "unique_eligible_samples": len(by_id),
                     "quota_shortfall": {c: original_quota[c] - counts[c] for c in by_class}},
    }
