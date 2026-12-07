# -*- coding:utf-8 -*-
"""
Core Enhanced Prototype Guidance (EPG) and Collaborative Progressive
Self-Training (CPST) components, including normalization, sample selection,
training-pool management, COU, and FIU.
"""
import numpy as np
import json
import os
from time import perf_counter
from typing import Dict, Tuple, List
import torch

# ==================== Normalization ====================

def compute_normalization_stats(hsi_cube, lidar_map, valid_mask, save_path='results/normalization_stats.json'):
    """
    Compute and save z-score normalization statistics.
    
    Args:
        hsi_cube: HSI cube with shape (H, W, D).
        lidar_map: LiDAR map with shape (H, W) or (H, W, C).
        valid_mask: Boolean mask where True indicates a valid pixel.
        save_path: Output path for the statistics.
    
    Returns:
        stats_dict: Dictionary containing means and standard deviations.
    """
    H, W, D = hsi_cube.shape
    
    # Compute HSI statistics for each band.
    hsi_means = []
    hsi_stds = []
    
    print("Computing HSI normalization statistics...")
    for band in range(D):
        band_data = hsi_cube[:, :, band]
        valid_data = band_data[valid_mask]
        
        mean_val = np.mean(valid_data)
        std_val = np.std(valid_data)
        
        hsi_means.append(float(mean_val))
        hsi_stds.append(float(std_val))
    
    # Compute LiDAR statistics after removing invalid values.
    print("Computing LiDAR normalization statistics...")
    lidar_valid = lidar_map[valid_mask]
    
    # Remove NaN and infinite values.
    lidar_valid = lidar_valid[~np.isnan(lidar_valid)]
    lidar_valid = lidar_valid[~np.isinf(lidar_valid)]
    
    # Clip to the 1st and 99th percentiles.
    p1, p99 = np.percentile(lidar_valid, [1, 99])
    lidar_clipped = np.clip(lidar_valid, p1, p99)
    
    lidar_mean = float(np.mean(lidar_clipped))
    lidar_std = float(np.std(lidar_clipped))
    
    # Build the statistics dictionary.
    stats_dict = {
        'hsi_means': hsi_means,
        'hsi_stds': hsi_stds,
        'lidar_mean': lidar_mean,
        'lidar_std': lidar_std,
        'lidar_p1': float(p1),
        'lidar_p99': float(p99),
        'num_bands': D,
        'valid_pixels': int(np.sum(valid_mask))
    }
    
    # Save the statistics.
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w') as f:
        json.dump(stats_dict, f, indent=2)
    
    print(f"Normalization statistics saved to: {save_path}")
    print(f"  - HSI bands: {D}")
    print(f"  - Valid pixels: {np.sum(valid_mask)}")
    print(f"  - LiDAR range: [{p1:.2f}, {p99:.2f}]")
    
    return stats_dict

def normalize_with_stats(hsi_cube, lidar_map, stats_path='results/normalization_stats.json'):
    """
    Normalize HSI and LiDAR data using saved z-score statistics.
    
    Args:
        hsi_cube: Raw HSI data with shape (H, W, D).
        lidar_map: Raw LiDAR data with shape (H, W) or (H, W, C).
        stats_path: Path to the normalization statistics.
    
    Returns:
        hsi_normalized: Normalized HSI data.
        lidar_normalized: Normalized LiDAR data.
    """
    # Load statistics.
    with open(stats_path, 'r') as f:
        stats = json.load(f)
    
    H, W, D = hsi_cube.shape
    hsi_normalized = np.zeros_like(hsi_cube, dtype=np.float32)
    
    # Normalize HSI bands.
    for band in range(D):
        mean = stats['hsi_means'][band]
        std = stats['hsi_stds'][band]
        if std == 0:
            std = 1e-8
        hsi_normalized[:, :, band] = (hsi_cube[:, :, band] - mean) / std
    
    # Normalize LiDAR channels.
    lidar_clipped = np.clip(lidar_map, stats['lidar_p1'], stats['lidar_p99'])
    lidar_clipped = np.nan_to_num(lidar_clipped, nan=stats['lidar_mean'])
    lidar_normalized = (lidar_clipped - stats['lidar_mean']) / stats['lidar_std']
    
    return hsi_normalized, lidar_normalized



# DETERMINISTIC_RANKING_V1
# Opt-in only: set PGPL_DETERMINISTIC_RANKING=1. Historical behaviour is the default.
def _stable_order(scores, pixel_ids):
    # Float64 ordering is applied to supplied scores. This does not recompute
    # upstream SAM, LiDAR or normalisation costs in float64.
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    ids = np.asarray(pixel_ids, dtype=np.int64).reshape(-1)
    if len(scores) != len(ids) or not np.all(np.isfinite(scores)):
        raise ValueError('Ranking inputs must be same length and finite')
    return np.lexsort((ids, scores))

def _stable_rank(scores, pixel_ids):
    if os.environ.get('PGPL_DETERMINISTIC_RANKING') == '1':
        return _stable_order(scores, pixel_ids)
    return np.argsort(scores)

# ==================== EPG ====================

def build_epg_unit_vectors(hsi_cube, valid_mask):
    """
    Build L2-normalized spectral vectors for EPG.
    
    Args:
        hsi_cube: HSI data with shape (H, W, D).
        valid_mask: Mask of valid pixels with shape (H, W).
    
    Returns:
        X_unit: L2-normalized spectral vectors with shape (N, D).
        coords: Corresponding row-column coordinates with shape (N, 2).
    """
    H, W, D = hsi_cube.shape
    
    # Extract valid pixels.
    coords = np.argwhere(valid_mask)  # (N, 2)
    X = hsi_cube[valid_mask]  # (N, D)
    
    # Apply L2 normalization.
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1  # Avoid division by zero.
    X_unit = X / norms
    
    return X_unit.astype(np.float32), coords

def compute_sam_matrix(X_unit, S_c):
    """
    Compute the spectral angle mapper (SAM) distance matrix.
    
    Args:
        X_unit: L2-normalized query spectra with shape (N, D).
        S_c: L2-normalized seed spectra with shape (M, D).
    
    Returns:
        SAM_c: SAM matrix with shape (N, M), measured in radians.
    """
    # Compute cosine similarity.
    cos_sim = np.dot(X_unit, S_c.T)  # (N, M)
    
    # Clip values to avoid numerical errors in arccos.
    cos_sim = np.clip(cos_sim, -1.0, 1.0)
    
    # Convert cosine similarity to angles in radians.
    SAM_c = np.arccos(cos_sim)
    
    return SAM_c

def epg_sample_selection(
    hsi_cube,
    lidar_map,
    gt_map,
    seeds_dict,
    gold_train_mask,
    test_mask,
    T_sam=0.15,
    T_h=0.75,
    topk_per_class=2000,
    lambda_epg=0.5,
    exclude_test_from_candidates=True,
    competitive_assignment=False,
    quota_competitive_assignment=False,
    houston_control_policy=None,
    selector_name=None,
    selector_seed=0,
    selector_target_count=None,
    candidate_cache_path=None,
    candidate_cache_input=None,
    selector_fixed_ids_path=None,
    selector_class_counts_path=None,
    valid_mask_override=None,
    timings_out=None,
    selection_mask_path='results/epg_selection_mask.npy',
    selection_labels_path='results/epg_labels.npy'
):
    """
    Select EPG samples using spectral-angle and height constraints.
    
    Args:
        hsi_cube: Normalized HSI data with shape (H, W, D).
        lidar_map: Z-score-normalized LiDAR data.
        gt_map: Ground-truth label map.
        seeds_dict: Seed dictionary in class-to-coordinate format.
        gold_train_mask: Mask of gold labels.
        test_mask: Test-set mask.
        T_sam: SAM threshold in radians.
        T_h: Height-difference threshold in z-score units.
        topk_per_class: Number or ratio of Top-K samples per class.
        lambda_epg: Weight between SAM and height difference.
    
    Returns:
        training_pool: Selected training-pool dictionary.
        preparation_pool: Preparation-pool mask.
    """
    selection_started = perf_counter()
    score_compute_seconds = 0.0
    selector_seconds = None
    H, W, D = hsi_cube.shape
    if lidar_map.ndim == 2:
        lidar_cube = lidar_map[..., np.newaxis]
    elif lidar_map.ndim == 3:
        lidar_cube = lidar_map
    else:
        raise ValueError("Unsupported LiDAR dimensionality")
    lidar_cube = np.asarray(lidar_cube, dtype=np.float32)
    lidar_channels = lidar_cube.shape[-1]
    valid_mask = (gt_map != 0) if valid_mask_override is None else np.asarray(valid_mask_override, dtype=bool)
    if valid_mask.shape != gt_map.shape:
        raise ValueError('valid_mask_override shape must match the scene')
    if np.any(gold_train_mask & ~valid_mask):
        raise ValueError('Gold support coordinates must lie in the valid-data mask')
    
    print("\n========== EPG Sample Selection ==========")
    print(
        f"Parameters: T_sam={T_sam:.3f} rad ({T_sam*180/np.pi:.1f} deg), "
        f"T_h={T_h:.2f} sigma, lambda_epg={lambda_epg:.3f}"
    )
    if 0 < topk_per_class < 1:
        print(f"Top-K per class: {topk_per_class*100:.1f}% of candidates")
    else:
        print(f"Top-K per class: {topk_per_class}")
    
    # Build normalized vectors for EPG.
    print("\nBuilding normalized EPG vectors...")
    X_unit, all_coords = build_epg_unit_vectors(hsi_cube, valid_mask)
    h_all = lidar_cube[valid_mask].reshape(-1, lidar_channels)  # (N, C)
    if len(h_all) == 0:
        raise ValueError("No valid pixels are available for EPG sample selection")

    h_range_vec = h_all.max(axis=0) - h_all.min(axis=0)
    h_range = float(np.linalg.norm(h_range_vec))
    if h_range < 1e-6:
        h_range = 1e-6
    print(f"Valid pixels: {len(X_unit)}, LiDAR range norm: {h_range:.4f}")
    
    # Initialize selection masks.
    epg_selection_mask = np.zeros((H, W), dtype=bool)
    epg_labels = np.zeros((H, W), dtype=int)
    epg_scores = np.zeros((H, W), dtype=float)
    # In the original independent selection mode, class loops can select the
    # same coordinate more than once and the final loop silently overwrites its
    # pseudo-label.  Competitive mode assigns every eligible coordinate to its
    # lowest-score class before applying class-balanced Top-K admission.
    competitive_scores = np.full((H, W), np.inf, dtype=np.float64)
    competitive_labels = np.zeros((H, W), dtype=int)
    quota_candidates = {}
    # Houston controls retain eligible per-class candidates and their ORIGINAL
    # reliability costs. No GT labels are consulted to choose pseudo-labels.
    h2018_candidates = {}
    if houston_control_policy not in (None, 'post_admission_min_score',
                                     'class_count_matched', 'uncontested_first_matched'):
        raise ValueError('Unknown Houston control policy')
    shared_candidate_ids = []
    shared_candidate_classes = []
    shared_candidate_scores = []
    shared_budgets = {}
    if competitive_assignment:
        print('Selection mode: competitive unique class assignment')
    if quota_competitive_assignment:
        print('Selection mode: quota-preserving competitive assignment')
    
    # Process each class.
    num_classes = len(seeds_dict)
    selected_per_class = {}
    
    for class_key, seed_coords in seeds_dict.items():
        if len(seed_coords) == 0:
            print(f"\n{class_key}: no seed samples; skipping")
            continue
        
        class_id = int(class_key.split('_')[1])
        seed_coords = np.array(seed_coords)  # (M, 2) [row, col]
        
        # Extract seed spectra and heights.
        S_c = []
        h_seed_c = []
        for row, col in seed_coords:
            spectrum = hsi_cube[row, col]  # (D,)
            norm = np.linalg.norm(spectrum)
            if norm > 0:
                S_c.append(spectrum / norm)
            else:
                S_c.append(spectrum)
            lidar_vec = lidar_cube[row, col].reshape(-1)
            h_seed_c.append(lidar_vec)

        S_c = np.array(S_c)  # (M, D)
        h_seed_c = np.array(h_seed_c, dtype=np.float32)  # (M, C)

        score_started = perf_counter()
        # Compute SAM distances.
        SAM_c = compute_sam_matrix(X_unit, S_c)  # (N, M)

        # Eq. (1) and Eq. (2) in the paper take independent minima over
        # the class seed set.  The spectrally nearest seed need not be the
        # closest in elevation, so do not couple the two criteria.
        sam_best = SAM_c.min(axis=1)
        height_residuals = np.linalg.norm(
            h_all[:, np.newaxis, :] - h_seed_c[np.newaxis, :, :], axis=2
        )
        delta_h_best = height_residuals.min(axis=1)
        
        # Apply both constraints.
        mask_sam = sam_best < T_sam
        mask_h = delta_h_best < T_h
        mask_pass = mask_sam & mask_h

        sam_pass = int(np.sum(mask_sam))
        h_pass = int(np.sum(mask_h))
        both_pass = int(np.sum(mask_pass))
        print(f"  Constraint counts -> SAM: {sam_pass}, height: {h_pass}, both: {both_pass}")
        
        # Compute the combined score; lower is better.
        score = (sam_best / (np.pi / 2)) + lambda_epg * (delta_h_best / h_range)
        score_compute_seconds += perf_counter() - score_started
        
        # Exclude gold and test regions.
        candidate_global_mask = valid_mask.copy()
        candidate_global_mask[gold_train_mask] = False
        if exclude_test_from_candidates:
            candidate_global_mask[test_mask] = False
        
        # Map the local mask to global coordinates.
        candidate_local_indices = []
        for i in range(len(all_coords)):
            coord = all_coords[i]
            row, col = int(coord[0]), int(coord[1])
            # Convert explicitly to bool to avoid array ambiguity.
            is_candidate = bool(candidate_global_mask[row, col])
            # Handle NumPy scalars and one-dimensional slices.
            _v = mask_pass[i]
            if isinstance(_v, np.ndarray):
                passed_epg = bool(_v.ravel()[0])
            else:
                passed_epg = bool(_v)
            if is_candidate and passed_epg:
                candidate_local_indices.append(i)
        candidate_local_indices = np.array(candidate_local_indices, dtype=np.int64)
        
        if len(candidate_local_indices) == 0:
            print(f"\n{class_key} (class {class_id}): no samples passed EPG gating")
            selected_per_class[class_id] = 0
            continue

        if selector_name is not None or candidate_cache_path is not None:
            candidate_coords = all_coords[candidate_local_indices]
            candidate_scores = score[candidate_local_indices]
            shared_candidate_ids.append(candidate_coords[:, 0].astype(np.int64) * W + candidate_coords[:, 1])
            shared_candidate_classes.append(np.full(len(candidate_coords), class_id, dtype=np.int64))
            shared_candidate_scores.append(candidate_scores.astype(np.float64))
            shared_budgets[class_id] = topk_per_class
        if selector_name is not None:
            selected_per_class[class_id] = 0
            continue

        if houston_control_policy is not None:
            candidate_coords = all_coords[candidate_local_indices].astype(np.int32, copy=False)
            candidate_scores = score[candidate_local_indices].astype(np.float64, copy=False)
            ordered = np.argsort(candidate_scores, kind='stable')
            h2018_candidates[class_id] = (candidate_coords[ordered], candidate_scores[ordered])
            selected_per_class[class_id] = 0
            print(f"\n{class_key}: {len(candidate_coords)} eligible for Houston control")
            continue

        if quota_competitive_assignment:
            candidate_coords = all_coords[candidate_local_indices]
            candidate_scores = score[candidate_local_indices]
            order = _stable_rank(candidate_scores, candidate_coords[:, 0].astype(np.int64) * W + candidate_coords[:, 1])
            if 0 < topk_per_class < 1:
                k = int(np.ceil(len(candidate_local_indices) * topk_per_class))
                k = max(1, min(k, len(candidate_local_indices)))
            else:
                k = min(int(topk_per_class), len(candidate_local_indices))
            quota_candidates[class_id] = (candidate_coords[order], candidate_scores[order], k)
            selected_per_class[class_id] = 0
            print(f"\n{class_key} (class {class_id}): {len(candidate_local_indices)} eligible candidates; quota={k}; admission deferred")
            continue

        if competitive_assignment:
            candidate_coords = all_coords[candidate_local_indices]
            candidate_scores = score[candidate_local_indices]
            rows, cols = candidate_coords[:, 0], candidate_coords[:, 1]
            replace = (candidate_scores < competitive_scores[rows, cols]) | (
                (candidate_scores == competitive_scores[rows, cols]) &
                (class_id < competitive_labels[rows, cols])
            )
            if np.any(replace):
                replace_rows, replace_cols = rows[replace], cols[replace]
                competitive_scores[replace_rows, replace_cols] = candidate_scores[replace]
                competitive_labels[replace_rows, replace_cols] = class_id
            selected_per_class[class_id] = 0
            print(f"\n{class_key} (class {class_id}): {len(candidate_local_indices)} eligible candidates; admission deferred")
            continue
        
        # Select Top-K using either a fixed count or a ratio.
        candidate_scores = score[candidate_local_indices]
        if 0 < topk_per_class < 1:
            k = int(np.ceil(len(candidate_local_indices) * topk_per_class))
            k = max(1, min(k, len(candidate_local_indices)))
        else:
            k = min(int(topk_per_class), len(candidate_local_indices))
        topk_indices_in_candidate = _stable_rank(candidate_scores, all_coords[candidate_local_indices, 0].astype(np.int64) * W + all_coords[candidate_local_indices, 1])[:k]
        selected_local_indices = candidate_local_indices[topk_indices_in_candidate]
        
        # Mark selected samples.
        for idx in selected_local_indices:
            row, col = int(all_coords[idx][0]), int(all_coords[idx][1])
            epg_selection_mask[row, col] = True
            epg_labels[row, col] = class_id
            epg_scores[row, col] = score[idx]
        
        selected_per_class[class_id] = k
        print(f"\n{class_key} (class {class_id}): {len(candidate_local_indices)} candidates, {k} selected")
        print(f"  SAM range: [{sam_best[selected_local_indices].min():.4f}, {sam_best[selected_local_indices].max():.4f}]")
        print(f"  Height-difference range: [{delta_h_best[selected_local_indices].min():.4f}, {delta_h_best[selected_local_indices].max():.4f}]")

    if candidate_cache_path is not None or selector_name is not None:
        all_ids = np.concatenate(shared_candidate_ids) if shared_candidate_ids else np.array([], dtype=np.int64)
        all_classes = np.concatenate(shared_candidate_classes) if shared_candidate_classes else np.array([], dtype=np.int64)
        all_scores = np.concatenate(shared_candidate_scores) if shared_candidate_scores else np.array([], dtype=np.float64)
        if candidate_cache_path is not None:
            parent = os.path.dirname(candidate_cache_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            if os.path.exists(candidate_cache_path):
                raise FileExistsError(f'Candidate cache already exists: {candidate_cache_path}')
            np.savez_compressed(candidate_cache_path, candidate_ids=all_ids,
                                candidate_class_ids=all_classes,
                                reliability_scores=all_scores,
                                class_ids=np.array(sorted(shared_budgets), dtype=np.int64),
                                topk_per_class=np.array(topk_per_class))
        if candidate_cache_input is not None:
            cached = np.load(candidate_cache_input)
            all_ids = cached['candidate_ids'].astype(np.int64)
            all_classes = cached['candidate_class_ids'].astype(np.int64)
            all_scores = cached['reliability_scores'].astype(np.float64)
            cached_rho = float(cached['topk_per_class'])
            if not np.isclose(cached_rho, topk_per_class):
                raise ValueError('Candidate cache budget differs from requested EPG budget')
            shared_budgets = {int(c): topk_per_class for c in cached['class_ids']}
            if (np.any(all_ids < 0) or np.any(all_ids >= H * W)
                    or np.any(gold_train_mask.ravel()[all_ids])
                    or (exclude_test_from_candidates and np.any(test_mask.ravel()[all_ids]))):
                raise ValueError('Candidate cache contains an invalid, gold, or test coordinate')
    if selector_name is not None:
        from study_2027.selectors import select_pseudolabels
        target_class_counts = None
        if selector_class_counts_path is not None:
            target_labels = np.load(selector_class_counts_path)['selected_labels']
            target_class_counts = {int(c): int(np.sum(target_labels == c))
                                   for c in np.unique(target_labels)}
        selected = select_pseudolabels(
            all_ids, all_classes, all_scores, np.ones(len(all_ids), dtype=bool),
            shared_budgets, selector_name, seed=selector_seed,
            config={'target_count': selector_target_count,
                    'target_class_counts': target_class_counts,
                    'target_ids': (np.load(selector_fixed_ids_path)['selected_ids']
                                   if selector_fixed_ids_path is not None else None)})
        selector_seconds = selected['runtime_ms'] / 1000.0
        picked_ids = selected['selected_ids']
        rows, cols = picked_ids // W, picked_ids % W
        epg_selection_mask[rows, cols] = True
        epg_labels[rows, cols] = selected['selected_labels']
        epg_scores[rows, cols] = selected['selected_scores']
        selected_per_class.update(selected['class_counts'])
        print(f"Shared selector {selector_name}: {len(picked_ids)} selected; "
              f"{selected['conflict_counts']['eligible_multi_claimed_samples']} multi-claimed")
    elif houston_control_policy is not None:
        # Replicate original competitive ownership strictly from the eligibility
        # graph to derive *diagnostic* class quotas for count-matched controls.
        owner_cost = np.full((H, W), np.inf, dtype=np.float64)
        owner_label = np.zeros((H, W), dtype=np.int32)
        claim_count = np.zeros((H, W), dtype=np.uint8)
        for cid, (coords, scores) in h2018_candidates.items():
            rr, cc = coords[:, 0], coords[:, 1]
            claim_count[rr, cc] += 1
            better = scores < owner_cost[rr, cc]
            owner_cost[rr[better], cc[better]] = scores[better]
            owner_label[rr[better], cc[better]] = cid
        def quota(n):
            if n <= 0:return 0
            if 0 < topk_per_class < 1:
                return min(n, max(1, int(np.ceil(n * topk_per_class))))
            return min(n, int(topk_per_class))
        owned_quotas = {cid: quota(int(np.count_nonzero(owner_label == cid)))
                        for cid in h2018_candidates}
        # Diagnostics saved beside selection labels, not using hidden labels.
        diag = {'policy':houston_control_policy,
                'classes':len(h2018_candidates),
                'unique_candidate_pixels':int(np.count_nonzero(claim_count)),
                'overlapping_candidate_pixels':int(np.count_nonzero(claim_count > 1)),
                'owned_quotas':{str(k):int(v) for k,v in owned_quotas.items()}}
        offers = []
        if houston_control_policy == 'post_admission_min_score':
            # Independently admit Top-K per class, then resolve duplicate pixels
            # to their lowest original reliability cost. NO backfill.
            for cid,(coords,scores) in h2018_candidates.items():
                for (r,c), cost in zip(coords[:quota(len(coords))],scores[:quota(len(coords))]):
                    offers.append((float(cost),int(cid),int(r),int(c)))
        else:
            # These two controls use PRE-derived class counts only as a
            # diagnostic intervention, not a deployable baseline.
            for cid,(coords,scores) in h2018_candidates.items():
                if houston_control_policy == 'uncontested_first_matched':
                    uncontested = claim_count[coords[:,0], coords[:,1]] == 1
                    order = np.lexsort((scores, ~uncontested))
                    coords,scores=coords[order],scores[order]
                for (r,c),cost in zip(coords,scores):
                    offers.append((float(cost),int(cid),int(r),int(c)))
        taken = np.zeros((H,W),dtype=bool)
        selected_counts = {cid:0 for cid in h2018_candidates}
        if houston_control_policy == 'post_admission_min_score':
            offers.sort(key=lambda e:(e[0],e[1],e[2],e[3]))
            for cost,cid,r,c in offers:
                if taken[r,c]: continue
                taken[r,c]=True
                epg_selection_mask[r,c]=True
                epg_labels[r,c]=cid
                epg_scores[r,c]=cost
                selected_counts[cid]+=1
        else:
            # For matched policies, iterate classes in round-robin sweeps so
            # one large class cannot monopolize all contested candidates.
            byclass={cid:[] for cid in h2018_candidates}
            for offer in offers: byclass[offer[1]].append(offer)
            if houston_control_policy == 'class_count_matched':
                for cid in byclass:byclass[cid].sort(key=lambda e:(e[0],e[2],e[3]))
            pointers={cid:0 for cid in h2018_candidates}
            while True:
                progress=False
                for cid in sorted(h2018_candidates):
                    if selected_counts[cid]>=owned_quotas[cid]:continue
                    arr=byclass[cid]
                    p=pointers[cid]
                    while p<len(arr) and taken[arr[p][2],arr[p][3]]:p+=1
                    pointers[cid]=p
                    if p>=len(arr):continue
                    cost,_,r,c=arr[p]
                    pointers[cid]+=1
                    taken[r,c]=True
                    epg_selection_mask[r,c]=True
                    epg_labels[r,c]=cid
                    epg_scores[r,c]=cost
                    selected_counts[cid]+=1
                    progress=True
                if not progress:break
        for cid,n in selected_counts.items():selected_per_class[cid]=n
        diag['selected_counts']={str(k):int(v) for k,v in selected_counts.items()}
        diag['total_selected']=int(np.count_nonzero(epg_selection_mask))
        if houston_control_policy != 'post_admission_min_score':
            diag['exact_quotas_reached']=all(selected_counts[k]==owned_quotas[k]
                                            for k in owned_quotas)
        if selection_labels_path:
            from pathlib import Path as _HPath
            diag_path=_HPath(selection_labels_path).with_suffix('.control_diagnostics.json')
            diag_path.parent.mkdir(parents=True,exist_ok=True)
            import json as _hjson
            diag_path.write_text(_hjson.dumps(diag,indent=2),encoding='utf-8')
        print('HOUSTON_CONTROL_DIAGNOSTICS:',diag)
    elif quota_competitive_assignment:
        # Each class keeps the same Top-K quota it would have received under
        # independent selection.  At each step, the globally best currently
        # available class candidate is admitted; occupied coordinates are
        # skipped and the losing class advances to its next candidate.  Thus a
        # coordinate has one label while no class is silently deprived of its
        # quota by an earlier class loop.
        pointers = {class_id: 0 for class_id in quota_candidates}
        remaining = {class_id: values[2] for class_id, values in quota_candidates.items()}
        occupied = np.zeros((H, W), dtype=bool)
        while any(value > 0 for value in remaining.values()):
            offers = []
            for class_id, remaining_quota in remaining.items():
                if remaining_quota <= 0:
                    continue
                coords, scores, _ = quota_candidates[class_id]
                pointer = pointers[class_id]
                while pointer < len(coords) and occupied[coords[pointer, 0], coords[pointer, 1]]:
                    pointer += 1
                pointers[class_id] = pointer
                if pointer < len(coords):
                    offers.append((float(scores[pointer]), class_id, pointer))
            if not offers:
                break
            _, class_id, pointer = min(offers, key=lambda item: (item[0], item[1]))
            coords, scores, _ = quota_candidates[class_id]
            row, col = int(coords[pointer, 0]), int(coords[pointer, 1])
            occupied[row, col] = True
            epg_selection_mask[row, col] = True
            epg_labels[row, col] = class_id
            epg_scores[row, col] = scores[pointer]
            pointers[class_id] = pointer + 1
            remaining[class_id] -= 1
        for class_id, values in quota_candidates.items():
            selected_per_class[class_id] = values[2] - remaining[class_id]
            print(f"\nclass_{class_id}: quota {values[2]}, uniquely selected {selected_per_class[class_id]}")
    elif competitive_assignment:
        for class_id in range(1, num_classes + 1):
            class_coords = np.argwhere(competitive_labels == class_id)
            if len(class_coords) == 0:
                print(f"\nclass_{class_id}: no uniquely assigned candidates")
                selected_per_class[class_id] = 0
                continue
            class_scores = competitive_scores[class_coords[:, 0], class_coords[:, 1]]
            if 0 < topk_per_class < 1:
                k = int(np.ceil(len(class_coords) * topk_per_class))
                k = max(1, min(k, len(class_coords)))
            else:
                k = min(int(topk_per_class), len(class_coords))
            selected = class_coords[_stable_rank(class_scores, class_coords[:, 0].astype(np.int64) * W + class_coords[:, 1])[:k]]
            epg_selection_mask[selected[:, 0], selected[:, 1]] = True
            epg_labels[selected[:, 0], selected[:, 1]] = class_id
            epg_scores[selected[:, 0], selected[:, 1]] = competitive_scores[selected[:, 0], selected[:, 1]]
            selected_per_class[class_id] = k
            print(f"\nclass_{class_id}: {len(class_coords)} uniquely assigned, {k} selected")
    
    # Build the training pool from gold and EPG samples.
    training_pool = {
        'coords': [],
        'labels': [],
        'confidences': [],
        'status': []
    }
    
    # Add gold samples.
    gold_coords = np.argwhere(gold_train_mask)
    for coord in gold_coords:
        row, col = int(coord[0]), int(coord[1])
        training_pool['coords'].append([row, col])
        training_pool['labels'].append(int(gt_map[row, col]))
        training_pool['confidences'].append(1.0)
        training_pool['status'].append('gold')
    
    # Add EPG samples.
    epg_coords = np.argwhere(epg_selection_mask)
    for coord in epg_coords:
        row, col = int(coord[0]), int(coord[1])
        training_pool['coords'].append([row, col])
        training_pool['labels'].append(int(epg_labels[row, col]))
        training_pool['confidences'].append(1.0)
        training_pool['status'].append('epg')
    
    # Convert lists to NumPy arrays.
    training_pool['coords'] = np.array(training_pool['coords'])
    training_pool['labels'] = np.array(training_pool['labels'])
    training_pool['confidences'] = np.array(training_pool['confidences'])
    training_pool['status'] = np.array(training_pool['status'])
    
    # Build the preparation pool.
    preparation_mask = valid_mask.copy()
    preparation_mask[gold_train_mask] = False
    if exclude_test_from_candidates:
        preparation_mask[test_mask] = False
    preparation_mask[epg_selection_mask] = False
    
    print(f"\n========== EPG Selection Complete ==========")
    print(f"Gold samples: {len(gold_coords)}")
    print(f"Selected EPG samples: {len(epg_coords)}")
    print(f"Total training-pool samples: {len(training_pool['coords'])}")
    print(f"Preparation-pool samples: {np.sum(preparation_mask)}")
    
    # Save EPG selections.
    if selection_mask_path:
        os.makedirs(os.path.dirname(selection_mask_path), exist_ok=True)
        np.save(selection_mask_path, epg_selection_mask)
    if selection_labels_path:
        os.makedirs(os.path.dirname(selection_labels_path), exist_ok=True)
        np.save(selection_labels_path, epg_labels)
    
    if timings_out is not None:
        timings_out.update(score_compute_s=score_compute_seconds,
                           selector_s=selector_seconds,
                           full_epg_generation_s=perf_counter() - selection_started)
    return training_pool, preparation_mask

# ==================== CPST ====================

class CPSTPool:
    """Manage training and preparation pools during CPST."""
    
    def __init__(self, training_pool, preparation_mask, hsi_cube, lidar_map, gt_map):
        """
        Args:
            training_pool: Initial training-pool dictionary.
            preparation_mask: Preparation-pool mask.
            hsi_cube: HSI data with shape (H, W, D).
            lidar_map: LiDAR data with shape (H, W) or (H, W, C).
            gt_map: Ground-truth labels used for diagnostics.
        """
        self.training_pool = training_pool
        self.preparation_mask = preparation_mask.copy()
        self.hsi_cube = hsi_cube
        self.lidar_map = lidar_map
        self.gt_map = gt_map
        
        # Cache preparation-pool coordinates.
        self.preparation_coords = np.argwhere(preparation_mask)
        
        print("Stage 2: Collaborative Progressive Self-Training")
        print("CPSTPool initialized:")
        print(f"  Training pool: {len(self.training_pool['coords'])}")
        print(f"  Preparation pool: {len(self.preparation_coords)}")
    
    def get_training_size(self):
        return len(self.training_pool['coords'])
    
    def get_preparation_size(self):
        return len(self.preparation_coords)
    
    def sample_from_preparation(self, sample_size=10000):
        """Randomly sample coordinates from the preparation pool."""
        if len(self.preparation_coords) == 0:
            return np.array([]), np.array([])
        
        sample_size = min(sample_size, len(self.preparation_coords))
        indices = np.random.choice(len(self.preparation_coords), sample_size, replace=False)
        sampled_coords = self.preparation_coords[indices]
        
        return sampled_coords, indices
    
    def add_to_training(self, coords, pseudo_labels, confidences):
        """Move samples from the preparation pool to the training pool."""
        # Add samples to the training pool.
        new_coords = coords.tolist()
        new_labels = pseudo_labels.tolist()
        new_confidences = confidences.tolist()
        new_status = ['cou'] * len(coords)
        
        self.training_pool['coords'] = np.concatenate([self.training_pool['coords'], coords])
        self.training_pool['labels'] = np.concatenate([self.training_pool['labels'], pseudo_labels])
        self.training_pool['confidences'] = np.concatenate([self.training_pool['confidences'], confidences])
        self.training_pool['status'] = np.concatenate([self.training_pool['status'], new_status])
        
      
        try:
            self.last_cou_added = {
                'coords': np.array(coords, dtype=np.int64),
                'labels': np.array(pseudo_labels, dtype=np.int64)
            }
        except Exception:
            pass
        
        # Remove samples from the preparation pool.
        for row, col in coords:
            self.preparation_mask[row, col] = False
        
        self.preparation_coords = np.argwhere(self.preparation_mask)
    
    def update_training_pool(self, indices, new_labels, new_confidences):
        """Update pseudo-labels and confidence scores during FIU."""
        for offset, idx in enumerate(indices):
            if self.training_pool['status'][idx] != 'gold':
                self.training_pool['labels'][idx] = new_labels[offset]
                self.training_pool['confidences'][idx] = new_confidences[offset]

# Backward-compatible alias.
ActiveLearningPool = CPSTPool
def get_confidence_threshold(epoch, total_epochs=140):
    """Return the dynamic confidence threshold for an epoch."""
    progress = epoch / total_epochs
    
    if progress < 0.3:
        return 0.99
    elif progress < 0.85:
        # Eq. (10) in the paper: linearly relax 0.99 to 0.92.
        return 0.99 - 0.07 * (progress - 0.3) / 0.55
    else:
        return 0.92

def cou_step(model, pool, device, conf_threshold=0.95, quota_per_class=200, patch_size=11, sample_size=10000):
    """
    Confidence-based Online Update
    Move high-confidence samples from the preparation pool to the training pool.
    
    Args:
        model: Current model.
        pool: CPSTPool instance.
        device: Inference device.
        conf_threshold: Confidence threshold.
        quota_per_class: Maximum samples per class.
        patch_size: Spatial patch size.
    
    Returns:
        added_count: Number of added samples.
    """
    model.eval()
    
    # Sample from the preparation pool.
    sampled_coords, sample_indices = pool.sample_from_preparation(sample_size=sample_size)
    
    if len(sampled_coords) == 0:
        return 0
    
    # Extract patches and predict labels.
    predictions = []
    confidences = []
    
    with torch.no_grad():
        # Run batched inference.
        batch_size = 256
        for i in range(0, len(sampled_coords), batch_size):
            batch_coords = sampled_coords[i:i+batch_size]
            
            # Extract patches.
            hsi_patches = []
            lidar_patches = []
            
            pad = patch_size // 2
            hsi_padded = np.pad(pool.hsi_cube, ((pad, pad), (pad, pad), (0, 0)), 'constant')
            
            # Preserve the LiDAR channel dimension.
            lidar_map = pool.lidar_map
            if lidar_map.ndim == 2:
                lidar_map = np.expand_dims(lidar_map, axis=-1)
            lidar_padded = np.pad(lidar_map, ((pad, pad), (pad, pad), (0, 0)), 'constant')
            
            for coord in batch_coords:
                row, col = int(coord[0]), int(coord[1])
                hsi_patch = hsi_padded[row:row+patch_size, col:col+patch_size, :]
                lidar_patch = lidar_padded[row:row+patch_size, col:col+patch_size, :]
                
                # Transpose to (C, H, W).
                hsi_patch = np.transpose(hsi_patch, (2, 0, 1))
                lidar_patch = np.transpose(lidar_patch, (2, 0, 1))
                
                hsi_patches.append(hsi_patch)
                lidar_patches.append(lidar_patch)
            
            hsi_batch = torch.FloatTensor(np.array(hsi_patches)).to(device)
            lidar_batch = torch.FloatTensor(np.array(lidar_patches)).to(device)
            
            # Predict labels and confidence scores.
            outputs = model(hsi_batch, lidar_batch)
            probs = torch.softmax(outputs, dim=1)
            max_probs, preds = torch.max(probs, dim=1)
            
            predictions.extend(preds.cpu().numpy())
            confidences.extend(max_probs.cpu().numpy())
    
    predictions = np.array(predictions)
    confidences = np.array(confidences)
    
    # Filter high-confidence samples.
    high_conf_mask = confidences > conf_threshold
    high_conf_coords = sampled_coords[high_conf_mask]
    high_conf_preds = predictions[high_conf_mask]
    high_conf_confs = confidences[high_conf_mask]
    
    if len(high_conf_coords) == 0:
        return 0
    
    # Apply per-class quotas.
    added_coords = []
    added_labels = []
    added_confs = []
    
    # Ascending over predicted classes; identical to the former range(1, 16) loop
    # for datasets with at most 15 classes, and also covers larger label sets.
    for class_id in (np.unique(high_conf_preds) + 1).tolist():
        class_mask = high_conf_preds == (class_id - 1)
        class_coords = high_conf_coords[class_mask]
        class_confs = high_conf_confs[class_mask]
        
        if len(class_coords) == 0:
            continue
        
        # Select Top-K by confidence.
        if 0 < float(quota_per_class) < 1:
            k = int(np.ceil(float(quota_per_class) * len(class_coords)))
            k = max(1, min(k, len(class_coords)))
        else:
            k = int(min(int(quota_per_class), len(class_coords)))
        topk_indices = np.argsort(class_confs)[::-1][:k]
        
        added_coords.append(class_coords[topk_indices])
        added_labels.append(np.full(k, class_id))
        added_confs.append(class_confs[topk_indices])
    
    if len(added_coords) == 0:
        return 0
    
    added_coords = np.concatenate(added_coords)
    added_labels = np.concatenate(added_labels)
    added_confs = np.concatenate(added_confs)
    
    # Add selected samples to the training pool.
    pool.add_to_training(added_coords, added_labels, added_confs)
    
    return len(added_coords)

def fiu_step(model, pool, device, alpha=0.3, sample_size=5000, patch_size=11):
    """
    Update pseudo-labels and confidence scores with EMA smoothing.
    
    Args:
        model: Current model.
        pool: CPSTPool instance.
        device: Inference device.
        alpha: EMA smoothing coefficient.
        sample_size: Number of samples to update.
        patch_size: Spatial patch size.
    
    Returns:
        updated_count: Number of updated samples.
    """
    model.eval()
    
    # Randomly sample non-gold entries.
    non_gold_mask = pool.training_pool['status'] != 'gold'
    non_gold_indices = np.where(non_gold_mask)[0]
    
    if len(non_gold_indices) == 0:
        return 0
    
    sample_size = min(sample_size, len(non_gold_indices))
    sampled_indices = np.random.choice(non_gold_indices, sample_size, replace=False)
    sampled_coords = pool.training_pool['coords'][sampled_indices]
    old_confidences = pool.training_pool['confidences'][sampled_indices]
    
    # Extract patches and predict labels.
    predictions = []
    confidences = []
    
    with torch.no_grad():
        batch_size = 256
        for i in range(0, len(sampled_coords), batch_size):
            batch_coords = sampled_coords[i:i+batch_size]
            
            # Extract patches.
            hsi_patches = []
            lidar_patches = []
            
            pad = patch_size // 2
            hsi_padded = np.pad(pool.hsi_cube, ((pad, pad), (pad, pad), (0, 0)), 'constant')
            
            # Preserve the LiDAR channel dimension.
            lidar_map = pool.lidar_map
            if lidar_map.ndim == 2:
                lidar_map = np.expand_dims(lidar_map, axis=-1)
            lidar_padded = np.pad(lidar_map, ((pad, pad), (pad, pad), (0, 0)), 'constant')
            
            for coord in batch_coords:
                row, col = int(coord[0]), int(coord[1])
                hsi_patch = hsi_padded[row:row+patch_size, col:col+patch_size, :]
                lidar_patch = lidar_padded[row:row+patch_size, col:col+patch_size, :]
                
                hsi_patch = np.transpose(hsi_patch, (2, 0, 1))
                lidar_patch = np.transpose(lidar_patch, (2, 0, 1))
                
                hsi_patches.append(hsi_patch)
                lidar_patches.append(lidar_patch)
            
            hsi_batch = torch.FloatTensor(np.array(hsi_patches)).to(device)
            lidar_batch = torch.FloatTensor(np.array(lidar_patches)).to(device)
            
            outputs = model(hsi_batch, lidar_batch)
            probs = torch.softmax(outputs, dim=1)
            max_probs, preds = torch.max(probs, dim=1)
            
            predictions.extend(preds.cpu().numpy())
            confidences.extend(max_probs.cpu().numpy())
    
    predictions = np.array(predictions)
    new_confidences = np.array(confidences)
    
    # Apply EMA smoothing.
    smoothed_confidences = alpha * new_confidences + (1 - alpha) * old_confidences
    new_labels = predictions + 1  # Convert predictions to one-based labels.
    
    # Update the training pool.
    pool.update_training_pool(sampled_indices, new_labels, smoothed_confidences)
    
    return len(sampled_indices)
