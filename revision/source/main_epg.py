# -*- coding:utf-8 -*-
"""Three-stage EPG and CPST pipeline with dataset selection."""

from __future__ import annotations

import argparse
import os
import numpy as np
import json
from pathlib import Path
import torch

from dataset_epg import load_data
from dataset_epg import create_test_dataloader
from epg_module import compute_normalization_stats, normalize_with_stats, epg_sample_selection
from generate_seeds import load_seeds_from_json
from test import result, evaluate_model_metrics, log_metrics_to_file
from train_epg import train_cpst, train_epg_warmup, train_refinement
from seed_utils import set_global_seed
from config_epg import (
    DATASET_CONFIG,
    get_dataset_config,
    get_epg_config,
    get_output_config,
    get_training_config,
    DEVICE_CONFIG,
    EXPERIMENT_CONFIG,
    print_config,
)


def full_inference(
    model: torch.nn.Module,
    hsi_cube: np.ndarray,
    lidar_map: np.ndarray,
    valid_mask: np.ndarray,
    gt_map: np.ndarray,
    device: torch.device,
    patch_size: int = 11,
    batch_size: int = 256,
    save_path: str = 'results/full_inference_map.npy'
):
    """Run full-scene inference and return label and probability maps."""

    print("\n" + "=" * 60)
    print("Full-scene inference")
    print("=" * 60)

    H, W, _ = hsi_cube.shape
    n_classes = int(np.max(gt_map))

    model.eval()
    valid_coords = np.argwhere(valid_mask)
    print(f"Valid pixels: {len(valid_coords)}")

    prob_map = np.zeros((H, W, n_classes), dtype=np.float32)

    pad = patch_size // 2
    hsi_padded = np.pad(hsi_cube, ((pad, pad), (pad, pad), (0, 0)), mode='constant')
    if lidar_map.ndim == 2:
        lidar_map = np.expand_dims(lidar_map, axis=-1)
    lidar_padded = np.pad(lidar_map, ((pad, pad), (pad, pad), (0, 0)), mode='constant')

    with torch.no_grad():
        for start in range(0, len(valid_coords), batch_size):
            batch_coords = valid_coords[start:start + batch_size]
            hsi_patches, lidar_patches = [], []
            for row, col in batch_coords:
                row, col = int(row), int(col)
                hsi_patch = hsi_padded[row:row + patch_size, col:col + patch_size, :]
                lidar_patch = lidar_padded[row:row + patch_size, col:col + patch_size, :]
                hsi_patches.append(np.transpose(hsi_patch, (2, 0, 1)))
                lidar_patches.append(np.transpose(lidar_patch, (2, 0, 1)))

            hsi_batch = torch.from_numpy(np.array(hsi_patches, dtype=np.float32)).to(device)
            lidar_batch = torch.from_numpy(np.array(lidar_patches, dtype=np.float32)).to(device)
            outputs = model(hsi_batch, lidar_batch)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            for (row, col), prob in zip(batch_coords, probs):
                prob_map[int(row), int(col), :] = prob

            if (start // batch_size + 1) % 10 == 0:
                print(f"  Processed: {start + len(batch_coords)}/{len(valid_coords)}")

    result_map = np.zeros((H, W), dtype=int)
    result_map[valid_mask] = np.argmax(prob_map[valid_mask], axis=1) + 1
    result_map[gt_map == 0] = 0

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.save(save_path, result_map)
    np.save(save_path.replace('.npy', '_prob.npy'), prob_map)

    print("Full-scene inference complete!")
    print(f"Results saved to: {save_path}")
    return result_map, prob_map


def positive_odd_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError('patch size must be an integer') from exc
    if parsed <= 0 or parsed % 2 == 0:
        raise argparse.ArgumentTypeError('patch size must be a positive odd integer')
    return parsed


def positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError('value must be an integer') from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError('value must be positive')
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Run EPG + CPST pipeline')
    parser.add_argument(
        '--dataset',
        choices=sorted(DATASET_CONFIG.keys()),
        help='Dataset to run (defaults to config_epg.CURRENT_DATASET)'
    )
    parser.add_argument(
        '--patch-size',
        type=positive_odd_int,
        help='Spatial patch size (recommended: Houston=11, Trento=7, MUUFL=9)'
    )
    parser.add_argument('--enable-mpsc', action='store_true',
                        help='Enable the multilevel prototype state consistency ablation.')
    parser.add_argument('--enable-acrs', action='store_true',
                        help='Enable adaptive cross-modal residual skips (ACRS).')
    parser.add_argument('--enable-rqkv', action='store_true',
                        help='Enable deep receptive QKV cross-modal attention.')
    parser.add_argument('--enable-sdc', action='store_true',
                        help='Enable the selective dual-convolution and channel recalibration stem.')
    parser.add_argument('--enable-ecea', action='store_true',
                        help='Enable edge contour enhanced attention in both modality stems.')
    parser.add_argument('--mpsc-weight', type=float,
                        help='Override the global MPSC loss weight (requires --enable-mpsc).')
    parser.add_argument('--mpsc-cross-modal-weight', type=float,
                        help='Override MPSC cross-modal prototype weight.')
    parser.add_argument('--mpsc-temporal-weight', type=float,
                        help='Override MPSC temporal-prototype weight.')
    parser.add_argument('--mpsc-momentum', type=float,
                        help='Override MPSC prototype EMA momentum; must be in [0, 1).')
    parser.add_argument('--cou-interval', type=positive_int,
                        help='Override the CPST confidence-update interval in epochs.')
    parser.add_argument('--fiu-interval', type=positive_int,
                        help='Override the CPST label-update interval in epochs.')
    parser.add_argument('--cou-quota', type=int,
                        help='Override the maximum admitted pseudo-labels per class per COU step.')
    parser.add_argument('--fiu-alpha', type=float,
                        help='Override FIU EMA alpha; must be in [0, 1].')
    parser.add_argument('--experiment',
                        help='Write models, metrics, and maps to results/experiments/<name>.')
    parser.add_argument('--skip-full-inference', action='store_true', help='Skip entire dense-scene inference after final evaluation')
    parser.add_argument('--skip-visualization', action='store_true',
                        help='Do not open the interactive classification-map display.')
    parser.add_argument('--dry-run', action='store_true',
                        help='Validate and print the resolved experiment configuration without training.')
    parser.add_argument('--random-seed', type=int,
                        help='Override the global model/training random seed for a repeatability run.')
    parser.add_argument('--seeds-path',
                        help='Use an explicit seed-coordinate JSON file. Useful for a versioned split protocol.')
    parser.add_argument('--strict-inductive', action='store_true',
                        help='Compute normalization statistics from the non-test domain only.')
    parser.add_argument('--epg-topk', type=float,
                        help='Override EPG Top-K; a value in (0, 1) selects that fraction per class.')
    parser.add_argument('--epg-t-sam', type=float,
                        help='Override EPG spectral-angle threshold T_sam in radians.')
    parser.add_argument('--epg-t-h', type=float,
                        help='Override EPG elevation-residual threshold T_h.')
    parser.add_argument('--houston-control-policy',
                        choices=['post_admission_min_score','class_count_matched','uncontested_first_matched'],
                        default=None, help='Houston 2018 selector controls (not for original submission)')
    parser.add_argument('--epg-competitive', action='store_true',
                        help='Assign each EPG candidate to its best-scoring class before Top-K admission.')
    parser.add_argument('--epg-quota-competitive', action='store_true',
                        help='Resolve EPG conflicts while preserving each class Top-K quota.')
    parser.add_argument('--epg-selector', choices=[
        'independent', 'post_admission_min_score', 'post_admission_min_score_refill',
        'pre_admission_competitive', 'quota_preserving_competitive',
        'count_matched_score', 'random_removal', 'conflict_removal_only',
        'conflict_removal_count_matched', 'fixed_ids_independent_labels',
        'class_count_matched_independent'],
        help='Shared sparse selector for controlled follow-up runs.')
    parser.add_argument('--epg-target-count', type=int,
                        help='Unique-sample count for a removal control.')
    parser.add_argument('--epg-candidate-cache',
                        help='Write the common candidate/score arrays; refuses to overwrite.')
    parser.add_argument('--epg-candidate-cache-in',
                        help='Use a previously extracted shared candidate/score cache for selection.')
    parser.add_argument('--epg-fixed-ids-path',
                        help='NPZ of proposed selected IDs for a fixed-sample relabeling control.')
    parser.add_argument('--epg-class-counts-path',
                        help='NPZ of proposed labels for class-composition-matched independent filtering.')
    parser.add_argument('--study-run', action='store_true',
                        help='Keep all new experiment outputs under study_2027/results.')
    parser.add_argument('--candidate-mask', choices=['submitted_gt', 'raw_data'], default='submitted_gt',
                        help='Use the submitted GT occupancy or a label-blind finite, nonzero HSI mask.')
    return parser.parse_args()


def ensure_parent_dir(path: str) -> None:
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)


def main() -> None:
    args = parse_args()
    dataset_config = get_dataset_config(args.dataset)
    dataset_name = dataset_config['name']
    epg_config = get_epg_config(dataset_name)
    training_config = get_training_config(dataset_name)
    output_config = get_output_config(dataset_name)
    if args.patch_size is not None:
        training_config['patch_size'] = args.patch_size
    if args.seeds_path is not None:
        epg_config['seeds_path'] = args.seeds_path
    if args.epg_topk is not None:
        if args.epg_topk <= 0:
            raise ValueError('--epg-topk must be positive.')
        epg_config['topk_per_class'] = args.epg_topk
    if args.epg_t_sam is not None:
        if args.epg_t_sam <= 0:
            raise ValueError('--epg-t-sam must be positive.')
        epg_config['T_sam'] = args.epg_t_sam
    if args.epg_t_h is not None:
        if args.epg_t_h < 0:
            raise ValueError('--epg-t-h must be non-negative.')
        epg_config['T_h'] = args.epg_t_h
    if args.epg_competitive:
        epg_config['competitive_assignment'] = True
    if args.epg_quota_competitive:
        epg_config['quota_competitive_assignment'] = True
    if args.epg_selector and (args.epg_competitive or args.epg_quota_competitive):
        raise ValueError('--epg-selector cannot be combined with legacy competitive flags')
    if args.epg_candidate_cache_in and not args.epg_selector:
        raise ValueError('--epg-candidate-cache-in requires --epg-selector')
    if args.epg_selector == 'fixed_ids_independent_labels' and not args.epg_fixed_ids_path:
        raise ValueError('--epg-fixed-ids-path is required for the fixed-ID control')
    if args.epg_selector == 'class_count_matched_independent' and not args.epg_class_counts_path:
        raise ValueError('--epg-class-counts-path is required for class matching')
    if args.epg_target_count is not None and args.epg_target_count < 0:
        raise ValueError('--epg-target-count must be nonnegative')

    if args.enable_mpsc:
        training_config['mpsc']['enabled'] = True
    if args.enable_acrs:
        training_config['architecture']['use_acrs'] = True
    if args.enable_rqkv:
        training_config['architecture']['use_rqkv'] = True
    if args.enable_sdc:
        training_config['architecture']['use_sdc'] = True
    if args.enable_ecea:
        training_config['architecture']['use_ecea'] = True
    for argument_name, config_key in (
        ('mpsc_weight', 'weight'),
        ('mpsc_cross_modal_weight', 'cross_modal_weight'),
        ('mpsc_temporal_weight', 'temporal_prototype_weight'),
    ):
        value = getattr(args, argument_name)
        if value is not None:
            if value < 0:
                raise ValueError(f'--{argument_name.replace("_", "-")} must be non-negative')
            training_config['mpsc']['enabled'] = True
            training_config['mpsc'][config_key] = value
    if args.mpsc_momentum is not None:
        if not 0 <= args.mpsc_momentum < 1:
            raise ValueError('--mpsc-momentum must be in [0, 1)')
        training_config['mpsc']['enabled'] = True
        training_config['mpsc']['prototype_momentum'] = args.mpsc_momentum
    active_overrides = {
        'cou_interval': args.cou_interval,
        'fiu_interval': args.fiu_interval,
        'cou_quota_per_class': args.cou_quota,
        'fiu_alpha': args.fiu_alpha,
    }
    for key, value in active_overrides.items():
        if value is not None:
            if key == 'cou_quota_per_class' and value <= 0:
                raise ValueError('--cou-quota must be positive')
            if key == 'fiu_alpha' and not 0 <= value <= 1:
                raise ValueError('--fiu-alpha must be in [0, 1]')
            training_config['active_learning'][key] = value

    experiment_dir = None
    experiment_name = None
    if args.experiment:
        safe_name = ''.join(ch if ch.isalnum() or ch in '-_' else '_' for ch in args.experiment)
        if not safe_name:
            raise ValueError('experiment name must contain a letter, number, hyphen, or underscore')
        experiment_name = safe_name
        experiment_base = os.path.join('study_2027', 'results') if args.study_run else 'results'
        model_base = os.path.join('study_2027', 'models') if args.study_run else 'models'
        experiment_dir = os.path.join(experiment_base, 'experiments', experiment_name, dataset_name)
        model_dir = os.path.join(model_base, 'experiments', safe_name, dataset_name)
        for stage_name in ('warmup', 'active_learning', 'refinement'):
            filename = os.path.basename(training_config[stage_name]['save_path'])
            training_config[stage_name]['save_path'] = os.path.join(model_dir, filename)
        output_config = {
            key: os.path.join(experiment_dir, os.path.basename(value))
            for key, value in output_config.items()
        }
    device_config = DEVICE_CONFIG
    balance_classes = EXPERIMENT_CONFIG.get('balance_classes', True)
    num_workers = device_config.get('num_workers', 0)
    save_intermediate = EXPERIMENT_CONFIG.get('save_intermediate', True)
    log_interval = EXPERIMENT_CONFIG.get('log_interval', 10)
    model_dropout = training_config.get('dropout', 0.0)

    ensure_parent_dir(output_config['training_pool_history_path'])
    ensure_parent_dir(output_config['log_dir'])
    for stage_name in ('warmup', 'active_learning', 'refinement'):
        ensure_parent_dir(training_config[stage_name]['save_path'])
    os.makedirs(output_config['log_dir'], exist_ok=True)
    os.makedirs(os.path.join('results', dataset_name), exist_ok=True)

    hyperparams_snapshot = {
        'dataset_config': dataset_config,
        'epg_config': epg_config,
        'training_config': training_config,
        'experiment_config': EXPERIMENT_CONFIG,
        'device_config': device_config
    }
    hyperparams_text = json.dumps(hyperparams_snapshot, ensure_ascii=False, indent=2)

    print_config(dataset_name, training_config)

    if args.dry_run:
        print('\nDry run: configuration is valid; no data was loaded or modified.')
        if experiment_dir:
            print(f'Experiment outputs: {experiment_dir}')
        return

    # Set the random seed.
    seed = args.random_seed if args.random_seed is not None else EXPERIMENT_CONFIG['random_seed']
    set_global_seed(seed, deterministic=False)

    use_gpu = device_config.get('use_gpu', True)
    gpu_id = device_config.get('gpu_id', 0)
    if use_gpu and torch.cuda.is_available():
        device = torch.device(f'cuda:{gpu_id}')
    else:
        device = torch.device('cpu')
    print(f"\nDevice: {device}\n")

    # Load data.
    print("\n" + "=" * 60)
    print("Stage 0: Data Loading and Preparation")
    print("=" * 60)
    print("Loading data...")
    HSI_data, LiDAR_data, Train_data, Test_data, GT = load_data(dataset_name)
    print(f"HSI shape: {HSI_data.shape}")
    print(f"LiDAR shape: {LiDAR_data.shape}")
    print(f"GT shape: {GT.shape}")

    if args.candidate_mask == 'raw_data':
        valid_mask = (np.all(np.isfinite(HSI_data), axis=2)
                      & np.all(np.isfinite(LiDAR_data), axis=2)
                      & (np.linalg.norm(HSI_data, axis=2) > 0))
    else:
        valid_mask = (GT != 0)
    original_gold_mask = (Train_data != 0)
    test_mask = (Test_data != 0)

    print(f"Valid pixels: {int(np.sum(valid_mask))}")
    print(f"Gold training samples (original TR): {int(np.sum(original_gold_mask))}")

    # Normalization statistics.
    stats_path = output_config['normalization_stats_path']
    ensure_parent_dir(stats_path)
    normalization_mask = np.logical_and(valid_mask, np.logical_not(test_mask)) if args.strict_inductive else valid_mask
    if not np.any(normalization_mask):
        raise ValueError('Normalization domain is empty.')
    if not os.path.exists(stats_path):
        print("\nComputing normalization statistics...")
        if args.strict_inductive:
            print('Normalization domain: non-test pixels only (strict inductive mode)')
        compute_normalization_stats(HSI_data, LiDAR_data, normalization_mask, stats_path)
    else:
        print(f"\nNormalization statistics already exist: {stats_path}")

    print("Applying z-score normalization...")
    HSI_norm, LiDAR_norm = normalize_with_stats(HSI_data, LiDAR_data, stats_path)
    print("Normalization complete")

    test_coords = np.argwhere(test_mask)
    test_labels = GT[test_mask]
    print(f"Test samples: {len(test_coords)}")
    test_loader = create_test_dataloader(
        test_coords=test_coords,
        test_labels=test_labels,
        hsi_cube=HSI_norm,
        lidar_map=LiDAR_norm,
        batch_size=64,
        patch_size=training_config['patch_size'],
        num_workers=num_workers
    )

    # Load seeds.
    print("\n" + "=" * 60)
    print("Stage 1: Build the Initial Training Pool with EPG")
    print("=" * 60)
    seeds_path = epg_config['seeds_path']
    if not os.path.exists(seeds_path):
        print(f"Error: seed file not found: {seeds_path}")
        print("Run generate_seeds.py first to create the seed file")
        return
    print(f"Loading seed file: {seeds_path}")
    seeds_dict = load_seeds_from_json(seeds_path)

    gold_train_mask = np.zeros_like(original_gold_mask, dtype=bool)
    seed_total = 0
    seed_class_counts = {}
    for class_key, coords in seeds_dict.items():
        if len(coords) == 0:
            continue
        coords_array = np.array(coords, dtype=int)
        if coords_array.ndim == 1:
            coords_array = coords_array.reshape(1, -1)
        rows, cols = coords_array[:, 0], coords_array[:, 1]
        gold_train_mask[rows, cols] = True
        seed_total += len(coords)
        seed_class_counts[class_key] = len(coords)

    if seed_total == 0:
        print("Warning: seeds.json contains no seed labels; fallback to original TR labels.")
        gold_train_mask = original_gold_mask.copy()
    else:
        print(f"Gold samples (seeds only): {seed_total}")
        for class_key in sorted(seed_class_counts.keys(), key=lambda k: int(k.split('_')[1])):
            print(f"  {class_key}: {seed_class_counts[class_key]}")

    print(f"Gold labeled pixels: {int(np.count_nonzero(gold_train_mask))}")

    exclude_test_from_candidates = (not epg_config.get('use_test_as_unlabeled', False))

    ensure_parent_dir(output_config['epg_selection_mask_path'])
    training_pool, preparation_mask = epg_sample_selection(
        hsi_cube=HSI_norm,
        lidar_map=LiDAR_norm,
        gt_map=GT,
        seeds_dict=seeds_dict,
        gold_train_mask=gold_train_mask,
        test_mask=test_mask,
        T_sam=epg_config['T_sam'],
        T_h=epg_config['T_h'],
        topk_per_class=epg_config['topk_per_class'],
        lambda_epg=epg_config['lambda_epg'],
        exclude_test_from_candidates=exclude_test_from_candidates,
        competitive_assignment=epg_config.get('competitive_assignment', False),
        quota_competitive_assignment=epg_config.get('quota_competitive_assignment', False),
        houston_control_policy=args.houston_control_policy,
        selector_name=args.epg_selector,
        selector_seed=seed,
        selector_target_count=args.epg_target_count,
        candidate_cache_path=args.epg_candidate_cache,
        candidate_cache_input=args.epg_candidate_cache_in,
        selector_fixed_ids_path=args.epg_fixed_ids_path,
        selector_class_counts_path=args.epg_class_counts_path,
        valid_mask_override=valid_mask if args.candidate_mask == 'raw_data' else None,
        selection_mask_path=output_config['epg_selection_mask_path'],
        selection_labels_path=output_config['epg_labels_path'],
    )

    if epg_config.get('use_test_as_unlabeled', False) and os.path.exists(output_config['epg_selection_mask_path']):
        try:
            epg_mask = np.load(output_config['epg_selection_mask_path'])
            before = int(np.sum(test_mask))
            test_mask = np.logical_and(test_mask, np.logical_not(epg_mask))
            after = int(np.sum(test_mask))
            print(f"\nRemoved selected EPG samples from the test mask: {before - after} / {before} ({after} remaining)")
        except Exception as exc:
            print(f"Failed to update the EPG test mask: {exc}")

    # Stage 1.5: warm-up.
    warmup_cfg = training_config['warmup']
    for path in [
        warmup_cfg['save_path'],
        training_config['active_learning']['save_path'],
        training_config['refinement']['save_path'],
    ]:
        ensure_parent_dir(path)

    model = train_epg_warmup(
        training_pool=training_pool,
        hsi_cube=HSI_norm,
        lidar_map=LiDAR_norm,
        device=device,
        input_channels_hsi=dataset_config['input_channels_hsi'],
        input_channels_lidar=dataset_config['input_channels_lidar'],
        n_classes=dataset_config['n_classes'],
        patch_size=training_config['patch_size'],
        epochs=warmup_cfg['epochs'],
        batch_size=training_config['batch_size'],
        lr=warmup_cfg['lr'],
        dropout_rate=model_dropout,
        weight_decay=warmup_cfg['weight_decay'],
        save_path=warmup_cfg['save_path'],
        balance_classes=balance_classes,
        num_workers=num_workers,
        save_intermediate=save_intermediate,
        mpsc_config=training_config.get('mpsc'),
        use_acrs=training_config['architecture']['use_acrs'],
        use_rqkv=training_config['architecture']['use_rqkv'],
        use_sdc=training_config['architecture']['use_sdc'],
        use_ecea=training_config['architecture']['use_ecea']
    )

    warmup_metrics = evaluate_model_metrics(
        model=model,
        test_iter=test_loader,
        dataset=dataset_name,
        device=device
    )
    print("\n" + "-" * 60)
    print("Test Evaluation: Stage 1.5 (EPG Warm-up)")
    print("-" * 60)
    print(f"Overall Accuracy: {warmup_metrics['oa']:.4f}")
    print(f"Average Accuracy: {warmup_metrics['aa']:.4f}")
    print(f"Kappa: {warmup_metrics['kappa']:.4f}")
    log_metrics_to_file(
        warmup_metrics,
        dataset_name,
        stage_name='Warmup',
        hyperparams=hyperparams_text,
        output_dir=experiment_dir
    )

    # Stage 2: collaborative progressive self-training.
    active_cfg = training_config['active_learning']
    model, final_pool = train_cpst(
        model=model,
        training_pool=training_pool,
        preparation_mask=preparation_mask,
        hsi_cube=HSI_norm,
        lidar_map=LiDAR_norm,
        gt_map=GT,
        device=device,
        input_channels_hsi=dataset_config['input_channels_hsi'],
        input_channels_lidar=dataset_config['input_channels_lidar'],
        n_classes=dataset_config['n_classes'],
        patch_size=training_config['patch_size'],
        epochs=active_cfg['epochs'],
        batch_size=training_config['batch_size'],
        lr=active_cfg['lr'],
        weight_decay=active_cfg['weight_decay'],
        cou_interval=active_cfg['cou_interval'],
        fiu_interval=active_cfg['fiu_interval'],
        cou_sample_size=active_cfg['cou_sample_size'],
        cou_quota_per_class=active_cfg['cou_quota_per_class'],
        fiu_sample_size=active_cfg['fiu_sample_size'],
        fiu_alpha=active_cfg['fiu_alpha'],
        save_path=active_cfg['save_path'],
        history_path=output_config['training_pool_history_path'],
        balance_classes=balance_classes,
        num_workers=num_workers,
        log_interval=log_interval,
        save_intermediate=save_intermediate,
        test_loader=test_loader,
        dataset_name=dataset_name,
        eval_interval=active_cfg.get('eval_interval'),
        mpsc_config=training_config.get('mpsc'),
        use_acrs=training_config['architecture']['use_acrs'],
        use_rqkv=training_config['architecture']['use_rqkv'],
        use_sdc=training_config['architecture']['use_sdc'],
        use_ecea=training_config['architecture']['use_ecea']
    )


    # Stage 3: refinement.
    refine_cfg = training_config['refinement']
    model = train_refinement(
        model=model,
        training_pool=final_pool.training_pool,
        hsi_cube=HSI_norm,
        lidar_map=LiDAR_norm,
        device=device,
        input_channels_hsi=dataset_config['input_channels_hsi'],
        input_channels_lidar=dataset_config['input_channels_lidar'],
        n_classes=dataset_config['n_classes'],
        patch_size=training_config['patch_size'],
        epochs=refine_cfg['epochs'],
        batch_size=training_config['batch_size'],
        lr=refine_cfg['lr'],
        weight_decay=refine_cfg['weight_decay'],
        save_path=refine_cfg['save_path'],
        balance_classes=balance_classes,
        num_workers=num_workers,
        save_intermediate=save_intermediate,
        mpsc_config=training_config.get('mpsc'),
        use_acrs=training_config['architecture']['use_acrs'],
        use_rqkv=training_config['architecture']['use_rqkv'],
        use_sdc=training_config['architecture']['use_sdc'],
        use_ecea=training_config['architecture']['use_ecea']
    )


    # Test evaluation.
    print("\n" + "=" * 60)
    print("Test Evaluation")
    print("=" * 60)
    print(f"Test samples: {len(test_coords)}")

    ensure_parent_dir(output_config['training_pool_history_path'])
    ensure_parent_dir(output_config['log_dir'])
    os.makedirs(output_config['log_dir'], exist_ok=True)
    os.makedirs(os.path.join('results', dataset_name), exist_ok=True)
    final_model_for_eval = (
        os.path.join('study_2027' if args.study_run else '', 'models', 'experiments', experiment_name, dataset_name, f'{dataset_name}.pt')
        if experiment_name else f'./models/{dataset_name}.pt'
    )
    ensure_parent_dir(final_model_for_eval)
    model_state_for_eval = model.state_dict()
    torch.save(model_state_for_eval, final_model_for_eval)
    model.load_state_dict(model_state_for_eval)
    final_metrics = result(
        test_loader, dataset_name, device, model, stage_name='Final',
        hyperparams=hyperparams_text, model_path=final_model_for_eval,
        output_dir=experiment_dir
    )

    if experiment_dir:
        Path(experiment_dir).mkdir(parents=True, exist_ok=True)
        with open(os.path.join(experiment_dir, 'summary.json'), 'w', encoding='utf-8') as handle:
            json.dump({
                'experiment': experiment_name,
                'dataset': dataset_name,
                'random_seed': seed,
                'mpsc': training_config['mpsc'],
                'oa': final_metrics['oa'],
                'aa': final_metrics['aa'],
                'kappa': final_metrics['kappa'],
                'ece': final_metrics['ece'],
                'brier': final_metrics['brier'],
            }, handle, indent=2)

    # Full-scene inference.
    if not args.skip_full_inference:
        result_map, prob_map = full_inference(
            model=model,
            hsi_cube=HSI_norm,
            lidar_map=LiDAR_norm,
            valid_mask=valid_mask,
            gt_map=GT,
            device=device,
            patch_size=training_config['patch_size'],
            batch_size=256,
            save_path=output_config['full_inference_map_path']
        )

    else:
        print('Skipped dense-scene inference (Houston 2018 pilot).')
        result_map = None

    # Visualize the classification map when possible.
    try:
        if args.skip_visualization or args.skip_full_inference:
            raise RuntimeError('Visualization skipped by command-line option')
        from module import dis_groundtruth

        dis_groundtruth(
            dataset=dataset_name,
            num_class=dataset_config['n_classes'],
            gt=result_map,
            p=True
        )
    except Exception as exc:
        print(f"Visualization failed: {exc}")

    print("\n" + "=" * 60)
    print("Training pipeline complete!")
    print("=" * 60)
    print("Model paths:")
    print(f"  - Warm-up: {training_config['warmup']['save_path']}")
    print(f"  - CPST: {training_config['active_learning']['save_path']}")
    print(f"  - Refinement: {training_config['refinement']['save_path']}")
    print("Result paths:")
    print(f"  - Full-scene prediction: {output_config['full_inference_map_path']}")
    print(f"  - Training-pool history: {output_config['training_pool_history_path']}")
    print(f"  - EPG selection mask: {output_config['epg_selection_mask_path']}")
    print(f"  - EPG labels: {output_config['epg_labels_path']}")


if __name__ == '__main__':
    main()
