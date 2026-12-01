# -*- coding:utf-8 -*-

from __future__ import annotations

import copy

# ==================== Dataset Information ====================
DATASET_CONFIG = {
    'Houston2018Pilot': {'name': 'Houston2018Pilot', 'input_channels_hsi': 48, 'input_channels_lidar': 1, 'n_classes': 20, 'class_names': [f'Class {i}' for i in range(1,21)]},

    'Houston': {
        'name': 'Houston',
        'input_channels_hsi': 144,
        'input_channels_lidar': 1,
        'n_classes': 15,
        'class_names': [
            'Healthy grass', 'Stressed grass', 'Synthetic grass', 'Tree',
            'Soil', 'Water', 'Residential', 'Commercial', 'Road', 'Highway',
            'Railway', 'Parking lot 1', 'Parking lot 2', 'Tennis court', 'Running track'
        ]
    },
    'Trento': {
        'name': 'Trento',
        'input_channels_hsi': 63,
        'input_channels_lidar': 1,
        'n_classes': 6,
        'class_names': [
            'Apple trees', 'Buildings', 'Ground', 'Wood', 'Vineyard', 'Roads'
        ]
    },
    'MUUFL': {
        'name': 'MUUFL',
        'input_channels_hsi': 64,
        'input_channels_lidar': 2,
        'n_classes': 11,
        'class_names': [
            'Trees', 'Mostly grass', 'Mixed ground surface', 'Dirt and sand',
            'Road', 'Water', 'Building shadow', 'Building', 'Sidewalk',
            'Yellow curb', 'Cloth panels'
        ]
    }
}

# Default dataset used when the CLI option is omitted
CURRENT_DATASET = 'MUUFL'

# ==================== EPG Parameters ====================
BASE_EPG_CONFIG = {}

EPG_CONFIG_OVERRIDES = {
    'Houston2018Pilot': {'T_sam': 0.15, 'T_h': 0.3, 'topk_per_class': 0.10, 'use_test_as_unlabeled': False, 'seeds_path': 'study_2027/houston2018_pilot/seeds_s42.json', 'lambda_epg': 0.04, 'seeds_per_class': 2},

    'Houston': {
        'T_sam': 0.15, #0.15
        'T_h': 0.3,  #0.3
        'topk_per_class': 0.1,
        'use_test_as_unlabeled': False,
        'seeds_path': 'seeds.json',
        'lambda_epg': 0.04,
        'seeds_per_class': 2
    },
    'Trento': {
        'T_sam': 0.35, #0.35
        'T_h': 0.6, #0.6
        'topk_per_class': 0.1,
        'use_test_as_unlabeled': False,
        'seeds_path': 'seeds_trento.json',
        'lambda_epg': 0.04,
        'seeds_per_class': 5
    },
    'MUUFL': {
        'T_sam': 0.24, #0.24
        'T_h': 2.0,  #2.0
        'topk_per_class': 0.1,
        'use_test_as_unlabeled': False,
        'seeds_path': 'seeds_muufl.json',
        'lambda_epg': 0.04,
        'seeds_per_class': 2
    }
}

# Augsburg (S2FL HS-SAR-DSM release; HSI + DSM only, data/Augsburg written by
# study_2027/scripts/prepare_augsburg.py), added for the follow-up dataset
# expansion. Additive only: no existing entry changes.
# Class order verified by matching the released per-class train/test counts
# (146/13361, 264/30065, 21/3830, 248/26609, 52/523, 7/1638, 23/1507) to SS-MAE
# Table II (study_2027/tables/extensions/RELATED_WORK_RECORDS.json, key 'ssmae').
# T_sam/T_h are NOT PGPL settings (PGPL publishes none for Augsburg): label-free
# quantile transfer of PGPL's Houston/Trento/MUUFL values, documented in
# study_2027/reports/THRESHOLD_CALIBRATION.md. K = 5 seeds per class follows PGPL's
# choice for its dataset with fewer than 10 classes (Trento). There is no default
# seed file: runs pass --seeds-path from protocols/Augsburg-*-v1/split_<seed>/.
DATASET_CONFIG['Augsburg'] = {
    'name': 'Augsburg',
    'input_channels_hsi': 180,
    'input_channels_lidar': 1,
    'n_classes': 7,
    'class_names': [
        'Forest', 'Residential area', 'Industrial area', 'Low plants',
        'Allotment', 'Commercial area', 'Water'
    ]
}
EPG_CONFIG_OVERRIDES['Augsburg'] = {
    'T_sam': 0.3057,
    'T_h': 0.4603,
    'topk_per_class': 0.1,
    'use_test_as_unlabeled': False,
    'seeds_path': 'seeds_augsburg.json',
    'lambda_epg': 0.04,
    'seeds_per_class': 5
}

# ==================== Training Parameters ====================
BASE_TRAINING_CONFIG = { #Houston 11, Trento 7, MUUFL 9
    'patch_size': 9,
    'batch_size': 32,
    'dropout': 0.1,
    'architecture': {
        'use_acrs': False,
        'use_rqkv': False,
        'use_sdc': False,
        'use_ecea': False,
    },
    # Disabled by default so existing PGPL runs remain an exact baseline.
    # Enable only for the explicit MPSC ablation after its unit test passes.
    'mpsc': {
        'enabled': False,
        'weight': 0.05,
        'cross_modal_weight': 1.0,
        'temporal_prototype_weight': 0.25,
        'mamba_state_weight': 0.0,
        'prototype_momentum': 0.90,
    },
    'warmup': {
        'epochs': 100,
        'lr': 0.001,
        'weight_decay': 0.0001,
        'save_path': './models/{dataset}_epg_warmup.pt'
    },
    'active_learning': {
        'epochs': 200,
        'lr': 0.0005,
        'weight_decay': 0.0001,
        'cou_interval': 15,
        'fiu_interval': 15,
        'cou_sample_size': 300,
        'cou_quota_per_class': 100,
        'fiu_sample_size': 300,
        'fiu_alpha': 0.3,
        'save_path': './models/{dataset}_epg_active.pt',
        'eval_interval': 0
    },
    'refinement': {
        'epochs': 10,
        'lr': 0.0001,
        'weight_decay': 0.0001,
        'save_path': './models/{dataset}_epg_final.pt'
    }
}

# ==================== Output Paths ====================
BASE_OUTPUT_CONFIG = {
    'normalization_stats_path': 'results/{dataset}/normalization_stats.json',
    'epg_selection_mask_path': 'results/{dataset}/epg_selection_mask.npy',
    'epg_labels_path': 'results/{dataset}/epg_labels.npy',
    'training_pool_history_path': 'results/{dataset}/training_pool_history.json',
    'full_inference_map_path': 'results/{dataset}/full_inference_map.npy',
    'full_inference_prob_path': 'results/{dataset}/full_inference_map_prob.npy',
    'log_dir': 'results/{dataset}/logs'
}

# ==================== Device and Experiment Settings ====================
DEVICE_CONFIG = {
    'use_gpu': True,
    'gpu_id': 0,
    'num_workers': 0
}

EXPERIMENT_CONFIG = {
    'random_seed': 2021,
    'save_intermediate': True,
    'log_interval': 10,
    'balance_classes': True
}

# ==================== Utilities ====================

def _deep_merge(base: dict, overrides: dict | None) -> dict:
    result = copy.deepcopy(base)
    if not overrides:
        return result
    for key, value in overrides.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def get_dataset_config(dataset_name: str | None = None) -> dict:
    dataset_name = dataset_name or CURRENT_DATASET
    return DATASET_CONFIG[dataset_name]


def get_epg_config(dataset_name: str | None = None) -> dict:
    dataset_name = dataset_name or CURRENT_DATASET
    cfg = EPG_CONFIG_OVERRIDES.get(dataset_name)
    if cfg is None:
        raise KeyError(f"Missing dataset configuration in EPG_CONFIG_OVERRIDES: {dataset_name}")
    return copy.deepcopy(cfg)


def get_training_config(dataset_name: str | None = None) -> dict:
    dataset_name = dataset_name or CURRENT_DATASET
    config = _deep_merge(BASE_TRAINING_CONFIG, {})
    for section in config.values():
        if isinstance(section, dict):
            for key, value in section.items():
                if isinstance(value, str) and '{dataset}' in value:
                    section[key] = value.format(dataset=dataset_name)
    return config


def get_output_config(dataset_name: str | None = None) -> dict:
    dataset_name = dataset_name or CURRENT_DATASET
    config = {}
    for key, value in BASE_OUTPUT_CONFIG.items():
        config[key] = value.format(dataset=dataset_name)
    return config


def print_config(dataset_name: str | None = None, training_config: dict | None = None) -> None:
    dataset_name = dataset_name or CURRENT_DATASET
    dataset = get_dataset_config(dataset_name)
    epg_config = get_epg_config(dataset_name)
    training_config = training_config or get_training_config(dataset_name)

    total_epochs = (
        training_config['warmup']['epochs']
        + training_config['active_learning']['epochs']
        + training_config['refinement']['epochs']
    )

    print('=' * 60)
    print('Current Configuration')
    print('=' * 60)
    print(f"\nDataset: {dataset['name']}")
    print(f"  HSI channels: {dataset['input_channels_hsi']}")
    print(f"  LiDAR channels: {dataset['input_channels_lidar']}")
    print(f"  Classes: {dataset['n_classes']}")

    print('\nEPG parameters:')
    print(f"  T_sam: {epg_config['T_sam']:.3f} rad ({epg_config['T_sam']*180/3.14159:.1f} deg)")
    print(f"  T_h: {epg_config['T_h']:.2f}")
    print(f"  Top-K per class: {epg_config['topk_per_class']}")
    print(f"  Seeds file: {epg_config['seeds_path']}")

    print('\nTraining parameters:')
    print(f"  Patch size: {training_config['patch_size']}")
    print(f"  Batch size: {training_config['batch_size']}")
    print(f"  Warm-up epochs (Stage 1): {training_config['warmup']['epochs']}")
    print(f"  CPST epochs (Stage 2): {training_config['active_learning']['epochs']}")
    print(f"  Refinement epochs (Stage 3): {training_config['refinement']['epochs']}")
    print(f"  Total epochs: {total_epochs}")
    print('=' * 60)


if __name__ == '__main__':
    print_config()
