# Datasets

No dataset, image, training cube or ground-truth label map is included in this package. The experiments use the following datasets, to be obtained from their providers.

| Dataset | Used for | Source |
|---|---|---|
| MUUFL Gulfport (HSI, LiDAR) | main experiments, controls | MUUFL Gulfport Hyperspectral and LiDAR data collection, University of Florida (GatorSense repository `MUUFLGulfport`) |
| Trento (HSI, LiDAR) | main experiments | prepared by `original_supplement/download_trento.py` |
| Houston 2018 (HSI, LiDAR) | exploratory evaluation | 2018 IEEE GRSS Data Fusion Contest data, identified as grss_dfc_2018: https://www.grss-ieee.org/community/technical-committees/2018-ieee-grss-data-fusion-contest/ . The contest terms forbid redistribution and make publication subject to approval by the IADF Technical Committee and the data owners. The runs use the processed version distributed with SS-MAE (first 48 channels, fixed index files whose hashes are in the protocol locks) |
| Augsburg (HSI, DSM), Berlin (HSI, SAR) | exploratory evaluation | multimodal remote sensing benchmark of Hong et al., https://github.com/danfenghong/ISPRS_S2FL |
| DLR Berlin, DLR Munich (Sentinel-1, Sentinel-2) | exploratory evaluation | DLR multi-sensor land-cover classification collection (MSLCC) |
| ZY_YC wetland scene (HSI) | exploratory Random Forest diagnostic | see `followup_records/wetland_hsi_rf/code/README_WETLAND_V3.txt` |
| NYU Depth V2 (RGB-D) | exploratory evaluation | https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html ; prepared by `followup_code/fixmatch_style_berlin_nyuv2/initial_release/study_additional/download_nyu.py` |

Preprocessing and split generation: `original_supplement/README.txt` (MUUFL, Trento), `original_supplement/protocols/README_SPLITS.md`, `followup_code/same_pipeline_runner/study_2027/scripts/prepare_augsburg.py` and `create_released_protocol.py` (Augsburg), and the README files inside each `followup_code/` folder.
