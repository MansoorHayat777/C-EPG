# Data setup

This repository contains no data. The steps below rebuild the inputs of the article's experiments (MUUFL Gulfport and Trento) from public sources. They were checked on 17 December 2026 from a clean download: every prepared array and all 30 split masks matched the digests recorded in [`check_data.py`](check_data.py) and in the protocol files.

Run the commands in `Supplementary_File_S1/original_supplement/` with Python 3, numpy and scipy (the versions used for the article are listed in its [`README.txt`](Supplementary_File_S1/original_supplement/README.txt)). The data are written to `data/` inside that folder; to keep them elsewhere, set the environment variable `PGPL_DATA_ROOT`, which every script reads.

## 1. MUUFL Gulfport

Source: the GatorSense MUUFL Gulfport repository, https://github.com/GatorSense/MUUFLGulfport, commit `695222a711b97bcd52fbda9f7746f9df8da60ef6` (MIT License). Only the scene-label file is needed (16,911,114 bytes, SHA-256 `69420a72866dff4a858ae503e6e2981af46f406a4ad8f4dd642efa43feb59edc`).

```
mkdir -p data/MUUFL/GatorSense-MUUFLGulfport-695222a/MUUFLGulfportSceneLabels
curl -L -o data/MUUFL/GatorSense-MUUFLGulfport-695222a/MUUFLGulfportSceneLabels/muufl_gulfport_campus_1_hsi_220_label.mat https://raw.githubusercontent.com/GatorSense/MUUFLGulfport/695222a711b97bcd52fbda9f7746f9df8da60ef6/MUUFLGulfportSceneLabels/muufl_gulfport_campus_1_hsi_220_label.mat
python prepare_muufl.py
```

`prepare_muufl.py` writes `HSI.mat` (325 × 220 × 64), `LiDAR.mat` (325 × 220 × 2), `gt.mat`, `mask_train_150.mat` and `mask_test_150.mat` to `data/MUUFL/`.

The GatorSense repository asks users of the data and of the scene labels to cite:

- P. Gader, A. Zare, R. Close, J. Aitken, G. Tuell, "MUUFL Gulfport Hyperspectral and LiDAR Airborne Data Set," University of Florida, Gainesville, FL, Tech. Rep. REP-2013-570, Oct. 2013.
- X. Du and A. Zare, "Technical Report: Scene Label Ground Truth Map for MUUFL Gulfport Data Set," University of Florida, Gainesville, FL, Tech. Rep. 20170417, Apr. 2017. Available: http://ufdc.ufl.edu/IR00009711/00001.

## 2. Trento

```
pip install rs-fusion-datasets==1.0.0
python download_trento.py
```

`download_trento.py` writes `HSI.mat` (166 × 600 × 63), `LiDAR.mat` (DSM, 166 × 600), `gt.mat`, `TRLabel.mat` and `TSLabel.mat` to `data/Trento/`. The copy used for the experiments stored the LiDAR raster as two channel-first bands (DSM and intensity); `dataset_epg.py` uses band 0 in both cases, and that band is identical to the DSM written by `download_trento.py`.

## 3. Split masks

```
python create_muufl_protocol.py
python create_muufl_protocol.py --output-root protocols/MUUFL-Inductive-v1-confirmation --protocol-name MUUFL-Inductive-v1-confirmation --split-seeds 31415,27182,16180,57721,86753
python create_inductive_protocol.py --dataset Trento
```

The three commands write `support_mask.mat` and `test_mask.mat` into every split folder of `protocols/MUUFL-Inductive-v1`, `protocols/MUUFL-Inductive-v1-confirmation` and `protocols/Trento-Inductive-v1` (five splits each). The regenerated `metadata.json` and seed files are identical to the committed ones; `protocol.json` can differ only in its path strings. See also [`protocols/README_SPLITS.md`](Supplementary_File_S1/original_supplement/protocols/README_SPLITS.md).

## 4. Check

From the repository root:

```
python check_data.py                # or: python check_data.py <DATA_ROOT>
```

It prints `OK` for each prepared file, the number of split masks checked, and `all present arrays match` when everything agrees. It compares digests of the arrays, not of the `.mat` files, because scipy writes the creation time into the file header.

The training and analysis commands are in [`Supplementary_File_S1/original_supplement/README.txt`](Supplementary_File_S1/original_supplement/README.txt). The exploratory datasets of File S1 (Houston 2018, Augsburg, Berlin, DLR, the wetland scene and NYU Depth V2) are listed with their sources in [`Supplementary_File_S1/DATASETS.md`](Supplementary_File_S1/DATASETS.md).
