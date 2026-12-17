# C-EPG: pre-admission resolution of conflicting pseudo-labels

Code and run records for the manuscript *Pre-Admission Resolution of Conflicting Pseudo-Labels for Few-Shot Hyperspectral–LiDAR Classification* (M. Hayat), accepted for publication in *Electronics* (MDPI).

Prototype-guided self-training admits pseudo-labels class by class, so one unlabeled pixel can be accepted by several classes at once. Competitive assignment gives each such pixel to the claimant with the lowest spectral–elevation cost *before* the class-wise budget is applied, which yields a pseudo-label pool that is conflict-free and independent of class order. The rule is evaluated as a controlled intervention in the PGPL pipeline on the MUUFL Gulfport and Trento hyperspectral–LiDAR datasets with two and five labeled pixels per class; the competitive configuration with a 5% budget is called C-EPG in the manuscript.

## Layout

| Folder | Contents |
|---|---|
| [`Supplementary_File_S1/`](Supplementary_File_S1/) | Supplementary File S1 of the revised submission: code, protocol metadata, seeds and run records of the original MUUFL and Trento experiments and of the follow-up experiments. Start with its `README.md`; `MANIFEST.md` lists per experiment which code and records are included, `TRANSFORMATIONS.md` the changes made to the working records, and [`S1_NOTES.md`](S1_NOTES.md) gives notes on this copy. |
| [`revision/`](revision/) | Code and records of the analyses added in the first revision: pool tracking during self-training, the modality-weight sweep, tie-breaking, a joint multimodal reference, class-normalized costs, the purity–accuracy association and the comparison with other methods, including five published methods re-run from their released code ([`revision/comparison_reruns/`](revision/comparison_reruns/)). See [`revision/README.md`](revision/README.md). |

All files are stored byte for byte ([`.gitattributes`](.gitattributes): `* -text`), so the checksums in `Supplementary_File_S1/SHA256SUMS.txt`, `revision/SHA256SUMS.txt` and the run manifests can be verified on a clone. The longest path in the repository has 164 characters; on Windows, clone into a short folder (for example `C:\src\C-EPG`) or enable long paths with `git config --global core.longpaths true`.

## Data

No dataset, ground-truth label map or model checkpoint is included. [`DATA.md`](DATA.md) gives the download and preparation steps for MUUFL Gulfport and Trento, and [`check_data.py`](check_data.py) checks the prepared arrays and split masks against those used in the article. [`Supplementary_File_S1/DATASETS.md`](Supplementary_File_S1/DATASETS.md) lists where to obtain each dataset, including the exploratory ones, and [`Supplementary_File_S1/original_supplement/protocols/README_SPLITS.md`](Supplementary_File_S1/original_supplement/protocols/README_SPLITS.md) describes how the split masks are regenerated and checked against their recorded hashes. Seed files, pseudo-label arrays and prediction maps are derived from the datasets and remain subject to their providers' terms; the Apache License covers the code. Please cite the dataset references given in `DATASETS.md` and in the manuscript when using these records.

## License

The code is derived from the public PGPL reference implementation (https://github.com/zhangyiyan001/PGPL) and is distributed under the Apache License 2.0 ([`LICENSE`](LICENSE)). [`NOTICE`](NOTICE) gives the attribution of the original code and lists the files that were modified.
