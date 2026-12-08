# Re-runs of published HSI-LiDAR methods (Table 9, panel a)

This folder holds the harness, the documentation and the per-run records of five published HSI-LiDAR
classification methods that were re-run under the few-shot protocol of the paper. The re-runs give panel (a) of
Table 9. Each method is trained and scored on the same splits, the same labeled seeds and the same test pixels as
PGPL and C-EPG.

Paths are those of the working tree in which the runs were made (relative to its root). In the public repository
this folder (`electronics_revision/sota_networks/`) is `revision/comparison_reruns/`; the per-run records of
`electronics_revision/results/sota/networks/<configuration>/` are in `revision/comparison_reruns/records/<configuration>/` (records of the five reported configurations only;
other record folders mentioned in the notes files are not included);
the scripts of `electronics_revision/scripts/` are in `revision/scripts/`; and the summary tables of
`electronics_revision/results/sota/` are in `revision/records/comparison/`. The split folders of `protocols/` are in
`Supplementary_File_S1/original_supplement/protocols/` (the split masks are not distributed). Bare file names such as `common.py`
or `notes/uacl.md` refer to this folder.

## Protocol

|  | MUUFL | Trento |
|---|---|---|
| Protocol directory | `protocols/MUUFL-Inductive-v1-confirmation` | `protocols/Trento-Inductive-v1` |
| Splits | 31415, 27182, 16180, 57721, 86753 (confirmation splits) | 42, 123, 2021, 3407, 9999 |
| Model seeds | 2026, 1337, 3407 | 2026 |
| Runs per method | 15 (5 splits x 3 model seeds) | 5 (5 splits x 1 model seed) |
| Labeled pixels (seeds) | 2 per class (22) | 5 per class (30) |
| Unlabeled support domain | 42,928 pixels | 24,140 pixels |
| Test pixels | 10,737 | 6,044 |

Each split is pixel-stratified. 80% of the ground-truth pixels of each class form the support domain, and the
remaining 20% are the held-out test pixels. The labeled seeds lie in the support domain. Every method receives the
following, through `common.load_split`:

- the labeled seeds with their labels;
- the unlabeled support domain, which is the support mask minus the seeds. It is passed as pixel coordinates only,
  and its labels are never passed to a method. Only the semi-supervised methods (UACL, PGS2Net) use it;
- the full HSI and LiDAR rasters. Test pixels may appear inside spatial patches as context, as in the main
  comparison. They are never training instances, and their labels are never passed to a method.

The model is trained once per run and predicts the test pixels once. `common.score` computes the metrics with the
definitions of `electronics_revision/scripts/sota_cpu_baselines.py`: overall accuracy (OA), average accuracy (AA,
the mean of the class-wise accuracies over the classes present in the test set) and Cohen's kappa, all x100.

## Policy of this comparison

- **Executed defaults.** Each method runs with the hyperparameters that its released code executes by default:
  argparse defaults and literal values in the training scripts. Values given only in code comments, help texts or
  the paper are not used. Where such a value differs from the executed one, the method's notes file lists it as not
  followed.
- **Exceptions.** There are only four kinds:
  - (i) changes the protocol requires: labeled = split seeds; unlabeled = support domain minus seeds, without
    labels; test = held-out test pixels; statistics without test pixels; no test- or label-based model selection;
  - (ii) defaults that are impossible with 2 or 5 labeled pixels per class (minimal change);
  - (iii) documented defects of the released code that make a component behave against its evident intent;
  - (iv) framework semantics needed to execute the released code, or a port of it, faithfully (device placement,
    library versions, a MATLAB-to-Python port).
- **No model selection on test pixels or labels.** The model after the last training epoch is evaluated once. For
  PGS2Net, these are the weights that the released stage-3 loop ends with (see below).
- **Statistics without test pixels.** Normalization statistics are computed over every pixel except the test pixels
  (`Split.nontest_mask`) and applied to the whole raster. The released codes use the whole image.
- **Own patch size.** Each method uses the patch size and padding of its released code, not the PGPL patch size
  (9x9 on MUUFL, 7x7 on Trento).
- **All runs of the reported configurations are reported.** No run, split or seed of a reported
  configuration is dropped; runs made with earlier adapter code or with unreported adapter options are
  described in the notes files.

## Methods re-run

| Method (configuration name) | Paper | Official code and commit | Training data | Patch |
|---|---|---|---|---|
| GLT-Net (`glt_net`) | K. Ding, T. Lu, W. Fu, S. Li, F. Ma, "Global-Local Transformer Network for HSI and LiDAR Data Joint Classification", IEEE TGRS 60 (2022) 1-13, doi:10.1109/TGRS.2022.3216319 | https://github.com/Ding-Kexin/IEEE_TGRS_GLT-Net, commit `31c3648c0268b165b066503837fa08641c28df53` | labeled pixels | 8, 16 and 24 jointly (multi-scale), symmetric padding |
| ExViT (`exvit`) | J. Yao, B. Zhang, C. Li, D. Hong, J. Chanussot, "Extended Vision Transformer (ExViT) for Land Use and Land Cover Classification: A Multimodal Deep Learning Framework", IEEE TGRS 61 (2023) 5514415, doi:10.1109/TGRS.2023.3284671 | https://github.com/jingyao16/ExViT, commit `4c119148adbd3e95a0574c20d8d39c2bb6b8874f` | labeled pixels | 13, mirror (symmetric) padding |
| CALC (`calc`), listed as CACL in the PGPL paper | T. Lu, K. Ding, W. Fu, S. Li, A. Guo, "Coupled adversarial learning for fusion classification of hyperspectral and LiDAR data", Information Fusion 93 (2023) 118-131, doi:10.1016/j.inffus.2022.12.020 | https://github.com/Ding-Kexin/IF_CALC, commit `5edb97aa9e7ad17cc3167efdee4ca01b7978e29b` | labeled pixels | 16, symmetric padding |
| UACL (`uacl`) | K. Ding, T. Lu, S. Li, "Uncertainty-Aware Contrastive Learning for Semi-Supervised Classification of Multimodal Remote Sensing Images", IEEE TGRS 62 (2024) 1-13, doi:10.1109/TGRS.2024.3406690 | https://github.com/Ding-Kexin/IEEE_TGRS_UACL, commit `b95a9725551b49ab0a54d11b1b35fb59f718e03e` | labeled pixels + unlabeled support domain | 16, symmetric padding |
| PGS2Net (`pgs2net_aligned`) | X. Wang, L. Wang, Y. Feng, W. Cheng, "Pseudo-label generation guided semi-supervised network for hyperspectral image and LiDAR data classification", Expert Systems with Applications 286 (2025) 128110, doi:10.1016/j.eswa.2025.128110 | https://github.com/LuWang0415/PGS2Net, commit `e1edf36b84e77e6b607b263602df53963899c6fc` | labeled pixels + unlabeled support domain | 9, zero padding |

- **CALC.** The PGPL paper lists this method as "CACL" and cites the Information Fusion 2023 paper above. The
  official code of that paper is IF_CALC. The repository linked for CACL in the PGPL paper
  (Ding-Kexin/IEEE_TCSVT_CACL) implements a different method, cross-scene hyperspectral classification
  (IEEE TCSVT 2024), and is not used.
- **PGS2Net.** The repository does not name its paper. The match rests on the repository name, the owner handle and
  the abstract.
- **Licenses.** None of the five repositories states a license at the recorded commit.

### Notes files

Each notes file documents the configuration and every deviation from the released code, with official file:line
references.

- `notes/glt_net.md`: configuration with its official sources, data mapping, deviations D1-D9, and values stated in
  comments that are not followed.
- `notes/exvit.md`: official files with SHA-256 hashes, configuration, data mapping, deviations 1-9, and fetch
  instructions for the official code.
- `notes/calc.md`: evidence that IF_CALC is the code of the Information Fusion 2023 paper, the CACL naming,
  configuration, paper and comment values that are not followed, deviations D1-D8, and the equivalence check
  against the official training step.
- `notes/uacl.md`: configuration (including `num_labelled`), data mapping, deviations 1-10, and official behaviour
  that is kept as coded.
- `notes/pgs2net.md`: the three-stage pipeline, configuration, the HSI/LiDAR pairing defect of the released code,
  comment values that are not followed, the stage-3 model selection as coded, and deviations 1-15.

### Executed configuration and main deviations

The full list of deviations is in the notes files. The main ones are listed below, each with its policy exception.
Official paths are relative to the root of the official repository at the recorded commit.

**GLT-Net (`glt_net`).**
- Configuration:
  - 500 epochs (`demo.py:22`);
  - Adam with lr 5e-4 and weight decay 0 (`demo.py:23, 25, 93`);
  - StepLR with step epochs // 10 = 50 and gamma 0.9 (`demo.py:24, 94`);
  - batch 64 (`demo.py:29`);
  - patches 8/16/24 (`demo.py:30-32`) with symmetric padding (`utils.py:70-79`);
  - cross-entropy plus the model's reconstruction MSE (`demo.py:91`, `GLT_Net.py:407-413`);
  - trained on the labeled pixels only.
- Deviations:
  - (i) The test-set evaluation every 5 epochs, the best-test-OA checkpoint and its reload are removed
    (`demo.py:21, 111-126`). The model after epoch 500 predicts once.
  - (i) The per-band min-max statistics (`utils.py:64-69`) are computed over non-test pixels.
  - (i) The protocol model seed replaces the default 0 (`demo.py:20`).
  - (i) The split data replace the hard-coded `.mat` loading (`demo.py:42-55`).
  - (iv) The `.cuda()` calls (`utils.py:138-144, 167-173`, `GLT_Net.py:193`) are routed to the run device.
  - (iv) torch 2.7.0+cu128 replaces the pinned torch 1.8.0 (`requirements.txt`).
- Not followed: the inline comments `# Muufl 200` (`demo.py:22`) and `# diffGrad 1e-3` (`demo.py:23`).

**ExViT (`exvit`).** D = `MViT_demo_h2013.py`, M = `MViT_pytorch_upload.py`.
- Configuration:
  - patch 13 (D:29) with the official mirror padding (D:84-104);
  - 500 epochs (D:30);
  - batch 64 (D:27);
  - Adam with lr 5e-4 and weight decay 0 (D:31, 33, 345);
  - StepLR(20, 0.9) (D:32, 346);
  - cross-entropy;
  - the MViT model with dim 64, depth 6, heads 4, mlp_dim 32, dropout 0.1 and emb_dropout 0.1 (D:329-340);
  - bandwise min-max HSI normalization (D:244-250, 271) and raw LiDAR (D:283);
  - trained on the labeled pixels only.
- Deviations:
  - (i) The split data replace the Houston 2013 loading (D:274-295).
  - (i) The min/max statistics (D:248-249) are computed over non-test pixels.
  - (i) The test evaluation every 10 epochs, the best-test-OA tracking and report, and the checkpoint saving
    (D:392-409, 418-424) are removed. The model after epoch 500 is evaluated once.
  - (i) The protocol model seed replaces `rngsd = 1` (D:19, 261-266).
  - visdom logging (D:372-373, 389-390, 401-403, 432-435) is dropped.
  - (iv) The `.cuda()` calls (D:171-172, 341, 343) are routed to the run device.
  - Prediction runs in test-pixel order under `torch.no_grad()`. A guard for a final batch of one pixel (M:173)
    never triggers in these runs.

**CALC (`calc`).** Official files in `Model/`.
- Configuration:
  - patch 16 (`demo.py:21`) with symmetric padding (`utils.py:61-68`);
  - 250 epochs (`demo.py:15`);
  - batch 64 (`demo.py:20`);
  - three Adam optimizers with lr 1e-3 (`demo.py:16`, `CALC.py:348-350`);
  - cross-entropy plus two MSE head-consistency terms plus 0.01 x the adversarial term (`CALC.py:379-381`);
  - prediction with the released per-class head weights, which are computed from the predictions on the labeled
    seeds (`CALC.py:388-428, 477-498`);
  - trained on the labeled pixels only.
- Deviations:
  - (i) The best-test-accuracy checkpoint is removed: the test evaluation (`CALC.py:387`), the saving
    (`CALC.py:463-468`) and the reload (`CALC.py:471-475`). The model after epoch 250 is used, with the head weights
    computed at that point.
  - (i) The min-max statistics (`utils.py:49-54`) are computed over non-test pixels.
  - (iv) The training step of `train_network` (`CALC.py:357-385`) is transcribed statement by statement, because
    the function hard-codes `.cuda()` and the test-based selection. `zero_grad(set_to_none=False)` keeps the
    torch 1.8 semantics.
  - (i) The protocol model seed replaces the default 1 (`demo.py:14`).
  - (i) The split data replace the `.mat` loading. `demo.py` has no Trento branch, so Trento takes the same code
    path with a one-band LiDAR (`demo.py:47`).
- Not followed:
  - the comment `# diffGrad 1e-3` (`demo.py:16`);
  - the fixed fusion coefficient and the scalar head weights described in the paper. The code's learnable
    coefficients and per-class weights are used;
  - the further paper and comment values listed in `notes/calc.md`.

**UACL (`uacl`).** Official files in `Model/`.
- Configuration:
  - two phases of 300 epochs each (`demo.py:22`, `UACL.py:296, 366`);
  - one Adam optimizer with lr 5e-4 and no schedule (`demo.py:23`, `UACL.py:288`);
  - factor_lambda 0.1 (`demo.py:24`);
  - labeled batch 64 (`demo.py:27`);
  - patch 16 (`demo.py:28`) with symmetric padding (`utils.py:30-39`);
  - `num_labelled` 220 (`demo.py:29`), which gives (220 x 5) // K unlabeled pixels per predicted class
    (`UACL.py:348`): 100 on MUUFL and 183 on Trento;
  - unlabeled batch 64 with `drop_last` (`UACL.py:359`);
  - phase-2 loss: cross-entropy + 0.1 x (RPC + UPC) (`UACL.py:374-375, 412-413`).
- Deviations:
  - (i) The unlabeled candidate pool is the support domain minus the seeds. The released code samples it from the
    test patches (`UACL.py:349-357`). The sampling rule is unchanged.
  - (i) The phase-1 test evaluation and the best-test predictions used for sampling are removed
    (`UACL.py:307-345`). Sampling uses the predictions of the model after the last pre-training epoch.
  - (i) The phase-2 test evaluation, the best-test checkpoint and its reload are removed (`UACL.py:418-460`). The
    model after the last epoch predicts once.
  - (i) The min-max statistics (`utils.py:24-29`) are computed over non-test pixels.
  - (i) The protocol model seed replaces the default 0 (`demo.py:21`). It is passed through the official
    `setup_seed`.
  - (iv) The hard-coded `torch.device('cuda')` in RPCLoss and UPCLoss (`UACL.py:215, 259`) and the `.cuda()` calls
    are routed to the run device. DataLoader `num_workers` is 0 instead of 8 (`UACL.py:359`).
  - A guard for fewer than 64 sampled unlabeled pixels (`UACL.py:359`) cannot fire with `num_labelled` 220 on
    these data.

**PGS2Net (`pgs2net_aligned`).** Official paths are relative to `PGS2Net/PGS2Net/PGS2Net/` in the repository.
- Configuration, stage 1 (FAM, `1-FAM/models.py`):
  - 500 epochs (`1-FAM/main.py:43`);
  - SGD with lr 0.003, momentum 0.9 and weight decay 5e-4 (`1-FAM/main.py:40, 117`);
  - cosine schedule with T_max 20 (`1-FAM/main.py:44, 120-122`);
  - batch 16;
  - cross-entropy + 0.1 x center loss (`1-FAM/main.py:42, 170-175`).
- Configuration, stage 2: `2-PAM/Houston.m` pseudo-label generation, ported to Python. The executed values are
  used on both datasets:
  - window d = 5 (`2-PAM/Houston.m:14`);
  - Alpha table 0.25/0.2/0.15/0.1 (`2-PAM/Houston.m:38-50`);
  - confidence-ratio threshold 0.15 (`1-FAM/utils.py:220`).
- Configuration, stage 3 (`3-Classifications/models.py`):
  - Adam with lr 3e-4 (`3-Classifications/main.py:38, 101-102`);
  - StepLR(20, 0.5) (`3-Classifications/main.py:42-43, 104-105`);
  - 200 epochs (`3-Classifications/main.py:41`);
  - batch 16;
  - 1% validation share of the pseudo-labels (`3-Classifications/datasets.py:12, 39`).
- Configuration, both stages: 9x9 patches with zero padding (`1-FAM/main.py:34`, `1-FAM/datasets.py:56-58`) and
  per-band z-score.
- Not followed: the Trento values that exist only in comments:
  - d = 20 (`2-PAM/Houston.m:14`);
  - the Alpha table 0.6/0.5/0.4/0.3 (`2-PAM/Houston.m:64-76`);
  - threshold 0.45 (`1-FAM/utils.py:220`).

  The released code has no MUUFL values.
- Deviations:
  - (iii) The released training loops zip two independently shuffled HSI and LiDAR loaders
    (`1-FAM/main.py:165`, `3-Classifications/main.py:146, 217`). Stage 3 also draws separate train/validation
    partitions for the two modalities (`3-Classifications/datasets.py:39`). As a result, HSI and LiDAR patches of
    different pixels are fused. `pgs2net_aligned` pairs the patches of the same pixel and uses one partition.
  - (i) The labeled set is the split seeds instead of 10 random pixels per class.
  - (i) Pseudo-labels are assigned only to unlabeled support pixels. The embedding and confidence-ratio pass covers
    the support domain.
  - (i) The z-score statistics come from non-test pixels.
  - (i) The protocol seed replaces 1334 (`1-FAM/main.py:54`, `3-Classifications/main.py:51`), and NumPy is seeded
    before the stage-3 split.
  - (i) The print-only test evaluations are not run.
  - (ii) The number of seeds per class `s` (`2-PAM/Houston.m:19`, 10) is the number of seeds per class in the
    split.
  - (iv) Stage 2 is ported from MATLAB (corr, fitdist Normal, paramci) and runs in float64.
  - (iv) `.cuda()` is routed to the run device, and `nn.DataParallel` (`1-FAM/main.py:113`) is dropped.
  - (i) The deterministic cuDNN setting of the harness replaces `cudnn.benchmark = True` (`1-FAM/main.py:74`,
    `3-Classifications/main.py:71`).
- Model selection, as coded:
  - The stage-3 loop saves a checkpoint at every validation epoch and reloads it unconditionally at epochs 20,
    40, ..., 200 (`3-Classifications/main.py:168, 178-181, 216-228`).
  - The final weights are therefore those after epoch 199.
  - No validation value and no label decides which weights are kept.

## Other rows of panel (a)

- **S2ENet trained on the labeled pixels only.** These rows come from the main pipeline: seeds-only runs launched by
  `electronics_revision/scripts/baseline_launcher.py` with `ELEC_BASELINE=seeds_only`.
  - The prototype-guided initial pool is emptied, and the expansion and refinement steps do nothing. The S2ENet
    network is therefore trained on the labeled seeds only, with the PGPL schedule.
  - Run names: `elec_sota_<dataset>_seeds_only_m<seed>_split<split>`.
  - Records: `revision/records/comparison/s2enet_labeled_only/` (one manifest per run, with its exact command line)
    and `revision/records/comparison/s2enet_labeled_only_runs.csv`; the queue script that launched them is not
    included.
- **SVM and Random Forest.** These rows come from `electronics_revision/scripts/sota_cpu_baselines.py` and are
  written to `electronics_revision/results/sota/cpu_baselines.csv`.
- **PGPL and C-EPG.** These rows are the runs behind the main comparison table.

## Results

The table gives the mean ± SD over the five splits. On MUUFL, the three model seeds are averaged within each split
first. Values are in % (kappa x100). They are copied from `electronics_revision/results/sota/sota_summary.csv`.

| Method | Training data | MUUFL OA | MUUFL AA | MUUFL kappa | Trento OA | Trento AA | Trento kappa |
|---|---|---|---|---|---|---|---|
| S2ENet | labeled | 62.7444 ± 2.8035 | 61.8394 ± 2.0087 | 53.7720 ± 3.1984 | 96.2012 ± 1.0438 | 95.0571 ± 0.8735 | 94.9495 ± 1.3726 |
| GLT-Net | labeled | 59.1115 ± 7.1128 | 58.3015 ± 3.1642 | 49.9564 ± 7.5205 | 97.5612 ± 0.9433 | 96.6061 ± 0.4416 | 96.7577 ± 1.2382 |
| ExViT | labeled | 54.1573 ± 9.3767 | 58.1742 ± 2.2104 | 45.4863 ± 9.0062 | 94.6823 ± 3.0847 | 93.0528 ± 1.1447 | 92.9890 ± 3.9918 |
| CALC | labeled | 59.1785 ± 4.0210 | 58.1301 ± 3.5020 | 49.5767 ± 4.6401 | 96.8762 ± 1.3707 | 94.4904 ± 1.7697 | 95.8508 ± 1.7986 |
| UACL | labeled + unlabeled | 55.2737 ± 7.8101 | 62.9992 ± 4.2408 | 47.0378 ± 7.5758 | 83.7326 ± 7.5938 | 85.3579 ± 5.6757 | 78.9356 ± 9.5470 |
| PGS2Net | labeled + unlabeled | 62.8493 ± 4.3260 | 59.5967 ± 1.9287 | 54.1095 ± 4.6465 | 97.4090 ± 1.5831 | 96.9811 ± 1.9099 | 96.5573 ± 2.0884 |
| PGPL | labeled + unlabeled | 56.2491 ± 11.7703 | 60.5591 ± 8.1843 | 47.9292 ± 12.1757 | 93.1999 ± 7.3048 | 95.5064 ± 3.7340 | 91.2235 ± 9.2769 |
| C-EPG | labeled + unlabeled | 64.1992 ± 15.4029 | 65.7580 ± 7.7706 | 56.8237 ± 15.8462 | 97.9947 ± 0.8962 | 97.3769 ± 1.4018 | 97.3338 ± 1.1871 |

"Unlabeled" means the unlabeled support domain.

## How the numbers of Table 9 are produced

`electronics_revision/scripts/make_sota_table.py` reads the per-run records of the re-run methods, the S2ENet, PGPL
and C-EPG runs, and `cpu_baselines.csv`. It then:

- averages the MUUFL model seeds within each split (Trento has one model seed);
- computes the mean and the standard deviation (ddof=1) over the five splits;
- writes `electronics_revision/results/sota/sota_summary.csv` and the LaTeX table;
- prints, for every method, the mean of the per-split OA differences of C-EPG minus that method, its 95%
  t-interval over the five splits, and the number of splits on which C-EPG is higher;
- checks that the PGPL and C-EPG OA means agree with the main comparison table (Table 7) and the S2ENet OA means
  with Table 9.

`summarize.py` applies the same aggregation to the five re-run methods alone and writes
`electronics_revision/results/sota/networks_summary.csv`.

Both scripts count a re-run only if its `code_sha256` equals the hash that `run_baselines.code_sha` computes from
`common.py` and the adapter files of that method family. Regenerating the panel (a) rows of the re-run methods with
these scripts therefore requires the adapter files. The means and SDs can also be recomputed directly from the OA,
AA and kappa fields of the per-run records with the aggregation above.

## Files

| File | Content |
|---|---|
| `common.py` | Protocol harness: loads a split (seeds, unlabeled support coordinates, test pixels, rasters) and checks it; seeds the RNGs (`cudnn.deterministic=True`, `cudnn.benchmark=False`); provides the non-test mask, patch and normalization utilities, and the scoring. |
| `run_baselines.py` | Runs one configuration over every run of the protocol (or one run) and writes one JSON record per run. A finished run is skipped only if its `code_sha256` matches the current code. Smoke runs go to a separate folder and are never reported. |
| `run_queue.py` | Runs the five configurations over both datasets (resumable; `--status` shows progress). |
| `summarize.py` | Aggregates the records of the five configurations (see above). |
| `notes/` | One notes file per re-run method (see "Notes files"). |
| `adapters/` | Not included (see below). |
| `third_party/` | Not included: the official code, which is obtained from the original repositories (see below). |

## Per-run records

There is one JSON file per run:
`electronics_revision/results/sota/networks/<configuration>/<dataset>_split<split>_m<model seed>.json`. The
configurations are `glt_net`, `exvit`, `calc`, `uacl` and `pgs2net_aligned`, with 20 records each (15 MUUFL,
5 Trento). Every record contains:

- `method`, `dataset`, `split`, `seed` and `smoke` (false for every reported run);
- `info`: paper, code URL, commit, license status, and a summary of the configuration;
- `n_seeds`, `n_unlabeled` and `n_test`, and the SHA-256 hashes of the support and test masks;
- `OA`, `AA` and `kappa` (x100), and `classwise`, the class-wise test accuracies as fractions;
- `code_sha256` (`common.py` plus the adapter files of the method family), `adapter_sha256` and `common_sha256`;
- timings: `seconds`, plus per-stage times in `extra` where the adapter records them;
- software and hardware: `python`, `platform`, `torch`, `cuda` and `gpu`;
- `extra`: diagnostics that use no label of the unlabeled or test pixels. Examples are epochs, optimizer steps,
  the final learning rate, the training loss and accuracy on the seeds, the number of unlabeled pixels used or
  sampled, pseudo-label counts, normalization and padding, and the model-selection rule.

Hashes of the code that produced the reported runs (identical across the 20 records of each configuration):

| Configuration | `code_sha256` | `adapter_sha256` |
|---|---|---|
| `glt_net` | `12f9e1eb91bad7eaf5afa88dc8cddce3bfcf98a3f1ad7428b2bd900019e19a68` | `f5d350ea9bc10cfdc5ddef94e16aa6d9ee6157985f7fc385dc89c7bc2e249054` |
| `exvit` | `f7de7a8f38e3a95d01db31ce5941a2383e7650830b7b736af39232a886fc058d` | `cc8447e2995fe20a5ebcc91a1fa3880ff071275bf24201380cfea7e8f7c6de44` |
| `calc` | `8d904b8f18d3ed9c0996086c3a31b6fc1422be16471213ec2c7ab8a49561cd3d` | `6166e2515f5ba8214b24d39a14029754dfc03cd34d93e04b5e9c4938d91d9889` |
| `uacl` | `fde411884f7b35b918281f728a085efbb742076e195c459e85638db0f4616759` | `a8347a179965021a9551bdc250b46efbc2fb566e64b4736dd3096cdcc9f3ca98` |
| `pgs2net_aligned` | `aed01bce4d2c2c28c0ed458b70421d2f6565c456a3cfc6748021f26422c831ac` | `9aebad919a64124fdae094cc998b0599fcf2df92cd477d0e3d7a59d33875ca86` |

`common_sha256` is `ed8502c67c3bf778766773d265915dc9f2107ccb77862365a1e2b1b498d66392` in every record.

## Adapters and official code

- **The adapters are not redistributed.** Each adapter (`adapters/<configuration>.py`, called through
  `train_predict(split, seed, device, smoke)`) imports the official code at run time. Some adapters also contain
  code transcribed from the official repositories, which state no license. The adapters are available from the
  author on request.
- **The official code is not redistributed either.** It must be obtained from the original repository at the
  recorded commit and placed at `electronics_revision/sota_networks/third_party/<name>`:

```
git clone https://github.com/Ding-Kexin/IEEE_TGRS_GLT-Net electronics_revision/sota_networks/third_party/glt_net
git -C electronics_revision/sota_networks/third_party/glt_net checkout 31c3648c0268b165b066503837fa08641c28df53
git clone https://github.com/jingyao16/ExViT electronics_revision/sota_networks/third_party/exvit
git -C electronics_revision/sota_networks/third_party/exvit checkout 4c119148adbd3e95a0574c20d8d39c2bb6b8874f
git clone https://github.com/Ding-Kexin/IF_CALC electronics_revision/sota_networks/third_party/calc
git -C electronics_revision/sota_networks/third_party/calc checkout 5edb97aa9e7ad17cc3167efdee4ca01b7978e29b
git clone https://github.com/Ding-Kexin/IEEE_TGRS_UACL electronics_revision/sota_networks/third_party/uacl
git -C electronics_revision/sota_networks/third_party/uacl checkout b95a9725551b49ab0a54d11b1b35fb59f718e03e
git clone https://github.com/LuWang0415/PGS2Net electronics_revision/sota_networks/third_party/pgs2net
git -C electronics_revision/sota_networks/third_party/pgs2net checkout e1edf36b84e77e6b607b263602df53963899c6fc
```

With the adapters and the official code in place, the runs and the table are produced from the repository root:

```
python electronics_revision/sota_networks/run_queue.py
python electronics_revision/sota_networks/run_baselines.py --method glt_net --dataset MUUFL --split 31415 --seed 2026
python electronics_revision/sota_networks/summarize.py
python electronics_revision/scripts/make_sota_table.py
```

## Hardware, software and runtime

According to the records, every reported run used:

- an NVIDIA GeForce RTX 5090;
- torch 2.7.0+cu128 (CUDA 12.8);
- Python 3.13.12;
- the platform `Windows-11-10.0.26300-SP0`.

The released codes pin older versions (for example torch 1.8.0+cu111). The RTX 5090 requires CUDA 12.8.

The runtimes below are the `seconds` field of the records: training, prediction and scoring, without split loading.

| Configuration | MUUFL, s per run (median, min-max) | Trento, s per run (median, min-max) | Total, 20 runs |
|---|---|---|---|
| `glt_net` | 42.8 (36.8-52.6) | 35.8 (35.1-38.3) | 836.8 s |
| `exvit` | 13.1 (12.1-14.4) | 12.9 (11.7-14.6) | 262.3 s |
| `calc` | 6.6 (6.3-9.8) | 6.2 (6.1-8.8) | 143.0 s |
| `uacl` | 167.4 (147.6-205.7) | 180.9 (161.5-182.0) | 3408.8 s |
| `pgs2net_aligned` | 50.1 (34.5-88.9) | 131.9 (100.7-207.1) | 1495.3 s |
