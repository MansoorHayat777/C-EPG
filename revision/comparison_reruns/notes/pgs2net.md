# PGS2Net under the few-shot protocol

This note documents how PGS2Net was re-run under the few-shot protocol of the comparison: the same splits, model seeds and test pixels as the other methods.

- **Reported configuration:** `pgs2net_aligned`.
- **Per-run records:** `electronics_revision/results/sota/networks/pgs2net_aligned/`, 20 JSON files.
  - MUUFL: 5 splits x 3 model seeds (1337, 2026, 3407).
  - Trento: 5 splits x model seed 2026.
- **Hardware:** all 20 runs ran on one NVIDIA GeForce RTX 5090 (torch 2.7.0+cu128, Python 3.13.12, Windows 11).

Repository paths in this note are relative to the repository root. Official-code paths are relative to the official repository, as explained below.

## Paper and code

- **Paper:** X. Wang, L. Wang, Y. Feng, W. Cheng, "Pseudo-label generation guided semi-supervised network for hyperspectral image and LiDAR data classification", *Expert Systems with Applications* 286 (2025) 128110, doi:10.1016/j.eswa.2025.128110.
  - The repository does not name its paper. The match rests on three things: the repository name, the owner handle (LuWang0415; the second author is Lu Wang) and the abstract. The abstract was read via Crossref and a search-engine snippet, because the publisher page could not be read.
  - No hyperparameter was taken from the paper.
- **Official code:** https://github.com/LuWang0415/PGS2Net, commit `e1edf36b84e77e6b607b263602df53963899c6fc` (2 July 2025).
  - No license is stated. The README contains only the title and no run instructions.
  - The official code is not included in this repository. Obtain it from the original repository at the commit above.
  - Official file references in this note (`1-FAM/...`, `2-PAM/...`, `3-Classifications/...`) are relative to the folder `PGS2Net/PGS2Net/PGS2Net/` of that repository. Line numbers refer to that commit.
- **Adapter code (not redistributed).** The re-run uses three files in `electronics_revision/sota_networks/adapters/`:

| File | Role |
|---|---|
| `pgs2net_aligned.py` | Entry point of the reported configuration. Calls `pgs2net.train_predict(..., pairing='aligned', stage2='executed')` |
| `pgs2net.py` | Shared pipeline. Imports the official networks, center loss and stage-3 sampling, and reproduces the two official training scripts line by line |
| `pgs2net_port.py` | Python port of the MATLAB stage 2 (`2-PAM/Houston.m`) and of the stage-1 confidence ratio |

These files contain code transcribed from the official repository, which has no license, so they are not redistributed. They are available from the author on request.

They run under the harness `electronics_revision/sota_networks/run_baselines.py` and `common.py`. The `code_sha256` field of every record is the SHA-256 over `common.py` and all `adapters/pgs2net*.py` files. All 20 reported records carry `aed01bce4d2c2c28c0ed458b70421d2f6565c456a3cfc6748021f26422c831ac`.

## Policy of this comparison

Policy of this comparison: every method runs with the hyperparameters that its released code actually executes by default, meaning argparse defaults and literal values in the scripts. Values that appear only in code comments, help texts or the paper are not followed; they are listed in this note. The only exceptions are:

- (i) changes required by the protocol;
- (ii) defaults that are impossible with 2 or 5 labels per class (minimal change);
- (iii) defects of the released code that make a component behave against its evident intent (documented as such);
- (iv) framework semantics needed to execute a port faithfully.

No test-set or label-based model selection is used: the model that the training loop ends with is evaluated (see "Model selection").

Every deviation below is tagged with one of these exceptions. No choice documented here depends on test scores. The PGS2Net stage-2 values for Trento (see "Stage-2 values") were settled under this policy before any reported run.

## Official files used

| File | How it is used |
|---|---|
| `1-FAM/models.py` (`FAM`, `create`) | Imported unmodified (stage-1 network) |
| `1-FAM/center_loss.py` (`CenterLoss`) | Imported unmodified |
| `1-FAM/main.py` | Not importable: it parses arguments at import time, has a hard-coded `E:\` path, calls `.cuda()` and evaluates on the test set. `main()` and `train()` are reproduced line by line, each line with its `main.py:<n>` reference |
| `1-FAM/datasets.py` | Not used directly (its `Dataset_call` reads `.mat` files from hard-coded paths). `pre_processing` (standardize, then zero-pad) and `select_small_cubic` are reproduced. `sample_spatial` (10 random pixels per class) is replaced by the split's seeds |
| `1-FAM/utils.py` (`encoded_features`, `output_label`) | Reproduced. The `.mat` saving and the print-only "70%" statistic (`:224-234`) are dropped |
| `2-PAM/Houston.m` (MATLAB) | Ported line by line, with a `L<n>` reference per block |
| `3-Classifications/models.py` (`Model_network`, `create`) | Imported unmodified. Its `torchsummary` import is stubbed only if that package is missing |
| `3-Classifications/datasets.py` (`Dataset_call.sampling`) | Imported. The official train/validation split of the pseudo-labels is called unbound on the pseudo-label map |
| `3-Classifications/main.py` | Not importable (same reasons as stage 1). `main()`, `train()` and `test()` are reproduced with `main.py:<n>` references |

## Pipeline of `pgs2net_aligned`

1. **Preprocessing.**
   - Each band is standardized (`(x - mean) / std`).
   - The image is zero-padded by 4 pixels and 9x9 patches are cut.
   - HSI patches have shape (N, 1, 9, 9, B) and LiDAR patches (N, 1, 9, 9, C).
2. **Stage 1 (FAM).**
   - FAM is trained on the split seeds for 500 epochs.
   - Loss: cross-entropy on the averaged HSI and LiDAR logits, plus 0.1 x center loss on the 4-d feature `cat(x5h, x5l)`.
   - Every batch holds the HSI and LiDAR patches of the same pixels.
3. **Confidence ratio and embeddings.** One eval-mode pass over the support domain (seeds + `split.unl_rc`) gives:
   - the embeddings `cat(x4h, x4l)` (48-d);
   - the per-class "accuracy" of `output_label`. This is a confidence ratio, not an accuracy: the share of pixels predicted as class c whose averaged softmax maximum is at least the threshold.
4. **Stage 2 (`Houston.m`, ported).**
   - For each class, a (2d+1)x(2d+1) window (d = 5) is placed around each seed, and the windows are merged.
   - A window pixel in `split.unl_rc` is pseudo-labeled if `corr(class-mean seed embedding, pixel embedding)` lies in the `paramci` confidence interval of the mean of the seeds' own correlations.
   - That interval comes from a `fitdist` Normal fit, and its `Alpha` is taken from the class's confidence ratio.
   - Where the windows of several classes overlap, the later class overwrites the earlier one.
5. **Stage 3 (Model).**
   - Training set: seeds + pseudo-labels. The official `sampling` draws one train/validation partition with `validation_ratio` 0.01.
   - Training: Adam, StepLR, 200 epochs, cross-entropy on `0.7 * HSI logits + 0.3 * LiDAR logits`. The HSI and LiDAR patches of the same pixel are paired.
   - Checkpoints follow the official logic (see "Model selection").
   - The model then predicts every pixel of `split.test_rc`.

## Configuration of `pgs2net_aligned`

Basis: **E** = executed default of the released code; (i)-(iv) = policy exception.

| Item | Value | Basis | Official source |
|---|---|---|---|
| Patch size | 9x9 (`patch_len` 4), both datasets | E | `1-FAM/main.py:34`, `3-Classifications/main.py:32` |
| Padding | zeros (`np.lib.pad`, `'constant'`, 0), after standardization | E | `1-FAM/datasets.py:56-58`, `3-Classifications/datasets.py:57-59` |
| Normalization | per-band z-score (`sklearn.preprocessing.scale`: ddof 0, std 0 -> 1), HSI and LiDAR separately; statistics from non-test pixels | E; statistics (i) | `1-FAM/datasets.py:50-55`, `3-Classifications/datasets.py:51-56` |
| LiDAR input | all rasters as channels (MUUFL C=2, Trento C=1); `conv21` kernel `(1,1,band2)` | E | `1-FAM/datasets.py:23` (`expand_dims`), `:53-55` (reshape to H x W x C), `1-FAM/models.py:98-99` |
| **Stage 1** | | | |
| Network | `FAM(band=B, num_classes=K, band2=C, num_classes2=K, in_dim=24)` | E | `1-FAM/main.py:110` |
| Labeled set | split seeds: 2/class on MUUFL, 5/class on Trento (official: `--sample-num 10` random pixels per class, numpy seed 1220) | (i) | `1-FAM/main.py:36`, `1-FAM/datasets.py:61-76` |
| Batch size | 16, shuffle, `drop_last=False` | E | `1-FAM/datasets.py:14-15`, `:156-161` (`main.py:39 --batch-size 16` is never passed; same value) |
| HSI/LiDAR pairing | one loader of co-registered (HSI, LiDAR, label) triples | (iii) | released: `1-FAM/main.py:165` (see "Pairing defect") |
| Loss | CE(`(out_h + out_l) / 2`) + 0.1 x CenterLoss(feat_dim 4) | E | `1-FAM/main.py:42`, `:115-116`, `:170-175` |
| Optimizer (model) | SGD lr 0.003, momentum 0.9, weight decay 5e-4 | E | `1-FAM/main.py:40`, `:117` |
| Optimizer (centers) | RMSprop lr 0.5; center gradients rescaled by 1/0.1 | E | `1-FAM/main.py:41`, `:118`, `:181-183` |
| Schedule | `CosineAnnealingLR(T_max=20, eta_min=0)`, stepped per epoch (periodic over 500 epochs) | E | `1-FAM/main.py:44-45`, `:120-122`, `:132` (`--gamma 0.5`, `:46`, is never read) |
| Epochs | 500 | E | `1-FAM/main.py:43` |
| Test evaluation | epoch 500 only (`--eval-freq 500`), print only; not run | (i) | `1-FAM/main.py:50`, `:134-140` |
| Seed | `torch.manual_seed(seed)` with the protocol model seed (official 1334) | (i) | `1-FAM/main.py:54`, `:64` |
| Embedding | `cat(x4h, x4l)`: 24 + 24 = 48-d average-pooled features from aligned loaders (`shuffle=False`) | E | `1-FAM/main.py:142-147`, `1-FAM/utils.py:168-177`, `1-FAM/datasets.py:180-184` |
| Confidence ratio | softmax(HSI) and softmax(LiDAR) averaged; ratio = #(predicted c and max probability >= threshold) / #(predicted c), 0 if c is never predicted; over seeds + `unl_rc` | E; domain (i) | `1-FAM/utils.py:212-243` |
| **Stage 2** | | | |
| Window half-size d | **5** on MUUFL and Trento | E | `2-PAM/Houston.m:14` (`d =5 ;`) |
| Alpha table | ratio >= 0.8 -> 0.25, >= 0.6 -> 0.2, >= 0.4 -> 0.15, else 0.1 (both datasets) | E | `Houston.m:38-50` (the active block) |
| Ratio threshold | **0.15** (both datasets) | E | `1-FAM/utils.py:220` (`if percent[i] >= 0.15:`) |
| s (seeds per class) | 2 (MUUFL), 5 (Trento), read from the seed map (official `s = 10`) | (ii)/(i) | `Houston.m:19`, `:21`, `:34`, `:141` |
| Statistics | `corr` (Pearson); `fitdist(...,'Normal')` (unbiased sigma, NaN ignored); `paramci(...,'Alpha',a)` mu row = exact interval `mu -/+ tinv(1-a/2, n-1) * sigma / sqrt(n)` | E; port (iv) | `Houston.m:140-166` |
| **Stage 3** | | | |
| Network | `Model_network(band=B, num_classes=K, band2=C, ...)`; logits `0.7 * HSI + 0.3 * LiDAR` | E | `3-Classifications/main.py:98`, `3-Classifications/models.py:169` |
| Train/validation split | per class: shuffle, train = `max(int(0.99 * n), 3)`, rest = validation (`validation_ratio` 0.01); **one** partition used by both modalities | E; one partition (iii) | `3-Classifications/datasets.py:12`, `:39`, `:92-123` |
| Batch size | 16, shuffle (training and validation), `drop_last=False` | E | `3-Classifications/datasets.py:11`, `:181-193` (`main.py:37` is never passed; same value) |
| HSI/LiDAR pairing | one loader of co-registered triples (training and validation) | (iii) | released: `3-Classifications/main.py:146`, `:217` |
| Loss | cross-entropy | E | `3-Classifications/main.py:100`, `:154` |
| Optimizer | Adam lr 3e-4, betas (0.9, 0.999), eps 1e-8, weight decay 0 | E | `3-Classifications/main.py:38`, `:101-102` |
| Schedule | `StepLR(step_size=20, gamma=0.5)`, per epoch | E | `3-Classifications/main.py:42-43`, `:104-105`, `:114` |
| Epochs | 200 | E | `3-Classifications/main.py:41` |
| Checkpoint logic | saved at every validation epoch; reloaded unconditionally at epochs 20, 40, ..., 200 (`eval_freq` 20); final weights = epoch 199 | E | `3-Classifications/main.py:47`, `:116`, `:168`, `:178-181`, `:216-228` |
| Seeds | `torch.manual_seed(seed)` (official 1334); `np.random.seed(seed)` before `sampling` (official: unseeded) | (i) | `3-Classifications/main.py:51`, `:62`; `3-Classifications/datasets.py:104`, `:119-120` |

The released code never reads these argparse values, so there is nothing to follow:

- Stage 3: `--weight_cent 1` and `--lr-cent 0.5` (`3-Classifications/main.py:39-40`). Stage 3 has no center loss.
- `--val-size 0.1` (`3-Classifications/main.py:34`). It is passed as `sample_num` (`main.py:90`, `:93`), which `sampling()` never reads (see "Stage-2 values").

## Pairing defect of the released code (exception iii)

**What the released code does.** Both training scripts build two `Dataset_call` objects, one for HSI and one for LiDAR:

- stage 1: `1-FAM/main.py:81-88` (the `--emb` branch, which the pipeline needs for stage 2; `:95-102` without it);
- stage 3: `3-Classifications/main.py:89-94`.

They then iterate `zip(enumerate(tqdm(trainloader1)), trainloader2)`:

- stage 1: `1-FAM/main.py:165`;
- stage 3: `3-Classifications/main.py:146` for training, and `zip(testloader, testloader2)` at `:217` for the validation loaders.

All of these loaders shuffle independently, each drawing its own permutation:

- the stage-1 training loaders (`1-FAM/datasets.py:156-161`);
- the stage-3 training loaders (`3-Classifications/datasets.py:181-186`);
- the stage-3 validation loaders (`3-Classifications/datasets.py:188-193`).

In stage 3 the partitions also differ. Every `Dataset_call.__init__` runs `self.sampling(validation_ratio)` (`3-Classifications/datasets.py:39`), and that function shuffles with the unseeded global numpy RNG (`:104` per class, `:119-120` for the concatenated lists). The HSI and LiDAR objects therefore get **different train/validation partitions** of the pseudo-labels.

The loss uses only the labels from the HSI loader (`1-FAM/main.py:172-173`, `3-Classifications/main.py:154`); `labels2` is never used. Each HSI patch is therefore fused with the LiDAR patch of a different pixel, and the LiDAR branch is trained against the labels of other pixels.

An instrumented CPU check measured this with synthetic rasters that encode each pixel's index, on the seed layout of MUUFL split 31415:

| Pairs | Same pixel, released pairing | Same pixel, `pgs2net_aligned` |
|---|---|---|
| Stage-1 training | 1 of 66 | all |
| Stage-3 training | 26 of 3,381 | all |
| Stage-3 validation | 5 of 209 | all |

**Why it is a defect.** The loaders used for the embedding pass and for testing are aligned (`shuffle=False`):

- stage 1: `1-FAM/datasets.py:163-167`, `:180-184`; zipped at `1-FAM/utils.py:171` and `:208`;
- stage 3: `3-Classifications/datasets.py:195-199`.

Both networks also fuse the two branches of one sample (`1-FAM/main.py:170-171`, `3-Classifications/models.py:169`). The evident intent is therefore to pair the patches of the same pixel.

**What `pgs2net_aligned` does.**

- Stage-1 training, stage-3 training and stage-3 validation each use one `DataLoader` over co-registered (HSI, LiDAR, label) triples.
- Stage 3 uses one train/validation partition: `sampling` is called once.
- Everything else is unchanged:
  - each sample carries the label of its own pixel;
  - each epoch visits every training pixel exactly once, with the same number of batches as the released loops;
  - the stage-3 partition is drawn by the same official `sampling` call as the released HSI partition, so the per-class training and validation counts are unchanged.

The released pairing remains available as the adapter option `pairing='official'` (method name `pgs2net`), which is not part of the reported comparison; its two GPU timing runs, made with earlier adapter code (different `code_sha256`) and kept in `electronics_revision/results/sota/networks/pgs2net/`, are not reported.

## Stage-2 values and other values stated only in comments

| Location | Stated value | Executed value (used) |
|---|---|---|
| `2-PAM/Houston.m:14` comment `window size Houston:5 Augsburg/Trento:20` | d = 20 for Trento | d = 5 (`d =5 ;`), both datasets |
| `Houston.m:53-63` (Augsburg), `:64-76` (Trento), commented-out blocks | Trento Alpha table 0.6 / 0.5 / 0.4 / 0.3 | Houston table 0.25 / 0.2 / 0.15 / 0.1 (`:38-50`), both datasets |
| `1-FAM/utils.py:220` comment `#houston0.15 Augsburg0.3 Trento0.45` | threshold 0.45 for Trento | 0.15, both datasets |
| `3-Classifications/main.py:34` `--val-size 0.1`, help "the ratio of training samples reserved for validation" | 10% validation | `validation_ratio=0.01` (`3-Classifications/datasets.py:12`, `:39`); `--val-size` only sets the unused `sample_num` |
| variable name `best_valid_loss` in `test()` (`3-Classifications/main.py:168`, `:226-228`) | keep the lowest-validation-loss checkpoint | the reload as coded (see "Model selection") |

The repository has one executed stage-2 configuration, the Houston one. `--dataset-dir` defaults to `...\Datasets\Houston` (`1-FAM/main.py:32`). There are no MUUFL values, and the Trento values exist only as comments.

**Status: settled.** Under the policy, the executed values (d = 5, Houston Alpha table, threshold 0.15) are used on both MUUFL and Trento. This was fixed before any reported run.

An adapter option (`adapters/pgs2net_aligned_commentcfg.py`) runs the comment-only Trento values instead (on MUUFL it is identical to the reported configuration); it is not part of the reported comparison, and in a label-free CPU check on Trento split 42 it enlarged the window candidates from 1,947 to 14,885 and the pseudo-labels from 407 to 1,110.

## Confidence ratio and Alpha in the reported runs

These values are label-free; the records hold them in `extra.confidence_ratio`, `extra.predicted_counts` and `extra.pam.alpha`.

**Trento (K = 6): saturation is structural.** The averaged softmax maximum over 6 classes is always at least 1/6 = 0.167, which exceeds the threshold 0.15.

- The ratio is therefore exactly 1 for every class that stage 1 predicts at least once, so Alpha = 0.25.
- A class that is never predicted gets ratio 0 (`1-FAM/utils.py:237-238`) and Alpha = 0.1.
- In all 5 Trento records, every class is predicted, so the ratios are 1.0 and Alpha = 0.25 for all 30 class-runs.
- On Trento, the adaptive-Alpha step of PGS2Net therefore has no effect under the executed threshold.

**MUUFL (K = 11): saturation is empirical, not guaranteed.** Here 1/11 = 0.091 is below 0.15, so the threshold can discriminate. Over the 15 MUUFL records (165 class-runs):

- Alpha is 0.25 in 152 class-runs.
- Alpha is 0.2 in 9 class-runs: ratios 0.61-0.80, in 3 runs.
- Alpha is 0.1 in 4 class-runs:
  - 3 of them are a class that stage 1 never predicts on the support domain (ratio 0);
  - 1 is a class with ratio 0.154, predicted for 13 pixels.
- 8 of the 15 runs have Alpha = 0.25 for every class. The adaptive-Alpha step changes at least one class's interval in the other 7.

| Split | Model seed | Ratio range (predicted classes) | Classes with Alpha < 0.25: class (ratio) -> Alpha |
|---|---|---|---|
| 16180 | 1337 | 0.851-0.994 | 9 (0, never predicted) -> 0.1 |
| 16180 | 2026 | 0.909-1.000 | none |
| 16180 | 3407 | 0.154-0.994 | 2 (0.154) -> 0.1 |
| 27182 | 1337 | 0.851-0.999 | 9 (0, never predicted) -> 0.1 |
| 27182 | 2026 | 0.939-1.000 | none |
| 27182 | 3407 | 0.899-0.998 | none |
| 31415 | 1337 | 0.726-0.999 | 2 (0.798), 9 (0.726), 10 (0.753) -> 0.2 |
| 31415 | 2026 | 0.921-0.998 | none |
| 31415 | 3407 | 0.913-0.998 | none |
| 57721 | 1337 | 0.707-0.999 | 9 (0.707) -> 0.2 |
| 57721 | 2026 | 0.870-0.998 | none |
| 57721 | 3407 | 0.829-0.998 | none |
| 86753 | 1337 | 0.612-1.000 | 2 (0.776), 3 (0.612), 9 (0.661), 10 (0.757), 11 (0.749) -> 0.2 |
| 86753 | 2026 | 0.869-0.998 | none |
| 86753 | 3407 | 0.923-0.991 | 1 (0, never predicted) -> 0.1 |

Class indices follow the label map of the dataset. The confidence ratio is computed over the 42,950 MUUFL and 24,170 Trento support pixels (`extra.ratio_domain_pixels`). On Houston (15 classes, 1/15 = 0.067), the dataset of the executed configuration, the threshold can also discriminate. No dataset-specific value was introduced.

## Data mapping

- **Labeled:** `split.seeds_rc` / `split.seeds_y`, 22 seeds on MUUFL and 30 on Trento.
  - They are the training set of stage 1 and the `train_set_idx` (`l1`) of `Houston.m`.
  - `Houston.m` needs the same number of seeds per class (`index_vec(i,:)`, `Houston.m:34`), and the adapter asserts this.
- **Unlabeled:** only `split.unl_rc` can receive pseudo-labels (42,928 pixels on MUUFL, 24,140 on Trento).
  - The confidence ratio and the embeddings are computed on the support domain (seeds + `unl_rc`). Test and background pixels are never instances.
  - The official code differs on both points. Its embedding/ratio pass covers every image pixel (`1-FAM/datasets.py:171-185`), and any window pixel can be pseudo-labeled, including background, future test pixels and other classes' seeds.
- **The unlabeled domain contains no background.**
  - `split.unl_rc` is the label-hidden support domain, and it consists only of ground-truth-labelled pixels (checked on MUUFL and Trento). The window candidates therefore exclude background, unlike `Houston.m`.
  - This is the protocol's domain, shared by PGPL, C-EPG and every re-run method. It is not leakage, since no label of these pixels is read.
  - It may favour PGS2Net relative to the published pipeline, because background pixels cannot become wrong pseudo-labels.
- **Test:** `split.test_rc` (10,737 pixels on MUUFL, 6,044 on Trento), predicted after stage 3 in `test_rc` order. The adapter never reads the test labels.
- **Patch, padding and context:** 9x9 patches with zero padding, cut from the full standardized rasters. Test pixels can appear as context inside patches, as in the main comparison.
- **Normalization:** the per-band mean and std are computed on the non-test pixels (`split.nontest_mask`) and applied to the whole raster. The official code uses the whole image.

## Model selection (as coded)

The variable name in `3-Classifications/main.py` suggests that the lowest-validation-loss checkpoint is kept. The code does something else:

- `best_valid_loss = float('inf')` (`main.py:168`) is a local variable of `test()`.
  - On every validation epoch, the first validation batch therefore triggers `torch.save` (`:226-228`); it would not only if that loss were NaN.
  - The saved file is simply the model after the most recent validation epoch.
- At epochs 20, 40, ..., 200, the evaluation branch of `test()` runs `model.load_state_dict(torch.load(...))` (`:178-181`).
  - This reverts the weights to the end of the previous epoch.
  - The Adam state and the scheduler are not reverted.
- The final prediction is therefore made by the epoch-199 weights, which are the weights that the released training loop ends with. No validation value and no label decides which weights are kept.
- The learning rate in epochs 181-200 is 3e-4 x 0.5^9 = 5.9e-7, so the discarded epoch-200 update is negligible.

The adapter reproduces this exactly. An in-memory `state_dict` copy stands in for the checkpoint file, and the reloads are recorded in `extra.stage3.reloads`. All 20 records show the reloads `[20, 19], [40, 39], ..., [200, 199]` and `extra.stage3.final_weights_epoch = 199`. The validation pixels are pseudo-labels or seeds, never true labels of unlabeled or test pixels.

The test-set evaluations at epochs 20, 40, ..., 200 (stage 3) and at epoch 500 (stage 1) only print metrics, so they are not run.

## Deviations of `pgs2net_aligned` from the released code

| # | Deviation | Basis | Official source |
|---|---|---|---|
| 1 | Labeled set = split seeds (2 or 5 per class) instead of 10 random pixels per class drawn with seed 1220. Test set = `split.test_rc` instead of every other ground-truth pixel | (i) | `1-FAM/main.py:36`, `1-FAM/datasets.py:61-76` |
| 2 | Pseudo-labels restricted to `split.unl_rc`. As a result, a seed can no longer be overwritten by another class's pseudo-label, which `Houston.m` allowed | (i) | `Houston.m:126`, `:171-174` |
| 3 | Embedding and confidence-ratio pass over the support domain (seeds + `unl_rc`) instead of all H x W pixels. The ratio therefore averages over a different population; the official one is mostly background | (i) | `1-FAM/datasets.py:171-185`, `1-FAM/utils.py:164-250` |
| 4 | Standardization statistics from non-test pixels | (i) | `1-FAM/datasets.py:50-55`, `3-Classifications/datasets.py:51-56` |
| 5 | `s` (10 in the official code) = seeds per class of the split. With 2 or 5 seeds, `index_vec(i,:)` and the loop `for j = 1:sample_num` cannot run with s = 10 | (ii) | `Houston.m:19`, `:21`, `:34`, `:141` |
| 6 | `torch.manual_seed(seed)` with the protocol model seed at the start of stages 1 and 3 (official: 1334, in two separate processes). `np.random.seed(seed)` before the stage-3 split (official: unseeded) | (i) | `1-FAM/main.py:54`, `:64`; `3-Classifications/main.py:51`, `:62`; `3-Classifications/datasets.py:104`, `:119-120` |
| 7 | Test-set evaluations during training are not run (print only). The stage-3 reload in the same branch is kept | (i) | `1-FAM/main.py:134-140`; `3-Classifications/main.py:116-121`, `:178-214` |
| 8 | **HSI and LiDAR patches of the same pixel paired** in stage-1 training, stage-3 training and stage-3 validation; one stage-3 train/validation partition instead of two independent ones | (iii) | `1-FAM/main.py:81-88`, `:165`; `3-Classifications/main.py:89-94`, `:146`, `:217`; `3-Classifications/datasets.py:39`, `:104`, `:119-120`, `:181-193` |
| 9 | Stage 2 ported from MATLAB to Python, computed in float64 (the official `.mat` embeddings are single precision). `paramci` = exact t interval (see "Limitations") | (iv) | `Houston.m:20-174`; `1-FAM/utils.py:185` |
| 10 | `.cuda()` replaced by `.to(device)`. `CenterLoss(use_gpu=...)` is constructed for the requested device inside `torch.cuda.device(dev)`. The `nn.DataParallel` wrapper is dropped (single GPU) | (iv) | `1-FAM/main.py:112-113`, `1-FAM/center_loss.py:20-23` |
| 11 | `cudnn.benchmark = True` replaced by the harness setting (`cudnn.deterministic = True`, `benchmark = False`) | (i) (protocol harness; numerics only) | `1-FAM/main.py:74`, `3-Classifications/main.py:71` |
| 12 | Pseudo-label map passed as integers. With a MATLAB-double `new_train.mat`, the official `sampling()` would call `range()` on a NumPy float and raise | (iv) (needed to execute) | `3-Classifications/datasets.py:19-22`, `:98-99`; `Houston.m:169`, `:216` |
| 13 | Inference batch 256 instead of 16 (embedding pass, test prediction) | none needed: eval-mode forward, so outputs do not depend on the batch size | `1-FAM/datasets.py:14-15`, `:180-184`; `3-Classifications/datasets.py:11`, `:195-199` |
| 14 | Empty-validation fallback: if no class has more than 3 labels, the current weights are kept and `extra.stage3.val_empty` is set. The official DataLoader would raise. Not triggered in any reported run (`val_empty` is false in all 20 records) | (ii) | `3-Classifications/datasets.py:106-113`, `:188-193` |
| 15 | tqdm, loggers, `.mat`/`.png` outputs, the "70%" print and the PAM report block are omitted. The report block uses test labels. None of these affects the computation | no effect on the computation | `1-FAM/utils.py:224-234`; `Houston.m:177-221` |

Nothing else differs from the executed code: the architectures, losses, optimizers, learning rates, schedules, epochs, batch sizes, patch size, padding, stage-2 values and stage-3 checkpoint behaviour are the executed ones.

## Label-free run facts from the records

| Dataset | Window candidates per split (`sum(extra.pam.candidates)`) | Pseudo-labels (`extra.pam.n_pseudo`) | Stage-3 train / validation pixels |
|---|---|---|---|
| MUUFL (15 runs) | 31415: 1,516; 27182: 1,658; 16180: 1,583; 57721: 1,695; 86753: 1,599 | 39-249 (median 98) | 57-264 / 4-9 |
| Trento (5 runs) | 42: 1,947; 123: 1,958; 2021: 1,981; 3407: 1,928; 9999: 2,026 | 271-680 (median 385) | 295-699 / 6-11 |

- The window candidates depend only on the split, so they are identical across model seeds.
- In every MUUFL run, at least one class receives no pseudo-label (1 to 5 classes per run, `extra.pam.selected`). With n = 2 seeds, the exact interval around the mean seed correlation then contains no window pixel's correlation. This is method behaviour in the 2-shot regime.
- On Trento, every class receives pseudo-labels in every run.
- Every record also holds the per-class interval inputs and bounds: `extra.pam.q_mu`, `q_sigma`, `ci_lo`, `ci_hi`.

## GPU and CPU behaviour

- On CUDA, `CenterLoss(use_gpu=True)` calls `.cuda()` (`1-FAM/center_loss.py:21`), which resolves to the current device. The adapter makes the requested GPU current with `torch.cuda.device(dev)`.
  - The centers are drawn with `torch.randn` on the seeded CPU generator before `.cuda()`, so the initial weights match a CPU run.
- GPU runs do not reproduce CPU runs exactly, for three reasons:
  - dropout (`1-FAM/models.py:88`, `:94`; `3-Classifications/models.py:87`, `:94`) draws from the CUDA RNG stream;
  - the GPU kernels differ from the CPU ones;
  - stage 2 is a hard interval threshold, so a different stage-1 model changes which pixels fall inside it.
- CPU reruns with the same seed reproduce every printed number.
- A label-free CPU run of the reported configuration (2 threads, model seed 2026) went up to the construction of the stage-3 training set and made no prediction. It compares with the GPU records as follows:

| | MUUFL 31415, CPU | MUUFL 31415, GPU record | Trento 42, CPU | Trento 42, GPU record |
|---|---|---|---|---|
| Confidence ratio | 0.956-0.998 | 0.921-0.998 | 1.0 | 1.0 |
| Alpha | 0.25 for all classes | 0.25 for all classes | 0.25 for all classes | 0.25 for all classes |
| Window candidates | 1,516 | 1,516 | 1,947 | 1,947 |
| Pseudo-labels | 99 | 139 | 407 | 385 |
| Stage-3 train / validation | 115 / 6 | 154 / 7 | 430 / 7 | 408 / 7 |

## Runtime

Runtimes come from the `seconds` fields of the 20 records, measured on the RTX 5090 with 24 CPU threads. The `extra.seconds` fields split each run as follows:

- `stage1`: preprocessing and stage 1;
- `stage2`: the embedding/ratio pass and the ported `Houston.m`;
- `stage3`: stage-3 training and test prediction.

| Dataset | Per run: min / median / max | Stage 1 | Stage 2 | Stage 3 | All runs |
|---|---|---|---|---|---|
| MUUFL (15 runs) | 34.5 / 50.1 / 88.9 s | 16.7-18.4 s | 1.2-1.3 s | 16.4-70.8 s | 766 s (12.8 min) |
| Trento (5 runs) | 100.7 / 131.9 / 207.1 s | 21.0-22.8 s | 0.7 s | 78.9-185.1 s | 729 s (12.1 min) |

- The 20 runs took 1,495 s (about 25 min) in total.
- The stage-3 time grows with the size of the stage-3 training set (seeds + pseudo-labels).
- Peak GPU memory was below 1 GB in a GPU test run of the adapter.
- For reference, the CPU run above (2 threads) took the following:

| Dataset | Stage 1 | Embedding pass | Stage 3 |
|---|---|---|---|
| MUUFL | 48 s | 48 s | 0.46 s per epoch |
| Trento | 61 s | 27 s | 1.86 s per epoch |

## Points of interpretation

1. **Pairing fix (deviation 8).** The reported numbers are not those of the code exactly as released. The released pairing is a defect (see "Pairing defect").
2. **`paramci` semantics.** See "Limitations". `fitdist` uses the unbiased sigma (n-1).
3. **Few-shot statistics.** With 2 seeds per class on MUUFL, `fitdist` sees 2 correlation values per class. The interval is wide relative to sigma (t(0.875; 1 dof) = 2.41), but sigma itself can be tiny or large.
4. **The embedding mixes both branches.** The file is saved as `HSI_embeddings` (`1-FAM/utils.py:183-185`), which is misleading: it holds `cat(x4h, x4l)` (`:175-176`).
5. **The "accuracy" input to `Houston.m` is a confidence ratio** (`1-FAM/utils.py:220`, `:236-243`), not an accuracy. Under the executed threshold it saturates structurally on Trento and is mostly high on MUUFL (see "Confidence ratio and Alpha").
6. **The stage-3 validation is not a best-validation-loss selection** (see "Model selection").
   - `validation_ratio` is 0.01, but the training count is floored per class (`int(0.99 n)`, at least 3). Every class with at least 4 labels therefore contributes at least one validation pixel.
   - The validation set holds 4-9 pixels on MUUFL and 6-11 on Trento.
   - Seeds can fall into the validation split.
7. **Architecture quirks kept as coded.**
   - `AvgPool3d((5,5,1))` (`1-FAM/models.py:85`, `:91`; `3-Classifications/models.py:85`, `:92`) uses stride 5 on the 7x7 maps, so it pools only the top-left 5x5 block.
   - The stage-1 scheduler is a cosine with a period of 40 epochs over 500 epochs (T_max = 20).
   - Where windows overlap, the later class wins.
8. **Patch size 9x9 on Trento**, where PGPL uses 7x7. This is the executed default, and the 7x7-to-1x1 pooling path is sized for it.
9. **No background in the candidate set** (see "Data mapping").
10. **Trento stage-2 values.** The executed values replace the Trento values that the official code has only in comments. The Trento window is therefore 11x11 instead of the 41x41 that the comment implies (see "Stage-2 values").

## Limitations

1. **`paramci` semantics are documented, not executed.**
   - The port uses the exact Student-t interval for mu (normfit's `muci`).
   - The MathWorks documentation of `prob.NormalDistribution.paramci` (read 8 Dec 2026) supports this. `Type` defaults to `"exact"` where available, and the normal-distribution row says the exact method is "based on t and chi-square distributions for uncensored samples". The version history (introduced R2013a) lists no change of this default.
   - MATLAB was not available to run it. The check is `pd = fitdist([0.90;0.95],'Normal'); paramci(pd,'Alpha',0.25)`, whose mu column should be `[0.8646; 0.9854]` (t = 2.4142).
   - A Wald interval would give `[0.8962; 0.9538]` (z = 1.1503). That is about 2.1x narrower with n = 2 and would give fewer MUUFL pseudo-labels.
2. **Evaluated weights.** The evaluated weights are those the released training loop ends with: epoch 199, because of the unconditional reload at epoch 200 (see "Model selection"). No label or validation value selects them. Evaluating the epoch-200 weights instead would differ by one epoch of Adam updates at lr 5.9e-7.
3. **Paper identity and license.** The paper match is inferred from the repository name, the owner handle and the abstract; the repository cites no paper. The repository states no license, so its code and the adapter code derived from it are not redistributed here.
