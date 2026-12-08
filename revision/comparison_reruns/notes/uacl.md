# UACL under the C-EPG few-shot protocol

This document describes how UACL was re-run under the few-shot protocol of the C-EPG comparison (Table 9, panel a):
configuration `uacl` in `run_queue.ORDER` and `summarize.ORDER`, 20 runs (MUUFL: 5 splits x 3 model seeds; Trento:
5 splits x 1 model seed), all with `num_labelled` = 220.

Paths of the form `adapters/...`, `notes/...`, `common.py`, `run_baselines.py`, `run_queue.py` and `summarize.py` are
relative to `electronics_revision/sota_networks/`. All other paths are relative to the repository root.

## Availability of the code

- **Official code.** https://github.com/Ding-Kexin/IEEE_TGRS_UACL, commit `b95a9725551b49ab0a54d11b1b35fb59f718e03e`.
  The repository has no LICENSE file, and the GitHub API reports no license. It is therefore not redistributed here.
  Obtain it from the original repository at this commit and place the checkout at
  `electronics_revision/sota_networks/third_party/uacl`. The adapter loads `Model/UACL.py` and `Model/utils.py` from
  there.
- **Adapter.** `adapters/uacl.py` contains code transcribed line by line from the official `Model/UACL.py`, which has
  no license. The adapter is therefore not redistributed either. It is available from the author on request. Every
  run record stores its SHA-256 (`adapter_sha256` = `a8347a179965021a9551bdc250b46efbc2fb566e64b4736dd3096cdcc9f3ca98`).
  The adapter line numbers in this document (`uacl.py:NN`) refer to that file version.
- **Harness** (written for this comparison; it contains no third-party code). `common.py` (splits, normalization
  helpers, scoring), `run_baselines.py` (one record per run), `run_queue.py` (queue of all runs) and `summarize.py`
  (Table 9 aggregation).
- An unreported variant, `adapters/uacl_ratio5.py` (`num_labelled` equal to the number of labeled seeds), is not part
  of the comparison.

## Policy of this comparison

Every method runs with the hyperparameters that its released code actually executes by default: the argparse
defaults and the literal values in the training script. Values that appear only in code comments or in the paper are
not used. Where a comment or the paper states another value, this document records it, and the comparison does not
follow it. The only exceptions are:

- (i) changes required by the protocol: labeled = split seeds; unlabeled = `split.unl_rc`; test = `split.test_rc`;
  statistics without test pixels; no test- or label-based model selection; the last-epoch model is evaluated;
- (ii) defaults that are impossible with 2 / 5 labels per class (minimal change);
- (iii) defects of the released code that make a component behave against its evident intent (documented as such);
- (iv) framework semantics needed to run the official code faithfully.

For UACL every hyperparameter is either an executed default of `Model/demo.py` (argparse) or a literal of
`Model/UACL.py`. No code comment states a different value. The full text of the paper was not available. Under the
policy a value that appears only in the paper would be documented here and not followed, so the paper text cannot
change the configuration. This configuration needs no type-(ii) and no type-(iii) change: every deviation below is of
type (i) or (iv). The one safety guard (deviation 5) cannot fire in this configuration, and it did not fire in any
of the 20 runs.

## Paper and code

- Paper: K. Ding, T. Lu, S. Li, "Uncertainty-Aware Contrastive Learning for Semi-Supervised Classification of
  Multimodal Remote Sensing Images", IEEE Transactions on Geoscience and Remote Sensing, vol. 62, pp. 1-13, 2024,
  doi:10.1109/TGRS.2024.3406690.
- Code: https://github.com/Ding-Kexin/IEEE_TGRS_UACL, commit `b95a9725551b49ab0a54d11b1b35fb59f718e03e`
  (2024-09-06). There is no license. Requirements: torch 1.8.0+cu111, numpy 1.21.6 (`Model/requirements.txt`).
- Adapter: `adapters/uacl.py`. No separate port file is needed, because the official code is PyTorch.

## Official files used

| File | What is used | How |
|---|---|---|
| `Model/UACL.py` | `Network` (`Encoder`, `Classifier`, `Mapper`), `RPCLoss`, `UPCLoss` | imported unmodified at runtime (`importlib.util.spec_from_file_location`, private module name `_uacl_official_UACL`; uacl.py:101-115) |
| `Model/UACL.py` | `train_network` (lines 284-512) | replicated line by line in `_uacl` (uacl.py:184-305), with the protocol changes below. It cannot be called as is (see Deviations). |
| `Model/utils.py` | `setup_seed` (lines 12-17) | imported and called with the protocol model seed, as in demo.py:97 (uacl.py:318) |
| `Model/utils.py` | `train_patch` (lines 20-62) | patch cutting replicated in `_Patches` (uacl.py:143-163). The normalization statistics change (protocol). |
| `Model/demo.py` | argparse defaults and the driver `train_1time` | reproduced. It cannot be imported: argparse runs at import time, the data paths are hard-coded Linux paths, and it sets `CUDA_VISIBLE_DEVICES='3'` (demo.py:30-32, 41-52). |
| `Model/log/Muufl_UACL_baseline_pretrain_20_4.pkl`, `..._finetune_20_4.pkl` | inspection only (`weights_only`), never used for training | They confirm that the official MUUFL run used 64 HSI bands and **2 LiDAR channels** (`encoder.spa2.0.weight` is 32x2x3x3), the same inputs as the MUUFL splits of this protocol. |

The module is loaded under a private name instead of through `sys.path.insert` plus `import utils`, because the
official module name `utils` collides with modules of other adapters. `UACL.py` imports only torch, numpy, itertools
and torch.utils.data, so it imports without stubs. Bytecode writing is switched off during these imports
(uacl.py:110), so no `__pycache__` is written into the official checkout. `git status --ignored` in
`third_party/uacl` is clean after the runs.

## Configuration of the reported runs (`uacl`, smoke=False)

| Hyperparameter | Value | Official source | Adapter |
|---|---|---|---|
| Epochs, phase 1 (supervised pre-training) | 300 | demo.py:22 `--epoches 300`; UACL.py:296 `for epoch in range(EPOCH)` | uacl.py:59 |
| Epochs, phase 2 (re-training) | 300 (the same `EPOCH`) | UACL.py:366 | uacl.py:59 |
| Optimizer | Adam, lr 5e-4, torch default betas/eps, no weight decay; one optimizer for both phases, its state carried over | demo.py:23; UACL.py:288 | uacl.py:60, 191 |
| LR schedule | none | UACL.py (no scheduler) | - |
| Labeled loader | batch 64, shuffle=True, drop_last=False. All 22 / 30 seeds form one batch, so phase 1 has 1 step per epoch (300 steps). | demo.py:27, 71 | uacl.py:62, 338 |
| `num_labelled` | **220**, the single default for every dataset | demo.py:29 `default=220, help='number of sampling from unlabeled samples'` | uacl.py:64, 309 |
| Unlabeled pixels per predicted class | (220*5)//K = **100 on MUUFL** (K=11), **183 on Trento** (K=6) | UACL.py:348 | uacl.py:219 |
| Unlabeled set | up to 1,100 (MUUFL) / 1,098 (Trento) pixels of `split.unl_rc`. A class gets fewer pixels only if the pre-trained model predicts it on fewer pool pixels (official behaviour, no refill). Per class: `np.random.shuffle`, then the first n. | UACL.py:349-357 | uacl.py:217-229 |
| Unlabeled loader | batch 64, shuffle=True, drop_last=True: up to 17 batches per epoch on both datasets | UACL.py:359 | uacl.py:67, 233-239 |
| Phase-2 iteration | `zip(cycle(train_loader), unlabeled_loader)`: one step per unlabeled batch, each step with all seeds as the labeled batch. Up to 17 x 300 = 5,100 steps. | UACL.py:367-368 | uacl.py:247-248 |
| Loss, phase 1 | CE(cls_1) + CE(cls_2) + CE(cls_3) on the seeds. As coded, `nn.CrossEntropyLoss` is applied to the softmax outputs of the heads. | UACL.py:301-302, 129-148 | uacl.py:204-205 |
| Loss, phase 2 | CE on the 3 heads (labeled) + factor_lambda * (RPC + UPC) on the unlabeled batch | UACL.py:374-375, 412-413 | uacl.py:254-293 |
| factor_lambda | 0.1 | demo.py:24 | uacl.py:61 |
| RPC margin | 2.0 (class default) | UACL.py:200 | official class |
| Uncertainty split | reliable if (p3_top - mean) > 3*std of the cls_3 probabilities (unbiased std), or argmax(cls_1) == argmax(cls_2); otherwise unreliable. See "Official behaviour retained as released". | UACL.py:381-393 | uacl.py:258-275 |
| UPC positive threshold | first rank j with p_rank[j] < mean | UACL.py:405-409 | uacl.py:285-289 |
| Pseudo-labels | argmax of cls_3 (reliable); rank list of cls_3 (unreliable) | UACL.py:397-403 | uacl.py:276-284 |
| Patch size | 16 (even); pad_width = floor(16/2) = 8 | demo.py:28, 66-67 | uacl.py:63, 327 |
| Padding | `np.pad(band, 8, 'symmetric')` per band | utils.py:30-39 | uacl.py:328-329 |
| Window | rows r-8..r+7, cols c-8..c+7 (centre pixel at index 8) | utils.py:46-54 | uacl.py:155-163 |
| Spectral input | centre vector `x[:, :, 8, 8]` | UACL.py:299, 371-372 | uacl.py:202, 251-252 |
| Normalization | per-band min-max, HSI and LiDAR, statistics on non-test pixels | utils.py:24-29 (whole image; see Deviations) | uacl.py:322-325 |
| Sampling predictions | model after the last pre-training epoch, applied to all of `split.unl_rc` | UACL.py:307-345 (best-test `best_y`; see Deviations) | uacl.py:213 |
| Prediction | argmax of cls_3 (`cnn(...)[2]`), eval mode, chunks of 100, model after the last phase-2 epoch | UACL.py:461-486 | uacl.py:166-180, 304 |
| Model seed | protocol seed (MUUFL 2026 / 1337 / 3407, Trento 2026) via `utils.setup_seed` | demo.py:21 (default 0), demo.py:97, utils.py:12-17 | uacl.py:318 |
| Network | Encoder(l1=B, l2=C), Classifier(K), Mapper; learnable fusion weights h/l initialised to 0.5 | UACL.py:15-189 (fusion weights: 58-59) | uacl.py:189 |

Every run records these values in `extra` (uacl.py:240-242, 353-357): `configuration`, `epochs_per_phase`, `lr`,
`batch`, `unl_batch_official`, `factor_lambda`, `patch`, `padding`, `normalization`, `num_labelled`,
`num_labelled_source`, `n_pool_scored`, `selection`, `smoke`, `steps_phase1`, `steps_phase2`, `n_reliable`,
`n_unreliable`, `pool_pred_hist` (predicted-class histogram of the pre-trained model on the pool),
`sample_num_perclass`, `n_unl_sampled`, `sampled_per_class`, `unl_batch`, `unl_batch_fallback` and
`unl_batches_per_epoch`.

### num_labelled: the executed default (220)

`demo.py:29` declares `--num_labelled` with `default=220` and the help text **"number of sampling from unlabeled
samples"**. The value is used only at UACL.py:348: `sample_num_perclass = (num_labelled * 5) // Classes`. demo.py has
a single default for every dataset, with no per-dataset override. Its `--dataset` and `--num_class` defaults are
MUUFL's (demo.py:25-26), and it has no Trento branch (demo.py:40-53 load Houston or MUUFL only).

- On MUUFL: (220*5)//11 = 100 per predicted class, up to 1,100 pixels.
- On Trento: (220*5)//6 = **183** per predicted class, up to 1,098 pixels.
- Both give up to 17 unlabeled batches per epoch and up to 5,100 phase-2 steps.
- The value is feasible on the protocol pools (42,928 MUUFL / 24,140 Trento candidate pixels), so no exception of
  type (ii) applies.
- 220 also equals 11 classes x 20 labels, the size of the official MUUFL labeled set (`train_test/20/`, demo.py:37-39,
  52-53). The released code does not scale `num_labelled` with the number of labels, however, and the help text
  describes it as a number of unlabeled samples. Under the policy, the executed value 220 is used.

## Data mapping

| Item | Official | Here |
|---|---|---|
| Labeled training set | `train_data` map of `train_test/20/..._4.mat` (20 per class), in row-major order (`np.where`, utils.py:41) | `split.seeds_rc/seeds_y` (2 per class MUUFL, 5 per class Trento), sorted row-major like `np.where`; labels - 1 (uacl.py:332-335) |
| Unlabeled candidate pool | **TestPatch**: all test pixels of the official split (transductive) | `split.unl_rc` (support domain minus seeds, row-major like `np.where`). Its labels are never read. |
| Pixels used for sampling | predictions of the best-test-accuracy pre-training checkpoint (`best_y`) on TestPatch | predictions of the model after the last pre-training epoch on all of `split.unl_rc` |
| Test pixels | TestPatch, also used at every evaluation for checkpoint selection | `split.test_rc`, predicted once by the final model. Only the runner's `common.score()` sees `test_y`. |
| Patch | 16x16, symmetric padding 8, from the full rasters | the same. Test pixels may appear as context inside patches; their labels never do. |
| Normalization | per-band min-max over the whole image (utils.py:24-29) | per-band min-max with min/max over `split.nontest_mask` (`common.minmax_per_band`). Values at test pixels can leave [0, 1]; the ranges are below. |
| HSI / LiDAR | MUUFL `hsi.mat` (64 bands), `lidar_DEM.mat` (2 channels, per the official checkpoint) | MUUFL 64 bands + 2 LiDAR rasters; Trento 63 bands + 1 LiDAR. demo.py has no Trento branch; `Data2.reshape(m, n, -1)` handles a single band, as in demo.py:57. |

Normalized values at the test-pixel positions, with statistics on non-test pixels (computed from the images only;
no test labels involved):

- MUUFL, all 5 splits: HSI from -0.0027 to 1.0077; LiDAR from 0 up to **1.84** (split 27182) and 1.55 (splits 31415
  and 86753). The LiDAR maxima lie in the test region.
- Trento, all 5 splits: HSI from -0.0244 to 0.9715; LiDAR from 0 to 0.852.
- Few values fall outside [0, 1]: at most 1.4e-4 of the test values per raster. This follows from the protocol's
  non-test statistics, and every adapter that min-max normalizes shares it.

## Deviations from the official code

| # | What | Official (file:line) | Policy category and reason |
|---|---|---|---|
| 1 | The unlabeled pool is drawn from `split.unl_rc` instead of TestPatch. The sampling rule is unchanged: per predicted class, `np.random.shuffle`, then the first `sample_num_perclass`. | UACL.py:349-357 | (i) Test pixels are never training instances. |
| 2 | The test evaluation every 500 steps and the best-test-accuracy checkpoint of phase 1 are removed. The sampling predictions come from the model after the last pre-training epoch (uacl.py:210-213). | UACL.py:307-345 (`best_y`, line 343) | (i) No test-based model selection. With 1 labeled batch per epoch, `step % 500 == 0` fires every epoch, so the official `best_y` is the prediction of the best-test epoch. Re-training continues from the last pre-training weights, both here and in the released code (b95a972 never reloads the phase-1 checkpoint). History of the official file, for reference only: commit 77657a9 (2024-04-29) saved the pre-training checkpoint at every evaluation (`step % 500 == 0`, i.e. after the first step of each epoch) and reloaded the last saved one (weights only, not the Adam state) before sampling and re-training. Commit d1b45bd (2024-04-30) saved only the best-test checkpoint and reloaded it before sampling and re-training. Commit 5d27160 (2024-04-30; `Model/` unchanged up to b95a972) samples with `best_y` and does not reload. With one labeled batch per epoch, as in this protocol, the 77657a9 rule would give the last-epoch model; with the official 220 labels (4 batches per epoch) it would not. |
| 3 | The test evaluation and the best-test checkpoint of phase 2 are removed, together with the reload of that checkpoint before the final prediction. The last-epoch model predicts the test pixels once (uacl.py:300-304). | UACL.py:418-460 | (i) |
| 4 | Normalization statistics on non-test pixels | utils.py:24-29 (whole image) | (i) |
| 5 | **Safety guard, which cannot fire in this configuration:** if fewer than 64 pixels are sampled, the unlabeled batch is the whole sampled pool (drop_last stays True). The event would be printed to the run log (`UACL SAFETY GUARD: ...`) and recorded in `extra.unl_batch_fallback` (uacl.py:233-242). | UACL.py:359 | With num_labelled = 220 it cannot fire on these data. By the pigeonhole principle some predicted class always covers at least ceil(\|pool\|/K) pixels: 3,903 on MUUFL and 4,024 on Trento (273 / 500 in the 3,000-pixel smoke pool). Hence at least min(100, 3,903) = 100 or min(183, 4,024) = 183 pixels are sampled, i.e. at least one full batch of 64. The guard exists only so that a run cannot silently do zero re-training steps: with an empty loader the official code would run zero steps and then crash at UACL.py:458, because no checkpoint was ever saved. `unl_batch_fallback` is false in all 20 records, and no guard line appears in the run logs. |
| 6 | `RPCLoss.forward` / `UPCLoss.forward` hard-code `torch.device('cuda')`. The official code objects are re-bound with globals in which `torch.device(...)` returns the run device (`_on_device`, uacl.py:118-139); the bytecode is unchanged. | UACL.py:215, 259 | (iv) Identical with device='cuda'. Needed for CPU tests. |
| 7 | `.cuda()` -> `.to(device)`; DataLoader `num_workers` 8 -> 0; `CUDA_VISIBLE_DEVICES='3'` and `CUDA_LAUNCH_BLOCKING=1` are not set | UACL.py:287, 298, 359, 369-370; demo.py:31-32, 71 | (iv) / Windows. No effect on the computation: the `_base_seed` and sampler RNG draws do not depend on num_workers. |
| 8 | Inference under `torch.no_grad()`; no `print` of test accuracy; no `./log/*.pkl` files | UACL.py:308-345, 418-486 | (iv) Same outputs. Under numpy 2.x the official phase-2 print (UACL.py:445-447) also raises `TypeError` whenever one of the two contrastive subsets is empty, because the loss then has shape (1,). The print is removed together with the test evaluation (deviation 3); training is unaffected. |
| 9 | Protocol model seeds instead of 0 | demo.py:21 | (i) Seeds go through the official `setup_seed` (torch, CUDA, numpy, cudnn deterministic). All randomness in the official path uses these global generators: model initialization, the DataLoader shuffles, and `np.random.shuffle` in the sampling. |
| 10 | torch 2.7.0+cu128 and numpy 2.4 instead of torch 1.8.0+cu111 and numpy 1.21.6 | `Model/requirements.txt` | (iv) The RTX 5090 (sm_120) needs CUDA 12.8. |

## Official behaviour retained as released

- **The 3-sigma reliability criterion is (almost) inactive.** It tests (p3_top - mean) > 3*std on softmax
  probabilities with torch's unbiased std (UACL.py:381-388, copied verbatim at uacl.py:261-268). By Samuelson's
  inequality, (max - mean)/std <= (K-1)/sqrt(K) for K values with the unbiased std.
  - On MUUFL (K=11) the bound is 3.015, so the criterion fires only for practically one-hot outputs.
  - On Trento (K=6) the bound is 2.041, so it **can never fire**.
  - On Trento the reliable/unreliable split therefore reduces to argmax(cls_1) == argmax(cls_2), and on MUUFL almost
    so. This is exactly the official computation. It is not treated as a type-(iii) defect: the split still works
    through the multi-scale agreement criterion, and nothing in the code or its comments states a different
    statistic.
  - In the 20 runs, 8.9-15.9 % (MUUFL) and 10.2-17.4 % (Trento) of the phase-2 unlabeled samples were classed as
    unreliable (`n_unreliable / (n_reliable + n_unreliable)`), so both contrastive terms were active.
- **CE on softmax outputs.** The heads return softmax probabilities (UACL.py:134-146), and `nn.CrossEntropyLoss`
  applies log-softmax again (double softmax). This is kept and not treated as a type-(iii) defect: the heads are
  probabilities by design (the uncertainty split and the UPC threshold use them as such), and the released model was
  trained this way.
- The even patch is off-centre (8 pixels above the centre, 7 below).
- A single Adam optimizer carries its state across the two phases.
- `itertools.cycle` replays the labeled batches of its first pass. With one batch holding all seeds this has no
  effect.
- There is no data augmentation and no validation set; none exists in the official code. The prediction head is
  cls_3.

## Equivalence checks (CPU)

The adapter was compared with the unmodified official functions on CPU with `python -I -B`. Test-only monkeypatches
make `.cuda()` a no-op, map `torch.device` to cpu and set num_workers to 0. The check scripts are not part of this
repository; they are available from the author on request together with the adapter.

1. **Patch cutting.** Patches cut by the adapter with whole-image statistics were compared with
   `utils.train_patch(Data1, Data2, 16, 8, Label)`. The seeds and 1,500 pool pixels are **bitwise identical** (max
   abs diff 0.0) on MUUFL (64+2 channels) and Trento (63+1).
2. **Training loop, with the official best checkpoint forced to equal the last one (the equivalence evidence).** The
   adapter's `_uacl` was run against the unmodified official `UACL.train_network` with the same seed,
   num_labelled 220, EPOCH 40 and a candidate pool of 4,000 pixels of `split.unl_rc`. The pool stands in for the
   official TestPatch, with random dummy labels; no ground truth is involved. Further test-only patches make the
   official best-test checkpoint equal the last model:
   - `torch.sum` (used in the official code only for the test-accuracy lines 333, 444 and 487) returns a strictly
     increasing counter, so every evaluation counts as the best;
   - `torch.save` is a no-op, and the final reload (UACL.py:458-460) is skipped;
   - during the official run, size-1 arrays are squeezed, which avoids the numpy-2 `TypeError` in the official print
     (deviation 8).

   The final state_dicts were **bitwise identical** (max abs diff 0.0), and the predictions were identical, in two
   non-degenerate cases:
   - MUUFL split 31415, seed 1337: 528 pixels sampled, including partially filled classes of 11 and 17 pixels;
     8 unlabeled batches per epoch, 40 + 320 steps; 11 classes in the final predictions.
   - Trento split 42, seed 2026: 966 pixels sampled, including partially filled classes of 56 and 178 pixels;
     15 batches per epoch, 40 + 600 steps; 6 classes in the final predictions.
3. **Earlier, weaker comparison (EPOCH = 1, official checkpointing left in place).** This comparison is exact only
   when there is one unlabeled batch per epoch. In that case the single evaluation per phase makes the best
   checkpoint equal the last model. The pool was 1,500 pixels of `split.unl_rc` with random dummy labels. On MUUFL
   split 31415, seed 2026 (100 pixels sampled, 1 batch; 4 reliable /
   60 unreliable samples, so both RPC and UPC were active) the predictions were identical. With more than one batch
   per epoch (Trento, 183 pixels, 2 batches) the official code saves only at step 0 of the epoch and reloads that
   checkpoint before predicting (UACL.py:418, 450-453, 458-460). Its final model is then one optimizer step behind
   the adapter's, so agreement in that setting is not evidence of equivalence. Check 2 replaces it.

## Smoke tests (CPU, OMP_NUM_THREADS=2, `python -I`)

A smoke run uses 2 epochs per phase and samples from a random subset of 3,000 pixels of `unl_rc`
(uacl.py:343-345, 350). It predicts all test pixels. Run from the repository root:

```
python -I electronics_revision/sota_networks/run_baselines.py --method uacl --dataset MUUFL --split 31415 --seed 2026 --device cpu --smoke --force
python -I electronics_revision/sota_networks/run_baselines.py --method uacl --dataset Trento --split 42 --seed 2026 --device cpu --smoke --force
python -I electronics_revision/sota_networks/run_baselines.py --method uacl --dataset MUUFL --split 31415 --seed 1337 --device cpu --smoke --force
```

The records are in `electronics_revision/results/sota/networks_smoke/uacl/`. They carry `gpu: null`, the same
`code_sha256` as the reported runs, and runtimes of 7.4 s, 6.3 s and 7.1 s. Their `extra` fields:

- MUUFL: num_labelled 220, sample_num_perclass 100, 100 pixels sampled, 1 batch of 64, no fallback, 2 + 2 steps.
- Trento: num_labelled 220, sample_num_perclass 183, 183 pixels sampled, 2 batches, no fallback, 2 + 4 steps.

Smoke runs test the plumbing only. After 2 + 2 or 2 + 4 Adam steps the network is untrained, so their accuracies
carry no information, and smoke runs are never reported.

## Reported runs and records

- Records: `electronics_revision/results/sota/networks/uacl/<dataset>_split<split>_m<seed>.json`, 20 files:
  - MUUFL splits 31415, 27182, 16180, 57721 and 86753 x model seeds 2026, 1337 and 3407;
  - Trento splits 42, 123, 2021, 3407 and 9999 x model seed 2026.
- Seeds 22 (MUUFL) / 30 (Trento); unlabeled pool 42,928 / 24,140 pixels; test pixels 10,737 / 6,044.
- All 20 records share:
  - `code_sha256` = `fde411884f7b35b918281f728a085efbb742076e195c459e85638db0f4616759`, the hash over `common.py` and
    `adapters/uacl*.py` computed by `run_baselines.code_sha`;
  - `adapter_sha256` = `a8347a17...`;
  - `common_sha256` = `ed8502c67c3bf778766773d265915dc9f2107ccb77862365a1e2b1b498d66392`;
  - Python 3.13.12, torch 2.7.0+cu128 (CUDA 12.8), Windows 11, NVIDIA GeForce RTX 5090.
- `summarize.py` counts a record only if its `code_sha256` equals the hash of the current `common.py` and
  `adapters/uacl*.py`, so it needs the adapter files. Without them, the records can be checked against the hashes
  above.

Label-free run facts, from the `extra` fields of the 20 records:

| | MUUFL (15 runs) | Trento (5 runs) |
|---|---|---|
| Phase-1 steps | 300 in every run | 300 in every run |
| sample_num_perclass | 100 | 183 |
| Pixels sampled | 1,100 in 8 runs; 1,000 in 7 runs, where the pre-trained model never predicted one class on the pool (class label 2 in six runs, class label 9 in one; labels 1..11) | 1,098 in every run |
| Unlabeled batches per epoch / phase-2 steps | 17 / 5,100 (1,100 sampled); 15 / 4,500 (1,000 sampled) | 17 / 5,100 |
| Smallest count of a predicted class on the pool | 205 or more (> 100, so every predicted class was filled completely) | 521 or more (> 183) |
| Safety guard (`unl_batch_fallback`) | never fired | never fired |

In every record `n_reliable + n_unreliable` = 64 x `steps_phase2`, and `steps_phase2` = 300 x `unl_batches_per_epoch`.

**Earlier adapter version.** Two single timing runs of an earlier adapter version used `num_labelled` equal to the
number of labeled seeds (22 / 30):

- MUUFL split 31415, seed 2026: 26.6 s;
- Trento split 42, seed 2026: 27.9 s;
- both with `code_sha256` `8294e433...`.

When the adapter code changed, the runner moved both records aside (`run_baselines.is_current`; "code changed since
this run; moved aside" in the run logs). They are now in `electronics_revision/results/sota/networks_stale/uacl/`
(`MUUFL_split31415_m2026.20261208-151131.json`, `Trento_split42_m2026.20261208-155349.json`). They are not part of
the reported results, and `summarize.py` ignores them.

## Runtime

**Measured on the RTX 5090** (field `seconds`: wall-clock time of `train_predict` plus scoring, without data loading):

| | Runs | Per run (min - max) | Mean | Total |
|---|---|---|---|---|
| MUUFL | 15 | 147.6 - 205.7 s | 169.1 s | 2,536.3 s (42.3 min) |
| Trento | 5 | 161.5 - 182.0 s | 174.5 s | 872.5 s (14.5 min) |
| All | 20 | | | 3,408.8 s (56.8 min) |

The official per-sample Python loops dominate each phase-2 step: the uncertainty split and the UPC threshold
(UACL.py:387-409) and the UPC mask (UACL.py:268-276). They synchronize with the device for every sample, so the GPU
is only about 2-2.5 times faster than 2 CPU threads.

**CPU reference** (2 threads, the full schedule of the reported configuration). In this diagnostic the final
prediction was made on the seed pixels only, so no test pixel was predicted or scored:

| | MUUFL split 31415, seed 2026 | Trento split 42, seed 2026 |
|---|---|---|
| Classes predicted on the pool by the pre-trained model | 10 of 11 (smallest 534 pixels) | 6 of 6 (smallest 1,093 pixels) |
| Pixels sampled / batches per epoch | 1,000 / 15 | 1,098 / 17 |
| Steps, phase 1 + phase 2 | 300 + 4,500 | 300 + 5,100 |
| CPU time: phase 1 / pool inference / phase 2 | 8.7 s / 10.4 s (42,928 patches) / 340.6 s (75.7 ms per step) | 9.8 s / 5.5 s (24,140 patches) / 413.7 s (81.1 ms per step) |

A complete CPU run, including the 10,737 / 6,044 test patches (about 3 s / 1.5 s), therefore takes about 6 min on
MUUFL and about 7.2 min on Trento.

## Independence of the configuration from test results

No choice in this document depends on test scores. `num_labelled` = 220 follows from the policy alone: it is the
executed default and it is feasible under the protocol. The two timing runs of the earlier adapter version (see above)
were made before the configuration was fixed. Their test accuracies were not used to fix it. All 20 reported runs
use the configuration described here, and no run, split or seed was dropped.

## Limitations and comparability

1. **The paper's numbers are not comparable** with these runs. The official README reports OA 88.29 on MUUFL and
   99.11 on Trento. Those runs used 20 labels per class, an unlabeled pool drawn from the test set, and best-test
   checkpoint selection in both phases.
2. **The sampled unlabeled set can be smaller than 1,100 / 1,098.** This happens when the pre-trained model predicts
   a class on fewer than 100 / 183 pool pixels or never predicts it. This is official behaviour (no refill), and
   `extra.sampled_per_class` records it per run. It happened in 7 of the 15 MUUFL runs (one class never predicted:
   1,000 pixels, 15 batches per epoch, 4,500 phase-2 steps).
3. **Splits and seeds.** The official code uses one fixed split (number 4, demo.py:39) and seed 0. This comparison
   uses 5 splits x 3 model seeds (MUUFL) and 5 splits x 1 model seed (Trento).
4. **Determinism.** `setup_seed` sets `cudnn.deterministic`, but the GPU and CPU paths can still differ in the last
   bits. Re-running a record on another device need not reproduce it exactly. For example, the CPU diagnostic and
   the GPU record of MUUFL split 31415, seed 2026 sample the same number of pixels (1,000), but their
   reliable/unreliable counts differ (255,007 / 32,993 vs 260,633 / 27,367).
5. **Paper text.** The full text of the paper was not available. Under the policy this cannot change the
   configuration: any value stated only in the paper would be documented here as not followed.
