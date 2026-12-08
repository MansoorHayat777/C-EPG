# ExViT under the C-EPG few-shot protocol (configuration `exvit`)

This document describes the configuration `exvit` (an entry of `run_queue.ORDER`, run with `smoke=False`). With it,
ExViT was re-run under the few-shot protocol of the C-EPG comparison (Table 9, panel a). The document lists every
deviation from the released code, with file:line references to the official sources. The 20 per-run records are in
`electronics_revision/results/sota/networks/exvit/*.json`. Paths are relative to the repository root.

## Availability of the code

- **Official ExViT code.** The repository has no license, so it is not included here. Obtain it from
  https://github.com/jingyao16/ExViT at commit `4c119148adbd3e95a0574c20d8d39c2bb6b8874f` (see "Reproduction").
- **Adapter.** `electronics_revision/sota_networks/adapters/exvit.py` is not redistributed either, because it
  reproduces the module-level driver of the official `MViT_demo_h2013.py` statement by statement. That makes it code
  transcribed from an unlicensed repository. The adapter is available from the corresponding author on request. Every
  run record stores its SHA-256 (`adapter_sha256` = `cc8447e2995fe20a5ebcc91a1fa3880ff071275bf24201380cfea7e8f7c6de44`),
  so a copy received on request can be checked against the records.
- **Abbreviations.** D = `MViT_demo_h2013.py` and M = `MViT_pytorch_upload.py`, both at the official commit above.
  A = `adapters/exvit.py`, the adapter. "D l.N" and "M l.N" refer to lines of the official files; "A l.N" refers to
  a line of the adapter with the SHA-256 above.

## Policy

Policy of this comparison: every method runs with the hyperparameters that its released code actually executes by
default (argparse defaults and literal values in the training script), not values from code comments or from the
paper. Where a comment or the paper states another value, it is documented and not followed. There are only four
exceptions:

- (i) changes required by the protocol: labeled = the split's seeds; unlabeled = `split.unl_rc`;
  test = `split.test_rc`; statistics without test pixels; no test- or label-based model selection; the last-epoch
  model is evaluated;
- (ii) defaults that are impossible with 2 or 5 labels per class (minimal change);
- (iii) defects of the released code that make a component behave against its evident intent (documented as such);
- (iv) framework semantics needed to execute a port faithfully.

No configuration choice depends on test scores.

How this applies to ExViT:

- Every training and model hyperparameter is the argparse default or literal of D (see the table below).
- Exception (i) covers the data source, the normalization statistics, the removal of best-test-epoch selection and
  the model seed (deviations 1-4).
- Exception (ii) is not needed. With batch size 64 and the default `drop_last=False`, the 22 (MUUFL) or 30 (Trento)
  seeds form one batch per epoch.
- Exception (iii) is not used. The two defects found in the released code lie in paths the runs never execute:
  `test_epoch` (D l.211-222) calls `model(batch_data)` with one argument, and `MViT.forward` squeezes the batch axis
  of a size-1 batch (M l.173). See deviation 7.
- Exception (iv) does not apply. The official code is PyTorch and runs unported.
- Code comments and other values:
  - `norm_type = 'bandwise'#'pixelwise', 'bandwise'` (D l.271). The comment only lists the alternatives; the
    executed value, `'bandwise'`, is used.
  - `--Seed` (D l.26, default 1) is overwritten by `args.Seed = rngsd` (`rngsd = 1`, D l.19, l.261). Both are
    replaced by the protocol model seed under exception (i).
  - `--Gpu_id` / `CUDA_VISIBLE_DEVICES` (D l.25, l.36) is not executed; the device is set by the `--device`
    argument of `run_baselines.py`.
  - No other comment in either official file states a hyperparameter value.
- The training settings stated in the paper were not compared with the code defaults. Under the policy, a paper value
  that differs from the code would not be used.
- No ExViT test-set result was used to set any part of this configuration. The adapter was final before the first
  ExViT run started, and all 20 records carry the same `code_sha256` (see "Runs and runtime").

## Paper and code

- **Paper.** J. Yao, B. Zhang, C. Li, D. Hong, J. Chanussot, "Extended Vision Transformer (ExViT) for Land Use and
  Land Cover Classification: A Multimodal Deep Learning Framework", IEEE Transactions on Geoscience and Remote
  Sensing, vol. 61, 2023, Art. no. 5514415, doi:10.1109/TGRS.2023.3284671.
- **Code.** https://github.com/jingyao16/ExViT, commit `4c119148adbd3e95a0574c20d8d39c2bb6b8874f` (2024-10-04,
  "Update README.md").
  - The two code files were added in commit `283f753a3e90705e3faa50fbf55014e36425d647` (2023-06-21).
  - `MViT_demo_h2013.py` was last changed in `1ff08958c236d33f25faf7ac3095e77032de57d1` (2023-06-21, "Update
    MViT_demo_h2013.py").
  - Later commits change only `README.md` and add a PNG figure.
- **License.** None. The repository has no LICENSE file and the GitHub API reports no license, so all rights are
  reserved by default. The adapter imports the official files at run time from a local clone at
  `electronics_revision/sota_networks/third_party/exvit/`. That clone is not part of this repository.
- **Adapter.** `adapters/exvit.py` (A), available on request (see above). There is no port file, because the official
  code is PyTorch.

## Official files used

| File (in the official repository) | sha256, LF (committed blob) | sha256, CRLF (working copy, as stored in the run records) | Used for |
|---|---|---|---|
| `MViT_pytorch_upload.py` (M) | `2912421c9cc524bfaf18fd6cf70a89dad4d4402afec75398aa92301c6f551bf5` | `7a8f365ec5a314205deca4dbdcf818d921e5eb99286da18ee9bb5338642680e8` | class `MViT` (the ExViT network), imported unchanged with `importlib` (A l.76-81, l.194) |
| `MViT_demo_h2013.py` (D) | `bd74b68d01dee9c7d14e6564b8dcfc09807255e11b54b64c7b85682f5043dbcc` | `d6e031eb84b28aa4c928ac51eaaf46d973ef029b3776f8cf5bc11b9c0f1d1122` | defaults and driver; nine definitions (`select_points`, `mirror_hsi`, `gain_neighborhood_pixel`, `prepare_data`, `AvgrageMeter`, `accuracy`, `train_epoch_MM`, `output_metric`, `cal_results`) are compiled from this file and executed unchanged (A l.68-69, l.84-97) |
| `log/HS-LiDAR Houston2013/13/precision.txt` | - | - | read only, as evidence that the published Houston number is a best-test-epoch number (see "Points to consider") |

Every result record stores the CRLF hashes in `extra.official_sha256`, because the runs used a Git for Windows
checkout (`core.autocrlf=true`). An LF checkout (Linux, macOS, or `core.autocrlf=false`) gives the LF hashes. The code
is the same either way: Python import and `ast` parsing ignore line endings.

`log/HS-LiDAR Houston2013/13/Houston490.pt` is never loaded. The official script loads it only in test mode
(`--Flag_test test`, D l.349-355), while the default is `'train'` (D l.23), which trains from random
initialization. The adapter reproduces the train branch only, so no pretrained weights are used. The checkpoint was
also built for Houston 2013 (144 HSI bands + 1 DSM band, D l.282-283), so its stems could not be loaded for MUUFL
(64 + 2) or Trento (63 + 1).

How the official code is used:

- **Helper definitions.** D is a script, not an importable module: at import time it parses `sys.argv`, imports
  `visdom`, loads the Houston 2013 `.mat` files from `./data/` and trains. The adapter therefore parses its syntax
  tree with `ast`, keeps only the nine function and class definitions listed above, and executes them in a fresh
  namespace (`_official_demo_functions`, A l.84-97). That namespace holds the module globals these definitions read:
  `np`, `torch`, `random`, `confusion_matrix`, and `band1`, the number of HSI bands (D l.285). The definitions are the
  official source, compiled unchanged.
- **Driver.** The module-level driver (D l.260-409) is reproduced in `train_predict()` (A l.152-249) statement by
  statement, in the same order and with the same calls. Every protocol change is marked `PROTOCOL` in the code.
- **Device.** The official `train_epoch_MM` moves each batch with a hard-coded `tensor.cuda()` (D l.171-172). While it
  runs, the adapter routes `torch.Tensor.cuda` to `.to(device)` (`_tensor_cuda_goes_to`, A l.100-109; the original is
  restored in a `finally` block). With `device='cuda'` this is the same call.
- **visdom.** The module-level `import visdom` (D l.17) is never executed, so visdom is not needed.

## Configuration used (smoke=False)

| Hyperparameter | Value used | Official source (executed default) | Adapter |
|---|---|---|---|
| Patch (window) size | 13 x 13 | D l.29 `--Patches` default 13 | A l.56, l.157 |
| Padding | official `mirror_hsi`: symmetric mirror with the edge row/column repeated, pad = 13//2 = 6 (identical to `np.pad(mode='symmetric')`) | D l.84-104, called at l.312 | A l.185 |
| Patch extraction | official `gain_neighborhood_pixel` / `prepare_data` on the padded multimodal cube | D l.106-118, l.314 (test: l.316) | A l.186; test A l.126-149 |
| HSI normalization | `bandwise` min-max (x - min)/(max - min) per band, float64; min/max over non-test pixels | D l.271 `norm_type='bandwise'`, `mynorm` l.244-250, applied at l.282 | A l.112-123, l.170 |
| LiDAR normalization | none (raw raster) | D l.283: the DSM is fed raw (`np.expand_dims(data_DSM1['DSM'], -1)`) | A l.171 |
| Modalities | `input_MultiModal = concat(HS, LiDAR)`, `band_MultiModal=[B_HS, C_LiDAR]`, model input split at `band1` | D l.285-289, l.176 | A l.169-175 |
| Epochs | 500 | D l.30 `--Epoches` default 500 | A l.57, l.158 |
| Batch size | 64, `shuffle=True`, `drop_last=False` (default) | D l.27, l.325 | A l.58, l.191 |
| Loss | `nn.CrossEntropyLoss()` (mean) | D l.343 | A l.208 |
| Optimizer | Adam, lr 5e-4, weight decay 0 (betas and eps are PyTorch defaults) | D l.31, l.33, l.345 | A l.59-60, l.209 |
| LR schedule | `StepLR(step_size=20, gamma=0.9)`, stepped once per epoch after the training epoch | D l.32, l.346 (literal `step_size=20`), l.385 | A l.61-62, l.210, l.220 |
| Training epoch | official `train_epoch_MM` (zero_grad, forward, CE, backward, step) | D l.165-187, l.381-383 | A l.218-219 |
| Model | `MViT(patch_size=13, num_patches=[B_HS, C_LiDAR], num_classes=K, dim=64, depth=6, heads=4, mlp_dim=32, dropout=0.1, emb_dropout=0.1, mode='MViT')` | D l.329-340 (literals; `mode` = `--Mode` default, l.24) | A l.63, l.195-206 |
| Model internals (unchanged) | `dim_head=16` (default), `nout=16`, separable conv stems (3x3 depthwise + 1x1 to 16/32/64 channels, each with BN+GELU), per-modality transformers of depth `depth-2=4`, joint transformer of depth `depth-4=2`, shared learned positional embedding (`torch.randn`), softmax token-weighting head (`mlp_head0`), classifier `mlp_head1` | M l.88-147 | - |
| num_classes | `np.max(label_TR)` = K (11 MUUFL, 6 Trento) | D l.297 | A l.179 |
| Seeding | `np.random.seed`, `random.seed`, `torch.manual_seed`, `torch.cuda.manual_seed` with the protocol model seed; `cudnn.deterministic=True`, `cudnn.benchmark=False` | D l.261-268 (official seed `rngsd=1`, l.19) | A l.161-166 |
| Test frequency | not used (one evaluation, after the last epoch) | D l.28 `--Test_freq` 10, l.392 | - |
| Model selection | the model after epoch 500 | D l.392 also evaluates at `epoch == Epoches-1` | A l.224-227 |
| Inference batch | 64, unshuffled (official: shuffled, deviation 7). A final batch of 1 would be merged into the previous batch, but this never happens in these runs | D l.326 | A l.126-149 |

Learning rate. Epoch e (0-based) trains with 5e-4 x 0.9^floor(e/20), so the last update (e = 499) uses
5e-4 x 0.9^24 = 3.99e-5. The record field `extra.lr_final` (A l.236) holds `scheduler.get_last_lr()` read after the
last `scheduler.step()`. In a full run that is 5e-4 x 0.9^25 = 3.59e-5, a value never used for an update. In a smoke
run (2 epochs) it is 5e-4.

Each epoch is one batch, so a run makes 500 Adam steps (`extra.gradient_steps` = 500 in every record).
The model has 237,600 parameters on MUUFL and 237,223 on Trento (`extra.n_params`).

## Data mapping

| Item | Value |
|---|---|
| Labeled training instances | `split.seeds_rc` / `split.seeds_y` only (MUUFL 22 = 2/class, Trento 30 = 5/class). They are written into a TrainImage-like map (`label_TR`, 0 elsewhere; A l.177-178). Positions and labels then come from the official `select_points(label_TR, K, 'normal')` + `prepare_data` (labels `y-1`, D l.117) |
| Unlabeled pixels | none. ExViT is supervised, and `split.unl_rc` is not used (`extra.n_unlabeled_used = 0`) |
| Test pixels | `split.test_rc`, predicted in that order after the last epoch. The adapter never reads `split.test_y`; only the scoring function `common.score` does |
| Patch size / padding | 13 x 13, with official mirror (symmetric) padding of the full rasters. Patches come from the full HSI and LiDAR rasters, so test and background pixels appear as context inside patches, never as training instances and never with labels |
| HSI normalization | official bandwise min-max, with min and max computed over `split.nontest_mask` pixels (official: whole image) |
| LiDAR | raw values as released, like the official DSM. MUUFL has 2 rasters, used as a 2-channel second modality (`num_patches=[64, 2]`; the official stem `separable2` is grouped by `num_patches[1]`, M l.111). Trento has 1 raster (`[63, 1]`) |
| Output | `argmax` of the logits via `topk(1)`, then `+1` (A l.229), so labels are 1..K |

## Deviations from the released code

1. **Data source (exception i).** The Houston 2013 `.mat` loading (D l.274-295) is replaced by the split's rasters.
   The training map `TrainImage` is replaced by a map that holds only the protocol seeds, and `TestImage` by
   `split.test_rc`.
2. **Normalization statistics (exception i).** `mynorm(..., 'bandwise')` takes min/max over the whole image
   (D l.248-249). The adapter uses the same formula with min/max over the non-test pixels, so test pixels can fall
   slightly outside [0, 1]. As in the official code, the LiDAR is not normalized.
3. **Model selection (exception i).** The official loop evaluates the test set every 10 epochs and at the last epoch
   (D l.392-403), tracks the best test OA (D l.405-406) and reports that best-test-epoch result (D l.418-424). It also
   saves a checkpoint at every evaluation (D l.408-409). All of this is removed. The model after the 500th epoch is
   evaluated once; this corresponds to the official last-epoch evaluation (`epoch == args.Epoches - 1`).
   Removing the evaluations also changes the random-number stream. The official test DataLoader (`shuffle=True`,
   D l.326) draws from the global torch CPU generator each time its iterator is created (51 times). Without those
   evaluations, the stream that orders the training batch differs from an official run with the same seed. With one
   batch per epoch, this only permutes the seeds inside the batch, which changes which dropout mask meets which seed.
   On CPU the masks themselves also differ, because dropout then draws from the same CPU generator; on CUDA it draws
   from the CUDA generator. The training distribution is unchanged.
4. **Seed (exception i).** `args.Seed = rngsd` with `rngsd = 1` (D l.19, l.261) is replaced by the protocol model seed
   in the same four seeding calls (D l.263-266). As in the official code, the training DataLoader uses the global
   torch generator. The three MUUFL model seeds give different runs. For example, the final training loss of smoke
   mode on MUUFL split 31415 is 2.3235 with seed 2026 and 2.3869 with seed 1337.
5. **visdom (logging only, no numerical effect).** `vis = visdom.Visdom(...)`, `assert vis.check_connection()` and
   every `vis.line`/`vis.close` (D l.372-373, 389-390, 401-403, 432-435) are dropped. The `precision.txt` log
   (D l.423-430) and the console prints are not written.
6. **Device (no numerical effect on CUDA).** `model.cuda()` and `criterion.cuda()` (D l.341, l.343) become
   `.to(device)`, with the device set by `run_baselines.py --device`. The `.cuda()` calls inside the official
   `train_epoch_MM` (D l.171-172) are routed to that device by a temporary `torch.Tensor.cuda` redirect. The record
   field `info.notes` summarizes this as ".cuda() removed".
7. **Test inference implementation (no numerical change).** The official code runs `valid_epoch_MM` on a shuffled
   loader (D l.189-209, l.326). The adapter runs the same prediction path instead: `model.eval()`,
   `model(x[:, :band1], x[:, band1:])`, `topk(1)`. It differs in four ways:
   - (a) it uses `torch.no_grad()`;
   - (b) batches follow the order of `split.test_rc` instead of a shuffled order;
   - (c) the float64 patches are cut and cast to float32 one batch of 64 at a time, instead of being built for all test
     pixels at once (about 1 GB in float64 for MUUFL); the values are identical to `prepare_data` followed by
     `.type(torch.FloatTensor)` (D l.316, l.322);
   - (d) if the last batch would hold a single pixel, it is merged into the previous batch, because `MViT.forward`
     calls `torch.squeeze` on the token weights (M l.173) and would drop the batch axis.

   Guard (d) never triggers in these runs: `n_test` mod 64 is 49 on all five MUUFL splits (10,737 test pixels) and 28
   on all five Trento splits (6,044 test pixels). In eval mode, a sample's output does not depend on the rest of its
   batch. A CPU check with a randomly initialized official `MViT` gave a maximum logit difference of 4.8e-7 (MUUFL
   shapes) and 2.4e-7 (Trento shapes) between one batch of 70 and ten batches of 7.
8. **Few-shot sizes: no change (exception ii not needed).** With batch 64, more than the 22 or 30 seeds, and the
   default `drop_last=False`, each epoch is a single batch that holds all seeds. The 500 epochs are therefore 500
   gradient steps, against about 45 batches per epoch on Houston 2013 with its 2,832 training pixels. The official
   epoch count and the per-epoch StepLR are kept as released.
9. **Smoke mode only (`smoke=True`).** The smoke mode runs 2 epochs instead of 500 and sets `torch.set_num_threads(2)`
   on CPU. Its predictions still cover all test pixels. `smoke=False` is exactly the configuration in the table above.

The adapter comments cite protocol requirements by number. For this adapter, rule 3 means that the training map holds
only the labeled seeds, rule 4 means no test-set evaluation during training and no model selection, rule 5 means
normalization statistics over non-test pixels, rule 6 means the model seed, and rule 8 means that the device follows
the `--device` argument.

Every record lists these changes in `extra.protocol_changes`: `seeds_only_training_map`,
`hsi_minmax_over_nontest_pixels`, `no_periodic_test_eval_no_best_test_tracking_no_checkpoints`,
`last_epoch_evaluation`, `rngsd_1_replaced_by_model_seed`, `visdom_removed`, `cuda_calls_follow_device_argument`,
`test_inference_no_grad_unshuffled_batched_patch_extraction`.

## Checks

Smoke tests (CPU, `OMP_NUM_THREADS=2`, current code, run from the repository root):

```
OMP_NUM_THREADS=2 python -I electronics_revision/sota_networks/run_baselines.py --method exvit --dataset MUUFL --split 31415 --seed 2026 --device cpu --smoke --force
OMP_NUM_THREADS=2 python -I electronics_revision/sota_networks/run_baselines.py --method exvit --dataset MUUFL --split 31415 --seed 1337 --device cpu --smoke --force
OMP_NUM_THREADS=2 python -I electronics_revision/sota_networks/run_baselines.py --method exvit --dataset Trento --split 42 --seed 2026 --device cpu --smoke --force
```

The three smoke runs wrote their records to `electronics_revision/results/sota/networks_smoke/exvit/`. They carry the
same `code_sha256` as the reported runs and record `gpu` as null. Smoke runs are plumbing tests and are not part of
the comparison.

| Smoke run | Seeds | Test pixels predicted | Run time | Training (2 epochs) | Inference (CPU) | Final training loss |
|---|---|---|---|---|---|---|
| MUUFL, split 31415, seed 2026 | 22 | all 10,737 | 43.6 s | 0.6 s | 41.5 s | 2.3235 |
| MUUFL, split 31415, seed 1337 | 22 | all 10,737 | 40.8 s | 0.5 s | 38.9 s | 2.3869 |
| Trento, split 42, seed 2026 | 30 | all 6,044 | 38.7 s | 1.1 s | 35.6 s | 1.6716 |

Their accuracies carry no information about the method: after two gradient steps, the BatchNorm running statistics
have received only two momentum-0.1 updates. The results are reproducible on CPU: repeating a smoke run with the same
code gives the same numbers.

A CPU development check of the same pipeline wrote no record and is not a result. It used Trento split 42, seed 2026,
with the smoke epoch count raised to 60. The training loss was 0.035, the training accuracy on the 30 seeds was 100%,
and all six classes occurred among the test predictions. This shows that the pipeline learns and that the label
mapping is consistent.

Further CPU checks, none of which use labels:

- The official `mirror_hsi` output is identical to `np.pad(..., mode='symmetric')` for a pad of 6.
- Eval-mode batch independence holds (deviation 7).
- The parameter counts of the official `MViT` are 237,600 (MUUFL shapes) and 237,223 (Trento shapes), as in the
  records.

## Runs and runtime (RTX 5090)

All 20 runs of the protocol are complete:

- MUUFL: splits 31415, 27182, 16180, 57721 and 86753, each with model seeds 2026, 1337 and 3407
  (protocol `protocols/MUUFL-Inductive-v1-confirmation`);
- Trento: splits 42, 123, 2021, 3407 and 9999, with model seed 2026 (protocol `protocols/Trento-Inductive-v1`).

Every record has `smoke` = false, `extra.epochs_run` = 500, `extra.gradient_steps` = 500 and
`extra.n_unlabeled_used` = 0. All 20 records carry the same code identifiers:

- `code_sha256` = `f7de7a8f38e3a95d01db31ce5941a2383e7650830b7b736af39232a886fc058d`, the SHA-256 over `common.py`
  and `adapters/exvit*.py`, as computed by `run_baselines.code_sha`;
- `adapter_sha256` = `cc8447e2995fe20a5ebcc91a1fa3880ff071275bf24201380cfea7e8f7c6de44`;
- `common_sha256` = `ed8502c67c3bf778766773d265915dc9f2107ccb77862365a1e2b1b498d66392`;
- the two official CRLF hashes listed above.

The environment was Python 3.13.12, PyTorch 2.7.0+cu128 (CUDA 12.8) and an NVIDIA GeForce RTX 5090, on Windows 11.
The run logs contain no warnings and no errors.

Runtime per run, from the record field `seconds` (which covers `train_predict` and scoring; split loading is outside
it and takes under 1 s):

| Dataset | Runs | Run time (`seconds`) | Training (`extra.train_seconds`, 500 epochs) | Inference (`extra.infer_seconds`) |
|---|---|---|---|---|
| MUUFL | 15 | 12.1-14.4 s, mean 13.2 s | 9.2-11.7 s | 1.5-1.8 s |
| Trento | 5 | 11.7-14.6 s, mean 12.9 s | 9.5-12.1 s | 0.9-1.0 s |

The 20 runs take 262 s in total, about 4.4 min. Peak GPU memory was not recorded. It is estimated to stay below 1 GB:
at inference batch 64 the joint transformer has 2 x 169 = 338 tokens, so one attention tensor holds
64 x 4 x 338 x 338 float32 values, about 117 MB. For scale, the official Houston 2013 log (`precision.txt`) reports
1,272.69 s for 500 epochs with about 45 batches per epoch plus 51 test evaluations, on unstated hardware.

Every record also stores `extra.final_train_loss` and `extra.final_train_OA_seeds`, the training loss and accuracy on
the labeled seeds in the last epoch. `summarize.py` aggregates the records for Table 9 as follows. On MUUFL, the three
model seeds are first averaged within each split. On Trento there is one model seed. The table then reports the mean
and standard deviation over the five splits.

## Reproduction

1. Obtain the official code at the recorded commit, from the repository root:

   ```
   git clone https://github.com/jingyao16/ExViT electronics_revision/sota_networks/third_party/exvit
   git -C electronics_revision/sota_networks/third_party/exvit checkout 4c119148adbd3e95a0574c20d8d39c2bb6b8874f
   ```

   Check the two SHA-256 values in "Official files used" (LF or CRLF, depending on the checkout).
2. Obtain `adapters/exvit.py` from the corresponding author and place it in
   `electronics_revision/sota_networks/adapters/`. Its SHA-256 must be `cc8447e2...`; with the unchanged `common.py`,
   `run_baselines.code_sha("exvit")` then returns the `code_sha256` above.
3. Run from the repository root:

   ```
   python electronics_revision/sota_networks/run_baselines.py --method exvit --dataset MUUFL --device cuda
   python electronics_revision/sota_networks/run_baselines.py --method exvit --dataset Trento --device cuda
   ```

   `python electronics_revision/sota_networks/run_queue.py --methods exvit` runs the same 20 runs. The official model
   needs `torch` and `einops`; the adapter also uses `numpy` and `scikit-learn`. visdom is not needed.

No official source file is modified. Importing M with `importlib` makes Python write
`__pycache__/MViT_pytorch_upload.cpython-313.pyc` into the clone, so `git status` inside the clone shows
`?? __pycache__/`. The adapter docstring (A l.11) says "Nothing under third_party/ is modified"; this refers to the
official source files. GPU runs are not bit-reproducible across machines: like the official code, the adapter sets
`cudnn.deterministic` but not `torch.use_deterministic_algorithms`.

## Points to consider

- **Raw LiDAR.** The official code normalizes only the HS cube and feeds the DSM raw (D l.282-283), and the adapter
  does the same. MUUFL's first LiDAR raster ranges from 0 to 26. The second has median 103.9, 99th percentile 191.9,
  99.9th percentile 215.5, 99.99th percentile 560.3 and maximum 3215.6; its large values come from 9 pixels above 500.
  On split 31415 these pixels fall inside the 13 x 13 window of 79 of the 10,737 test pixels (0.74%) and of none of
  the 22 seeds. Trento's raster ranges from 0 to 20. These figures come from a CPU data check that uses pixel
  positions only, no labels and no model. The LiDAR stem `separable2` starts with a linear depthwise + pointwise
  convolution followed by BatchNorm (M l.110-113), which absorbs much of the input scale. Whether the authors' Houston
  `data_DSM_HR.mat` was already scaled is unknown, because the Houston data are distributed separately (Baidu/Google
  Drive links in the README) and were not used here.
- **Patch 13 against PGPL's 9 (MUUFL) and 7 (Trento).** The policy requires the method's executed default. The
  network accepts any odd patch: the positional embedding has `patch_size**2` tokens (M l.126, l.130). The released
  default is 13 (D l.29), and the shipped log folder is `13/`. A 13 x 13 window gives ExViT more spatial context than
  PGPL's window.
- **Number of gradient steps.** The schedule is epoch-based, as released. With 22-30 seeds this gives 500 steps, with
  the learning rate decaying from 5e-4 to 3.99e-5 in the last epoch. Nothing was changed: the policy keeps executed
  defaults, and exception (ii) does not apply because the default runs with 2 or 5 labels per class.
- **BatchNorm running statistics** are estimated only from the seed batch (momentum 0.1, 500 updates). This is the
  official behavior for its training set, and the protocol provides no other labeled data.
- **Published numbers are best-test-epoch numbers.** The official script reports the test OA of the best of its 51
  test evaluations; the shipped Houston log reports "the best epoch 490, OA 90.62". The last-epoch protocol removes
  this selection, as for every method in the comparison.
- **Extracted official functions and the `torch.Tensor.cuda` redirect.** Both serve to run the unchanged official
  code. The nine compiled definitions can be compared with D directly. On `device='cuda'` the redirect makes the same
  call.
- **Unused official code.** `test_epoch` (D l.211-222) calls `model(batch_data)` with one argument and would fail. The
  official script does not use it, and neither does the adapter. `select_points(..., 'random')` (D l.64-75) is never
  called by the official script and is not used here.

## Known caveats of the record fields

These fields are part of the hashed adapter code. They were left as they are, so that `code_sha256` of the finished
runs stays valid.

- `info.notes` says ".cuda() removed". Precisely, the model and criterion `.cuda()` calls become `.to(device)`, and the
  batch `.cuda()` calls inside `train_epoch_MM` are redirected to the same device (deviation 6).
- `extra.lr_final` records the learning rate after the last scheduler step (3.59e-5), not the learning rate of the last
  update (3.99e-5); see "Configuration used".
- The adapter comments and the record field `info.notes` refer to `notes/exvit.md`, which is this document.
