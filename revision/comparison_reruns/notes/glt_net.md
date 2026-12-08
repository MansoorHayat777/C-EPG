# GLT-Net: configuration `glt_net`

This document describes the GLT-Net configuration that is reported in the comparison of re-run published methods (Table 9, panel a). The configuration name is `glt_net`. It is run as

```
python electronics_revision/sota_networks/run_baselines.py --method glt_net --dataset MUUFL --device cuda
python electronics_revision/sota_networks/run_baselines.py --method glt_net --dataset Trento --device cuda
```

or through `electronics_revision/sota_networks/run_queue.py`, which runs the same command for every configuration in its `ORDER` list (`glt_net` is the first entry). Both use `smoke=False`.

| | |
|---|---|
| Runs | 20: MUUFL, 5 splits x 3 model seeds (2026, 1337, 3407); Trento, 5 splits x 1 model seed (2026) |
| Protocol | `protocols/MUUFL-Inductive-v1-confirmation` and `protocols/Trento-Inductive-v1` (the same splits and test pixels as every other method in Table 9) |
| Per-run records | `electronics_revision/results/sota/networks/glt_net/<dataset>_split<split>_m<model seed>.json` |
| `code_sha256` of all 20 runs | `12f9e1eb91bad7eaf5afa88dc8cddce3bfcf98a3f1ad7428b2bd900019e19a68` (identical in all 20 records; see "Runs and records") |
| Hardware and software | NVIDIA GeForce RTX 5090, torch 2.7.0+cu128 (CUDA 12.8), Python 3.13.12, Windows 11 |

## Policy of this comparison

Every re-run method uses the hyperparameters that its released code actually executes by default: argparse defaults and literal values in the training script. Values given only in code comments or in the paper are not used. Where a comment or the paper states another value, it is documented in this file and marked as not followed. The only exceptions are:

- (i) changes the protocol requires: labeled = split seeds, unlabeled = `split.unl_rc`, test = `split.test_rc`, normalization statistics without test pixels, no model selection on test or labeled pixels, the last-epoch model is evaluated;
- (ii) defaults that are impossible with 2 or 5 labels per class (minimal change);
- (iii) defects of the released code that make a component behave against its evident intent (documented as such);
- (iv) framework semantics needed to execute a port faithfully.

For GLT-Net this means:

- **500 epochs on both datasets** (demo.py:22, executed default). The inline comment `# Muufl 200` on the same line is not followed.
- **Adam at lr 5e-4** (demo.py:23, 93). The inline comment `# diffGrad 1e-3` and the `torch_optimizer==0.3.0` entry in requirements.txt:11 are not followed.
- Exceptions used: (i) for D1, D2, D4, D5 and the output order in D6; (iv) for D3 and D9 (see "Deviations from the released code"). Nothing falls under (ii): one batch of 22 or 30 seeds per epoch is possible with the default batch size of 64. Nothing falls under (iii): no defect of the released code was found that contradicts an evident intent (remarks 5 and 6 describe two oddities that are kept as coded).

The policy was fixed on 8 December 2026, after the two timing runs of this configuration (MUUFL split 31415 and Trento split 42, model seed 2026) had finished and the score of the MUUFL run had been seen. The policy is the same for every re-run method; for GLT-Net it selects the 500 epochs that demo.py executes. No other GLT-Net configuration was run, and both timing runs are part of the 20 reported runs.

## Paper and code

| | |
|---|---|
| Paper | K. Ding, T. Lu, W. Fu, S. Li, F. Ma, "Global-Local Transformer Network for HSI and LiDAR Data Joint Classification", *IEEE Transactions on Geoscience and Remote Sensing*, vol. 60, pp. 1-13, 2022, doi:10.1109/TGRS.2022.3216319 |
| Code | https://github.com/Ding-Kexin/IEEE_TGRS_GLT-Net (the README's link github.com/Ding-Kexin/GLT-Net redirects there) |
| Commit | `31c3648c0268b165b066503837fa08641c28df53` (2023-05-20, "Delete flow chart for GLT-Net.vsdx") |
| License | None stated (the GitHub API reports no license) |
| Learning type | Supervised: cross-entropy on the labeled patches plus a reconstruction (MSE) loss computed inside the model on the same labeled patches. No unlabeled pixels and no pre-training are used. `flag_test='pretrain'` is declared (demo.py:28) but not implemented. |

All official file:line references in this document refer to the files of that commit.

## Obtaining the code

**Official code.** The official code is not redistributed here, because its repository carries no license. Clone https://github.com/Ding-Kexin/IEEE_TGRS_GLT-Net, check out commit `31c3648c0268b165b066503837fa08641c28df53`, and place it unmodified at `electronics_revision/sota_networks/third_party/glt_net`. The runs used that commit with a clean working tree (`git status` empty); no official file was edited.

**Adapter.** The adapter files `electronics_revision/sota_networks/adapters/glt_net.py` and `adapters/glt_net_check.py` are not redistributed either, because `glt_net.py` reproduces the padding and window-slicing lines of the official `utils.train_patch` (utils.py:70-79 and 81-101) verbatim. They are available from the author on request. Their identity is fixed by the hashes below and in every run record. Adapter line numbers given in this document (`glt_net.py:<line>`) refer to the adapter file with sha256 `f5d350ea9bc10cfdc5ddef94e16aa6d9ee6157985f7fc385dc89c7bc2e249054`.

| File | sha256 | Role |
|---|---|---|
| `adapters/glt_net.py` (on request) | `f5d350ea9bc10cfdc5ddef94e16aa6d9ee6157985f7fc385dc89c7bc2e249054` | Adapter: `INFO`, `CFG`, `train_predict(split, seed, device, smoke)` |
| `adapters/glt_net_check.py` (on request) | `69eade7adbc301158e5038641dc9e72fbfaf9358d6665276a67d3ba383e0a31f` | Parity checks against the official code (CPU, about 1 min, no training) |
| `common.py` (in this repository) | `ed8502c67c3bf778766773d265915dc9f2107ccb77862365a1e2b1b498d66392` | Protocol splits, seeding, scoring |
| `third_party/glt_net/GLT_Net.py` (official) | - | **Imported unmodified**: the `GLT` model (CNN encoder, SA_GDR fusion, transformer encoder and decoder, CNN decoder, reconstruction loss, two classifier heads) |
| `third_party/glt_net/utils.py` (official) | - | **Imported unmodified**: `setup_seed`, `train_epoch`, `valid_epoch`, `output_metric`. `train_patch` is called only by the parity check; its normalization step is replaced (D2), so the adapter reproduces its padding and slicing lines verbatim. |
| `third_party/glt_net/demo.py` (official) | - | Not importable: it runs argparse at import time and has hard-coded Linux data paths. Its `train_1times()` driver (demo.py:38-135) is reproduced line by line in `train_predict`. |

The official modules are loaded by file path under unique module names (`glt_net_official_GLT_Net`, `glt_net_official_utils`), because the module name `utils` is generic (glt_net.py:74-92). Bytecode writing is switched off during the import, so no `__pycache__` appears inside `third_party`. The modules import only torch, einops, sklearn and numpy, so nothing is stubbed.

## Configuration (smoke=False, device cuda)

"Executed default" means the value the released code runs with when started as `python demo.py`, as its README instructs (README.md:11-13).

| Item | Value used | Official source | Adapter | Status |
|---|---|---|---|---|
| Epochs | **500** on MUUFL and on Trento | demo.py:22 `--epoches default=500` | glt_net.py:58, 190 | executed default. The inline comment `# Muufl 200` on demo.py:22 is **not followed** (policy). |
| Optimizer | `torch.optim.Adam` (torch default betas and eps) | demo.py:93 | glt_net.py:226 | executed default. DiffGrad (`torch_optimizer==0.3.0`, requirements.txt:11; never imported by the released code) is **not followed**. |
| Learning rate | **5e-4** | demo.py:23 `--learning_rate default=5e-4` | glt_net.py:59, 226 | executed default. The inline comment `# diffGrad 1e-3` on demo.py:23 is **not followed** (policy). |
| Weight decay | 0 | demo.py:25 | glt_net.py:61, 226 | executed default |
| LR schedule | `StepLR(step_size = epoches // 10 = 50, gamma = 0.9)`, stepped once after every epoch. The last epoch trains at 5e-4 x 0.9^9 = 1.94e-4; after the final step the LR is 5e-4 x 0.9^10 = 1.74e-4 (`extra.lr_final`). | demo.py:94, 24, 109 | glt_net.py:60, 227, 239 | executed default |
| Batch size | 64, `shuffle=True`, no `drop_last` | demo.py:29, 73-74 | glt_net.py:62, 218 | executed default |
| Optimizer steps | 500 per run: all 22 (MUUFL) or 30 (Trento) seeds fit in one batch per epoch | follows from the above | `extra.optimizer_steps` | consequence of the defaults; no change under exception (ii) needed |
| Loss | `CrossEntropyLoss(x_cls, y) + con_loss` (weight 1) | demo.py:91, utils.py:148 | glt_net.py:225, 234 (official `train_epoch`) | executed default |
| Reconstruction loss | `con_loss = 1/3 * sum over the 3 scales of (0.5 * MSE(HSI) + 0.5 * MSE(LiDAR))`, sigmoid outputs of the CNN decoder against the input patches | GLT_Net.py:407-413, 103-140 | imported | executed default |
| Classifier output | `mlp_head(cls token) * coefficient1 + softmax(CNN_Classifier) * coefficient2` (learnable, initialized to 0.5) | GLT_Net.py:373-385, 171, 317-318 | imported | executed default (see remark 5) |
| Model constructor | `GLT(l1=#HSI bands, l2=#LiDAR channels, patch_size=8, num_patches=64, num_classes=K, encoder_embed_dim=64, decoder_embed_dim=32, en_depth=5, en_heads=4, de_depth=5, de_heads=4, mlp_dim=8, dropout=0.1, emb_dropout=0.1)`, `dim_head=16` (default) | demo.py:86-88, GLT_Net.py:311-312 | glt_net.py:68-69, 223 | executed default |
| Parameters | 458,276 (MUUFL: 64 + 2 channels, 11 classes); 453,748 (Trento: 63 + 1 channels, 6 classes) | counted | `extra.n_params` | - |
| Patch sizes (multi-scale) | 8, 16 and 24, used jointly | demo.py:30-32 | glt_net.py:63-65, 203 | executed default |
| pad_width | floor(p/2) = 4, 8, 12 | demo.py:59-66 | glt_net.py:204 | executed default |
| Padding | `np.pad(band, pad_width, 'symmetric')`, per band | utils.py:70-79 | glt_net.py:126-134 | executed default (lines reproduced verbatim) |
| Window | rows `[r - pw, r + pw)` and columns `[c - pw, c + pw)`. The size is even, so the pixel sits at index pw, one pixel below and right of the geometric centre. | utils.py:86-94 | glt_net.py:137-160, 175-183 | executed default (lines reproduced verbatim) |
| Normalization | per-band min-max `(x - min) / (max - min)` in float32, HSI and LiDAR separately | utils.py:64-69 | glt_net.py:113-123, 196-197 | formula as released; statistics over non-test pixels (D2, exception (i)) |
| Labels | `label - 1` for cross-entropy; predictions + 1 back to 1..K | utils.py:100 | glt_net.py:158, 249 | executed default |
| Seeding | `setup_seed(seed)`: torch, torch.cuda and numpy seeds, `cudnn.deterministic=True`, `cudnn.benchmark=False` | utils.py:52-57, demo.py:139 (the call inside `train_1times`, demo.py:39, is commented out) | glt_net.py:191 | official function; the seed is the protocol model seed instead of the default 0 (demo.py:20; D4, exception (i)) |
| Training epoch | official `train_epoch` | utils.py:132-158 | glt_net.py:234 | imported unmodified |
| Prediction | official `valid_epoch` (top-1 via `accuracy`), batch 64 | utils.py:161-186, 37-49 | glt_net.py:244-246 | imported unmodified |
| Dataset and class count | the protocol split; K = `split.n_classes` (MUUFL 11, Trento 6) | demo.py:26-27 (argparse defaults `Houston` and 15) | glt_net.py:223 | replaced by the protocol data (D5, exception (i)) |
| `test_freq` | not used: there is no periodic test evaluation | demo.py:21 (default 5) | - | removed (D1, exception (i)) |
| Model selection | **the model after the last epoch** (epoch 500) predicts once | demo.py:111-126 (test OA after epochs 1, 6, 11, ..., 496 and 500; the best-test-OA checkpoint is reloaded) | glt_net.py:242-246 | removed (D1, exception (i)) |
| `gpu_id`, `CUDA_VISIBLE_DEVICES` | not set; the device passed to `train_predict` is used | demo.py:19, 35 | glt_net.py:187, 224 | exception (iv) |
| `flag_test`, `training_mode` | `train`, `one_time`, i.e. the `train_1times` path that is reproduced | demo.py:28, 33, 97, 140-141 | - | executed default |

`smoke=True` changes only the number of epochs, to 2 (glt_net.py:70, 190). The StepLR step size stays 50, and the full test set is predicted. On CPU it also sets `torch.set_num_threads(2)` (glt_net.py:188-189). Neither applies to the 20 reported runs (`smoke: false` in every record).

`INFO['name']` is `GLT-Net`. `INFO` is stored in every run record (field `info`); its `notes` entry (glt_net.py:49-53) summarizes this configuration: the demo.py defaults (500 epochs, Adam at lr 5e-4, wd 0, StepLR(50, 0.9), batch 64, patches 8/16/24 with symmetric padding, cross-entropy plus reconstruction MSE), training on the seeds only, non-test min-max statistics, the last-epoch model and the `Tensor.cuda` redirect. The comment on `CFG['epoches']` (glt_net.py:58) cites the `# Muufl 200` annotation and states that the default 500 is used.

## Data mapping

| Protocol element | GLT-Net input |
|---|---|
| Labeled | `split.seeds_rc` and `split.seeds_y` (2 per class on MUUFL = 22; 5 per class on Trento = 30) are written into an (H, W) label map, the equivalent of the official `train_data` map (demo.py:54; glt_net.py:200-201). Patches are taken in `np.where(Label > 0)` order, exactly as in utils.py:81. |
| Unlabeled | **Not used.** The method is supervised, and `split.unl_rc` (42,928 pixels on MUUFL, 24,140 on Trento) is never read (`extra.unlabeled_pixels_used = 0`). |
| Test | `split.test_rc` (10,737 pixels on MUUFL, 6,044 on Trento), in row-major order (the same order as `np.where` on the official `test_data` map). Patches are sliced on the fly, and predictions are returned in `split.test_rc` order (asserted, glt_net.py:250). `split.test_y` is never read by the adapter; scoring is done by `common.score` after `train_predict` returns. The prediction loader carries a dummy target 0, needed only because `valid_epoch` computes a loss that is discarded. |
| Rasters | `split.hsi` (H, W, B) and `split.lidar` (H, W, C), as released: MUUFL 325 x 220 with 64 bands and 2 LiDAR rasters; Trento 166 x 600 with 63 bands and 1 LiDAR raster. GLT takes `l2` = number of LiDAR channels (demo.py:78-80). |
| Patch size and context | The native multi-scale 8 / 16 / 24 windows from the full rasters. Test pixels can appear inside patches as unlabeled context. |
| Normalization | per-band min-max, with min and max over `split.nontest_mask` (all pixels except test pixels), applied to the whole raster before padding |

## Deviations from the released code

| # | Deviation | Reason (policy exception) |
|---|---|---|
| D1 | The official script evaluates on the **test set** every 5 epochs, saves the model with the best test OA, and reloads it for the final result (demo.py:111-126; `test_freq=5`, demo.py:21). Here the model after epoch 500 predicts once, and there is no periodic test evaluation. | (i): no test-set model selection; the last-epoch model is evaluated. A side effect is that the global torch RNG stream differs from an official run with the same seed: every iteration of the official `test_loader` (`shuffle=True`) draws values from the global generator (the DataLoader base seed and the RandomSampler seed), and the same generator drives dropout and the training shuffle. The distribution of runs is unchanged. |
| D2 | The min-max statistics are computed over non-test pixels instead of the whole image (utils.py:64-69). | (i): statistics without test pixels. The formula is unchanged. As a result, test pixels can fall slightly outside [0, 1]. Over all 10 protocol splits, the test values after normalization lie in: MUUFL HSI [-0.0027, 1.0077] (the maximum on splits 16180 and 86753), MUUFL LiDAR [0, 1.8397] (the maximum on split 27182), Trento HSI [-0.0244, 0.9715] (both extremes on split 3407), Trento LiDAR [0, 0.8516]. On MUUFL split 31415, a fraction of 1.3e-5 of the HSI test values and 4.7e-5 of the LiDAR test values lie outside [0, 1]. These are raster values at test coordinates; no test labels were read. The official `train_patch` re-normalizes over the whole image every time it is called, so it cannot be called as is; its padding and slicing lines are reproduced verbatim in `_pad_symmetric` and `_train_patch` (glt_net.py:126-160). |
| D3 | `Tensor.cuda()` is redirected to `Tensor.to(device)` while the official functions run (`_cuda_calls_go_to`, glt_net.py:95-109; restored in a `finally` block). The official code calls it at utils.py:138-144 and 167-173, and at GLT_Net.py:193 (the SA_GDR output buffer). The model and the loss use `.to(device)` instead of `.cuda()` (demo.py:89, 91). | (iv): honors the `device` argument and allows CPU smoke tests without editing the official code. With `device='cuda'`, `.to('cuda')` is the same operation as `.cuda()`, so the GPU path executes the official code unchanged. The SA_GDR buffer is created with `torch.empty`, and every channel is overwritten in the loop at GLT_Net.py:194-204, so no uninitialized values remain. |
| D4 | The model seed is the protocol seed (2026, 1337 or 3407) instead of the default 0 (demo.py:20). | (i). The official code uses only torch's global RNG (initialization, dropout, DataLoader shuffle), and `setup_seed(seed)` seeds it, so the three MUUFL model seeds give different runs. |
| D5 | The data come from the protocol `Split` (`common.load_split`) instead of the hard-coded `.mat` paths (demo.py:42-55). demo.py has no Trento loader branch; Trento goes through the identical code path, and only the arrays and the class count differ. | (i). The official README lists Trento among the method's datasets (README.md:7). |
| D6 | Test patches are sliced on the fly (`_PatchesAt`, glt_net.py:163-183) instead of precomputed (which would take about 2.5 GB of host RAM on MUUFL). The test loader uses `shuffle=False` (official: `True`, demo.py:76). Prediction runs inside `torch.no_grad()`. | (i) and (iv): predictions must be returned in `split.test_rc` order, and memory is limited. None of these changes affects predictions, because in eval mode every pixel is predicted independently. Bit-identity of the patches is verified by `glt_net_check.py` and by an assertion on the seed pixels in every run (glt_net.py:210-213). |
| D7 | Per-epoch training metrics are printed for epoch 1 and every 50 epochs instead of every epoch. They are still computed on the seeds as in the official loop (demo.py:105-108). | Logging only; no effect on training. |
| D8 | `_minmax_nontest` asserts that no band is constant on the non-test pixels (glt_net.py:121). | No effect on any run: the official code would divide by zero and produce NaN, and the assertion fails loudly instead of silently changing the formula. It never triggers on the protocol data. |
| D9 | Software: torch 2.7.0+cu128 and einops 0.8.2 instead of the pinned torch 1.8.0+cu111 and einops 0.6.1 (requirements.txt:10, 1). | (iv): the RTX 5090 (sm_120) needs CUDA 12.8. The model uses only plain torch and einops operations. |

There is no change under exception (ii). With batch 64 and no `drop_last`, all 22 (MUUFL) or 30 (Trento) seeds form one batch per epoch, so 500 epochs give 500 Adam steps. With the 20-per-class splits that the official paths imply (`train_test/20/`, demo.py:45, 53), there would be about 4-5 steps per epoch. The schedule is defined in epochs, and the executed epoch count is kept.

## Values stated elsewhere and not followed

| Value | Where | Why it is not used |
|---|---|---|
| 200 epochs on MUUFL (which, through `epoches // 10`, would also mean a StepLR step of 20) | Inline comment `# Muufl 200`, demo.py:22 | A comment, not executed code. The policy uses the executed default of 500 on both datasets. |
| DiffGrad optimizer at lr 1e-3 | Inline comment `# diffGrad 1e-3`, demo.py:23; `torch_optimizer==0.3.0`, requirements.txt:11 | A comment and an unused dependency. The released code executes Adam at 5e-4 (demo.py:23, 93). |
| Per-dataset training settings in the paper | doi:10.1109/TGRS.2022.3216319, implementation-details section | Not checked: the paper is behind the IEEE Xplore paywall, and no open copy was found. Under the policy, a paper value would be documented here but not followed. |

## Verification (CPU)

**Parity check** (`OMP_NUM_THREADS=2 python -I electronics_revision/sota_networks/adapters/glt_net_check.py`). It covers 300 random test-pixel locations plus the four image corners, on both datasets, at patch sizes 8, 16 and 24. The adapter's patches are bit-identical to the official `utils.train_patch`, and the labels are identical. The on-the-fly test patches equal the precomputed ones, and the labeled pixel sits at index pw. The official GLT runs forward and backward on CPU (MUUFL logits (4, 11), Trento (4, 6)). The check prints "all checks passed".

**Equivalence with demo.py.** A literal transcription of demo.py `train_1times` was compared with `train_predict` over 5 epochs on Trento split 42. It used the official `train_patch`, GLT, Adam, StepLR, `train_epoch` and `valid_epoch`, without the periodic test evaluation and with whole-image normalization substituted into the adapter. The per-epoch losses and the predictions at 400 test locations were bit-identical.

**Smoke tests** (2 epochs, outputs in `electronics_revision/results/sota/networks_smoke/glt_net/`, not part of the reported results; same `code_sha256` as the reported runs):

```
OMP_NUM_THREADS=2 python -I electronics_revision/sota_networks/run_baselines.py --method glt_net --dataset MUUFL --split 31415 --seed 2026 --device cpu --smoke --force
Epoch: 001 | train_loss: 2.5829 | train_OA: 0.0909 | lr: 5.00e-04
Epoch: 002 | train_loss: 2.5319 | train_OA: 0.1364 | lr: 5.00e-04

OMP_NUM_THREADS=2 python -I electronics_revision/sota_networks/run_baselines.py --method glt_net --dataset Trento --split 42 --seed 2026 --device cpu --smoke --force
Epoch: 001 | train_loss: 1.9642 | train_OA: 0.2000 | lr: 5.00e-04
Epoch: 002 | train_loss: 1.9410 | train_OA: 0.1000 | lr: 5.00e-04
```

`train_OA` is the accuracy on the labeled seeds. MUUFL: 22 seeds, 42,928 unlabeled pixels (unused), 10,737 test pixels predicted; 25.8 s in total (training 0.4 s, prediction 23.9 s). Trento: 30 seeds, 24,140 unlabeled pixels (unused), 6,044 test pixels predicted; 16.1 s (training 0.6 s, prediction 13.8 s). These runs test only the plumbing.

**Learning check** (CPU; MUUFL split 31415, model seed 2026; the smoke code path with 100 epochs instead of 2; not part of the records). The training loss on the seeds fell 2.58 -> 2.19 -> 0.81 (epochs 1 / 50 / 100), and the seed accuracy reached 1.00 at epoch 100. The LR decayed to 4.5e-4 after epoch 50, as specified. The 10,737 test predictions covered all 11 classes. No test accuracy was computed.

## Runs and records

The 20 records are `electronics_revision/results/sota/networks/glt_net/{MUUFL_split{31415,27182,16180,57721,86753}_m{2026,1337,3407}, Trento_split{42,123,2021,3407,9999}_m2026}.json`. Every record holds `smoke: false`, `gpu: NVIDIA GeForce RTX 5090`, `torch: 2.7.0+cu128`, `cuda: 12.8`, `python: 3.13.12`, and, in `extra`, the following values, which are the same in all runs of a dataset:

| Field | MUUFL (15 runs) | Trento (5 runs) |
|---|---|---|
| `n_seeds` / `extra.n_train` | 22 | 30 |
| `n_unlabeled` (not used) | 42,928 | 24,140 |
| `n_test` | 10,737 | 6,044 |
| `extra.epochs` / `extra.optimizer_steps` | 500 / 500 | 500 / 500 |
| `extra.step_size` / `extra.lr_final` | 50 / 1.7434e-4 | 50 / 1.7434e-4 |
| `extra.n_params` | 458,276 | 453,748 |
| `extra.unlabeled_pixels_used` | 0 | 0 |
| `extra.final_train_OA_seeds` (accuracy on the labeled seeds after epoch 500) | 1.0 | 1.0 |
| `extra.torch_threads` | 24 | 24 |

**Code identity.** `code_sha256` is computed by `run_baselines.code_sha` as the SHA-256 over `common.py` followed by every `adapters/glt*.py` file in sorted order (`glt_net.py`, `glt_net_check.py`), each entered as file name, a NUL byte and the file bytes. All 20 records carry

```
code_sha256    12f9e1eb91bad7eaf5afa88dc8cddce3bfcf98a3f1ad7428b2bd900019e19a68
adapter_sha256 f5d350ea9bc10cfdc5ddef94e16aa6d9ee6157985f7fc385dc89c7bc2e249054
common_sha256  ed8502c67c3bf778766773d265915dc9f2107ccb77862365a1e2b1b498d66392
```

Recomputing `code_sha256` from the current files gives the same value. `run_baselines.is_current` keeps a finished run only if its stored `code_sha256` equals the current one; otherwise the run is moved to `networks_stale` and run again. No GLT-Net run with any other `code_sha256` exists.

**Run history.** The first two runs (MUUFL split 31415 and Trento split 42, model seed 2026) were produced as a timing pass with the same command and code as the other 18 (same `code_sha256`), and they are kept under the rule above. The run MUUFL split 57721 / model seed 3407 was interrupted once by a manual stop of the queue after epoch 250, before it wrote a record. The queue was restarted with the same code, and the run was started again from the beginning. The restarted run reproduced the training losses logged by the interrupted attempt at epochs 1, 50, 100, 150, 200 and 250 to all four printed decimals. Its record is the one from the complete restarted run.

## Runtime (measured; RTX 5090)

The `seconds` field of a record is the wall-clock time from the call of `train_predict` to the end of scoring. It excludes process start, imports and loading the split. `extra.seconds_data`, `extra.seconds_train` (500 epochs) and `extra.seconds_predict` are the parts measured inside the adapter; the remainder of about 1 s is model construction and scoring.

| Dataset | Runs | `seconds`: mean (min-max) | Sum | Training: mean (min-max) | Prediction: mean (min-max) |
|---|---|---|---|---|---|
| MUUFL | 15 | 43.8 s (36.8-52.6) | 656.5 s | 37.8 s (30.9-46.1) | 5.5 s (4.5-7.1) |
| Trento | 5 | 36.1 s (35.1-38.3) | 180.3 s | 32.8 s (31.3-34.1) | 2.6 s (2.5-2.7) |
| All | 20 | 41.8 s | 836.8 s = 13.9 min | | |

| Dataset | Split | Model seed | `seconds` | data | training | prediction |
|---|---|---|---|---|---|---|
| MUUFL | 31415 | 2026 | 36.8 | 0.1 | 30.9 | 4.5 |
| MUUFL | 31415 | 1337 | 42.8 | 0.1 | 35.5 | 5.4 |
| MUUFL | 31415 | 3407 | 40.5 | 0.1 | 35.5 | 4.9 |
| MUUFL | 27182 | 2026 | 45.9 | 0.1 | 39.5 | 6.3 |
| MUUFL | 27182 | 1337 | 49.5 | 0.2 | 42.2 | 7.1 |
| MUUFL | 27182 | 3407 | 52.6 | 0.2 | 46.1 | 6.2 |
| MUUFL | 16180 | 2026 | 46.9 | 0.2 | 41.4 | 5.2 |
| MUUFL | 16180 | 1337 | 43.2 | 0.2 | 37.7 | 5.3 |
| MUUFL | 16180 | 3407 | 48.3 | 0.2 | 41.0 | 7.1 |
| MUUFL | 57721 | 2026 | 48.0 | 0.2 | 42.4 | 5.5 |
| MUUFL | 57721 | 1337 | 41.9 | 0.2 | 36.3 | 5.4 |
| MUUFL | 57721 | 3407 | 42.3 | 0.1 | 35.7 | 5.2 |
| MUUFL | 86753 | 2026 | 40.2 | 0.1 | 35.0 | 5.0 |
| MUUFL | 86753 | 1337 | 38.9 | 0.1 | 33.9 | 4.8 |
| MUUFL | 86753 | 3407 | 38.7 | 0.1 | 34.0 | 4.5 |
| Trento | 42 | 2026 | 35.1 | 0.1 | 31.3 | 2.5 |
| Trento | 123 | 2026 | 38.3 | 0.2 | 34.1 | 2.7 |
| Trento | 2021 | 2026 | 35.1 | 0.1 | 32.3 | 2.7 |
| Trento | 3407 | 2026 | 35.8 | 0.1 | 33.1 | 2.6 |
| Trento | 9999 | 2026 | 36.0 | 0.1 | 33.2 | 2.6 |

All times are in seconds. GPU time is set by kernel-launch overhead, because the model is small (0.46 M parameters, one batch of 22-30 patches per epoch). A dispatcher-level count on CPU gives 7,164 ATen operations (3,772 non-view) per training step, dominated by the 64-iteration loop in SA_GDR (GLT_Net.py:194-204), and 2,241 (731 non-view) per inference batch of 64. Memory is small: well under 1 GB of GPU memory and about 60 MB of padded host rasters (MUUFL, three scales). On 2 CPU threads, one epoch takes about 0.23 s, and predicting the MUUFL test set takes 24-30 s.

## Remarks on the configuration

1. **Epoch count on MUUFL.** The executed default is 500 epochs (demo.py:22). The same line carries the comment `# Muufl 200`, which suggests that 200 epochs (and so a StepLR step of 20) may have been used on MUUFL for the published results. The argparse defaults also look like Houston settings (`--dataset default='Houston'`, `--num_classes default=15`, demo.py:26-27). Under the policy, the executed 500 epochs are used on both datasets, and the comment is not followed. The same policy is applied to every re-run method. Because the last-epoch model is evaluated, 500 versus 200 epochs (and the LR reached at the end) can change the MUUFL numbers.
2. **Optimizer and learning rate.** The comment `# diffGrad 1e-3` (demo.py:23) and the `torch_optimizer` pin (requirements.txt:11) point to an alternative: DiffGrad at lr 1e-3. Some published results may have used it. The released code executes Adam at 5e-4 (demo.py:93), and that is what runs here.
3. **Context size.** The patch sizes are even, as in the official code, so the labeled pixel is one pixel off the geometric centre. The largest window, 24 x 24, gives far more context than the 9 x 9 (MUUFL) or 7 x 7 (Trento) patches of PGPL. This is the method's own design: the sizes of the Linear embeddings depend on `(patch_size // 2) * k` (GLT_Net.py:326-328).
4. **Test pixels in the reconstruction targets.** The reconstruction loss rebuilds the full input patches of the labeled seeds. Across the protocol splits, 1,524-1,696 of the 10,737 MUUFL test pixels (1,602 on split 31415) and 1,630-1,824 of the 6,044 Trento test pixels (1,706 on split 42) lie inside some seed's 24 x 24 window. Their spectra enter the unsupervised MSE target, but their labels are never used, and no test pixel is a training instance. This is the same exposure as test pixels appearing as patch context in any patch-based method, which the protocol allows.
5. **Classifier as coded.** `x_cls` adds the MLP logits to the *softmax probabilities* of the CNN head and feeds the sum to `CrossEntropyLoss` (GLT_Net.py:171, 384; utils.py:148). The softmax is written explicitly in `CNN_Classifier.forward`, so this is not treated as a defect under exception (iii), and it is kept exactly as coded.
6. **Unused modules.** The `Transformer.skipcat` convolutions are created but never used in `forward` (GLT_Net.py:298-300, 302-307). They count in the parameter number and receive no gradient. Nothing in the code shows an intended use (there is no mode switch), so they are kept.
7. **Published numbers.** The README results (MUUFL OA 85.23, Trento OA 99.27; README.md:18-19) come from best-test-checkpoint selection (demo.py:111-126), with what appear to be 20 labels per class (`train_test/20/train_test_gt_1.mat`, demo.py:45, 53). They are not comparable to these runs.
8. **MUUFL LiDAR.** The official code reads `lidar_DEM.mat['lidar']` (demo.py:50, 52), whose channel count is not documented. The protocol provides 2 LiDAR rasters, which GLT handles through `l2` (demo.py:78-80). Because of D2, some MUUFL LiDAR test values exceed 1, up to 1.84 on split 27182.
9. **Reproducibility on GPU.** `cudnn.deterministic=True` is set, as in the official code. `torch.use_deterministic_algorithms` is not set (also as in the official code). The backward pass of `nn.AdaptiveAvgPool2d` in `CNN_Classifier` (GLT_Net.py:161) is documented by torch as nondeterministic on CUDA, so GPU reruns of the same seed may differ in the last bits. The nearest-mode `nn.Upsample` layers in `CNN_Decoder` (GLT_Net.py:118-136) are not on torch's list of nondeterministic operations. In the one repeated run (MUUFL split 57721, model seed 3407; see "Run history"), the logged losses agreed to four decimals through epoch 250. Seed-to-seed and split-to-split variation is far larger than this effect.
10. **Shuffling.** With a single batch per epoch, the training shuffle only permutes rows inside the batch. It is kept as in the official code.
