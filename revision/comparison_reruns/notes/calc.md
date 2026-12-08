# CALC (listed as "CACL" in the PGPL paper): re-run notes

This file documents how CALC was re-run under the few-shot protocol of Table 9, panel (a), of the manuscript (configuration name `calc`, listed in `run_queue.ORDER`). It covers the paper and code used, the configuration, every deviation from the released code with official file:line references, the verification of the port, and label-free facts about the 20 runs.

Paths are relative to the repository root.

| | |
|---|---|
| Per-run records | `electronics_revision/results/sota/networks/calc/<dataset>_split<split>_m<seed>.json` (20 files: MUUFL 5 splits x 3 model seeds, Trento 5 splits x 1 model seed) |
| Harness | `electronics_revision/sota_networks/common.py`, `run_baselines.py`, `run_queue.py`, `summarize.py` |
| Adapter | `electronics_revision/sota_networks/adapters/calc.py`, with the verification script `adapters/calc_equivalence_check.py` (the runner never imports it). **Not redistributed** (see below). |
| Official code | https://github.com/Ding-Kexin/IF_CALC at commit `5edb97aa9e7ad17cc3167efdee4ca01b7978e29b`. **Not redistributed**; the adapter expects a clone at `electronics_revision/sota_networks/third_party/calc`. |

**Availability of the adapter.** The official repository has no license (section 1), and the adapter contains code transcribed from it: the training step, the head weighting and the weighted prediction of `CALC.train_network` (section 2, D3). The adapter and its verification script are therefore not included in this repository; they are available from the author on request. The official code must be obtained from the original repository at the commit above. Each run record identifies the exact code that produced it:
* `code_sha256` = `8d904b8f18d3ed9c0996086c3a31b6fc1422be16471213ec2c7ab8a49561cd3d`. This is the hash over `common.py` and every `adapters/calc*.py` file (`run_baselines.code_sha`). All 20 records carry this value.
* `adapter_sha256` = `6166e2515f5ba8214b24d39a14029754dfc03cd34d93e04b5e9c4938d91d9889` (`adapters/calc.py`). All adapter line numbers in this file (`calc.py:N`) refer to this version.
* `common_sha256` = `ed8502c67c3bf778766773d265915dc9f2107ccb77862365a1e2b1b498d66392`.
* `extra.official_sha256`: the SHA-256 of the official `CALC.py`, `utils.py` and `demo.py` (section 2).

`INFO['name'] = 'CALC'`. `INFO['notes']` (copied into every record as `info.notes`) summarises the configuration in section 3.

## 0. Policy

**Policy of this comparison.** Every method runs with the hyperparameters that its *released code actually executes by default* (argparse defaults and literal values in the training script), not values from code comments or from the paper. Where a comment or the paper states another value, that value is documented (section 4) and is not followed. The only exceptions are:
1. **(i) Protocol requirements.** The labeled training pixels are the seeds of the split. The unlabeled pixels are `split.unl_rc`, and the test pixels are `split.test_rc`. No statistic is computed over test pixels. There is no model selection based on test pixels or labels, and the model after the last epoch is evaluated.
2. **(ii) Impossible defaults.** A default that cannot be executed with 2 or 5 labeled pixels per class gets the minimal change.
3. **(iii) Defects.** A defect of the released code that makes a component behave against its evident intent is corrected and documented as such.
4. **(iv) Framework semantics.** Changes needed to execute a port faithfully.

For CALC, every hyperparameter in section 3 is an argparse default of `demo.py` or a literal of `CALC.py` / `utils.py`. The adapter uses exceptions (i) and (iv) only. No (ii) change is needed: batch 64 with 22 or 30 seeds still works (D8). No (iii) change is made: section 11, items 4-5, explains why the two official quirks do not qualify.

**No setting depends on test scores.** Every setting in this file was fixed before any CALC test score was examined. The adapter code did not change afterwards: all 20 run records carry the same `code_sha256`. The CPU smoke runs (section 9) train for 2 epochs and only show that the code path runs. No setting was chosen from them.

## 1. Paper and code

| | |
|---|---|
| Paper | T. Lu, K. Ding, W. Fu, S. Li, A. Guo, "Coupled adversarial learning for fusion classification of hyperspectral and LiDAR data", *Information Fusion* 93 (2023) 118-131, doi:10.1016/j.inffus.2022.12.020 |
| Code | https://github.com/Ding-Kexin/IF_CALC |
| Commit | `5edb97aa9e7ad17cc3167efdee4ca01b7978e29b` (2024-07-15, "Update index_2_data.py"), used read-only and unmodified |
| License | None. The repository has no LICENSE file at this commit, and GitHub shows no license, so all rights are reserved by default. The official code is imported at runtime from a local clone and is not redistributed. |
| Framework | PyTorch. `Model/requirements.txt` pins torch 1.8.0+cu111 and numpy 1.21.6. The runs used torch 2.7.0+cu128 and numpy 2.4.3. No compiled extensions. |

Page references `p.N/M` below are PDF page / printed page of the CALC paper.

### Evidence that IF_CALC is the official code of the Information Fusion 2023 paper
* **Title.** `README.md:2` says that the repository "contains the implementations for **Coupled Adversarial Learning for Fusion Classification of Hyperspectral and LiDAR Data**". It links the ScienceDirect PDF `S156625352200269X`.
* **Citation.** `README.md:26-36` gives the BibTeX entry `LU2023118`: *Information Fusion* vol. 93, pp. 118-131, 2023, doi 10.1016/j.inffus.2022.12.020, authors Ting Lu, Kexin Ding, Wei Fu, Shutao Li and Anjing Guo. These are the authors, in the same order, of the reference that the manuscript cites for this method.
* **Owner and date.** The repository owner, Ding-Kexin, is the paper's second author. `Model/CALC.py:3` gives `@AUTHOR :DingKexin` and is dated 2022/9/8, before the paper's DOI (2022.12.020). `README.md:40` names Kexin Ding as the contact.
* **Reported results.** `README.md:17-21` reports OA/AA/kappa of 82.90 / 79.65 / 77.89 on MUUFL, 99.36 / 98.52 / 99.14 on Trento and 94.77 / 95.36 / 94.34 on Houston. The OA values are those reported in the paper (p.9/126, p.10/127).
* **Training settings.** The paper's training settings (p.6/123: Adam, lr 0.001, batch 64, patch 16 x 16, 250 epochs) and its adversarial weight (p.7/124: 0.01) are the values the code executes (section 3).
* **Label budget.** The default budget in `Model/index_2_data.py:25-27` is 20 labels per class over 10 random splits. This matches the paper's protocol (p.8/125).
* **Earlier name.** The image link at `README.md:4` points to `github.com/Ding-Kexin/CALC`, an earlier name of the same repository.

### The "CACL" name
The PGPL paper (Zhang et al., IEEE Transactions on Image Processing, 2026) calls this method "CACL [38]" in its Tables VII-IX (p.12) and "CALC" in its Fig. 6 (p.10). Its reference [38] is the Information Fusion 2023 paper above, which the manuscript also cites for this method.

The repository linked in the PGPL footnote for CACL, `github.com/Ding-Kexin/IEEE_TCSVT_CACL`, implements a different paper: K. Ding, T. Lu, W. Fu, L. Fang, "Cross-Scene Hyperspectral Image Classification With Consistency-Aware Customized Learning", IEEE TCSVT 2024 (its `README.md:1-20`, inspected at commit `fa8fa4512886655fb63e937900abbc5c1feb3fba`). That method is unsupervised cross-scene adaptation, and nothing from it is used here.

The method is therefore re-run from IF_CALC, the code of the cited paper. In Table 9 of the manuscript, panel (a) lists the re-run under the name CALC. Panel (b) reproduces the values reported in the PGPL paper and keeps that paper's label, CACL. Both rows cite Lu et al. (2023).

## 2. Official files used

| File | SHA-256 | Use |
|---|---|---|
| `Model/CALC.py` | `470663f7ef2eca46728857c54e81791338cb27270393d0297852e0310e79eb1a` | **Imported** with `importlib` under a unique module name, with bytecode writing disabled so that the clone stays unmodified (`calc.py:85-101`). `Network` (= `Encoder` + `Decoder` + `Classifier`), `Discriminator_H`, `Discriminator_L` and `SpatialAttention` are used unmodified. Three parts of `train_network` are transcribed statement by statement (D3): the training step (lines 357-385), the per-class head weighting (388-428) and the weighted prediction (477-498). |
| `Model/utils.py` | `6915179261a9681e2a580aa1fb7339aad3935a529acf8d771689b46bcfcf4f7e` | **Imported**. Only `train_2_patch_label2` is called, and only inside the diagnostic `patch_check` (section 7), whose output never reaches the model. `common.set_seed` reproduces `setup_seed` (lines 38-42). |
| `Model/demo.py` | `f78a934b66dd9468eb0fdd8caaab1138e6247142259dfaaa62940b8110dc48b5` | Read only. It cannot be imported: it parses arguments at import, hard-codes Linux paths and has no Trento branch. Section 3 runs its argparse defaults and driver logic. |
| `Model/gen_classmap.py`, `Model/index_2_data.py`, `Model/requirements.txt`, `README.md` | (n/a) | Read only (sections 1 and 4). |

The SHA-256 values of `CALC.py`, `utils.py` and `demo.py` are written into every run record (`extra.official_sha256`). All 20 records carry the values above.

## 3. Configuration that was run (`calc`, smoke=False)

Policy column: **code** = argparse default or literal executed by the released code; **(i)** = protocol; **(iv)** = framework semantics.

| Item | Value used | Official source (executed) | Adapter | Policy |
|---|---|---|---|---|
| Patch (window) size | 16 x 16 | `demo.py:21` (`--patch_size` default 16) | `calc.py:66` | code |
| Pad width | floor(16/2) = 8 | `demo.py:55-56` | `calc.py:257` | code |
| Padding mode | numpy `symmetric`, per band | `utils.py:61-68` | `calc.py:71,105-107` (`common.pad_cube`, the same `np.pad` on all bands at once) | code |
| Window geometry | `x_pad[r:r+16, c:c+16]` = rows r-8..r+7, cols c-8..c+7; the labeled pixel is at index (8, 8) (even window, off-centre) | `utils.py:80-88` | `calc.py:110-117` | code |
| Layout | (N, bands, 16, 16) float32 | `utils.py:76-77,84,87` | `calc.py:113-116` | code |
| Normalization | per-band min-max to [0, 1], HSI and LiDAR separately; **statistics over `split.nontest_mask`** | `utils.py:49-54` (whole image) | `calc.py:268-271` | code + (i), D2 |
| Labels | 0-based (`y - 1`); prediction + 1 for the harness | `utils.py:93-94,99-100` | `calc.py:278,291` | code |
| Training order | row-major (`np.where(map > 0)`), then shuffled by the loader | `utils.py:74` | `calc.py:120-122,274-275` | code |
| Epochs | 250 | `demo.py:15` (`--epoches` default 250) | `calc.py:67,258` | code |
| Batch / loader | 64, `shuffle=True`, `drop_last=False`, `num_workers=0` (defaults) | `demo.py:20,59-60` | `calc.py:69-70,279-280` | code |
| Optimizers | three `Adam(lr=1e-3)` (cnn, dis_H, dis_L); default betas (0.9, 0.999), eps 1e-8, no weight decay | `demo.py:16`; `CALC.py:348-350` | `calc.py:68,158-160` | code |
| LR schedule | none | `CALC.py:341-475` | (none) | code |
| Generator loss | `CE(cx1, y) + MSE(cx1, cx2) + MSE(cx1, cx3) + 0.01 * a_loss`, `a_loss = 0.5*mean(1 - D_H(rec_H)) + 0.5*mean(1 - D_L(rec_L))`; `cx*` are softmax outputs, so the CE is applied to probabilities | `CALC.py:192,198,204,351-352,379-381` | `calc.py:72,161-162,188-190` | code |
| Discriminator losses | `1 - mean D(real) + mean D(rec)`, separately for D_H and D_L | `CALC.py:364-377` | `calc.py:173-186` | code |
| Update order | zero_grad D_H, then backward d_loss1 (retain_graph); zero_grad D_L, then backward d_loss2 (retain_graph); zero_grad cnn, then backward g_loss; then step D_H, D_L, cnn. Adversarial gradients are not detached. | `CALC.py:364-385` | `calc.py:173-194` | code |
| `zero_grad` semantics | `set_to_none=False` (torch 1.8 behaviour; numerically identical here) | `CALC.py:364,371,378` | `calc.py:173,180,187` | (iv) |
| Device | `.to(device)` in place of `.cuda()` | `CALC.py:345-347,360-362` | `calc.py:149-151,166-168` | (iv) |
| Architecture | **Encoder:** conv3x3-BN-ReLU-pool per modality (32 ch), then a shared conv 64 + pool and a shared conv 128 + pool, with learnable fusion `xishu1 = xishu2 = 0.5`. **Decoder:** nearest Upsample x2 + conv three times, with separate HSI/LiDAR last stages and sigmoid outputs. **Classifier:** 3 heads (1x1 convs, GAP, softmax). **Discriminators:** spatial attention, 6 convs, GAP, `Linear(128, Classes)`, sigmoid. PyTorch default initialization. | `CALC.py:11-336` | imported unchanged | code |
| Model construction order | Network, Discriminator_H, Discriminator_L (same RNG draws) | `CALC.py:342-344` | `calc.py:144-152` | code |
| Head weights | per class: `w_k = right_k / (right_1 + right_2 + right_3 + 1e-5)` from the three heads' predictions on the labeled seeds (eval mode) | `CALC.py:388-428` | `calc.py:211-232,286` | code |
| Prediction | `argmax(w2*cx3 + w1*cx2 + w0*cx1)`, chunks of 100, eval mode, `no_grad` | `CALC.py:430-452,477-498` | `calc.py:76,235-247,287-291` | code (+ (iv) `no_grad`) |
| Model selection | model after the last epoch (epoch 250) | `CALC.py:387-475` select the best **test** accuracy | `calc.py:196-198,285-286` | (i), D1 |
| Seed | protocol model seed (MUUFL 2026/1337/3407, Trento 2026) via `common.set_seed` (torch, cuda, numpy, python `random`, `cudnn.deterministic=True`, `cudnn.benchmark=False`); model initialization and loader shuffle use the global torch RNG | `demo.py:14,85` (default 1); `utils.py:38-42` | `calc.py:264` | (i), D4 |
| Number of classes | `split.n_classes` (11 MUUFL, 6 Trento) | `demo.py:18` (choices 11/6/15, default 15 = Houston) | `calc.py:272` | (i), data |
| LiDAR | MUUFL 2 rasters (l2 = 2), Trento 1 raster (l2 = 1) | `demo.py:47`; `gen_classmap.py:25-26` (MUUFL LiDAR read as multi-band) | `calc.py:272` | data |
| Precision on GPU | PyTorch defaults, not changed: cuDNN convolutions may use TF32 (`cudnn.allow_tf32=True`); matmuls are FP32 (`cuda.matmul.allow_tf32=False`) | (torch defaults) | (none) | (iv), section 11 item 12 |
| Unlabeled pixels | none (CALC is supervised) | `demo.py:57` (labeled map only) | `calc.py:298` (`unlabeled_used=0`) | code |
| Smoke (`smoke=True`) only | 2 epochs; `torch.set_num_threads(2)` on CPU; all test pixels are still predicted | (n/a) | `calc.py:78,253-254,258` | (n/a) |

## 4. Paper and comment values that differ from the executed code (not followed)

Under the policy, the executed code is followed in every case below.

| Item | Released code executes (followed) | Comment or paper states (not followed) | Effect |
|---|---|---|---|
| Optimizer | `torch.optim.Adam` (`CALC.py:348-350`); the paper also says Adam (p.6/123) | Comment `# diffGrad 1e-3` on the lr line (`demo.py:16`) | None. The lr is the same, and diffGrad is never used. |
| Encoder fusion coefficients | two independent **learnable** parameters `xishu1`, `xishu2`, both initialised at 0.5 and trained by Adam (`CALC.py:72-73,78,81,84`) | Paper Eq. (2) (p.4/121): fixed lambda = 0.5 and 1 - lambda | The coefficients start at the paper's value and then drift independently. |
| Head (decision-fusion) weights | per-class weight vectors w0/w1/w2 from per-class correct counts on the training seeds (`CALC.py:404-424`) | Paper p.5/122: three scalar weights, the normalized overall accuracies of the three heads | Per-class weights can zero out a class (section 11, item 5). |
| Adversarial loss | sigmoid-bounded discriminator outputs averaged over `Classes` units (`CALC.py:248,261-262,305,318-319`); each discriminator minimises its own `1 - mean D(real) + mean D(rec)` with weight 1 (`CALC.py:364-377`); generator term `0.5*mean(1-D_H) + 0.5*mean(1-D_L)` (`CALC.py:380`) | Paper Eqs. (5), (10), (11) (p.5/122, p.6/123): "a GAN loss based on the Wasserstein distance", with lambda / (1 - lambda) weighting of the HSI and LiDAR terms for the discriminators as well | The code has no Lipschitz constraint and no lambda factor on the discriminator losses. Under Adam, a constant loss factor has almost no effect. |
| Discriminator-loss constant | `d_loss2 = 1 - real + fake` (`CALC.py:376`) | Comment `# -1 - real + fake` on the same line | None. A constant has no gradient. |
| Commented-out layers | not executed | `nn.Dropout(0.5)` (`CALC.py:61,69`); `BatchNorm2d` before the decoder's sigmoid (`CALC.py:111,118`, comment "qudiao" = removed); `Linear` heads (`CALC.py:177-179`) | None. There is no dropout and no extra BN in the run. |
| Unused classifier coefficients | `coefficient1-3 = 0.31/0.33/0.36` are parameters that `forward` never uses (`CALC.py:180-182`) | Commented alternative values 0.14/0.29/0.57 (`CALC.py:183-185`) | None. |
| `gen_classmap.py` literals | not a training script: it loads a saved checkpoint (`gen_classmap.py:70`) and maps the scene with head 1 only (`:107`; the weighted fusion is commented out at `:108-109`) | `patchsize 16`, `batchsize 64` ("the best is 64"), `TrainNum 300`, `EPOCH 250`, `LR 0.001` (`:17-21`) | None. The values agree with `demo.py`, and `TrainNum` is unused. `train_network` is followed, since it is the code path that produces the reported OA/AA/kappa. |

The paper and the code agree on Adam, lr 0.001, batch 64, patch 16 x 16 and 250 epochs (p.6/123), and on the 0.01 adversarial weight (p.7/124). They also agree on the 0.5 fusion value (p.4/121), which the code uses as the initial value.

## 5. Data mapping

| | |
|---|---|
| Labeled training instances | `split.seeds_rc` / `split.seeds_y` only: 22 on MUUFL (2/class), 30 on Trento (5/class) |
| Unlabeled pixels | None. CALC is supervised: the official code trains on the labeled map only, and the paper lists semi-supervised learning as future work (p.13/130). `split.unl_rc` is never read. The records give its size (`n_unlabeled`: 42,928 MUUFL, 24,140 Trento) and `extra.unlabeled_used = 0`. |
| Test pixels | `split.test_rc` in the harness order (10,737 MUUFL, 6,044 Trento), predicted once after training in chunks of 100. The adapter never reads `split.test_y`. |
| Patches | 16 x 16 windows cut from the full normalized rasters after symmetric padding. Neighbouring test or unlabeled pixels may appear as spectral context, as in the main comparison, but their labels never do. |
| Normalization statistics | per-band min/max over `split.nontest_mask`: every pixel except the test pixels, background included (D2) |
| Iterations | There are fewer than 64 seeds, so each epoch is one full-batch step: 250 optimizer steps in total (`extra.optimizer_steps = 250` in every record). With 20 labels per class, the official runs take 4 steps/epoch on MUUFL (220 seeds, 1000 steps), 2 on Trento (120 seeds, 500 steps) and 5 on Houston (300 seeds, 1250 steps). The epoch count stays at the executed default (policy). |
| Runs | MUUFL: 5 splits (31415, 27182, 16180, 57721, 86753) x 3 model seeds = 15; Trento: 5 splits (42, 123, 2021, 3407, 9999) x 1 seed = 5; total 20 |

## 6. Deviations from the official code

* **D1. No best-test checkpoint; the model after the last epoch is evaluated (policy (i)).**
  * **Official behaviour.** `train_network` evaluates on the test set whenever the within-epoch batch index satisfies `step % 50 == 0` (`CALC.py:387`). That is after the first batch of every epoch, and after every 50th batch in larger sets. It saves `CALC_Trento.pkl` whenever the test accuracy improves (`:463-468`). At the end it reloads that checkpoint together with the head weights of that evaluation (`:471-475`). All of this is removed.
  * **Same end point.** With one batch per epoch, the official code evaluates after every epoch, so its last evaluation point is exactly the end of training. The model and head weights used here are what the official code computes at that point. Each run records `extra.last_epoch_is_official_last_eval_point`, which is true in all 20 records.
  * **No effect on training.** The in-loop evaluation runs in eval mode and changes no parameters, BN buffers or RNG state. The equivalence check (section 8) shows that removing it leaves the trained parameters bit-identical.
  * **Selection is active.** In that check, the official evaluation set is the labeled seeds tiled to at least 100 rows. Over 250 epochs, the official checkpoint was saved 17 times on MUUFL 31415/2026 and 16 times on Trento 42/2026, each time the evaluated accuracy improved. The official selection rule therefore chooses among epochs rather than defaulting to the last one.
* **D2. Normalization statistics exclude test pixels (policy (i)).** The formula is the same per-band min-max as `utils.py:49-54`, with min/max over `nontest_mask` instead of the whole image. The size of the change was computed from raster values and test coordinates only, with no labels and no scores:
  * **HSI.** The range ratio (whole image / non-test) is at most 1.0077 on MUUFL and 1.0244 on Trento. Over all ten splits, test-pixel values lie in [-0.0244, 1.0077].
  * **Trento LiDAR.** Unchanged in all five splits (ratio 1.0000).
  * **MUUFL LiDAR raster 1.** Unchanged except in split 57721 (ratio 1.0147; test values up to 1.0147).
  * **MUUFL LiDAR raster 2.** The whole-image maximum (3215.63) lies on a test pixel in splits 31415 and 86753 (non-test max 2069.99, ratio 1.5535) and in split 27182 (non-test max 1747.88, ratio 1.8397). The minimum is not a test pixel. In those three splits the whole raster, including every training patch, is therefore scaled **1.55-1.84x** relative to the official whole-image normalization. Test-pixel values then reach 1.5535 or 1.8397. In splits 16180 and 57721, raster 2 is unchanged, so the input scale of this raster depends on the split.
  * **Constant bands.** No band is constant over the non-test pixels in any split. The guard in `common.minmax_per_band` for a zero range is never used.

  The protocol requires this change. Section 11, item 11, covers what the network sees.
* **D3. The training loop is transcribed, not called (policy (iv)).**
  * **Why.** `train_network` cannot be called, because of D1 and because it hard-codes `.cuda()` (`CALC.py:345-347,360-362,390-392,426-428,435-436,446-447,482-483,493-494`).
  * **Training step.** Lines 357-385 are reproduced one statement per line in the adapter's `train` (`calc.py:155-208`), with `.cuda()` replaced by `.to(device)`. `zero_grad(set_to_none=False)` reproduces the torch 1.8 semantics the code was written for. torch 2.x defaults to `set_to_none=True`, and the check shows that both give identical results.
  * **Prediction.** The network is called once per chunk instead of three times (`cnn(...)[4]`, `[3]`, `[2]`), under `torch.no_grad()`. In eval mode the three calls return identical tensors. The summation order `w2*cx3 + w1*cx2 + w0*cx1` is kept.
* **D4. Seeds (policy (i)).** The protocol model seed replaces the default `--seed 1`. It seeds torch, cuda, numpy and python `random`. The official code has no other internal RNG: there is no dropout, and the shuffle uses the global torch generator. Seeds 2026 and 1337 give different runs.
* **D5. Data input (policy (i)).** The harness rasters replace the official `.mat` loaders. `demo.py` has no Trento branch, although Trento is an argparse choice and the README reports Trento results. Trento therefore goes through the same code path with a one-band LiDAR (handled as `demo.py:47` handles a one-band LiDAR) and 6 classes.
* **D6. Memory only.** Test patches are extracted in chunks of 100 instead of building the full (N_test, B, 16, 16) tensor up front. The values are identical.
* **D7. Environment (policy (iv)).** The runs used torch 2.7.0 instead of 1.8.0 and numpy 2.4.3 instead of 1.21.6. No code changes were needed. GPU precision defaults are those of torch 2.7 (section 11, item 12).
* **D8. No change needed for 2 or 5 labels per class (no policy (ii) change).** The batch size of 64 exceeds the 22 / 30 seeds. The official loader keeps `drop_last=False`, so every epoch is one batch with all seeds. BatchNorm in train mode works with 22 / 30 samples.

## 7. `patch_check`: a diagnostic that never feeds training

`calc.py:125-140,266` calls the official `utils.train_2_patch_label2` in every run. The function receives **copies** of the rasters (`split.hsi.copy()`, `split.lidar.copy()`) and the seed map. As in the official code, it normalizes with **whole-image** min/max statistics, test pixels included. `patch_check` then compares its output with the adapter's own extraction, given the same whole-image statistics (`common.minmax_per_band` without a mask, which returns a new array). The comparison covers shapes, values, order and labels. Data flow:

* **Output.** The only thing `patch_check` returns is a dict of four scalars (`shape_equal`, `max_abs_diff_hsi`, `max_abs_diff_lidar`, `labels_equal`), stored in `extra['patch_check']`. All arrays computed inside it, including the whole-image statistics, are local and discarded.
* **Training data.** The training and test patches come from a separate computation, with statistics over `nontest_mask` (`calc.py:268-271`).
* **Test pixels.** It reads test-pixel **values** for the whole-image min/max, never labels. `test_y` and `unl_rc` are not touched.
* **RNG.** It uses none.

**Isolation check (CPU, smoke setting, MUUFL 31415/2026 and Trento 42/2026).** A separate one-off script (not included) made `split.hsi` and `split.lidar` read-only and replaced `split.test_y` and `split.unl_rc` with objects that raise on any access. Under those conditions:
* Running with `patch_check` replaced by a stub that touches nothing gives identical predictions (10,737 / 6,044 pixels), loss history, head weights, seed accuracies and shapes.
* The torch, numpy and python `random` states are identical before and after a `patch_check` call.
* The rasters are unchanged, and no forbidden access occurred.

A second, independently written check also found identical predictions with `test_y` and `unl_rc` made inaccessible.

In all 20 run records, `patch_check` reports exact equality: shape_equal true, max abs diff 0.0 for HSI and LiDAR, labels_equal true.

## 8. Verification against the official `train_network`

`adapters/calc_equivalence_check.py` runs the **unmodified official** `CALC.train_network` on CPU, with three hooks only:
* `Tensor.cuda` / `Module.cuda` are no-ops.
* In a separate copy of the module, `torch.save` / `torch.load` keep the state in memory, and `load` returns the current (last-epoch) state.
* `Network.__init__` is wrapped to remember the instance. The official `__init__` runs unchanged.

It then runs the adapter's `train` from the same seed on the same seed patches and compares every parameter and BN buffer. With E = 1 it also compares the final weighted predictions.

Both loops receive identical inputs: the seed patches of the official extraction, with whole-image statistics. The official function's two "test" arguments receive these seed patches tiled to at least 100 rows, because its chunked evaluation needs 100 rows. No test pixel is used as a training or evaluation instance, and no test label is read.

Commands (repository root; the script belongs to the adapter package, which is available on request):
```
OMP_NUM_THREADS=2 python -I electronics_revision/sota_networks/adapters/calc_equivalence_check.py --dataset MUUFL --split 31415 --seed 2026 --epochs 3
MUUFL split 31415 seed 2026 E=1: tensors differing 0/99 (max abs diff 0); ... final predictions identical: True (132 rows)
MUUFL split 31415 seed 2026 E=3: tensors differing 0/99 (max abs diff 0); ...
EQUIVALENT

... --dataset MUUFL --split 31415 --seed 1337 --epochs 20
MUUFL split 31415 seed 1337 E=1: tensors differing 0/99 (max abs diff 0); ... final predictions identical: True (132 rows)
MUUFL split 31415 seed 1337 E=20: tensors differing 0/99 (max abs diff 0); official checkpoint saves 3; official 6.3s, adapter 2.8s
EQUIVALENT

... --dataset Trento --split 42 --seed 2026 --epochs 20
Trento split 42 seed 2026 E=1: tensors differing 0/99 (max abs diff 0); ... final predictions identical: True (150 rows)
Trento split 42 seed 2026 E=20: tensors differing 0/99 (max abs diff 0); official checkpoint saves 2; official 8.2s, adapter 3.2s
EQUIVALENT
```
Over the full official schedule (250 epochs, seeds only):
```
... --dataset MUUFL --split 31415 --seed 2026 --epochs 250
MUUFL split 31415 seed 2026 E=250: tensors differing 0/99 (max abs diff 0); official checkpoint saves 17; official 78.2s, adapter 35.0s;
  shapes {'input': [64, 16, 16], 'encoder_hw': [8, 4, 2], 'decoder_H': [64, 16, 16], 'decoder_L': [2, 16, 16]};
  adapter seed accuracy of the 3 heads [1.0, 0.9091, 0.9091], classes with all-zero head weights []
EQUIVALENT
... --dataset Trento --split 42 --seed 2026 --epochs 250
Trento split 42 seed 2026 E=250: tensors differing 0/99 (max abs diff 0); official checkpoint saves 16; official 103.8s, adapter 43.7s;
  shapes {'input': [63, 16, 16], 'encoder_hw': [8, 4, 2], 'decoder_H': [63, 16, 16], 'decoder_L': [1, 16, 16]};
  adapter seed accuracy of the 3 heads [1.0, 1.0, 1.0], classes with all-zero head weights []
EQUIVALENT
```
The check was also run on two further pairs, MUUFL 27182/3407 and Trento 9999/2026, with E = 1 and 5. Both gave EQUIVALENT: 0/99 tensors differ, and the final predictions are identical.

Further checks:
* **Window geometry.** It was checked against a direct symmetric-reflection definition, including at the image corners.
* **Parameter counts.** Counted from the official classes, `Network` has 238,296 parameters on MUUFL and 236,807 on Trento.
* **Patch size.** The encoder and decoder work at the native patch size: 16 -> 8 -> 4 -> 2 -> 4 -> 8 -> 16. The reconstruction therefore has the size of the patch that the discriminators compare it with, and the adapter asserts this at every step (`calc.py:171`).

## 9. Smoke tests (CPU, 2 threads; outputs in `electronics_revision/results/sota/networks_smoke/calc`, not reported)

Run on 8 Dec 2026 with the code of the reported runs (`code_sha256` 8d904b8f18d3...), from the repository root (the adapter package is required):
```
OMP_NUM_THREADS=2 python -I electronics_revision/sota_networks/run_baselines.py --method calc --dataset MUUFL --split 31415 --seed 2026 --device cpu --smoke --force
OMP_NUM_THREADS=2 python -I electronics_revision/sota_networks/run_baselines.py --method calc --dataset Trento --split 42 --seed 2026 --device cpu --smoke --force
```
The runs took 7.6 s (MUUFL) and 5.9 s (Trento). They train for 2 epochs (2 optimizer steps), so the network still predicts a single class. They only show that the code path runs end to end: all 10,737 MUUFL and 6,044 Trento test pixels were predicted. The recorded `extra` values:
* `n_train` 22 / 30, `steps_per_epoch` 1, `optimizer_steps` 2.
* `shapes`: input [64,16,16] / [63,16,16], encoder_hw [8,4,2], decoder_L [2,16,16] / [1,16,16].
* `patch_check`: shape_equal true, max_abs_diff 0.0 / 0.0, labels_equal true.
* `unlabeled_used` 0, `last_epoch_is_official_last_eval_point` true.

After 2 epochs, 9 of 11 MUUFL classes and 3 of 6 Trento classes have all-zero head weights, as expected for an untrained network. A smoke run with seed 1337 gave different losses and head weights from seed 2026 (D4).

## 10. Protocol runs and runtime

All 20 protocol runs (15 MUUFL, 5 Trento) were made once on an NVIDIA GeForce RTX 5090 with torch 2.7.0+cu128 (CUDA 12.8) and Python 3.13.12 on Windows 11. Label-free facts from the 20 records:
* **Code.** Every record carries the same `code_sha256`, `adapter_sha256`, `common_sha256` and `official_sha256` values (see the top of this file and section 2).
* **Training.** `epochs_run` 250, `steps_per_epoch` 1 and `optimizer_steps` 250; `n_train` 22 (MUUFL) / 30 (Trento); `unlabeled_used` 0.
* **Last epoch.** `last_epoch_is_official_last_eval_point` is true in all 20 records.
* **Patch check.** `patch_check` reports exact equality in all 20 records.
* **Head weights.** `classes_with_zero_weights` is empty in all 20 records, so every class can be predicted.
* **Seed accuracy.** Head 1 classifies every labeled seed correctly in all 20 runs (`train_acc_heads[0] = 1.0`). The `train_acc_heads` values are accuracies on the labeled training seeds, not test metrics.

**Runtime.** The runner's wall time per run (`seconds`) covers the adapter call (official-module import, normalization, patch extraction, training, head weighting, prediction of all test pixels) and scoring, but not the loading of the rasters and split.
* MUUFL: 6.3-9.8 s per run, 107.1 s for 15 runs.
* Trento: 6.1-8.8 s per run, 35.9 s for 5 runs.
* All 20 runs: 143.0 s, about 2.4 minutes of GPU time.
* Training proper (`extra.seconds_train`: normalization, patch extraction and 250 steps): 5.7-8.1 s on MUUFL and 5.8-7.5 s on Trento.

No unlabeled pixels are processed, so the runtime does not depend on the size of the support domain. For reference, on CPU with 2 threads the 250 epochs take 35.0 s (MUUFL) and 43.7 s (Trento) (section 8).

## 11. Points to note

1. **Name.** "CACL" in the PGPL paper refers to this CALC paper, and the PGPL footnote links an unrelated repository (section 1). The method is re-run from IF_CALC, the code of the cited paper. The manuscript lists the re-run as CALC in Table 9(a) and keeps the PGPL label CACL for the values copied from the PGPL paper in Table 9(b).
2. **Supervised baseline.** CALC uses no unlabeled pixels. At 2 and 5 labels per class it is therefore compared as a purely supervised fusion network. This is the published method, not a weakened variant.
3. **Fewer optimizer steps than in the paper.** The executed default of 250 epochs is kept. With 22 / 30 seeds this gives 250 updates, against 500-1250 at the paper's 20 labels per class. The schedule is not rescaled: the policy fixes the executed defaults, and 250 epochs can be run with 2 or 5 labels per class.
4. **CE applied to softmax outputs.** The classifier returns `F.softmax`, and `nn.CrossEntropyLoss` applies `log_softmax` again (`CALC.py:192,379`), which compresses the gradients. The same tensors also feed the MSE terms and the decision fusion. This is not treated as a policy (iii) defect: the loss still decreases monotonically as the true-class probability rises, so the heads still learn to classify. Head 1 fits every labeled seed after 250 epochs in all 20 runs (section 10). The quirk is part of the code that produced the published numbers, so it is kept.
5. **Head-weighting quirk.** The per-class head weights come from each head's seed accuracy (`CALC.py:388-428`). The paper describes scalar weights instead (section 4). With 2 seeds per class the weights are coarse. If all three heads misclassify every seed of a class, that class gets weight 0 for all heads and can never be predicted. This is not treated as a (iii) defect either, because the per-class loop is explicit, deliberate code. The case does not occur in any of the 20 protocol runs: `extra.classes_with_zero_weights` is empty in every record. Every run records `extra.train_acc_heads`, `extra.head_weights` and `extra.classes_with_zero_weights`, so it can be audited. The decision to keep the quirk was made before any CALC test score was examined.
6. **Off-centre even window.** The 16 x 16 window puts the labeled pixel at index (8, 8), with 8 rows/cols before it and 7 after. This is the official geometry.
7. **Other official quirks preserved.**
   * `Classifier.coefficient1-3` are parameters that `forward` never uses (`CALC.py:180-182`).
   * The discriminators output `Classes` sigmoid units, which are averaged (`CALC.py:248,261-262,305`).
   * The adversarial gradients are not detached. Gradients of `a_loss` also reach the discriminators, and those of `d_loss` reach the generator before `cnn.zero_grad()` clears them. Keeping the same call order preserves this.
8. **Parameter count.** At this commit the generator `Network` has 284,147 parameters for Houston (l1=144, l2=1, 15 classes): encoder 134,690, decoder 134,353, classifier 15,104. Discriminator_H has 330,481 parameters and Discriminator_L 289,297. The paper reports 336.26 K (p.13/130, Table 4). No simple combination reproduces that number, so the paper may have used a different counting convention or code version. The adapter reproduces the released code (Network: MUUFL 238,296; Trento 236,807).
9. **Class maps.** `gen_classmap.py:107` draws its maps from head 1 only, with the weighted fusion commented out at lines 108-109. The re-run follows `train_network`, the code path that produces the reported OA/AA/kappa, which uses the weighted fusion of the three heads.
10. **MUUFL LiDAR bands.** The harness supplies 2 MUUFL LiDAR rasters. The repository does not record the band count of its `lidar_DEM.mat`. However, `gen_classmap.py:25-26` reads the MUUFL LiDAR as a multi-band array, so l2 = 2 is consistent with the official setup.
11. **What the network sees after D2.** Inputs are not confined to [0, 1] after D2:
    * **Training inputs.** On MUUFL LiDAR raster 2, all training inputs are 1.55-1.84x larger than under the official normalization in splits 31415, 86753 and 27182.
    * **Test patches.** Test patches can contain raster-2 values up to 1.84 and HSI values down to -0.024.
    * **Seed windows.** About 12-16% of the positions in the seed windows are test pixels. With mirrored border positions counted, this is 791-905 of 5,632 positions per MUUFL split (876 on split 31415, or 823 when the window is clipped at the image border) and 927-1,055 of 7,680 per Trento split. The real patches that the discriminators see during training are therefore not guaranteed to stay in [0, 1]. In the protocol splits, no seed window contains a LiDAR value outside [0, 1]. Only 0-3 of the 22 / 30 seed windows per split contain HSI values below 0, and none is lower than -0.023.

    The decoder's sigmoid outputs stay in (0, 1). The split-dependent scale follows from the protocol rule and is not changed.
12. **CPU/GPU agreement and GPU determinism.**
    * **TF32.** GPU convolutions use cuDNN with TF32 allowed (`torch.backends.cudnn.allow_tf32 = True`, the PyTorch default). Matmuls stay FP32 (`torch.backends.cuda.matmul.allow_tf32 = False`). Neither the harness nor the adapter changes these defaults, since disabling TF32 would depart from the framework default.
    * **CPU/GPU agreement.** GPU runs therefore match the CPU-verified training loop (section 8) only to numerical precision, not bit for bit. The model is initialised on CPU, so a GPU run starts from the same weights as the CPU run with the same seed.
    * **Determinism.** `cudnn.deterministic=True` and `cudnn.benchmark=False` are set, but `torch.use_deterministic_algorithms` is not. Bit-reproducibility of GPU reruns is therefore not guaranteed, and it was not tested: each GPU run was made once.
    * **Operations without a deterministic CUDA implementation.** These are the operations that raise an error under `torch.use_deterministic_algorithms(True)` in torch 2.7. Of these, CALC uses `NLLLoss` on CUDA (inside `nn.CrossEntropyLoss`, `CALC.py:351,379`). `AdaptiveAvgPool2d` is also on that list, but with output size 1 it is computed as a mean (`MeanBackward1`, checked on CPU). Nearest-mode `Upsample` is not on the list.
    * **Authors' setup.** Whether TF32 was active in the authors' torch 1.8 runs depends on their GPU, which the paper does not name (p.13/130 lists only a Xeon Silver 4216 CPU). torch 1.8 enabled TF32 by default for cuDNN convolutions and matmuls on Ampere or newer GPUs.

    CPU runs are bit-reproducible.
13. **Reported numbers are not comparable.** The README and paper numbers (MUUFL 82.90, Trento 99.36 OA) use 20 labels per class and best-test-accuracy checkpoint selection. The protocol here uses 2 / 5 labels per class and the last epoch.
