# Same-pipeline runner: source and revision verification

All 655 run manifests in `followup_records/muufl_trento_controls_and_reports/study_2027/manifests/` record the source commit `14234287c09967228d415b27dd9a8b93eba9a267` and a SHA-256 hash for `main_epg.py`, `epg_module.py`, `dataset_epg.py`, `train_epg.py`, `config_epg.py`, `S2Enet.py`, `study_2027/selectors/common.py` (and `test.py` for Augsburg). Launch and analysis scripts are not hashed in the manifests.

## Files in this folder whose hash equals the recorded hash

| File | SHA-256 | Runs recording this hash |
|---|---|---|
| `main_epg.py` | `aca1ea147d4526a526921731145e1e0e4e8cebb6487bf16cf27338ee1a59a127` | 575 |
| `epg_module.py` | `1a115a17b51b907e0b79670543f298478b679469d6886acb3c4b2e17169d8a7d` | 496 |
| `dataset_epg.py` | `40c15e6048acbcfa84f7e609601b25ea61ebed24dc428086fada88a7473abf50` | 485 |
| `config_epg.py` | `2d0d88f821dfde85b1fc260e29336113f921dcbffa423f94f94526e150b5b343` | 453 |
| `train_epg.py` | `da2a3a22a9a1064b59cd6bb81042c31c84851a3d4f839767e9cecbddd578c303` | 655 |
| `S2Enet.py` | `97734a31b2d42f23b1e52e1009a9b516126842105852b34b0c4d35b5631b6a56` | 655 |
| `study_2027/selectors/common.py` | `ab4fa98a0402598076ac36107e18572d3a8032a5e2d9886734718d14bd0f677e` | 575 |
| `test.py` | `0325db74b7b26da8511a151a34c247085710f5eb749210ca2e3652810af7f20d` | 257 |

For 453 of the 655 runs every recorded source hash is matched by a file here. These include, on MUUFL at the 10% budget: competitive assignment with all three model seeds; post-admission deduplication, the count-matched control and the three budget controls with model seeds 1337 and 3407; the budget controls with model seed 2026; the 15% and 20% budget runs; and all Augsburg runs.

## Recovered scripts without a recorded hash
`study_2027/scripts/` (launchers, preparation, validation and analysis scripts) and `study_2027/tests/`. These are the files as they stood in the research repository at recovery time; their revision at run time is not recorded.

## Recorded revisions that are not in this folder

| File | SHA-256 | Runs | Experiments |
|---|---|---|---|
| `main_epg.py` | `df37040df82e458b57c3fd3c02acf79aebc4dec7148c981d7e2e824c945e5efb` | 80 | runs of 6 November: single-seed post-admission, strict removal, size-matched, quota-preserving (MUUFL, Trento) |
| `study_2027/selectors/common.py` | `710ba17c9442e1574afc98b9feeb356691245cbc4224eb87868c3534f573b1da` | 80 | same |
| `epg_module.py` | `e2b8220b4c42de52df04d3bd490a54986f21b9b4548186389b46b9e5b5e91a55` | 80 | same |
| `epg_module.py` | `db202b3861a160b26de6bce994e515d9989f65bb365068baaccb58db544406fd` | 79 | runs of 7 to 8 November: single-seed count-matched and relabeling controls, MUUFL label-blind and confirmation-split runs |
| `dataset_epg.py` | `9565b8f1e2e8103f77e5995329edd0ede0a71f2b6a01d10654858adb195a756c` | 159 | both groups above |
| `dataset_epg.py` | `d795a5639f65e7e85760aea445b200b6baccea5953f137cf803d1291d151a5e8` | 11 | Trento label-blind, 5% budget |
| `config_epg.py` | `f114a6c17584ffd436e3e73f21007d743da03145da9be643f2d79ca4e2335aea` | 202 | both groups above and 43 Trento and MUUFL runs of 8 November |

These runs were completed and their records are in the package; what is not available is the exact file revision that produced them.

Line endings: `main_epg.py`, `dataset_epg.py` and `config_epg.py` are stored with LF line endings, the form whose hash equals the recorded one.
