Supplementary code: reliability-controlled competitive assignment for few-shot multimodal pseudo-labeling
=====================================================================================================

Contents
  Code (root): the training/evaluation pipeline, including the competitive-assignment option (epg_module.py,
  flag --epg-competitive in main_epg.py), configuration (config_epg.py), protocol builders and run scripts.
  The pipeline is derived from the public PGPL reference implementation (Apache-2.0, see LICENSE); personal
  author headers of the original files were removed. They were the docstring lines "Author: Yiyan Zhang" and
  "Date: October 22, 2022" in S2Enet.py and "Author: Yiyan Zhang" and "Date: September 22, 2022" in module.py
  and test.py, and are restated here.
  protocols/: split manifests (class counts, mask hashes), seed files and masks for every split used in the paper.
  results/experiments/: compact records (summary.json, normalization_stats.json, epg_labels.npy) of every run that
  enters a table or figure; model checkpoints and raw datasets are not included.
  paper_assets/: analysis CSVs and the scripts that turn result records into the paper's tables.

Environment
  Python 3.13.12, PyTorch 2.7.0+cu128 (CUDA 12.8), numpy 2.4.3, scipy 1.17.1, matplotlib 3.10.8, scikit-learn 1.8.0,
  thop, torchsummary. One NVIDIA GeForce RTX 5090 (32 GB). Training is not bit-wise deterministic.

Data
  MUUFL Gulfport and Trento are public. prepare_muufl.py and download_trento.py prepare them under data/.

Reproducing the experiments (each command runs all five splits of a protocol)
  python run_inductive_protocol.py --dataset Trento --protocol-root protocols/Trento-Inductive-v1 --name pgpl_baseline
  python run_inductive_protocol.py --dataset Trento --protocol-root protocols/Trento-Inductive-v1 --name competitive_epg --extra-args --epg-topk 0.05 --epg-competitive
  python run_muufl_protocol.py --protocol-root protocols/MUUFL-Inductive-v1 --name pgpl_baseline
  python run_muufl_protocol.py --protocol-root protocols/MUUFL-Inductive-v1 --name competitive_epg_topk_005 --extra-args --epg-topk 0.05 --epg-competitive
  python run_muufl_protocol.py --protocol-root protocols/MUUFL-Inductive-v1 --name epg_topk_005 --extra-args --epg-topk 0.05
  python run_muufl_protocol.py --protocol-root protocols/MUUFL-Inductive-v1-confirmation --name confirmation_pgpl_baseline
  python run_muufl_protocol.py --protocol-root protocols/MUUFL-Inductive-v1-confirmation --name confirmation_competitive_epg --extra-args --epg-topk 0.05 --epg-competitive
  python run_muufl_confirmation_stability.py           (confirmation protocol, additional model seeds)
  bash run_factorial_controls.sh                       (off-diagonal cells of the 2x2 design)
  Independent selection is the default; rho is --epg-topk (0.10 default); ties and class order are as in epg_module.py.

Reproducing the tables and figures from the included records
  python analyze_conflicts.py            -> paper_assets/analysis/conflict_statistics.csv, contested_accuracy.csv, order_sensitivity.csv
  python analyze_class_mechanism.py      -> paper_assets/analysis/class_mechanism.csv
  python analyze_regime.py               -> paper_assets/analysis/overlap_regime.csv
  python analyze_mechanism_extended.py   -> mechanism_per_split.csv, margin_bins.csv, pool_difference.csv, class_matched.csv (needs data/)
  python analyze_pooled_mechanism.py     -> pooled_mechanism.csv (instance-pooled disputed-rule and pool-change statistics; needs data/)
  python paper_assets/manuscript/make_tables.py    -> paper_assets/manuscript/tables.md (all numeric tables)
  python paper_assets/latex/make_tex_tables.py   (base tables)
  python paper_assets/latex/make_tables2.py   (run last: per-split mechanism, pooled disputed-rule, class-level and margin tables; overrides t4/tcm/tregime)
  python generate_latex_figures.py       -> paper_assets/latex/figures/*.pdf
  (analyze_conflicts.py and analyze_class_mechanism.py also need the prepared datasets under data/.)
