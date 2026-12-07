# Splits: how to regenerate the masks

The files `support_mask.mat` and `test_mask.mat` are not distributed, because together they reproduce the datasets' ground-truth label maps. Everything else that defines a split is here: `metadata.json` (class-wise counts and SHA-256 hashes of both masks), the seed files, and `protocol.json`.

To regenerate the masks, obtain the dataset (see `DATASETS.md` at the top level) and run, from `original_supplement/`:

- MUUFL: `python create_muufl_protocol.py` (development and confirmation protocols)
- Trento: `python create_inductive_protocol.py`

The scripts are deterministic given the split seeds. Check the regenerated masks against the hashes in each `metadata.json` before use.

Depends on the masks: every training and diagnostic script in `original_supplement/`, and `class_table_check/verify_class_table.py`.
