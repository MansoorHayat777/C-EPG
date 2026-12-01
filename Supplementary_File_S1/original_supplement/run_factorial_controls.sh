#!/bin/bash
# Fills the missing cells of the 2x2 (assignment x Top-K) design. New result folders only.
cd "$(dirname "$0")"
python run_inductive_protocol.py --dataset Trento --protocol-root protocols/Trento-Inductive-v1 --name epg_topk_005 --extra-args --epg-topk 0.05
python run_inductive_protocol.py --dataset Trento --protocol-root protocols/Trento-Inductive-v1 --name competitive_epg_topk_010 --extra-args --epg-competitive
python run_muufl_protocol.py --protocol-root protocols/MUUFL-Inductive-v1 --name competitive_epg_topk_010 --extra-args --epg-competitive
