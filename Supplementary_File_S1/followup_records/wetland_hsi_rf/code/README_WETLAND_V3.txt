Wetland HSI V3. Controlled exploratory research, NOT a reproduction of multimodal PGPL.

Extract Wetland_V3_All_In_One.zip at:
<WORKSPACE>\Downloads\PGPL-main\PGPL-main

Run from PowerShell:
cd "<WORKSPACE>\Downloads\PGPL-main\PGPL-main"
powershell -ExecutionPolicy Bypass -File .\RUN_WETLAND_V3_ALL.ps1

Optional GF Yancheng too:
powershell -ExecutionPolicy Bypass -File .\RUN_WETLAND_V3_ALL.ps1 -IncludeGF

Default runs FOUR studies: ZY Yancheng 119 and 147 bands, each with pixel-disjoint
and buffered spatial-tile evaluation. Five paired support splits and three repeated
RF model seeds per study. Same candidate gate, budget, and model settings throughout.

Controls: support-only, independent, post-admission min-score dedup,
pre-admission, greedy count-matched, uncontested-first count-matched,
random count-matched, and random-ranked within independently owned pools.

The proposed count-matched controls use its class counts as an oracle, strictly for
mechanism decomposition. If such a control duplicates the proposed pool, the
reports reveal that fact. Pool signatures and selected-pool label accuracy are
stored by split. Candidate/evaluation/support overlap is asserted zero. A 3-pixel
buffer surrounds held-out tiles, so tiles do not directly touch training pixels.

This study is not LiDAR-based; it uses a fixed RF classifier. It does NOT establish
strong geographic domain transfer and does NOT by itself justify changes to PGPL
novelty claims. Do not pool the pixel and spatial protocols as independent splits.

All files go under study_2027\wetland_v3\TIMESTAMP\.
Existing results, Hou2018 files, PGPL source and baseline scripts remain untouched.

To package all results into Downloads after completion:
$Latest = Get-ChildItem 'study_2027\wetland_v3' -Directory | Sort-Object Name -Descending | Select-Object -First 1
Compress-Archive -Path "$($Latest.FullName)\*" -DestinationPath "$env:USERPROFILE\Downloads\Wetland_V3_Results.zip" -Force
