# Frozen YOLO object supplementation — approved30/11/2026

User approved a bounded VALID comparison after fixed200 TRAIN coverage audit.29h GPU reported; prepare a2h stop-cap notebook, not a29h training run. User runs Kaggle; no local model/Torch/scorer execution. No training/SCST, architecture change, TEST, rerank, new detector or CLIP encoding.

## Question and locked comparison

Can inference-only supplementation of missing object classes improve the current frozen M3 captioner? Both arms use exact SCSTepoch2 `ducanh3/notebook7bc83c4c76/202`, export SHA5373f5800109e8d24d56968a222f1b9424ceb119497a8e530212f76026de37cb,53,183,736parameters,FP32/eval/beam5/max20. Native arm unchanged. Candidate keeps every original object slot and all UPT relations and adds at most2new classes into empty object slots only. Totalcap8 unchanged; images alreadycap8 unchanged. No claim that this tests all potential input improvements or retraining efficacy.

Use the exact1000 VALID IDs/rows from the prior null pilot, sealed in `VALID_LOCK.json`; reused development set, not unseen validation. Separate GPU per arm, same patch cache and no optimizer/DDP. Same frozen noun/verb banks, projection, M2, M3 and decoder. Archive native captions for replay comparison, but no archived caption or GT used for selection. Compare newly decoded paired arms, not a new candidate against old scores alone.

## Selection fixed before VALID results

Read native175 and original YOLO metadata SHA498825da… only. Reconstruct confidence-sort/top150/FP32-clipped boxes. Verify native slot ROI boxes/index/count against YOLO and all selected native arrays against the existing SCST VALID cache. Candidate policy: confidence≥0.70; class absent from native objects; ROI not used by native objects; reject near-duplicate boxes with IoU≥0.80 against existing or earlier eligible added boxes; one highest-confidence eligible proposal per new class; sort confidence descending then ROI index; add at most min(2,8−native_count). Thresholds are conservative fixed choices, not calibrated probabilities or optima; overlapping distinct objects may be excluded. No tuning within this pilot.

Use exactly the established `noun(label)` template and an existing native175 text embedding. If its text is absent from the sealed410-vector dictionary, skip and log; do not synthesize a new phrase, download CLIP or mix embedding spaces. Added slot box and pooled ROI both use the normalized YOLO rectangle. Preserve relation endpoint identity, geometry, text, subject/target support bit-for-bit. Existing object slots remain byte-identical. Classes already represented are not supplemented even if a native slot is wrong; this experiment addresses missing information, not prompt correctness.

Policy module receives an allowlisted prediction-only record (no caption, GT, annotations, split-derived targets); TEST is never loaded. Full dataset split metadata and VALID references are used outside this module for scope and scoring only. No object selection based on the40TRAIN audit examples or caption relevance/GT overlap at inference.

## Runtime and checks

Reuse full SCST cache's VALID patches and sealed metadata only; do not stage TRAIN arrays or copy large patches. Exact API202 download with enabled Kaggle Secret `codex`/`KAGGLE_API_TOKEN`, or SHA-verified mounted export; no latest/version fallback. Keep source/cache/input/caption seals. CUDA runtime check before costly work; no blind Torch reinstall. No API token in output/logs. Dependency installs pinned/reuse existing scorer assets; preserve failed outputs, no automatic retry.

GPU preflight checks exact checkpoint lineage/count, no trainable parameters, native-versus-augmented tensor invariance for untouched fields/slots, first-batch beam path and model tensor hashes before/after. Full run checks unchanged-input images give identical captions; mismatches are explicit and prevent a clean continuation claim. Both arms must complete1000images before ranking. All changed-image counts and additions are saved; zero eligible additions is a no-op diagnostic, not a negative method result.

Score saved captions on the same VALID1000 reference subset/IDF: BLEU1/4,ROUGE-L,CIDEr,CHAIRs/i,Recall,length; METEOR/SPICE deferred for this small pilot. Save per-image CIDEr/CHAIR and paired10000bootstrap intervals. Whole1000 is primary; changed-input subset descriptive. Numerical signal for further consideration: ≥0.5CIDErpoint gain, no extra CHAIRs flagged captions, and ≥95%native mean caption length; require paired-example review and note uncertainty before any new training/full evaluation. No claim of significance from point gate alone, no automatic scale-up or TEST.

## Host validation limit

Static/import/literal/hash/NumPy fixtures can verify selection, preservation, matching source reconstruction and package closure. They cannot establish CUDA/model output, API availability or actual metric results. User receives a local Downloads notebook; GitHub and existing Sheet record READY until user-run review ZIP arrives.
