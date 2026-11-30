# Prompt object coverage audit — approved 30/11/2026

User approved a CPU check of what useful object information is missing before deciding between changing prompt inputs and changing M3. No new model/architecture, prompt generation, training, GPU, VALID/TEST or automatic next-stage experiment is authorized by this audit.

## Fixed sample and inputs

Reuse the exact 200 Karpathy TRAIN/restval images of native_prompt_region_train_audit_v1, seed20261130. Embed a seal of the audited native records, selected IDs and review cohort hash; do not select a new sample after examining coverage. Use native prompt175 and the same official noncrowd COCO2014 GT locks. Source UPT cache SHA24e7861a… and YOLO SHA498825da… are the exact sources that built native175. Source UPT is already confidence/relation-selected prompt_cache.json, NOT raw network output; unknown losses before that cache must remain unknown.

Four required existing datasets: `ducanh2403/csa-prompt-full-karpathy-v175`, `vuthetam/mscoco-2014`, `ducanh2403/upt-prompts-full-all-actions-v2`, `ducanh2403/objectdetectionecache`. Paths are prefilled. No Kaggle API, secrets or checkpoint. No visual/ROI feature datasets or image downloads. Optional ANNOTATION_SOURCE can reuse an attached old audit output's official annotation archive; otherwise fetch only the SHA-locked official archive.

## Measurements

1. Across image–class pairs with noncrowd valid GT, report class-name presence separately for selected UPT cache objects, YOLO top150 cached proposals, and native M3 object slots. Report all classes plus classes literally/synonym-matched in TRAIN captions and supported by GT. Reuse existing conservative COCO noun/plural/person lexicon, adding only explicit bike/sofa/TV aliases; longest token match. Captions are diagnostic-only and never enter matching, prompt content or detector selection. Names in captions are not proof that an object must be mentioned. Record unmatched caption terms/known limitations, no semantic completeness claim.
2. Across all valid noncrowd GT instances, count same-class IoU≥0.5 matches with a maximum one-to-one bipartite matching. Distinguish selected UPT boxes, YOLO top150 proposals and native pooled ROIs. One predicted box cannot count as multiple GT instances. Report bbox-pixel-area bins <32², 32²–96² and ≥96² and separately by class; these are diagnostic bins, not official COCO AP size evaluation using segmentation area. Crowd and invalid/degenerate annotations excluded with counts. No visual absence inference from unmatched GT or unmatched predictions.
3. Reconstruct YOLO confidence-sort/top150/FP32 clip and replay the exact existing join_entry/collision/slot-cap rules; verify native object/relation/count fields against locked175, allowing only documented tiny numeric drift. Trace each selected UPT object: no same-class YOLO, IoU rejection, ambiguous maximum, ROI collision, cap, kept. Do not identify these as reasons for raw detector failure.
4. For classes mentioned in caption and supported by GT, list those missing from native class names, whether cached UPT/YOLO has the class, and whether YOLO has same-class IoU≥0.5 GT support. This is annotation-supported supplementation opportunity, not a tested repair or expected CIDEr gain. GT is never used to propose inference prompts in this audit.

## Outputs and checks

Save summary, per-image/class/GT records, trace reasons, all200 filtered UPT/YOLO/native sources, filtered official GT, diagnostic TRAIN captions/mentions, lexicon, source receipts and code in a compact review ZIP. Keep full annotation archive in Output/assets but outside review ZIP. No new manual annotation page required. Fixed CPU cap1h is a stop cap, not ETA; preserve incomplete outputs and no automatic retry.

Host validation uses synthetic geometry/parser/cohort/trace fixtures and static notebook/import/hash checks only. User runs actual Kaggle data. Results may prioritize a next mechanism but cannot establish decoder use of prompts, causal caption error, performance gain, novelty, or training label validity. Do not train a filter or append YOLO prompts without a separate user decision.
