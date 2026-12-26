# CE43 runtime guard correction

User-run log cho thấy tải nguồn `ducanh2403/baseline-ce-seed43-fresh-ce10/3` đã thành công. Lỗi quyền API trước không còn ở lượt này. Notebook dừng tại `checkpoint_preflight`, sau `validate_checkpoint_state`, trước TEST inference/scoring/rerank.

Guard `test199_data.runtime_policy` kế thừa chỉ nhận trainingTorch `2.11.0+cu128`; identity CE43 v3 đã audit tại `experiments/multiseed_completion/baseline43_review_cache/identity.json` ghi `2.11.0+cu130`. Đây là lỗi nối contract của gói CE43, không phải checkpoint hỏng. Log không chứa con số inferenceTorch thực tế; không tự đoán nó. Guard V2 chỉ nhận hai inferenceCUDA builds đã nằm trong policy cũ (`2.11.0+cu128`, `2.11.0+cu130`) và ghi cả actual training/current trong thông báo từ chối.

V2 chỉ thay `baseline_test_data.py` để gọi helper metadata `baseline43_runtime.py`: khóa seed43/method/best8/SHA `1014204eb9b33ca0e3fcd9afadbab10711e18f812535bcbb74f6ed057005dadc` và trainingCUDA130. Giữ nguyên source CE, weights, model strict loading, beam GPU checks, vocab, FP32, scorer và selector DCO. Không cài lại Torch hoặc claim bitwise equivalence giữa CUDA builds. Ba notebook cũ, nhất là artifact44 đã audit, giữ nguyên byte/hash.

Notebook mới `BASELINE_CE_SEED43_TEST5000_RERANK_RUNTIME_V2_2GPU.ipynb`, Output mới `baseline_ce_seed43_test5000_rerank_runtime_v2_run1`; tự tái dùng whole CE output từ `baseline_ce_seed43_test5000_rerank_run1/input_source` nếu còn. Không xóa/thay output lỗi; nếu root đó không còn, vẫn hỗ trợ API exact v3 hoặc whole mounted output như trước. Full bind/hash guards vẫn chạy trước model.

`RUNTIME_V2_BUILD.json` và `RUNTIME_V2_CHECKS.json`: syntax hai cách đọc source, source/notebook/Downloads hashes, real trainingmetadata, tái hiện guard cũ, 2 build hợp lệ, 9 ca từ chối, cache-root reuse/explicit override, byte parity model/scorer/selector và ba notebook cũ PASS. Host chỉ stdlib/static/metadata/mock; không Torch/model/GPU/scorer/Kaggle local. CUDA/TEST/RR của V2 chờ user chạy. Không train lại hoặc thay nguồn CE43 bằng M2/SCST.
