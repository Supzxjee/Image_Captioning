# Seed43 — Baseline CE hoàn tất, M2 CE cần resume

Nguồn do người dùng xác nhận: Baseline `ducanh2403/baseline-ce-seed43-fresh-ce10/1`; M2 `ducanh3/notebook7bc83c4c76/231`. Review cache đọc một lần; không model/Torch/scorer/Kaggle local. 492 kiểm tra SHA/mã nguồn/identity/cursor/VALID/CIDEr/NLL/CHAIR PASS. Trọng số không nằm trong reviewZIP; SHA dưới đây là receipt, phải kiểm lại binary trên Kaggle trước SCST/resume.

## Baseline CE seed43 — COMPLETE

Đủ10epoch/177110updates/5667470captionevents. Best epoch8 theo maxCIDErVALID, không đổi sangepoch10 dù CHAIREnd10 thấp hơn. Worker20349.52s ≈5giờ39phút, chưa tính toàn setup/CPUquality hoặc GPUquota.

| Thang đo VALID5000 | Best8 | End10 |
|---|---:|---:|
| BLEU-1 | 77.8022 | 77.4096 |
| BLEU-4 | 37.4821 | 37.6415 |
| ROUGE-L | 57.6038 | 57.6311 |
| CIDEr | 118.3983 | 118.1689 |
| CHAIRs (%) | 6.3400 | 5.8200 |
| CHAIRi (%) | 4.4559 | 4.2210 |
| Recall (%) | 42.7172 | 42.0517 |
| NLL | 2.1964 | 2.1912 |

Best8 SHA `1014204eb9b33ca0e3fcd9afadbab10711e18f812535bcbb74f6ed057005dadc`; latest10 SHA `5083c5a9a39b02fda61f587317174bc78e4d43ce083c94bf83f4997e8de3a246`. Giữ cả hai và toàn Output. Best8 có317caption CHAIRCờ/328mentions; end10 có291/304 nhưng không thay quy tắc chọn best. METEOR/SPICE/TEST chưa có ở lượt này.

CùngVALID seed43, Full cũ C=121.7778/CHAIRs=4.18% soBaseline C=118.3983/CHAIRs=6.34%. Đây là điểm VALID đã dùng chọn checkpoint, không phải chênh lệch TEST hay ý nghĩa thống kê. Chưa có đủ Baseline/M2 seed44 hoặc M2CE43endpoint, chưa hoàn tất mean±SD3seeds.

## M2 CE seed43 — PARTIAL, dừng có lưu vì cap

Dừng ởepoch8/cursor11289, update135266/177110 (76.37%),4328477captionevents. ĐãVALIDđủepoch1–7; besttạm7CIDEr120,1696. Không coi đây là kết quả M2CE10, không lấy besttạm đểSCST/TEST hoặc so nhưđãtrainđủlịch.

Latest SHA `4ad67fde591feb3eaae4129b90da424b5e1ae98b7c5d0f372794f1222b0e7956`; besttạmSHA `1521e2ff8d0fc24375693d89bcce5a325cbb05f23cdd24b619bb5654e17e2a22`. Log hai rank ghi `TimeoutError: Saved before parent/worker cap`; không thấy OOM/nonfinite/modelerror trong log đã kiểm. Tiếp tục từlatest cùngoptimizer/RNG/cursor, khôngfreshrestart/best7.

Còn41844updates, gồm6422updates còn lại epoch8 và17711 mỗi epoch9/10, cùng3VALID. Tốc độ cuối0.2511s/update → train-onlyước2.92giờ; dự trù3,5–5giờ gồmsetup/VALID/checkpoint/quality, khôngETA hoặcquota đo. Resume cap8giờ.

## Notebook tiếp theo đã điền nguồn

- `M2_CE_SEED43_RESUME_V231_API_2GPU.ipynb`: APIexact231, metadata6fileSHA+seed/method/sourceguard, latest đúngupdate135266. Cùng3DatasetM2, bậtSecretcodex/KAGGLE_API_TOKEN, GPU T4x2,InternetON; không cần gắnOutput.
- `BASELINE_CE43_V1_BEAM_SCST2_VALID_TEST_2GPU.ipynb`: APIexactCE43v1, chỉbest8đúngSHA; purebeamSCST2epochs/internal4342 nhưFull43, sauđóVALIDhaiendpointvàTESTendpoint2, norrerank. Cùngvisual-cache/mscoco-2014, thêmcsa-scst-full-karpathy-cache-v1. BậtSecretcóquyềnnguồn, T4x2/InternetON.

Cảhaiđãcompile/<1MB vàpayloadtrainingbyte-identicalvớigóichuẩn bị; chưaAPI/CUDA/model/scorerthựctế. Không sửa bản thảo hoặc tự chạy thêm mô hình. Hai tài khoản hiện có theo user: baselineSCST43 vàM2resume43 cóthểchạyđồngthời, seed44sauquota.
