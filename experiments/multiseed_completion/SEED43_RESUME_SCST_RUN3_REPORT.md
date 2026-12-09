# Seed 43: M2 CE đã hoàn tất; Baseline SCST chờ chấm tiếp

## M2 — nguồn ducanh3/notebook7bc83c4c76/v232

Resume đúng v231 từ update 135.266; đã đủ 10 epoch CE, 177.110 update và 5.667.470 cặp ảnh–caption. Nguồn mã, identity và bảy kỳ VALID trước resume giữ nguyên; log tiếp nối đúng phần cũ. Chọn best epoch 8 bằng CIDEr VALID, không chọn epoch 10 theo CHAIR.

Best SHA: `efe20c3b1f76deff965c3f6c7724a5dcacbb2c46f62174dbf99c910f29957bf5`.
Latest SHA: `25958468c0e1b6128192585ab01acc25d92f210332d3ece8682e6ba062b6d3b1`.
Worker phiên resume: 11.066,91 giây (3 giờ 04 phút), không gồm phiên trước, setup và chấm CPU.

### Đối chiếu trên VALID5000, CE seed 43

| Mô hình | CIDEr | BLEU-4 | CHAIRs (%) | CHAIRi (%) | Recall (%) |
|---|---:|---:|---:|---:|---:|
| Baseline | 118.40 | 37.48 | 6.34 | 4.46 | 42.72 |
| M2 | 120.71 | 37.98 | 4.90 | 3.48 | 42.89 |
| Full | 121.78 | 38.10 | 4.18 | 3.00 | 42.48 |

M2 so với Baseline: CIDEr +2,32, CHAIRs −1,44 điểm phần trăm. Full so với M2: CIDEr +1,06, CHAIRs −0,72 điểm phần trăm. Tuy nhiên recall Full là 42,48%, thấp hơn M2 42,89%; không diễn giải bảng này thành cải thiện mọi chỉ số. Đây là VALID dùng chọn checkpoint; chưa có TEST M2 seed 43 và chưa đủ ba seed để tính độ lệch chuẩn cho M2/Baseline.

## Baseline beam SCST — nguồn ducanh2403/baseline-ce-seed43-fresh-ce10/v14

Huấn luyện đã xong hai epoch: 7.082 update, 226.574 lượt ảnh, 19.572,80 giây (5 giờ 26 phút). CE nguồn v3, best epoch 8, seed CE 43; seed SCST 4342, beam 5, global batch 32, reward CIDEr và baseline phần thưởng trung bình năm beam. Không cộng CE hoặc reward đối tượng.

Checkpoint export epoch 1: `dbdf48c2689d709806b38b75eca06767033a6a60acaee84d30dcfb6d4d586d36`.
Checkpoint export epoch 2: `e9d321d6d8d14f30d6cfc86ea55437fd8761e195e9af03d6eb071cc26dae8ff2`.

Lỗi trước khi sinh caption VALID epoch 1: `test199_data.runtime_policy` chỉ nhận training Torch `2.11.0+cu128`, trong khi cả training và inference của lượt này là `2.11.0+cu130`. Vì vậy chưa có điểm VALID/TEST SCST. Đây là điều kiện guard quá hẹp trong mã đánh giá đã chuẩn bị; không phải bằng chứng huấn luyện thất bại hoặc checkpoint hỏng.

## Phục hồi

Đã giao `BASELINE_SCST43_V14_VALID_TEST_RECOVERY_2GPU.ipynb` trong Downloads. Dùng API exact v14; chỉ đọc lại hai checkpoint, sinh/chấm VALID hai epoch và TEST epoch 2 cố định. Không chạy train, không rerank Baseline. Tải nguồn bằng Kaggle Secret codex/KAGGLE_API_TOKEN và giữ toàn bộ Output v14.

Sửa nhỏ: chấp nhận thêm cặp runtime cu130→cu130; bổ sung tải export epoch bằng API; lưu riêng hash mã đánh giá và hash mã huấn luyện cũ. Giữ kiểm SHA endpoint, nguồn CE, seed, recipe và GPU beam-path. Không cài lại Torch, không tự động thử lại. Input như lượt trước: `ducanh3/csa-scst-full-karpathy-cache-v1`, `ducanh2403/visual-cache`, `vuthetam/mscoco-2014`. GPU T4 x2, Internet ON; giới hạn dừng 4 giờ, không phải ETA.

## Kiểm tra và giới hạn

570 kiểm tra SHA/cache/nguồn/resume/50.000 caption VALID M2 và 10.000 câu CHAIR/số học PASS. Notebook phục hồi: 32 payload Python compile, hai cách đọc source cell, sáu trường hợp runtime chấp nhận/từ chối PASS; không có lệnh train trong phần điều phối phục hồi. Không chạy Torch, model, scorer, CUDA hoặc Kaggle trên máy. Review ZIP không chứa binary checkpoint: SHA thực tế của file trọng số sẽ được kiểm khi người dùng chạy notebook phục hồi. Không sửa bản thảo hoặc điền điểm SCST còn thiếu.
