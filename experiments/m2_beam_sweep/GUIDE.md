# Quét beam trên M2 CE seed42

Mở M2_CE245_SEED42_BEAM_SWEEP_2GPU.ipynb trong Downloads. GPU T4 x2, Internet ON, bật Kaggle Secret codex hoặc KAGGLE_API_TOKEN có quyền đọc ducanh2403/2-vi-cai-kia-qua-nhieu/245.

Gắn hai Dataset ducanh2403/visual-cache và vuthetam/mscoco-2014. Đường dẫn đã điền đầu cell cấu hình. CHECKPOINT_ROOT để trống sẽ tải best.bin đúng v245, best epoch9, SHA3fe31a92… Nếu có đúng file mounted, điền đường dẫn file/root vào CHECKPOINT_ROOT.

Giữ M1/M2 + decoder49.24M, FP32, max20token/rawlogprob, eval/dropoutOFF. Quét trên toàn5000TEST, beam5 trước để kiểm soátcaptionSHA vàmetrics so với TESTv248, rồi beam3/7/10. Không cần detector hay cacheprompt. Mỗi width giải mã độc lập, không lấy các câu đầu của beam10 làm beam3. Không train và không rerank.

Output /kaggle/working/m2_ce245_seed42_beam_sweep. Thư mục beam_5, beam_3, beam_7, beam_10 giữcaption/beam/worker/metric riêng. Mỗi nhánh có đủ BLEU1/4, METEOR, ROUGE-L, CIDEr, SPICE, CHAIRs/i, recall/NLL. result.json tổng hợp cả4nhánh, partial_results.json giữnhánh đã xong. timing ghi worker_max_seconds và beam_search_ms_per_image. Thời gian beamsearch đồng bộCUDA nhưng không gồm encoder, tải model, NLL vàmetric; thônglượng2GPU, mộtlượtđo.

WALL_HOURS=4 là giới hạn dừng toàn lượt, không phải ETA/quota. Nếu lỗi, giữ toàn bộ Output để recovery từcaption, không tự chạy lại mô hình. Gửi m2_ce245_seed42_beam_sweep_review.zip. Chạy trong phiên mới nếu thư mục Output đã tồn tại.

Kiểm tra local syntax/SHA,4widthcontracts/wrongwidthrejection,model+beamcodebyteidentical,oneTESTstage và exactCE245 PASS. Chưa chạy GPU/APIbinary/scorer. Phân tích độ nhạy trên TEST đã được dự án dùng trước, giữ beam5 là cấu hình báo cáo, không chọn lại width theoTEST.
