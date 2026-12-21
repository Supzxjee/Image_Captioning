# M2 CE hai seed bổ sung

Seed43 đã hoàn tất ở ducanh3/notebook7bc83c4c76/v232. Gói này chọn44 và45, dùng learned aggregation như CE42. Chưa thay bằng truy hồi theo ảnh. Nếu đã có lượt44 đang chạy hoặc đã xong, giữ kết quả đó, không chạy fresh44 trùng lặp.

Import M2_CE_SEED44_RUN1_2GPU.ipynb và M2_CE_SEED45_RUN1_2GPU.ipynb trên hai tài khoản có quyền đọc Dataset. Chọn GPU T4x2, Internet ON. Gắn đủ ba Dataset ducanh2403/visual-cache, vuthetam/mscoco-2014 và ducanh2403/csa-semantic-banks-v130. RUN1 không cần API token. Đường dẫn nằm đầu cell cấu hình.

Mỗi seed CE10 có thể cần hai phiên. RUN1 cap10.5h, RESUME cap8h, làcap để chủ động lưu chứ không đảm bảo hoàn thành10epoch ởRUN1. Giữ toàn bộOutput, không chỉ review ZIP. Import notebook RESUME đúng seed, điền SOURCE_VERSION='owner/notebook/version_run_truoc' và bật Secretcodex/KAGGLE_API_TOKEN. Hoặc mount toàn bộOutput rồi điền RESUME_ROOT. Không thể biết trước SaveVersion của lượt chưa chạy nên để trống nguồnAPI. Nếu cần thêm phiên resume, dùng nguồn mới nhất đã xác nhận của cùngseed và đổiRUN_TAG để tránh ghi đè.

Giữ CE10/global32/FP32/percaption/decoder3/dropout0.2/scheduler/optimizer như seed42. Best theo CIDErVALID, khôngTEST. Không cần cache UPT/prompt/YOLO. Gửi reviewZIP và owner/notebook/version sau mỗi lượt. ChấmTEST/rerank sẽ khóa đúngbest của từngseed khi có nguồn.

Đã kiểm tra syntax, payloadhash, recipe không đổi và mô phỏng bộ ràng buộc resume. Chưa chạyTorch/model/CUDA/Kaggle trênhost.
