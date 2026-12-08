# Baseline seed43 SCST — ZIP lần gửi thứ hai

API preflight đã qua; lỗi lần trước về Secret không còn là lỗi hiện tại. Lượt mới vẫn dừng ở `phase=source`: `Need exactly one matching CE method/seed output`. ZIP không có tệp trong input_source, chưa tạo checkpoint_source/training_runtime/epoch1/epoch2 hoặc điểm mới. Nguồn yêu cầu giữ nguyên ducanh2403/baseline-ce-seed43-fresh-ce10/2.

Không đủ dữ liệu để phân biệt nguồn v2 không có Output, Output không có identity đúng recipe/seed, hay vấn đề tải/lọc. CE review gốc có method matched_visual_parallel3_xe10_v1 và seed43 đúng; không nới binding để bỏ qua kiểm tra hoặc tự đổi nguồn.

Đã tạo BASELINE_CE43_SOURCE_V1_V2_PROBE_CPU.ipynb ở Downloads: Accelerator None, Internet ON, Secret Kaggle hợp lệ. Chỉ liệt kê exact v2 và v1, tải metadata nhỏ và đối chiếu recipe/history/receipt/best8SHA; không tải weights/visual cache, không model/scorer/GPU. Gửi ZIP probe để quyết định nguồn train. Match metadata không thay kiểm SHA binary ở notebook train.

Kiểm tra local stdlib: source SHA khớp; trạng thái/log/absence artifacts khớp; notebook và Python compile theo cả hai cách đọc cell; fixture dùng metadata CE43 gốc khớp, seed sai/CE partial/nguồn rỗng bị từ chối. Chưa chạy API probe thực tế.
