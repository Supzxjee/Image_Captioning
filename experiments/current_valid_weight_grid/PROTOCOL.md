# Quét VALID đúng CE179 / SCST202 — 08/12/2026

Người dùng yêu cầu hoàn tất phần VALID của việc3, xác nhận30h GPU. Hai checkpoint cố định seed43: CE179 SHAa51e7ec21be68aa1cda9e0805bd6248add6199914a5c262fce138988066051a5 và SCST2 v202 SHA5373f5800109e8d24d56968a222f1b9424ceb119497a8e530212f76026de37cb. Người dùng tự chạy; không localmodel/scorer/Kaggle. VALID chỉ lưu top1 ở các lượt trước, chưa có đủ5beam/CLIP, nên chuẩn bị captureGPU mới; không huấn luyện hoặc mở TEST.

Giữ kiến trúc/beam5/max20/FP32/prompt175/patchB16, cùng image preprocessing CLIP và detector SHA như lượt rerank cũ. Capture hai mô hình nối tiếp, lưu25kứngviên/arm cùng rawD, CLIP, O và nguồn. Tải đúng API phiên179 best.bin và202 pilot_checkpoint.bin, kiểm SHA trước model; không latest. GPU capture cap4h là giới hạn, không ETA. CPU chấm/quét tách riêng để không giữ GPU trong lúc chấm.

Giữ quy tắc đã dùng v190: chia5000VALID bằng SHA256 valid-weight-v1/42/{id}, TUNE2000/CHECK3000, cùng IDs cảhaiarm. Grid66 bộ D/C/O bước0.1 tổng1. Không giảmCIDEr/recall và không tăngCHAIRs/i so với0.3/0.4/0.3 ở TỪNGarm trênTUNE; trong bộ đạt điều kiện chọn CIDEr trung bình cao nhất. Ties theo quy tắc cũ: gần bộgốc nhất, rồi C/O tăng. Khóa chọn trước CHECK. CHECK yêu cầu cùngguards và meanCIDEr tăng nghiêmngặt để chấp nhận thay bộcũ; không thửbộkhác sauCHECK.

Xuất tất cả66bộ và ràngbuộc đạt/trượt; D+O0.5/0/0.5 là mộtdònggrid, đối chiếu trựctiếp với0.3/0.4/0.3; thêm bộmaxCIDErkhôngràngbuộc như diagnostic, khônglénđổi quy tắc. Báo cảBLEU4 (khôngdùngselector). CIDEr TUNE/CHECK cóIDF riêng, CHAIRi ratiooftotals. Quy tắc này ưu tiên không đánhđổi so với bộcũ, không phải tốiưu toàngcục. Phải ghi ràngbuộc nào loại D+O nếu có; nếu bộcũ khôngthắng thì báo đúng.

Đây là xác minh hồi cứu sau khiTEST đãđược xem; dù bộcũthắng trênVALID, khôngđượcviết lại là bằngchứng banđầu đãchọn bộtrướcTEST. Khôngchọn/báo môhình mới từTEST. Khôngthaymanuscript hoặc nhậnclaim giảmảo giácđộclậpdetector từquét này. ChờcaptureZIP/version trước khóanguồn CPU notebook, khôngđặtversiontươnglaihoặclatest.
