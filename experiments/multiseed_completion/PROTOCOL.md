# CE seeds43/44 và baseline SCST43 — quyết định08/12/2026

Người dùng duyệt phân bổ3tài khoản: account1 BaselineCE43→BaselineSCST43(2epochs)→BaselineCE44; account2 M2CE43; account3 M2CE44. Dự trù18–21h/account1 và14–16h/account2/3, không phải quota đo hoặc cam kếtETA. Chưa biết owner/slug/version của các lượt tương lai; không đặt giả nguồn.

Giữ đúng notebook seed42 đã thành công: CLIPB16 cached, decoderparallel3/dropout.2, FP32, Accelerate/DDP2GPU, global32/percaption,113287TRAIN/566747events/epoch/10epochs/177110updates, scheduler/optimizer/sampler/beam5/max20 không đổi; chỉ seed43/44. Best=maxVALIDCIDEr,tie earliest; không dùngTESTchọnseed. Không SCST/rerank trong CE. HaiM2 chia2phiên dự kiến: run1cap10.5h rồi resume cap8h (giới hạn dừng, không ETA/platformlimit). Baselinecap9h. Lưu nguyênoptimizer/RNG/cursor/best/history; exact-source/method/seedresume, không freshfallback.

SCSTbaseline43 lấyCE43best từ nguồn output của chính lượt mới (gắnfolder hoặc APIexactversion do người dùng điền sau), kiểm SHA receipt + đầy đủCE10 + sourcehashes khóa trongpack + identity + firstmaxVALID, không dùngCE42/v188, khôngbestepochcứng9. GiữSCSTrecipeFull43:2epoch/7082updates,beam5/max20,rewardbaseline mean5beams,CIDErreward,Adam4e-6/betas.9,.99,CEweight0,seed4342, cùngcache113287TRAIN/VALID. Giữ codebaselineSCST đã chạy, sửabindingseed/nguồn; TESTendpoint2 và metrics nhưtrước, khôngrerankSCSTbaseline.

Cung cấp localfresh/resumenotebooks,nguồnAPIkhônglatest,guideDataset; không tự chạyKaggle/Torch/model/scorer. Static/stdlib/mockmetadata kiểm notebooksize<1MB,cellcompile,payloadSHA, khôngđổiCErecipe ngoàiseedguard,resumeidentity,SCST dynamicbinding vàwrongseed/source rejection. TESTCE riêng chỉchuẩnbịsau nhậnreview đểkhóaSHAactual, tránhbáoSD từVALIDthànhTEST. Khôngsửamanuscript.

## Cập nhật sau người dùng chạy seed43

Người dùng xác nhận còn2tài khoản và đã chạy BaselineCE43/M2CE43. Nguồn Baseline ducanh2403/baseline-ce-seed43-fresh-ce10/v1 COMPLETE; M2 ducanh3/notebook7bc83c4c76/v231 PARTIALcap. Tiếp theo accountBaseline chạySCST43 từbest8; accountM2resumelatest231. Seed44xếpsautheoquota, khônggiảcòn3accounts. Chi tiết SEED43_RUN1_REPORT.md, khôngđổirecipe hoặcchọncheckpointtheoCHAIR.

Người dùng đính chính nguồn BaselineCE43 là v2 (không phải v1). Giữ nguyên reviewZIP/best8SHA1014204e… và recipe; notebook SCST V2 thay SOURCE_VERSION=/2. V1 giữ trong lịch sử nhưng đã superseded, không dùng để chạy. M2v231 không đổi.


08/12/2026 — Fix notebook serialization: Baseline CE43 V2 helper cell source was a character list. Normalize source to complete newline-terminated lines; retain joined code and all training payloads. Validate both standard joining and newline-joining readers before delivery. No model/Kaggle execution.

08/12/2026 — Second SCST review: source auth passed, CE bind found no matching downloaded identity; no input_source files in ZIP. Do not infer wrong model or change seed/version silently. Prepare CPU-only inventory of exact Baseline CE43 v2 and v1, metadata only, no weights/model/scorer/GPU. Record names and matching recipe/best receipts; no latest fallback.

08/12/2026 — User corrects Baseline CE43 source to v3. Deliver V3 SCST notebook, no v1/v2 probe required first. Keep reviewed CE best8 SHA and all training/source payloads and recipe; both source readers compile PASS. API/binary verification remains required at runtime. Earlier v2 empty/nonmatching Output failure is not proof of training defect.

09/12/2026 — Nhận ZIP resume M2 CE43 và lần thứ ba Baseline SCST43. Kiểm tra bản lưu bằng metadata, nguồn mã, caption và số học các điểm đã chấm; lưu cache text và SHA, không nạp trọng số hay chạy scorer/model. Không sửa bản thảo trước khi xác nhận kết quả và nguồn Save Version mới.

09/12/2026 — User yêu cầu dùng MCP thay vì mở trình duyệt cho Sheet. Dừng kiểm tra browser; chỉnh và xác minh ô/định dạng bằng connector MCP. Không tuyên bố đã xác nhận hiển thị các ô sau sửa bằng ảnh Google-rendered.

09/12/2026 — Nhận Baseline SCST43 recovery v18, nguồn cùng notebook ducanh2403/baseline-ce-seed43-fresh-ce10; train vẫn v14/CEv3. Audit metadata/source/caption/CHAIR/CIDEr saved arithmetic; so Full43 endpoint2, không rerank baseline, không tự sửa bản thảo hay chạy model/scorer. Sheet chỉ MCP theo user.

09/12/2026 — User yêu cầu McNemar Baseline SCST2→RCP-Cap SCST2 và họ Holm sáu phép trong bài. Tính từ CHAIR saved flags trên cùng5000IDs, không scorer/model; giữ họ năm cũ làm lịch sử. Kiểm thời gian worker cùng quy ướcmax/5000; không xem là decode-only benchmark. Không suy RCP tăng CHAIR ít hơn: TEST CE43 baseline chưa có; VALID cả hai +1.42pp. Bảng3 giữ – và giải thích.
