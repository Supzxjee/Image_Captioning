# M2-only v232 → hai epoch beam SCST — 14/12/2026

Người dùng chốt bỏ M3, không cần cơ chế prompt gắn vùng nữa; yêu cầu notebook M2-only v232 học2epoch SCST cùng cấu hình baseline seed43. Không tự chạy mô hình/Kaggle.

- CE nguồn ducanh3/notebook7bc83c4c76/232, seed43, đủCE10/177110updates. Best8 theoVALID CIDEr1.2071377467630826; SHAefe20c3b1f76deff965c3f6c7724a5dcacbb2c46f62174dbf99c910f29957bf5. Không lấy latest10, không Fullv179/202.
- Giữ đúng thuật toán beamSCST baseline thực tế v14:113287ảnhTRAIN/epoch,3541updates/epoch,2epochs7082updates; seed4342+rank; original sealed cache once/no shuffle; global32,local4×accum4×2GPU;beam5,max20,denominator20,mean5rewardbaseline,trainmode,FP32/noTF32. Adam4e-6,betas(.9,.99),eps1e-8,weightdecay0; CEweight0,khôngobjectreward,khônggradientclip(thực tế chỉ đo norm vớiinf).
- Chỉ thay captioner visual-only bằng BankOnlyCaptioner từCE232;49239288trainableparams; buffersnouns/verbs lấy trực tiếp checkpoint, không cần cacheprompt hoặc Datasetbankngoài. Strictload và CEidentity/sourceSHA trướctrain; giữ M1/M2/decoder, khôngM3.
- Preflight trênGPU do người dùng chạy: beamparity/gradient/tail7/throughput rồi khởi tạo lại từCEbest; không học tiếp từ các update đo thử. Kiểm gradient bổ sung M2; phần loss/beam/reward/batching giữ byte-identicalbaseline.
- Đánh giá như notebookbaseline: VALIDepoch1/2 và TESTepoch2cốđịnh, khôngrerank/khôngchọntrênTEST. Lưu5beamsđểtáisdụng. Không tuyên bốTESTchưa từng xem; user đã xemTEST trước đây.
- Dùng cachefullKarpathyV1/visual-cache/mscoco-2014; tải CEquaAPIexactversion, bậtSecretcodex hoặcKAGGLE_API_TOKEN. Khôngtải latest. Timer10h nhưbaseline,checkpoint địnhkỳ100updatesvà gầncap; resume nguyênAdam/RNG/cursor quaRESUME_ROOT nếu cần. Đây làstopcap,khôngETAhoặcbilling.
- Runtimepolicy giữcácCUDAwheelTorch2.11.0+cu128/cu130đãquan sát, chấp nhậntraining/inferencecùngcu130đểkhônglặplỗiguardbaseline. KhôngtựcàiTorch.
- Static/stdlibchecks:payloadSHA/compile/notebooksource<1MB/serialization/bindingwrongmodelwrongseed/SHA/model166statekeys/nobankshape/recipeAST. KhôngTorch/localforward/autograd/CUDA/scorer.

## Amendment 14/12/2026 — user approved fixed TEST rerank

Thêm rerank TEST epoch2 trong cùng notebook, tái sử dụng đúng5beam đã lưu; không đổi training source/identity, không thêm decode, không tuning. Giữ VALID1/2 top1 như trước. D/C/O=.3/.4/.3, CLIP B16 revision và SHA assets, detector cache cùng quy tắc đã dùng trong bài. Gắn thêm objectdetectionecache; JPEG dùng mscoco-2014 đã có. Không cần prompt-test-cache vì M3 đã bỏ. Tách TEST top1 và TEST/rerank; lưu score/selected ranks/candidate receipt trước CPU metrics. Rerank thất bại vẫn giữ đủ training/top1 output. Chưa chạy GPU/API/model/scorer.

## 15/12/2026 — Phân tích sau SCST

Dùng lại 5 ứng viên mỗi ảnh của M2 seed 43. So sánh D, C, O, DC, DO, CO, DCO theo complete_selection.py với tỷ lệ 3/4/3 chuẩn hóa trên các thành phần còn lại. Kiểm tra chọn câu bằng metadata, đối chiếu D và DCO với kết quả gốc. Người dùng chạy bộ chấm CPU cho BLEU-4, CIDEr, CHAIRs/i. Giữ DCO cố định. Chọn có chủ đích ví dụ cơ sở → M2, M2 → DCO và thất bại, đối chiếu ảnh và cờ CHAIR. Bản thảo riêng bỏ M3, tách CE42 và SCST43.
