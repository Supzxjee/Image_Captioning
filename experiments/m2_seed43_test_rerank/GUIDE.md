# TEST seed43 kèm rerank

Notebook Downloads/M2_CE43_V232_TEST5000_RERANK_2GPU.ipynb. KaggleT4x2, InternetON. Gắn ducanh2403/visual-cache, vuthetam/mscoco-2014(JSON vàảnhJPEG) và ducanh2403/objectdetectionecache. Bật Secretcodex hoặcKAGGLE_API_TOKEN cóquyền đọc ducanh3/notebook7bc83c4c76/232. CHECKPOINT_ROOT trống tải best.bin qua APIv232, kiểmSHAefe20c3b…; nếuđãmount điềnfilehoặcroot.

Chỉđánhgiá CEseed43best8. Khônggắnbankcache/prompt/UPT. 5000TEST,5beam,max20,FP32 nhưseed42. Xuất top1+RRDCO.3/.4/.3,cùngCLIP/detector/normalization. BankM2 lấy từcheckpoint. Khôngtrain/chọncheckpointhayweighttrênTEST.

Gửi m2_ce43_v232_test5000_rerank_run1_review.zip vàsốSaveVersion. GiữtoànbộOutput nhấtlàtop1_result.json,beam,candidate_scores,CHAIRperimage đểchấmCPUtiếp nếulỗi. ReviewZIPkhôngweight. Cap4h trongmãkhôngETA. Static/mockmetadataPASS,chưaTorch/checkpointGPU/CLIP/scorer trênhost.
