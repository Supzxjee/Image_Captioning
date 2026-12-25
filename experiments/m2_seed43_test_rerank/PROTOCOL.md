# M2 CE43 v232 best8 TEST + rerank

User yêu cầu chấm TEST seed43 kèm rerank để hoàn thiện42/43/44. Checkpoint ducanh3/notebook7bc83c4c76/232 best8 SHAefe20c3b1f76deff965c3f6c7724a5dcacbb2c46f62174dbf99c910f29957bf5, VALIDCIDEr1.2071377467630826. Lấy best.bin qua APIexactversion hoặc filemountedSHAkhớp. Khônglấy latest10 hay SCST.

Kế thừa M2CE42 TEST đã chạy và cùng bank-only model49.239288M, strictstate/sourcehash/identityseed43/bestcursor8/141688updates. TEST5000/FP32/beam5/max20/rawlogprob/vocab/scorers không đổi. GiữnguồnTorchtraining2.11cu128 củaidentity, runtimecu128/cu130theopolicycũ, actualchecktrướcmodel.

Chấm top1 vàrerankDCO.3/.4/.3 trongmột notebook, cùng CLIP/detectorcache/selector củaCE42. Lưu25kbeam trướcscorer; top1result riêng trướcRR. Haiđầu ra phải cócùngtop1metric trong1e-7. NLLsamecaptioner lịch sử top1, khônggọi làlikelihoodcâuRR. Khôngtrain/chọnseed/checkpoint/trọngsốtrênTEST. Cap4h gồmsetup/GPU/CPU, giữOutputnếulỗi đểrecoverkhôngdecodeGPUlại. Hostchỉstatic/mockmetadata.
