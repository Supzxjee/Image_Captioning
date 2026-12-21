# Baseline CE42 + xếp hạng lại

Import BASELINE_CE188_SEED42_TEST5000_RERANK_2GPU.ipynb trong Downloads. T4x2, Internet ON. Gắn hai Dataset vuthetam/mscoco-2014 có ảnhJPEG/metadata và ducanh2403/objectdetectionecache có objectdetectioncache.json. Không cần Secret haycheckpoint.

Ứng viênTESTv189 đãcó, giữcheckpointCE42v188best9. Chỉ chấm CLIP/đối tượng rồi chọncâu DCO=.3/.4/.3 như M2, cùngminmax/decoder-score/YOLOcache. Chấm8metrics vàRecall, top1 phải khớp119.9613CIDEr/CHAIRs5.22%; NLLtái dùng cùngcaptioner, không tính trên caption đãrerank. Không train/decode mới/đổi tham số.

Gửi baseline_ce188_seed42_rerank_test5000_run1_review.zip. GiữtoànbộOutput nhất làTEST/rerank/candidate_scores.json/captions/perimageCHAIR vàCLIPassetsreceipt đểphân tích tiếp màkhôngGPUlại. NếuCPUscorerlỗi khôngtrain/chấmCLIP lại tựđộng.

NotebookM2seed44 là lượttrainriêng. Kết quảBaseline+RRhiện tạichỉseed42, chưatrởthànhtrungbình3seed. Source experiments/baseline_ce_rerank; static/mock khôngphảiGPU/scorerPASS.
