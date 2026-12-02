# Baseline visual B/32 — hoàn tất CE10, output v261

Nguồn cuối user xác nhận: `ducanh2403/2-vi-cai-kia-qua-nhieu/261`. Các số251/61 trước đó được sửa thành261, không dùng làm nguồn checkpoint. ZIP review SHA f1090a19…; checkpoint không nằm trong ZIP. Giữ toàn bộ Output261, đặc biệt best.bin/checkpoint.bin.

Lượt freshseed42 hoàn tất10epoch,177110update,5667470captionevents trên113287TRAIN; VALID5000. Accelerate1.15/DDP2GPU/FP32, global32, paralleldecoder3/dropout.2, khôngsharing/SCST/rerank/TEST.64update preflight bỏ đi; causal/gradientparity/full32+tail27/beamrescore PASS.47source SHA khớp notebookV3. Sharedinitial tensors và software trùng baselineB16 nguồn188.

Best=maxVALIDCIDEr ởepoch10, đồng thời là checkpoint cuối; SHA hai receipt cùng18822f358b54b7807416edc245d9f4fffbcdfb47696bc3da4d7493662d1554be. Epochcursor11 là trạng thái đã kết thúc10epoch, không phải đã train epoch11.

| Độ đo trên VALID5000 | Baseline B/16 (best9) | Baseline B/32 (best10) |
|---|---:|---:|
| BLEU-1 |77,87|76,46|
| BLEU-4 |37,89|36,46|
| ROUGE-L |57,90|56,64|
| CIDEr |119,14|112,91|
| CHAIRs (%) |5,70|8,90|
| CHAIRi (%) |3,99|6,32|
| Recall (%) |42,64|41,54|
| VALID NLL |2,1942|2,2789|

Các điểm caption được nhân100; CHAIR thấp hơn tốt hơn. B32−B16 CIDEr−6,2269; CHAIRs+3,20điểmphầntrăm,285→445captionflags; CHAIRi+2,3289điểmphầntrăm. Đây là cờ của evaluator, không phải xác nhận 160ảnh mới sai bởi người chấm. METEOR/SPICE/TEST chưa đo.

CIDEr từngepoch B32:92,57;99,81;105,45;108,09;108,95;110,73;111,66;111,61;112,79;112,91. Epoch9→10 chỉ+0,1208điểm; chưa chứng minh hội tụ và không tự kéo dài lịch10epoch. Thời gian worker12228,34s≈3h23m48, gồmtrain+VALID định kỳ, khôngsetup/finalqualityscoring/tổngquota. B16worker19496,71s≈5h24m57; thấp hơn khoảng37,28% elapsed trong hai lượt, không phải benchmark tốc độ có kiểm soát. Metadata prepare18,15s, khôngcopyfullfeature.

Audittext/metadata:137ZIPfiles cache một lần;47sourceSHA;1780logrows đúngcursor/exposure;10×5000caption IDs cùngVALID;CIDEr per-imagemeans, NLL weightedtoken aggregates, hashes toàn bộevaluationpayload,5000CHAIRcaptions/counts khớp. Không importTorch/model/checkpointbinary hoặc chạy metric scorer local. Best/final binary chỉ được xác nhận qua receipt và user-run source checks; không độc lập tải/đọc weights.

Giới hạn: mộtseed,VALID dùng chọncheckpoint vàpháttriển; producer/interpolation/precision của B32 khácB16, không quy hết cho patchsize. H5 encoder identity dựa user-declared reviewed snapshot, exactproducerrevision/noCrop chưa xác minh độc lập. Chưa có FullB32 kết quả để tính mức tăngcủaM2/M3 trên cùngvisual. Khuyến nghị giữB16 làm mốcchính,hoàn tất FullB32 đãchuẩnbị trước quyết địnhchuyểnbackbone; không tựtrainthêm/SCST/chấmTEST hoặc sửa bài báo.
