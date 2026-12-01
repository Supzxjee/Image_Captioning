# Baseline + hai epoch SCST — kết quả kiểm tra ngày01/12/2026

**Hoàn tất cả hai epoch và TEST đủ8chỉ số.** Người dùng báo output **v209**, chưa xác nhận riêng owner/slug; không lấy đường dẫn nguồnCE trong log làm bằng chứng về notebook chứa output mới. NguồnCE đã khóa là `ducanh3/notebook7bc83c4c76/188`, baseline seed42/best9/SHA1eade1fc…. [Số và audit](RUN1_RESULT.json), [ZIP manifest](RUN1_ZIP_MANIFEST.json), [protocol trước chạy](PROTOCOL.md).

## Kết quả TEST5000

Caption metrics nhân100, CHAIR là%. Baseline và Full trong hai cột SCST đều lấy top1beam5/max20, chưa rerank. Full+rerank là kết quả hệ thống bổ sung, không dùng để quy lợi ích riêng cho căn chỉnh.

| Thang đo | Baseline CE | Baseline + SCST2 | Full + SCST2 | Full + SCST2 + rerank |
|---|---:|---:|---:|---:|
| BLEU-1 |77,75|80,44|81,44|82,06|
| BLEU-4 |37,73|39,61|40,36|40,04|
| METEOR |28,45|28,54|29,12|29,34|
| ROUGE-L |57,93|59,10|59,35|59,48|
| CIDEr |119,96|128,40|132,55|132,85|
| SPICE |21,38|22,33|23,06|23,55|
| CHAIRs |5,22|7,18|5,42|4,04|
| CHAIRi |3,69|4,69|3,56|2,69|

Full nguồn202/seed43; baseline nguồn188/seed42. So với baseline cùng SCST2, **Full trước rerank có CIDEr cao hơn4,1477điểm; CHAIRs thấp hơn1,76điểm phần trăm; CHAIRi thấp hơn1,1353điểm phần trăm**. Cả6chỉ số chất lượng caption đều cao hơn. CHAIR gắn cờ359caption ở baseline và271ởFull, chênh ròng88/5000, tương đương giảm24,51% số caption bị gắn cờ. Đây là so sánh hệ thống quan sát được, không phải88lỗi đã được người chấm ảnh xác nhận.

Trong chính baseline42, SCST tăng CIDEr119,9613→128,3998(+8,4384), nhưng CHAIRs tăng5,22→7,18%(+1,96điểm phần trăm); CHAIRi tăng3,6854→4,6932%. Vì vậy, SCST có lợi choCIDEr nhưng không tự giải quyết ảo giác. Full43 cũng tăng CHAIRs sauSCST so với chính bảnCE của nó; không tuyên bố SCST cải thiện mọi mặt.

## VALID và thời gian

| Mốc baseline42 | CIDEr | CHAIRs | CHAIRi | NLL |
|---|---:|---:|---:|---:|
| CE best9 |119,14|5,70|3,99|2,1942|
| SCST epoch1 |122,80|6,38|4,35|3,1737|
| SCST epoch2 |127,86|7,76|5,15|3,6386|

Epoch2 TEST được định trước, không chọn theoTEST hoặc đổi sang endpoint thuận lợi hơn. Hai epoch113.287ảnh/epoch,3.541update/epoch,7.082tổng/226.574imageevents; tail7mỗi epoch được kiểm tra. Train worker20.227,83giây≈5giờ37phút08giây, chưa gồmsetup/VALID/TEST/scorer hoặc cách tínhGPUquota. TESTworker dài nhất163,56giây. Không dùng thời gian khác công việc/khác phiên để kết luận tốc độ hơnFull.

## Kiểm tra và bảo toàn

- 162ZIPmembers được đọc một lần và cache text;40sourceSHA khớp notebook đã giao.16.183kiểm tra metadata/text/count PASS; không importTorch thật, chạy mô hình, loadbinary hay chạy lại metric scorer trên máy.
- Hai rank cùngidentity; đúngbaseline29.553.424tham số, purebeam-meanSCST/FP32/DDP/global32/Adam4e-6. Preflight6update được bỏ; kiểmbeam/EOS/autograd/gradientbốn nhómcore/tail7.285dòngtraininglog khớpepoch/update/cursor và hữu hạn. Adam/RNG liên tục theo mãsource vàreceipt; review không chứabinary để kiểm lại state thực.
- VALID5000 hai endpoint đồngcohort, TEST5000 tách biệt. Mỗi phase có25.000beam, hashworker/caption/beam/seal/ref khớp; tái dựngchuỗi từtoken+vocabulary và toàn bộtop1. CIDEr/SPICEsavedmeans, CHAIRintegercounts/ratios/Recall, NLLsums được tính lại; không tính lạiBLEU/METEOR/SPICE từảnh/caption.
- TESTreference bytes khớpFull202 vàbaselineCE189; referencePTB khớpbaselineCE; tokenizer/metric/JAR/Javaassetdigests bằng nhau. Fullrerank không lưureferencePTB nên không khẳng định byte-identicalPTB trực tiếp vớiFull. RuntimeTorch ởlượt nàycu128.
- `run_status.complete=true`; nhãnphase cuối vẫn làTEST_CPU_metrics do cáchghi runner, không phải lỗi. Không cófailure.txt. Giữ toàn bộOutput209, không chỉZIPreview.

Checkpoint epoch1 exportSHA `0aa14ec81a31800fa86116d4173a5b528d90f4b9f06e82f6ee271dfb2b8e1fb1`; epoch2exportSHA `b041118ec5abb3ca20ec29e3cb4a35915c22bba1cf927e46c03f8e7f487c9edd`; latestmodel+Adam+RNGSHA `94a65d3821b04a42562e4ecce3ea3c5c228a6a2579a3f74744cf044c84bcbdf7`. CácSHA này làreceipt người dùng chạy, chưa đối chiếubinary trênmáy.

## Diễn giải để viết bài

Đối chứng mới loại bỏ cáchso sánh thiếu lịch học “Full+SCST so với baseline chỉCE”: khi baseline cũng học2epochSCST, Full vẫn có điểm chất lượng caption cao hơn và CHAIR thấp hơn trong các lượt đã chạy. Bằng chứng này củng cố giá trị của **toàn bộ mô hình có nhánh ngữ nghĩa**, nhưng chưa tách riêng M3/chữprompt khỏiM2/ROI/tham số/seed. Baseline42 vàFull43 khácseed, checkpointCE và29,55M/53,18Mtham số; mộtlượt không đại diện độbất địnhseed. BootstrapM3 đã có vẫn phải trìnhbày giới hạn riêng, không được thay bằng kết luận từ bảng này.

Khuyến nghị: đưa đối chứng này vào bảnthảo, chốt kết quảCE/SCST/rerank thành các nhóm rõràng và bắt đầu viết. Không tự mởepoch3, retuneTEST, rerankbaseline hoặc trainseedmới. Không sửaWord/LaTeX trong công việc kiểmZIP này.
