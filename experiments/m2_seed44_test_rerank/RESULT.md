# Seed44 CEbest7 TEST5000 + rerank hoàn tất

CheckpointCEsource ducanh3/notebook7bc83c4c76/250best7SHAb1da53a5…đãkhớp. V2searchtìm1filematching. ReviewZIP1243a5f5…complete; chưa có SaveVersion của lượtchấm.

| Cấu hình | BLEU1 | BLEU4 | METEOR | ROUGE-L | CIDEr | SPICE | CHAIRs% | CHAIRi% | Recall% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M2 seed44 |77,96|38,18|28,63|58,04|121,89|21,73|5,02|3,52|43,78|
| M2 seed44 + rerank |78,24|37,68|29,13|58,26|123,61|22,47|3,90|2,63|44,97|

Rerank tăng1,72CIDEr,giảm1,12ppCHAIRs/0,89ppCHAIRi,tăng1,19ppRecall;BLEU4giảm0,51. 86hếtcờ/30mới,McNemar exact2sidedp1,91827e-7,chưahiệuchỉnhđakiểmđịnh. KhôngquyCIDErgainchoM2architecturevìcùngcaptionertrướcsaurerank.

Nguồn/sourcehash/endpoint/top1replay/25kDCOscore/10kcaps/CHAIRRecall/sharedGT/meanCIDErperimagePASS. Khôngrerunmodel/scorerhost. Seed42TEST121,41/CHAIRs4,70→RR123,41/3,76;seed44hướngthayđổitươngtự. Seed43TESTreviewtrướccònbịAPIaccessdenied,chưađủ3seedđểbáomean±SD. Bảngchi tiết2seedtrongSEED42_44_TEST.csv.
