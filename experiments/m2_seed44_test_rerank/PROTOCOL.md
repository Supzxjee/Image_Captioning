# CE44 v250 TEST + rerank

Theo kếhoạch chấmba seed sauCE, chuẩn bịTEST44 saukhiusergửireview vàxácnhậnv250. Seed44CE10hoànthành/177110updates, bestepoch7 SHA b1da53a59d324d8e01da9febbb3f15af9a3402ae4d3e555ef033576978c0a52e. Nguồnducanh3/notebook7bc83c4c76/250; khônglấylatestepoch10. Bestcursor8/123977updates/3967229captionevents đượckiểmtratrướcmodel.

GiữTEST5000/beam5/max20/FP32, modelM2 vàvocabulary/cácscorer. RRcùngDCO.3/.4/.3/CLIP/detectorcache như42/43. Khôngtrain/tunetrênTEST. Lưu top1 riêng rồi kiểmRRtop1khớp. ChạyKaggleuserT4x2, 3DSvisual-cache/mscoco-2014/objectdetectionecache, Secretquyềnđọcv250 hoặcmountedbest.bin. Cap4h, hostchỉstatic/mockmetadata,khôngTorchmodel/scorer.

## V2 sửa chọn checkpoint
V1 dừng len(matches)!=1 sauAPI tải best.bin từfolderinput_sourcelồng nhau. Logkhôngcho biếtmatches=0 hay>1. V2 nhận>=1file khớpSHAđãkhóa, chọnpathítlồngnhất vàghi checkpoint_search.jsonmọicandidateSHA. KhôngnhậnfilekhácSHA. Mock2bảnsaoidentical/foreign/directfileđãqua, chưaactualbinaryuser. OutputV2riêng, khôngđổidecode/RR.
