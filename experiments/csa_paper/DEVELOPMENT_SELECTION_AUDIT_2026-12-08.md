# Nguồn gốc lựa chọn và TEST exposure — kiểm tra08/12/2026

## 1. Trọng số0,3/0,4/0,3

Mốc sớm nhất tìm thấy trong lịch sử repo của các tài liệu đang kiểm là commit1dd4dc1 ngày18/10/2026. `QFORMER_FIXED_RERANKING_ABLATION.md` tại commit đó ghi rõ bộ0,3/0,4/0,3 được giữ từvalidation củaPrompt-ConditionedQFormer và áp dụng vào candidatesTESTcủaQFormer cũ. Đây là bằng chứng tài liệu về nguồnVALID, không phải rawlog/sweep được kiểm lại ở lượt này; không suy ngày18/10 là ngày thực tế lần đầu chọn hoặc toàn dự án chưa từng xemTESTtrước đó.

ProtocolRERANK_VALID05/11 (f72d54d) khóa0,3/0,4/0,3 từ selectorQFormer; protocolTEST05/11 (0f511bc) áp dụngfixed sauVALID. V19008/11 quétVALIDtrênCONTROL180/PROMPT60 rồi giữ bộ gốc. V22908/12 làm tương tự trênCE179/SCST202; cả hai là xác minh về sau, không chứng minh cách chọn ban đầu trướcTEST. Không tìm thấy bằng chứng từ các nguồn đã kiểm về một gridTEST chọn ba trọng số này; điều đó không chứng minh chưa từng có tìm kiếmTESTngoài các nguồn đó.

Kết luận: có dấu vết bộ đã cố định trước các lượtTESThiện tại và được tài liệu cũ ghi nguồnVALID. Chưa đủ gọi là đã tái dựng đầy đủ rawinitialselection. Cách viết an toàn: “Giữ cố định trọng số(0,3;0,4;0,3) từ cấu hình trước; thực hiện khảo sátVALIDhồi cứu để đánh giá độ nhạy.” Không gọiv229làinitialpreTESTselection/globaloptimum.

## 2. CHECK3000

Đã kiểm lại manifest: TUNE2000 vàCHECK3000 rời nhau, hợp thành đúng5000IDcủabundleVALID, khônggiaoTEST199_LOCK5000; CHECK∩TEST=0. Captuređược xác minh cùngrefs/ID vàSCSThistoricalVALIDtop1. Split SHA256 `valid-weight-v1/42/{id}` nhưprotocol. CHECKlàphầnVALIDnội bộ đã có khả năng ảnhhưởngphát triển, khôngholdoutmới độc lập. Không trộn điểmCHECK-IDF với toànVALID/TEST-IDF.

## 3. Vì saoFullseed43 cho beamSCST

ProtocolbeamSCSTngày25/11 (c6f2e29) khởiđầudựkiếnFullCEseed42best9. Saulỗinguồnkhôngtìmthấy đúngcheckpoint42, amendmentV2 (fcb7330) ghilýdochuyểnCE43v179lànguồnđãrõ/đãaudit, ghi “not because of TEST score”. Cùngprotocolđổi cảRNG4342 vàmốcCEVALIDcùngseed. Đây là lýdo đượcghi trước lượtbeamSCST199/202, khôngphải suy từTESTsauđó.

Tuy nhiênSCSTsampled/greedy1500trướcđó đã cóseed42/43/44: `CSA_PER_CAPTION_THREE_SEEDS_SCST1500_TEST_RESULT.json`, commit868ecb4ngày18/11. Không được nói “seed43làseedSCSTduynhất đãtừngchạy”. Nênviết “nhánhbeamSCSThaiepoch hiện chỉđượcđánhgiá trênseed43; checkpointCEđượcchọn trênVALID; seed43đượcsửdụngvìnguồncheckpointxácminhđược”. CácseedđãxemTESTlàgiớihạnexposure, dùprotocolghilýdokhác.

SCSTepoch2đượcquyếtđịnhsauđãxemepoch1TEST200: protocol26/11 ghiđiềuđó; endpoint2khóatrướcTEST202, nhưngsốepochvẫnlàquátrìnhpháttriểnlặplại. KhônggọitoànchuỗichọnSCSTlàđánhgiáholdoutchưaxem. BaselineSCST43đangchuẩnbị sẽgiúpmatchedseed, khôngxóalịchsửTESTexposure.

## 4. Các lựa chọn kiến trúc và số version

229làsốSaveVersioncủanotebook, khôngphảisố229kiếntrúcđãso. NhưngdựánthựcsựđãxemTESTnhiềulầntrongpháttriển. Ví dụ `BANK_PROMPT_TEST_RESULT.json` ghiTESTv10, `SEMANTIC_STRENGTH_TEST_RESULT.json` ghiTESTv14; commit46f4161ngày10/11reviewstrengthTEST, sauđócommit0323747cùngngàychuyểnsangCSA-stylecascade/dualdecoder. Đây là bằngchứng chuỗipháttriểnđãtiếpxúcTEST, khôngthểkhẳngđịnhmọiquyếtđịnhđềudựaVALID.

ProtocolBANK_PROMPT_SCRATCH đãkhóa150noun/verbprototypes, cache175giữmax8objects/3relations vàUPTclass+IoUmatchedYOLO trướcTESTcủalượtđó. NhữngthôngsốđãcótrướcTESTmộtlượt khôngchứngminhnguồngốcbanđầuđượcchọntừVALIDtrướcmọiTEST. LượtnàychưatáidựngriênglịchsửquétK/slots/IoU/mapping trênmọinhánhhaymọinotebook; khôngsuyrằngchúngđãtuneTESThoặchoàntoànkhôngtuneTEST.

## Khuyến nghị báo cáo

Giữkếtquảđãcóvàđóngbăngmodel/recipe/weights trước cácseedđangchạy. BáoTESTlàbenchmarkđãđượcdùnglặptrongpháttriển, nêurủiroselectionbias; khôngtuyênbốholdoutđộclậphoặcmọilựachọnđượckhóatrướclầnxemTESTđầutiên. Ba seed vàmatchedSCSTgiúpđộổnđịnh/phépsosánh, khôngbiếnTESTcũthànhholdoutmới. Nếu cần bằngchứng độclậpmạnh hơn, chốtphươngpháprồiđánhgiá trênnguồndữliệumới chưađượcdùngchọnthiếtkế; khôngtựmởthínghiệmmớitronglượtnày.

KhôngchạyTorch/model/scorer/Kaggle, khôngsửabảnthảo/Sheet. Chỉđọclog/protocol/Git vàmetadataID. Kếtluậngiớihạnởcácnguồnđãkiểm, khôngphảichứngnhậncomprehensiveabsenceofleakage.
