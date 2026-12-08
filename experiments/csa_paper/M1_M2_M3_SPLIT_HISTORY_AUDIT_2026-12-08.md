# Kiểm tra VALID/TEST từ lúc dùng M1–M2–M3

> Bổ sung sau xác nhận của người thực hiện ngày 08/12: các lượt TEST định kỳ phục vụ báo cáo tuần. Không suy việc đánh giá TEST rồi phát triển tiếp thành bằng chứng đã dùng TEST chọn thiết kế. Báo cáo diễn giải cập nhật: [BAO_CAO_SU_DUNG_DU_LIEU_M1_M2_M3.md](BAO_CAO_SU_DUNG_DU_LIEU_M1_M2_M3.md). Timeline bên dưới giữ làm bằng chứng thứ tự, không phải kết luận nhân quả về động cơ lựa chọn.

08/12/2026. Phạm vi: ngân hàng TRAIN(M1), encoder bank/visual(M2), promptgắnvùng(M3); phân biệt tiền thânROI05/11, patch-bankpromptđầutiên10/11 và kiến trúc per-captioncuối11–12/11. Khônggộpmọinhánhcũthànhmộtmôhìnhhoặcsuyquyếtđịnhchỉtừthứtựcommit.

## Kết luận đã kiểm

- Dữ liệu họcM1: danh sáchlemmađượclọc từtrain/restval; `run_lemma_correction.py` bỏmọisplitkhác. KhôngdùngcaptionVALID/TEST đểlậpngânhàngtrongmãđãkiểm.
- CEcủaM2/M3: `full_data.py` tạoTRAIN=train+restvalvàVALID=val, rows=train+val; TRAINupdatesgiớihạn113287ảnh/566747captionevents, khôngTESTfeatures. VALIDđượcdecodeđịnhkỳvàchọnmaxCIDEr, khôngbackpropVALID/TESTtrongrunnerđãkiểm.
- FullCEseed42 selectionmetadata ghi rõmaxVALIDCIDEr10epoch,tieearliest,best9,test_used=false. Đãkiểmriênghistory10epochcủaseed43/44: maxVALIDđúngbestreceipt lầnlượtepoch8/7, identityseedđúng,test_used=false. KhôngthấythaybestbằngepochcóTESTcao hơntrongcácnguồnnày.
- Nhiềupilots/cáchgiảimã/SCSTđượcquyếtđịnh trênVALID. Khôngđượcgọi tấtcảpháttriểnlàTEST-tuning.
- DựánvẫnxemTESTgiữacácvòngrồipháttriểntiếp. Vìvậycũngkhôngđượcgọi toànchuỗikiếntrúcđượcthiếtkếvàchọnchỉtrênVALID vớiTESThoàntoànchưaxem.

## Chuỗi bằng chứng

| Giai đoạn | TRAIN/VALID | TEST và thay đổi tiếp theo | Kết luận đúng phạm vi |
|---|---|---|---|
| 01–02/11 M1+M2 | Modelcore/smokevàbankTRAIN; bank130từTRAINPOS/CLIP | CócácbenchmarkTESTCSA/NoCSA04/11trướcM3 | KhônggọiM3bắtđầutừdựánchưatiếpxúcTEST |
| 05/11 thêmM3ROI | Scope reconciliationghiM3đượcđưatrởlạivìyêucầuđềcương; pairedpilot500đoVALID5000, khôngTEST | TESTCSAđãcótrướcđó | Lýdođượcghilàyêucầuđềtài, khôngphảibằngchứngM3đượcchọnvìTEST |
| 06/11CONTROL/PROMPTscratch | FullCE10chọnmaxVALID; SCSTcũngđoVALID | SauđóprotocolkhóaTESTcủaCONTROL180/PROMPT60,normal/zero/shuffle vàrerankfixed | MộtlượtTESTkhóatrướcđánhgiá, nhưngtoàndựánđãexpose |
| 10/11 bank+promptpatchđầutiên | v9freshCE10,best9từVALID; C119,094→120,580 | TESTv10 C120,514→120,452; sauđóthêmstrengthgate | ĐãxemTESTgiữacácphiênbản; khôngthểchỉdựaprotocol“noTESTdevelopment”đểbỏqualịchsử |
| 10/11 strengthgate | v12best8từVALID; gateđềxuấtcódựaphântíchcơchếfusion, khôngchứngminhscoreTESTlànguyênnhân | TESTv14 C120,910; rồixemlạibàigốcvàchuyểncascade/dualdecoder | Exposure rõ; thứtựnàykhôngtựchứngminhtừngthôngsốK/slot/IoUđãtuneTEST |
| 11–12/11cấutrúccuốiper-caption | ModelM1M2M3đãkhóatrướcfullCE;10epoch,best9từVALIDC120,296 | TESTtop1C121,638(277851d) rồiTESTrerank125,23(fbbfbe9); sauđóVALIDrerankreference(cd3c8eb) | Khôngphảichọnbest9trênTEST. RiêngthứtựVALIDrerankreferencecủabảncuốilàsauTESTrerank |
| 12–14/11SCSTbounded | XE+SCST500/2500đoVALID; SCSTonly1000/1500đoVALID;3000trượtVALIDgate | Chỉendpoint1500đãkhóađượcchấmTEST; khôngthấy3000đượcgiữthay1500vìTEST | Phầncải tiếnnàycódecisiongateVALIDthựctế |
| Cácđềxuấtdecoder/promptkhác | Promptguidedbeam/promptcontrast,relationaudit/objectslot/ROI/spatial/RegionCLIP/RCA chủyếuTRAIN/VALIDtheoartifactsthínghiệm; khôngđưachúngvàokiếntrúccuốihiệntại | ĐượcthửsaukhiTESTmôhìnhgốcđãđượcxem | KhôngcoichỉthửnhánhmớilàtuneTESTtrựctiếp; cũngkhônggọidựánfreshholdout |
| FullCEseed43/44 | CùngarchitectureCE10,maxVALIDbest8/7;TESTsauđóchỉđánhgiácheckpointđãkhóa | NhiềuseedđãđượcbáoTEST | KhôngthấybestepochchọnTEST; vẫnphảibáođủseed |
| 25–26/11beamSCST | Đầu tiênVALIDepoch1,seed43cónguồnCErõ; nguồn/lýdođãghiprotocol | TESTepoch1v200đãxemrồiquyếtđịnhepoch2; endpoint2khóatrướcTESTv202 | TrainingbudgetđượcmởrộngsauTESTexposure; khôngđồngnghĩachọncheckpointởtrongepochbằngTEST |

## Trả lời câu hỏi

**Huấn luyện:TRAIN. Chọncheckpointvànhiềupilots:VALID. Toànquátrìnhpháttriển:đãxemcảVALIDvàTEST, cóTESTđánhgiágiữacácphiênbảnrồitiếptụcpháttriển.** Khôngchứngminhcógradient/labelleakageTESTởrunnerđãkiểm; rủirolàdevelopment/selectionbias. Khôngtuyênbốmọiquyếtđịnhkiếntrúcđượclấy từTESThoặctấtcảchỉdựaVALID.

Cầnđínhchínhcáchdiễnđạtlượttrước: việcTESTv14đượcreviewtrướccommitđổicấutrúclàbằngchứngEXPOSURE, khôngtựnólàbằngchứngnhânquảrằngngườipháttriểnđãchọntừngthiếtkếvìTEST. Ngượclại, việcchọncheckpointbằngVALIDkhôngđủchứngminhtoànquytrìnhkhôngchịuảnhhưởngTEST.

Nếuchỉxét**kiếntrúcM1M2M3cuốiđãcốđịnhsau11/11**, chưathấylướiTESTđểchọnK150/slot8+3/IoU.5/maskvàkhôngthấychọnCEbestbằngTESTtrongcácnguồnđãkiểm. CácpilotVALIDcóthật. Nhưngkhôngxóanhữngnhánhngữ nghĩađãTESTtrướcđóvàviệcmởrộngSCSTsauTEST.

## Nguồn cụ thể

- csa_paper/run_lemma_correction.py; PROMPT_SCOPE_RECONCILIATION_2026-11-05.md; PROMPT_PILOT_PROTOCOL.md; PROMPT_TEST_PROTOCOL.md.
- clip_patch_baseline/BANK_PROMPT_SCRATCH_PROTOCOL.md; BANK_PROMPT_RESULT.md; BANK_PROMPT_TEST_RESULT.md; SEMANTIC_STRENGTH_PROTOCOL.md; SEMANTIC_STRENGTH_TEST_RESULT.md; CSA_STRUCTURE_PROTOCOL.md.
- clip_patch_baseline/full_data.py, run_csa_full.py; CSA_PER_CAPTION_FULL_XE10_RESULT.json; CSA_PER_CAPTION_H5_SEED43_FULL_XE10_RESULT.json; CSA_PER_CAPTION_H5_SEED44_FULL_XE10_RESULT.json; CSA_SCST_XE2500_VALID_RESULT.json; CSA_SCST_ONLY3000_RERANK_VALID_RESULT.json; PROMPT_GUIDED_BEAM_VALID5000_RESULT.json; PROMPT_CONTRAST_BEAM_VALID5000_RESULT.json.
- beam_scst_epoch1/PROTOCOL.md vàbeam_scst_epoch2/PROTOCOL.md.
- Git fc14137→cc6a20e;46f4161→03873bc→0323747;5eb0122→3eaeedc→32f04a7→277851d→48ee1ed→fbbfbe9→d324d89→cd3c8eb. CommitdatekhôngthaychoKaggleruntime; dùngthứtựlưutrữvàprotocol/resultđểđốichiếu, khôngsuychínhxácngàybắtđầuthựcnghiệm.

KhôngchạyTorch/model/scorer/Kaggle, khôngđọclạiZIPhoặcsửamanuscript. Đây là kiểm tra cácnguồnđãdẫn, khôngchứngnhậnđãtáidựngmọiquyếtđịnhngoàilog.
