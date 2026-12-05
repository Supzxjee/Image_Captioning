# Đổi trình bày theo PDF mẫu — 01/12/2026

Người dùng yêu cầu “trình bày như này” sau khi gửi PDF 1.+412.pdf. Chốt tạo bản LaTeX mới theo bố cục mẫu; giữ bản v1 và PDF tham khảo nguyên trạng. Tham khảo hình thức, không chuyển phương pháp/số liệu của tác giả khác thành kết quả của dự án.

Áp dụng Cambria, một cột, khổ 205 × 285 mm, lề 18 mm, thân 10 pt, tóm tắt 9 pt, tiêu đề 14 pt in hoa, mục La Mã, tiểu mục A/B/C, bảng có đường kẻ, caption nghiêng, số trang ở đầu. Không giả tên tác giả hoặc nhãn HUFLIT Journal of Science. Khối tác giả cấu hình được nhưng để trống, đầu trang đầu dùng “Bản thảo bài báo khoa học”. Không tự thêm nội dung tiếng Anh vì yêu cầu hiện tại là tiếng Việt.

Chỉ đổi định dạng và tham chiếu số mục sang La Mã; giữ công thức, số liệu, caption định tính, hình, tài liệu tham khảo, các giới hạn và kết luận. Thay đổi font máy Windows dùng Cambria có sẵn, không đóng gói font Microsoft; bản nguồn có fallback TeX Gyre Termes nếu máy/Overleaf chưa có Cambria. Biên dịch, render và rà từng trang trước giao PDF và ZIP mới. Không chạy mô hình/scorer/Kaggle.

## Điều chỉnh theo phản hồi trong lúc làm

Người dùng làm rõ: “k cần giống hết từ đầu đến cuối đâu chỉ là xem họ trình bày thôi”. Vì vậy mẫu chỉ là tham khảo cách tổ chức và giải thích, không phải yêu cầu sao chép template. Bỏ khoảng trống giữ chỗ tác giả khi chưa có thông tin; giữ lựa chọn một cột dễ đọc. Chỉnh lời văn theo vai trò → cơ chế → đầu ra, bổ sung đoạn dẫn M3/rerank và định nghĩa cấu hình; lược các câu giải thích kiểu trao đổi học tập. Bảng số, các công thức đã đánh số và giới hạn thực nghiệm giữ nguyên. Không sao chép nội dung khoa học của PDF tham khảo, không tự thêm thực nghiệm.

## V3 — đưa pipeline tổng quan đã duyệt vào bài báo

Người dùng xem pipeline gọn và yêu cầu “ok sửa lại bài báo nhé”. Thay duy nhất hình tổng quan bằng bản đã duyệt (PDF vector), cập nhật đoạn dẫn và caption để giải thích nhánh M1, prompt riêng ảnh, hai bộ nhớ và lựa chọn năm ứng viên. Giữ hình M3 chi tiết và phụ lục M1/M2. Không thay kiến trúc, công thức, số liệu hay kết luận. Biên dịch/rà bố cục lại toàn bộ PDF, xuất Downloads v3 và ZIP tự chứa; v1/v2 đã giao giữ nguyên.

Rà trang v3 phát hiện hình M3 nổi lên giữa đoạn giải thích kéo qua hai trang. Giữ hình M3 tại vị trí khai báo và dành đủ chỗ cho tiêu đề phần thực nghiệm; chỉ sửa phân trang, không đổi nội dung.

## V4 — hoàn chỉnh theo layout và so sánh công trình công bố

Người dùng yêu cầu bản hoàn chỉnh, đặc biệt mục4.1 Kết quả định lượng có bảng đối chiếu công trình gần đây và các công trình đó được phân tích ởI/II. Chốt giữLaTeXtiếngViệt, pipeline gọn đã duyệt; viết lại phầnI theo mạch problem/importance→priorworks→gap→approach/mechanism→contributions→layout. PhầnIV có ba đầu mục không đánh số về dữ liệu, cài đặt, độ đo trước4.1; tiếp theo4.2định tính,4.3ablation/seed,4.4chi phí,4.5thảo luận. Cách này giữ thứ tự nội dung của layout và đúng tên4.1 mà người dùng nhấn mạnh.

Nguồn so sánh đang kiểm chứng: SmallCap(CVPR2023), OSIC(IJCAI2024), ViPCap(AAAI2025), VRST(ScientificReports2025). Chỉ lấy hàng kết quả của chính phương pháp trong nguồn gốc, COCO Karpathy offline/singlemodel; táchCE/CIDErRL, không lấy online/ensemble hoặc điểm của phương pháp khác được họ dẫn lại. Ghibackbone/decoder/dữ liệu/epoch/beamkhác nếu biết; chỉ là đối chiếu công bố, không đối chứng kiểm soát/SOTAclaim. Không đoán giá trị thiếu hoặcFLOPs, không chạy mô hình/scorer/Kaggle. Tất cả source URL/table/page, metric và trạng thái xác minh được lưu trongLITERATURE_COMPARISON.json; chỉ đưa hàng đã xác minh vào bản giao. Giữ nguyên kết quả nội bộ, bootstrap và giới hạnseed/capacity/TEST.

### V4 — kết quả kiểm tra và bàn giao

Đã kiểm nguồn gốc bốn công trình và táchCE/RL; bảng SmallCap dùngGPT-2Base119.7, VRST dùngsinglemodel138.9 thay vìensemble141.9. Natureweb bịredirect, dùngfull-textXML do nhà xuất bản nộp tạiEuropePMC; AAAIHTML bịBotStopper, dùngPDFfinal của tác giả vàmetadataDOICrossref. BaPDFbảng1 đãrender/xem, VRSTbảng1 kiểm các ôXML. Tất cả4 phương pháp được dẫnI và phân tíchII, cóbibliographyvenues/DOIs phù hợp.

PDF12trang đãrender/xemđủ, khôngtràn/cắt hoặcundefinedreference.42kiểm tra PDF/content/source PASS và3kiểm traZIP PASS; giữ nguyên số liệu nội bộ,10equations,8caption vàhình đãduyệt. Nguồn5bảng,23references, layoutaudit vàliteraturemanifest tựchứa trongZIP. FLOPschưađo, khônginvent; costtiming giữ đúngphạmviworker. BảnDownloads v4 giữ cácbảnđãgiao nguyêntrạng. Khôngchạymodel/scorer/Kaggle hoặcghiSheet.

## V5 — tập trung câu chuyện phương pháp vào bộ thích nghi prompt–vùng

Người dùng đồng ý thử đề xuất trình bày tập trung sau khi đối chiếu hình/mô tả CSA. Phạm vi là biên tập MụcIII: tổng quan→nền thị giác–ngữ nghĩa(M1/M2)→M3 theo liên kết/slot/mặt nạ/cập nhật→decoder→huấn luyện→lựa chọn caption. Rút phần kể thao tác, giải thích rõ đầu vào/vai trò/đầu ra và thêm một ví dụ giả định xuyên suốt người–xe đạp trong văn bản, không gọi là kết quả mô hình. Giữ nguyên10công thức,hai thuật toán,các hình đãduyệt,năm bảng,kếtquả,tài liệu và phạmvi4.1. Không thay kiến trúc/loss/cache/model hoặc diễn giải chắc chắn hơn về đónggóp. Không nhận đã kiểm toàn văn/bố cục CSA; chỉ học cách dẫn dắt từ hình và mô tả tác giả đã truy cập. Giữ v4 Downloads và tạo v5 để so sánh, compile/rà toànPDF; khôngmodel/scorer/Kaggle/Sheet.

V5 đã biên tập xong:6tiểu mục ởIII, M3 có3đầu mục cơ chế vàví dụ minh họa. Neo hai thuật toán vàhình định tính tại vị trí để khôngchen giữa đoạn; giảm khoảng cách giữa23tài liệu thamkhảo, giữfont/nội dung. PDF12trang đãrender/xem, khôngoverflow hoặcundefinedreference. Kiểmtra côngthức,thuậttoán,5bảng,hình,nguồn số/côngtrình,phầnngoàiIII vàv4Downloads; không đổi môhình hoặc kếtluận.

## V6 — hoàn thiện bản thảo04/12 theo yêu cầu người dùng

Người dùng chốt viết với bằng chứng hiện có, không chạy thêm đối chứng mặt nạ. Giữ tiếng Việt, LaTeX, layout đã duyệt, pipeline/M1/M2/M3, công thức, hai thuật toán và các kết quả lịch sử. Bổ sung ablation rerank v223 (nguồn mô hình/ứng viênv202), giữ DC theo tỷ lệ D:C3:4, báo đủ8metric và47sửa/2phát sinh theoCHAIR. D/DCO METEOR/SPICE reuse phải ghi rõ. Viết lại bốn đóng góp: hai thiết kế/tích hợp kỹ thuật(M3;rerank) và hai nhóm đánh giá thực nghiệm(CE/ablation/seed/bootstrap; SCST/reranktradeoff). Không nhận thuật toán nền mới, causalspatialmask hoặc kết quả quan hệ đã được chứng minh, không gộp RCA/B32/thử nghiệm chưa hoàn tất.

Giữ bảng công trình công bố ở4.1 và phần phân tíchI/II; so sánh chỉ theo ngữ cảnh, không cùngngânsách/SOTA. Chốt abstract/kết luận theoCE vàrerank với giới hạn dung lượng,seed,TEST đãquan sát. Source SHA mới được thêm vàoEVIDENCE_MANIFEST; kiểm lại toàn bộ bảng/citation/assets, biên dịch và render/xem từng trang. Xuất Downloads v6.pdf và v6_LaTeX.zip, giữv1–v5 nguyên trạng. Thông tin tác giả đang hỏi bổ sung, không tự suy đoán. Khôngmodel/Torch/scorer/Kaggle hoặc dòngSheet thí nghiệm mới.

V6 đã hoàn thiện: tác giả/email do user cung cấp theo thứ tự, đơn vị HCMUE theo dự án; không chỉ định tác giả liên hệ. PDF14trang Cambria/Tectonic0.17 đã render/xem đầy đủ,90kiểm tra nguồn/nội dung/citation/numeric/PDF PASS. Bảng v223 bổ sung24ô; giữ nguyên5bảng cũ,10công thức,2thuật toán,23nguồn và hình. Sửa ngắttrang4.4 và giữ từng bibliographic entry nguyên trang. Downloads v6 PDF+ZIP tựchứa, CRC/closure/SHA PASS, không fontMicrosoft/binary/scorer; v5 nguyên trạng. Chỉ biên tập/chấm metadata, không thực nghiệm mới/Sheet mới.

## V7 — học cách diễn đạt từ khóa luận Nguyễn Trung Tính,05/12

User yêu cầu đọc bài Tính để học trình bày câu chữ. Tài liệu80trang `4801104136_NguyenTrungTinh_Thesis-v1_edit.pdf`, SHAbff1acc7e94e2affe6fb5dc760a8e62cc5e690cdc545e98fc53359d3f962b83b. Đọc các phần mở đầu/tổng quan, phương pháp, bàn luận kết quả và kết luận; xem trang PDF33,59,60 để kiểm cả cách trình bày. Đây là học mạch diễn đạt, không đánh giá lại kết quả hay tiếp thu mô hình/số liệu của tài liệu.

Áp dụng: đoạn dẫn nêu bài toán của từng thành phần trước phép tính; trình bày đầu vào→cơ chế→đầu ra và nối sang thành phần tiếp; công trình liên quan theo hướng tiếp cận và quan hệ với bài hiện tại; kết quả theo câu hỏi so sánh→chênh lệch→ý nghĩa; gom các giới hạn vào chỗ phù hợp thay vì ngắt mạch ở từng đoạn. Giữ đầy đủ giới hạnmask/seed/capacity/TEST/CHAIR và bootstrap, không tăng mức khẳng định hoặc suy diễn từ CIDEr sang tính đúng của quan hệ. Không sao chép câu văn, tuyên bố ưu thế, tên mô hình hay kết quả của Tính.

Biên tập lời văn tiếng Việt trong nguồn hiện tại, giữ layout đã chốt, tác giả/tên bài,6bảng số,10công thức,2thuật toán,23nguồn, sơ đồ và8caption nguyên văn. Xuất V7PDF+LaTeX để user so vớiV6; V6Downloads không sửa. Compile/render/xem từng trang và đối chiếu nguồn/nội dung trước giao; không nghiên cứu mới/model/scorer/Kaggle/Sheet.

V7 hoàn tất05/12: biên tập mạch lời văn, giữ nguyên6bảng,10công thức,2thuật toán,23tài liệu và toàn bộ hình/kết quả/caption. PDF14trang đãrender/xem;65kiểm tra nguồn/nội dung/bất biến/citation/PDF PASS. Có cảnh báo phụ thuộc/font không gây lỗi hiển thị; khôngtràn/mấtglyph/undefinedreference. Giao PDF+LaTeXv7 riêng tạiDownloads, CRC/inputclosure/SHA kiểm sau đónggói; v6 giữnguyên. Khôngmôhình/scorer/Java/Kaggle hoặcSheet; đây là biên tập phongcách, không kiểm chứng toàn bộ nghiêncứu Tính.

## V8 — chuẩn hóa văn phong học thuật05/12 theo góp ý người dùng

User chỉ ra ví dụ người–xe đạp không có hình/kết quả đi kèm, yêu cầu giọng học thuật. Bỏ ví dụ giả định và mọi diễn giải phụ thuộc vào ví dụ trong M3; thay bằng mô tả tổng quát liên kết prompt đối tượng với ROI, prompt quan hệ với cặp ROI chủ thể–đối tượng. Rà lời văn phương pháp/kết quả, thay cách nói hội thoại và chú thích về quá trình biên soạn bằng diễn đạt trung tính, giữ nguồn gốc và giới hạn thực nghiệm. Không đổi kiến trúc/công thức/thuật toán/số liệu/bảng/hình/caption đầu ra/tài liệu; không suy diễn hiệu quả mask, quan hệ hoặc tính đúng detector. Kiểm bất biến, compile/render lại và giao V8 riêng, giữV7Downloads. Khôngmodel/scorer/Kaggle/Sheet.

V8 hoàn tất:21chỉnh sửa lời văn, loại bỏ cả ba vị trí phụ thuộc ví dụ giả định trong M3. Giữ6bảng/10công thức/2thuật toán/5khối hình/23nguồn/8caption và mọi số liệu (kiểm số loại trừ tênM1/M2/M3 được nhắc lại).32checks nguồn/bấtbiến/PDF PASS;14trang đãrender/xem. PDF+ZIPLaTeXv8 tạiDownloads được kiểmCRC/inputclosure/SHA;V7 giữnguyên. Khôngmôhình/scorer/Kaggle/Sheet.

## V9 — phương pháp theo văn phong bài báo, tinh gọn sơ đồ05/12

User chốt không viết theo lối giảng giải mô hình. Biên tập MụcIII thành mô tả phương pháp trực tiếp: phát biểu bài toán/biểu diễn/cơ chế/ràng buộc/mục tiêu; rút diễn giải kiến thức nền, mô tả thao tác từng khối và lặp lại luồng. Giữ ký hiệu cần tái lập,10công thức,2thuật toán,6bảng,23nguồn,ảnh/caption định tính, kếtquả và giới hạn. Theo phương án hai hình đã đề xuất và user đồng ý: giữ pipeline tổng thể và chi tiếtM3, bỏ phụ lục hìnhM1/M2 cùng tham chiếu đến phụ lục; không xóa asset gốc khỏirepo. Không đổi môhình,loss,điểm số hoặc tăng mức khẳngđịnh đónggóp. XuấtV9riêng, giữV8; compile/render/kiểm toànPDF. Khôngmodels/scorer/Kaggle/Sheet.

V9 hoàn tất:26chỉnh sửa đoạn/caption và bỏ phụ lụcM1/M2, phần lời vănIII ngoài công thức/thuật toán giảm30,8% theo đếm đơn vị cách trắng. Giữ nguyên10công thức,2thuật toán,6bảng,23nguồn,hình/8caption định tính và toàn vănIV–kếtluận.34kiểm tra nguồn/bất biến/thamchiếu/thiếtlập/PDF PASS. PDF12trang đãrender/xem đầy đủ; hai sơ đồ phương pháp pipeline+M3 và hai hình định tính. DownloadsV9PDF+LaTeX kiểmCRC/SHA/inputclosure;V8 giữnguyên. Khôngmodel/scorer/Kaggle/Sheet hoặc kếtquả mới.

## V10 — viết lại II theo bài HUFLIT và đối chiếu cấu trúc05/12

User làm rõ tài liệu Tính cần học là bài HUFLIT `1.+412.pdf`, không phải khóa luận đã dùng ởV7. Nguồn đúng: DOI10.71091/2354-113X/412, localSHA702dd3dd620c5cbaf0249204158c1c0513248779ec1fe865cf7ace06ff2ec05b. Đã đọc trọnII ởtrang2–3 và kiểm các heading cả14trang. Bài HUFLITII có5đoạn không chia tiểu mục; hai bài cùng6mụcI–VI, khác cấp heading và thứ tự nhỏ trongIV. User chốt viết lạiII: gom các công trình theo hướng, kết bằng vấn đề của nghiêncứu; không lặp soM3 sau từng bài hoặc thêmclaimkhoảngtrống chưa xácminh. Giữ toàn bộ tập citation và4côngtrìnhso4.1,10côngthức/2thuậttoán/6bảng/hình/kếtquả/giớihạn và layoutuser. Không sửaIII–VI, không đổi numberingchỉđểgiốngHUFLIT. SửaSTYLE_REFERENCE để phânbiệt đúngbài và lịchsửkhóaluận, sửa metadata layoutcònnhắcfụlục đãbỏ. XuấtV10riêng saucompile/render/kiểm;V9giữnguyên. Khôngmodel/scorer/Kaggle/Sheet.

V10 hoàn tất:II viết5đoạn,khôngtiểumục; giữ citationkeys/thứtựxuấthiện và4côngtrìnhở4.1. Chỉ bổ sungNeedspace100mm trướcIII để pipeline khôngtrôivàogiữa3.2, không đổi nộidungngoàiII.35checks PASS;PDF12trang. Trang2/3 đãxem bảncuối; chỉtrang2 khác renderV9,11trangcòn lại byte-identical đãkiểmtrước. Giữ10côngthức/2thuậttoán/6bảng/4hình/23nguồn/8caption vàkếtquả. Metadata nguồnđúngHUFLIT412, ghilịch sửnhầmthesis. DownloadsV10PDF+LaTeX CRC/SHA/inputclosurePASS;V9giữnguyên. Khôngmodel/scorer/Kaggle/Sheet.

## V11 — sáu góp ý PDF trang1 và chỉ đạo không viết kế thừaCSA05/12

User yêu cầu: bỏ tác giả để thêm cuối, bỏ nhãn đầu trang, đổi tên, giải thích câu giữquytắcTEST và cụm ablationngânhàng, không thêmý kếthừaCSA. Quyết định: đểtrống tácgiả/đơnvị/email vàPDFauthor; bỏ nhãnBảnthảo đầu trang. Tên mới: Chú thích ảnh bằng căn chỉnh prompt đối tượng–quan hệ theo vùng và xếp hạng lại. Viết rõ trọngsố giữ cốđịnh khi đánhgiá, không điều chỉnh theo điểmTEST; vẫngiữ giớihạnTESTđãquan sátởIV. Sửa ablationngânhàng thành đánhgiá khối cănchỉnh ngữnghĩa/thôngtinprompt vì M2-only vsbaseline không côlậpriêngbank. Bỏ mọi câu kếthừaCSA ởI/II/III, mô tả trực tiếp cơchế; giữ citationcsa trong tổngquan và cạnh côngthứcphươngpháp, không thêmclaim nguyênbản/sángtạotấtcả. Giữ10côngthức,2thuậttoán,6bảng,4hình,23nguồn vàkếtquả/giớihạn. XuấtV11riêng, giữV10,compile/render/kiểmtoànPDF. Khôngmodel/scorer/Kaggle/Sheet.

V11 hoàn tất:sửađủ6comment,author/affiliation/email/PDFauthortrống,nhãnđầutrangbỏ,tênmới,câuTEST/ablationM2rõhơn;khôngcòncáchdiễnđạt kếthừa trongmanuscript,citationcsa giữởtổngquan/phươngpháp.37checks nguồn/côngthức/thuậttoán/bảng/hình/citation/numerics/metadataPASS;PDF12trang. Bảytrangthayđổi1/2/3/5/6/7/9đãxem,còn5trangbyte-identicalV10đãkiểm. DownloadsV11PDF+LaTeXCRC/SHA/inputclosurePASS,V10giữnguyên. Khôngmodel/scorer/Kaggle/Sheet.

## V12 — tóm tắt user và hai trích dẫn Nguyễn Văn Thịnh05/12

User gửi tóm tắt rút gọn và yêu cầu thêm1–2citecủathầyThịnh. Dùng đoạnuser, chuẩn hóaUnicode, gộp hai câu kết trùng ý và nêu đúng học tăngcường dựatrênbeamsearch đãđối chiếumã (beam-meanSCST). ChỉgiữCIDEr132,85/CHAIRs4,04% trongabstract; sốliệubodygiữnguyên. Trích dẫn ởII, khôngabstract: OD-VR-Cap (JCSC40(4),327–346,2024,DOI10.15625/1813-9663/20929) và RGTranCNet (VJST64(1),123–138,2026,DOI10.15625/2525-2518/22381). Đã kiểmCrossref+primarypublisherHTML/PDFtrang1 vàauthors NguyenVanThinh/TranVanLang/VanTheThanh. RGonline2025 nhưngbảninissue/PDF2026:ghi2026vàlưuchênhlệchmetadata. Bổsungmôtảngắnđúngabstracthai bài,khôngchépclaimSOTA/điểmso. BộacademicMCPkhôngcó, dùngCrossrefdirectvàprimaryweb; AMRIEEEkhôngtruycậpđượcpublishernênkhôngchọn. Sắp25bibitems theothứtựciteđầu,khôngđổi4côngtrìnhbảng4.1. Title/authorblockV11giữvìuserchưachốtđổi; khôngthêmýkếthừaCSA. Giữ10côngthức/2thuậttoán/6bảng/4hình/điểmbody/giớihạn. XuấtV12PDF+LaTeXriêngsaucompile/render/QA,giữV11;khôngmodels/scorer/Kaggle/Sheet.

V12 dàntrang:hai nguồn mới làm ba tài liệu cuối tràn sang trang13. Thử giữ cỡ chữ9pt, giảm giãndòng thamkhảo10,6→10pt và khoảngcáchmục1→0pt để tránh tranglẻ;không sửa bibliographiccontent hoặc cỡchữthân.

V12 giãndòng10ptvẫncòn1mụcSPICEsangtrang13; chọn9,6ptcùngcỡchữ9pt để giữ25nguồn chungmộttrangthamkhảo, cầnkiểmrendercuối.

V12 hoàn tất:abstracttheouserchuẩnUnicode,haiđiểmcuối132,85/4,04%,gộpcâukếttrùngý,dùngRLbeamsearch. Hai bàiThịnhởII[12][13] và25refsđúngciteorder;primaryPDF/CrossrefđãkiểmvàghiTHINH_REFERENCES.json,khôngsaochépkếtquả. Giữ10côngthức/2thuậttoán/6bảng/4hình vànguồnbodysauIII.41checksPASS;PDF12trangđãrender/xem,thamkhảo9pt/lead9,6đủ25nguồn. DownloadsV12PDF+LaTeXCRC/SHA/inputclosurePASS,V11giữnguyên. Khôngmodels/scorer/Java/Kaggle/Sheethoặcthựcnghiệmmới.

## V13 — trích dẫn câu định nghĩa mở đầu06/12

UserannotateV11trang1:câuđịnhnghĩa/ứngdụngchúthíchảnhcầncite. ÁpdụngtrênV12mớinhất,giữnguyênabstractuservà2citeThịnh. Thêm1nguồnAl-Malla,Hamdoun,Ghneim(2026),JournalofBigData13:48,DOI10.1186/s40537-026-01377-w;Crossrefpublishermetadata+SpringerfullHTMLđãkiểm. ĐịnhnghĩaởIntroduction;ứngdụngassistive/indexing/media taggingởReal-lifeapplication/Table23. Khôngtríchhiệunănghoặckhuyếnnghịhighstakestrongnguồn. Gắnngaysaucâuđầukhôngđổicâuchữ;26bibitemsđánhsốlạitheociteđầu. Giữphôngthamkhảo9pt,giãndòng9,4ptđểchứa26nguồnnếukhôngtràn. Khôngđổi10côngthức/2thuậttoán/6bảng/4hình/điểmsố/giớihạn. XuấtV13PDF+LaTeXriêng,giữV12;compile/render/QA.Khôngmodels/scorer/Kaggle/Sheet.

V13 hoàn tất:câuđầugiữnguyênvăngắn[1]đúngnguồntổngquanAl-Mallaetal2026;26refsđúngciteorder,hai bàiThịnhgiữnguyênnộidung.32checksnguồn/bấtbiến/cite/PDFPASS;PDF12trang,8trangthayđổiđãxem,4trang8–11byte-identicalV12đãkiểm;thamkhảo9pt/lead9,4đủ26mục. DownloadsV13PDF+LaTeXCRC/SHA/inputclosurePASS,V12giữnguyên. Khôngmodels/scorer/Kaggle/Sheet.


## V14 — tách M1/M2/M3 và mô tả đầy đủ M2, 06/12

Người dùng yêu cầu viết lại theo từng mô-đun và nhấn mạnh M2 cũng phải đầy đủ. Giữ văn phong phương pháp nghiên cứu; chia III thành tổng quan, M1, M2, M3, giải mã/lựa chọn và huấn luyện. Đối chiếu SemanticAggregation/Alignment/Fusion/encode trong experiments/csa_paper/model.py và bản bank_layers.py của final pipeline trước khi viết: hai nguồn giống nhau. M2 cần nêu tổng hợp ngân hàng bằng trọng số học, cosine reweighting theo đầu vào từng khối, self-attention/FFN với residual và LayerNorm, cross-attention/FFN, cổng vô hướng từng patch, hai tầng đối tượng và một tầng quan hệ. Mô tả trực tiếp, giữ citation liên quan, không thêm phát biểu kế thừa hoặc nguyên bản. Sửa ký hiệu kích thước và dấu đóng ngoặc trích dẫn mẫu prompt M1 đang hỏng trong nguồn. Giữ abstract, tiêu đề, trạng thái ẩn tác giả, số liệu, bảng, hình và giới hạn; không thêm hình M1/M2. Có thể bổ sung công thức M2 và tăng trang để đủ cơ chế. Xuất V14 PDF/LaTeX riêng, giữ V13; compile/render/kiểm tra, không chạy model/scorer/Kaggle/Sheet.

Bổ sung theo ảnh user: để trống nội dung Tóm tắt, Từ khóa, I và II, giữ tiêu đề. Chỉ áp dụng vào V14; V13 giữ toàn bộ nội dung trước. Danh mục 26 tài liệu được giữ làm nguồn cho bản thảo đang viết; một số trích dẫn sẽ trở lại khi tác giả hoàn thiện I/II. Không khẳng định danh mục hiện đã theo thứ tự xuất hiện đầu tiên.

V14 hoàn tất nội dung và dàn trang: M1/M2/M3 tách mục; M2 đủ tổng hợp, cosine, self/cross-attention, residual, LayerNorm, FFN, cổng scalar từng patch và ba khối nối tiếp. Đối chiếu hai nguồn model giống nhau, không chạy mô hình. 13 công thức, hai thuật toán đổi thứ tự trình bày, sáu bảng và bốn hình giữ. Tóm tắt/từ khóa/I/II để trống; 26 tài liệu giữ để viết tiếp, không khẳng định mọi mục đã được dẫn hay theo thứ tự xuất hiện. Sửa câu IV dẫn tới II đang trống, giữ số liệu/giới hạn. 58 kiểm tra PASS; 12 trang render/xem đủ; bản cuối chỉ đổi trang6 và đã xem lại. Không model/scorer/Java/Kaggle/Sheet.


## V15 — bỏ trích dẫn và đổi tên, 06/12

User yêu cầu xóa cả trích dẫn và đặt tên chính xác: Kết hợp đặc trưng thị giác và prompt đối tượng–quan hệ có ràng buộc vùng trong chú thích ảnh. Bỏ citation trong thân và bảng, bỏ danh mục tham khảo khỏi PDF; giữ file tài liệu gốc trong repo để tránh mất nguồn lịch sử, không đóng gói references.tex trong ZIP V15. Đổi cả tên hiển thị và metadata PDF; header dùng tên rút gọn tương ứng. Giữ các phần đầu trống như V14, giữ đủ M2 và nội dung/kết quả. Xuất V15 riêng, compile/render/kiểm; không model/scorer/Kaggle/Sheet.

V15 hoàn tất: tên đúng user ở trang đầu/PDF metadata, header rút gọn tương ứng; bỏ 18 citation trong main và bảng, bỏ danh mục hiển thị. 25 kiểm tra PASS: giữ nguyên 13 công thức/2 thuật toán/4 hình, sáu bảng chỉ bỏ citation; nội dung/kết quả giữ. PDF11 trang đã render bằng Poppler100dpi và xem đủ. V14 Downloads giữ nguyên. Không model/scorer/Kaggle/Sheet.


## V16 — rút gọn độ dài sau phản hồi 11 trang, 06/12

User nhận xét 11 trang dài; mục tiêu biên tập khoảng8trang với cùng cỡ chữ/lề, không thay mô hình hoặc kết quả. Giữ đầy đủ13công thức, các toán tử/thứ tự/kích thước M2, sáu bảng nguyên số liệu, bốn hình và tám caption gốc. Bỏ hai thuật toán đang lặp lại quy trình đã mô tả bằng văn/công thức; rút câu diễn giải lặp ởIII/IV/kếtluận và các Needspace quá lớn. Giữ các giới hạn thực nghiệm quan trọng; tên mới/đầu mục trống/khôngcitation theo V15. Không thu nhỏ chữ để ép trang. Xuất V16 riêng sau compile/render/QA; V15 giữ. Khôngmodels/scorer/Kaggle/Sheet.

V16 hoàn tất: 11→8trang; 46 đoạn được rút/gộp, nguồn giảm34,84%; bỏ hai thuật toán trùng nhưng giữ nguyên13côngthức/6bảng/4hình/8caption và đủ cơ chếM2. Font10pt/lề không đổi; khoảng đoạn5→3pt, khoảng công thức7pt, hai hình phươngpháp95%width, M3 float trong phạmvi trước3.5, bỏ Needspace lớn. Các giới hạn và thông tin huấn luyện/chọncheckpoint vẫn giữ. 31kiểmtraPASS; renderPoppler100dpi và xem đủ8trang; khôngoverfull/undefined/missingglyph, còn1underfullkhôngảnhhưởngnộidung. XuấtV16PDF/LaTeX riêng, V15giữ; khôngmodels/scorer/Kaggle/Sheet.


## V17 — sửa toàn văn diễn đạt mơ hồ, 06/12

User phản đối cách viết tổng hợp ngân hàng và yêu cầu sửa toàn bộ. Rà toàn thân/caption/bảng, dùng mô tả rõ đối tượng và phép tính: tổng hợp các véc-tơ trong ngân hàng ngữ nghĩa bằng trọng số học; ngân hàng là ma trận lưu embedding lemma. Giảm lối ghi chú/dấu gạch chéo, thống nhất từ Việt và định nghĩa thuật ngữ cần dùng. Giữ đầy đủ M2,13côngthức,6bảng số liệu,4hình,8caption tiếng Anh, tiêu đề/các mục đầu trống/khôngcite/giới hạn; không đổi claim hoặc kết quả. Cố giữ8trang bằng biên tập/dàntrang, không thu nhỏfont hoặc cắt cơ chế. XuấtV17 riêng và giữV16; compile/render/QA; khôngmodels/scorer/Kaggle/Sheet.

Amendment V17 theo user trong lúc biên tập: 13côngthức quá dày so với nhu cầu, bảng thuật toán không bắt buộc. Chuyển phép chiếu thị giác, chi tiết khối Transformer, cổng/hệ phân tầng M2, decoder và CE sang mô tả/vănxuôi có kýhiệu ngắn; giữ6côngthức đánh số cho tổng hợp véc-tơ, cosine reweighting, slotM3, cập nhật cómask, điểm/lựa chọncaption, beamSCST. Gộp q/O/rerank trong một côngthức, giữ đúng quy tắc toán học; không thêm bảng thuật toán. Thay quyết định giữ13côngthức trước đó vì yêu cầu mới nhất, vẫn giữ đủcơchếM2 và sốliệu.

V17 hoàn tất: viết lại III–V và caption hình/bảng theo văn phong học thuật, rõ đối tượng/phép xử lý, thay các cách viết mơ hồ và ghi chú. M2 vẫn đủ tổng hợp véc-tơ/trọng số/cosine/self–cross attention/FFN/dư/LayerNorm/cổng/hai tầng đối tượng+một tầng quan hệ. Theo steering mới giữ6côngthức đánh số thay13, gộp q/O/lựa chọn; năm công thức cốt lõi còn lại giống hệtV16, các bước chuẩn chuyển sangvăn. Không thuậttoán. Sáu bảng giữ toàn bộ số và bold; tám captionEnglish/hình/kếtquả/giới hạn giữ. 43 kiểm traPASS; PDF8trang đãrenderPoppler100dpi/xemđủ, khôngoverfull/undefined/missingglyph. Font/lề khôngđổi; bảnV16 giữ. Khôngmodels/scorer/Java/Kaggle/Sheet.
