"""Apply six-comparison statistical amendment to preserved v22, no model/scorer."""
from pathlib import Path
import hashlib,json,re
P=Path(__file__).resolve().parent;R=P.parents[1];OLD=P.parent/'manuscript_vi_2026-12-09_rcpcap_v22'
result=json.loads((R/'experiments/multiseed_completion/SCST43_MCNEMAR_HOLM6_RESULT.json').read_bytes())
assert result['cells']['b']==201 and result['cells']['c']==112
assert abs(result['p_Holm']-1.663462398273952e-6)<1e-18
assert round(result['timing']['amortized_ms_per_image'],2)==34.46
s=(OLD/'main.tex').read_text(encoding='utf8')
def replace(a,b):
    global s
    assert a in s,a[:100]
    s=s.replace(a,b)
replace('Sau hai epoch beam SCST và xếp hạng lại, kết quả đạt CIDEr 132,85 và CHAIRs 4,04\\%.',
        'Sau hai epoch SCST cùng seed, RCP-Cap đạt CIDEr 132,55 so với 128,07 của mô hình cơ sở và giảm CHAIRs từ 7,20\\% xuống 5,42\\%; xếp hạng lại giảm tiếp còn 4,04\\%.')
replace('Hiệu chỉnh Holm được áp dụng chung cho năm phép so sánh được báo cáo: mô hình cơ sở–RCP-Cap và cơ sở + M2–RCP-Cap sau CE, $DC$–$DCO$ sau CE và SCST, cùng RCP-Cap–(RCP-Cap + XHL) sau SCST.',
        'Hiệu chỉnh Holm được áp dụng chung cho sáu phép so sánh được báo cáo: mô hình cơ sở–RCP-Cap và cơ sở + M2–RCP-Cap sau CE; $DC$–$DCO$ sau CE và SCST; mô hình cơ sở–RCP-Cap cùng RCP-Cap–(RCP-Cap + XHL) sau hai epoch SCST.')
replace('cùng cách lấy câu đầu beam, cho thấy lợi ích quan sát được của cấu hình đầy đủ vẫn hiện diện sau tối ưu CIDEr.',
        'cùng cách lấy câu đầu beam. Trong 5.000 ảnh, có 201 câu hết cờ và 112 câu mới có cờ khi chuyển từ mô hình cơ sở sang RCP-Cap; McNemar cho $p=5{,}54\\times10^{-7}$ trước hiệu chỉnh và $1{,}66\\times10^{-6}$ sau Holm. Mức giảm CHAIRs cho thấy lợi ích quan sát được của cấu hình đầy đủ vẫn hiện diện sau tối ưu CIDEr.')
for a,b in [(r'4{,}03\times10^{-10}',r'5{,}37\times10^{-10}'),(r'4{,}17\times10^{-11}',r'5{,}21\times10^{-11}'),(r'2{,}18\times10^{-11}',r'2{,}61\times10^{-11}')]:replace(a,b)
replace('M2 thêm 19.685.864 tham số học; M3 thêm 3.944.448 tham số vào M2.',
        'M2 thêm 19.685.864 tham số học, đưa cấu hình cơ sở + M2 lên 49.239.288 tham số; M3 bổ sung thêm 3.944.448 tham số.')
replace('Chi phí giải mã RCP-Cap được quy đổi từ 197,80 giây cho 5.000 ảnh thành 39,56 ms/ảnh; chấm CLIP cho năm ứng viên tương ứng 18,74 ms/ảnh. Các giá trị mô tả thông lượng bình quân hai GPU, chưa bao gồm trích đặc trưng từ ảnh mới.',
        'Thời gian worker trên TEST của mô hình cơ sở và RCP-Cap lần lượt là 172,28 và 197,80 giây cho 5.000 ảnh, tương ứng 34,46 và 39,56 ms/ảnh. Thời gian này bao gồm tải dữ liệu/trọng số, sinh caption, tính NLL và đồng bộ, không phải độ trễ giải mã riêng lẻ. Chấm CLIP cho năm ứng viên của RCP-Cap tương ứng 18,74 ms/ảnh; các giá trị chưa bao gồm trích đặc trưng từ ảnh mới.')
old=next(x for x in s.split('\n\n') if x.startswith('SCST nâng CIDEr của RCP-Cap'))
replace(old,r'''Sau hai epoch SCST cùng seed, RCP-Cap đạt 132,55 CIDEr so với 128,07 của mô hình cơ sở và giảm CHAIRs từ 7,20\% xuống 5,42\% ($p=1{,}66\times10^{-6}$ sau Holm). XHL nâng kết quả lên 132,85 CIDEr và giảm CHAIRs tiếp còn 4,04\%. Chuỗi checkpoint RCP-Cap cho thấy SCST cải thiện CIDEr nhưng làm tăng CHAIRs so với CE, trong khi lựa chọn đa tín hiệu hỗ trợ giảm lỗi ở đầu ra. Các kết quả định lượng và độ bao phủ cho thấy cần xem xét đồng thời chất lượng, ảo giác và lượng nội dung được mô tả.''')
replace('Ba đóng góp chính của nghiên cứu gồm:',r'\begin{samepage}'+'\n'+'Ba đóng góp chính của nghiên cứu gồm:')
replace(r'\end{itemize}',r'\end{itemize}'+'\n'+r'\end{samepage}')
(P/'main.tex').write_text(s,encoding='utf8')
t=(OLD/'table_scst.tex').read_text(encoding='utf8')
t=t.replace('$b/c$ so với RCP-Cap SCST 2 & – &','$b/c$ so với RCP-Cap SCST 2 & $201/112$ &')
t=t.replace('$p$ sau Holm & – &','$p$ sau Holm & $1{,}66\\times10^{-6}$ &')
t=t.replace(r'4{,}03\times10^{-10}',r'5{,}37\times10^{-10}')
t=t.replace('$b$: câu hết cờ, $c$: câu mới có cờ. $p$ thuộc họ năm phép so sánh ở Mục 4.3.',
            '$b$: câu hết cờ, $c$: câu mới có cờ. Hai cặp có hướng: cơ sở $\\to$ RCP-Cap và RCP-Cap $\\to$ RCP-Cap + XHL, đều sau SCST 2. $p$ thuộc họ sáu phép ở Mục 4.3.')
(P/'table_scst.tex').write_text(t,encoding='utf8')
t=(OLD/'table_cost.tex').read_text(encoding='utf8')
t=t.replace('Cơ sở & 29,55 & 5,65 & 5,44 & – & –','Cơ sở & 29,55 & 5,65 & 5,44 & 34,46 & –')
t=t.replace('Cơ sở + M2 & 49,24 & – & – & – & – \\\\\n','')
t=t.replace('*: ms/ảnh theo thông lượng hai T4 ($t_{\\mathrm{worker,max}}/5.000$), chưa gồm trích đặc trưng và không phải độ trễ một ảnh.',
            'Decode*: thời gian worker sinh caption và tính NLL; CLIP*: thời gian worker tính điểm CLIP. Đơn vị ms/ảnh theo thông lượng hai T4 ($t_{\\mathrm{worker,max}}/5.000$); chưa gồm trích đặc trưng, không phải độ trễ một ảnh hoặc phép đo tốc độ trong cùng phiên phần cứng.')
assert '\nCơ sở + M2 &' not in t
(P/'table_cost.tex').write_text(t,encoding='utf8')
t=(OLD/'table_ablation.tex').read_text(encoding='utf8').replace('Dấu –: chưa có kiểm định tương ứng.','Dấu –: không áp dụng hoặc chưa có kiểm định tương ứng.')
(P/'table_ablation.tex').write_text(t,encoding='utf8')
(P/'HOLM_FAMILY_SIX.json').write_text(json.dumps(dict(date='2026-12-09',rows=result['Holm_family'],scope=result['Holm_scope'],new_pair=result['cells'],p_exact_new=result['p_exact'],p_Holm_new=result['p_Holm'],models_or_scorers_run=False),ensure_ascii=False,indent=2)+'\n',encoding='utf8')
(P/'CHANGES.json').write_text(json.dumps(dict(version=23,source_v22_sha256=hashlib.sha256((OLD/'main.tex').read_bytes()).hexdigest(),statistics_source='experiments/multiseed_completion/SCST43_MCNEMAR_HOLM6_RESULT.json',statistics_source_sha256=hashlib.sha256((R/'experiments/multiseed_completion/SCST43_MCNEMAR_HOLM6_RESULT.json').read_bytes()).hexdigest(),only_new_test='Paired CHAIR McNemar, not new inference or scorer',B3='Retained dashes with clarified note',timing_baseline_ms=result['timing']['amortized_ms_per_image']),ensure_ascii=False,indent=2)+'\n',encoding='utf8')
(P/'README.txt').write_text('V23 RCP-Cap: thêm McNemar cơ sở SCST2 so với RCP-Cap SCST2, Holm chung sáu phép; đưa so sánh vào tóm tắt/kết luận. Bảng7 chỉ giữ cấu hình có số đo thời gian; số tham số cơ sở+M2 ở văn xuôi. Tác giả để trống. Biên dịch main.tex bằng XeLaTeX/Tectonic, giữ .tex/.sty và figures. Không kèm font thương mại; dùng Cambria nếu có, TeX Gyre Termes dự phòng.\n',encoding='utf8')
(P/'MISSING_RESULTS.md').write_text('# Các kết quả chưa có\n\nChưa có TEST CE của mô hình cơ sở seed43 và TEST cơ sở+M2 seed43; không thay bằng VALID. Chưa đủ ba seed TEST cho các đối chứng. FLOPs chưa đo, cột đã bỏ. Không diễn giải RCP-Cap tăng ảo giác ít hơn sau SCST: chưa có cặp CE–SCST TEST của cơ sở cùngseed; trên VALID cảhai tăng1,42pp. Giữ các ô – ở Bảng3 và chú thích không áp dụng/chưa kiểm định.\n',encoding='utf8')
print('V23 updated: b/c201/112, six-comparison Holm, baseline worker34.46ms/image')
