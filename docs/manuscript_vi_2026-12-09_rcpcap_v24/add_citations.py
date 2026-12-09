"""Add grounded discussion of two existing references, without duplicate entries."""
from pathlib import Path
import hashlib,json,re
P=Path(__file__).resolve().parent;OLD=P.parent/'manuscript_vi_2026-12-09_rcpcap_v23'
s=(OLD/'main.tex').read_text(encoding='utf8')
needle='Đối với ảo giác đối tượng, Rohrbach'
addition=r'''Trong các nghiên cứu trong nước, Nguyễn Văn Thịnh và cộng sự khai thác phát hiện đối tượng và dự đoán quan hệ trong OD-VR-Cap~\cite{odvrcap}, đồng thời kết hợp đặc trưng thị giác với kiến thức ngữ nghĩa thông qua chú ý chéo trong RGTranCNet~\cite{rgtrancnet}. Các công trình này cho thấy hướng tiếp cận bổ sung thông tin đối tượng–quan hệ vào bộ sinh chú thích, phù hợp với bối cảnh nghiên cứu của RCP-Cap.

'''
assert needle in s;s=s.replace(needle,addition+needle,1)
old=r'Các công trình trong nước như OD-VR-Cap và RGTranCNet của Nguyễn Văn Thịnh và cộng sự~\cite{odvrcap,rgtrancnet} cũng nghiên cứu thông tin đối tượng, quan hệ và chú ý chéo trong sinh chú thích.'
new=r'''Nguyễn Văn Thịnh và cộng sự đề xuất OD-VR-Cap~\cite{odvrcap}, trong đó quan hệ giữa các đối tượng được dự đoán để tạo đồ thị biểu diễn ảnh. Mô hình dùng chú ý kép trên vùng đối tượng và đỉnh của đồ thị quan hệ, kết hợp LSTM để sinh chú thích. Với RGTranCNet~\cite{rgtrancnet}, nhóm tác giả kết hợp đặc trưng vùng, đồ thị quan hệ và kiến thức ConceptNet trong kiến trúc Transformer; chú ý chéo được sử dụng để hợp nhất thông tin thị giác và ngữ nghĩa. Hai công trình khai thác thông tin quan hệ theo các cấu trúc đồ thị và kiến thức bổ sung, còn RCP-Cap tập trung vào prompt đối tượng–quan hệ riêng ảnh và mặt nạ cập nhật gắn với ROI.'''
assert old in s;s=s.replace(old,new)
(P/'main.tex').write_text(s,encoding='utf8')
refs=(OLD/'references.tex').read_text(encoding='utf8')
entries=dict(re.findall(r'\\bibitem\{([^}]+)\}\s*(.*?)(?=\\bibitem\{|\\end\{thebibliography\})',refs,re.S))
expanded=re.sub(r'\\input\{([^}]+)\}',lambda m:'' if m.group(1)=='references.tex' else (P/m.group(1)).read_text(encoding='utf8'),s)
keys=[]
for group in re.findall(r'\\cite\{([^}]+)\}',expanded):
    for key in group.split(','):
        if key not in keys:keys.append(key)
assert len(keys)==30 and set(keys)==set(entries)
(P/'references.tex').write_text(refs[:refs.index(r'\bibitem')]+ '\n'.join(r'\bibitem{'+k+'} '+entries[k].strip() for k in keys)+'\n'+r'\end{thebibliography}'+'\n',encoding='utf8')
verification=json.loads((OLD/'THINH_REFERENCES.json').read_bytes())
verification.update(date='2026-12-09',workflow=['citation-verification'],edition=24,abstract_has_citations=False,new_unique_bibliography_entries=0,academic_MCP_available=False,verification='Existing verified primary-PDF records plus publisher HTML abstracts rechecked09Dec2026; no new score claims.')
for work in verification['works']:
    work['manuscript_placement']=['I. Giới thiệu','II.1. Transformer và CLIP'];work['publisher_rechecked']='2026-12-09'
(P/'THINH_REFERENCES.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
(P/'CHANGES.json').write_text(json.dumps(dict(version=24,source_v23_sha256=hashlib.sha256((OLD/'main.tex').read_bytes()).hexdigest(),added_citation_positions=['I: OD-VR-Cap','I: RGTranCNet'],expanded_existing_discussion=['II.1: OD-VR-Cap','II.1: RGTranCNet'],reference_count=30,model_or_scorer_execution=False),ensure_ascii=False,indent=2)+'\n',encoding='utf8')
(P/'README.txt').write_text('V24 RCP-Cap: bổ sung vị trí trích dẫn OD-VR-Cap và RGTranCNet của Nguyễn Văn Thịnh và cộng sự ở Giới thiệu; mở rộng thảo luận ở II.1. Giữ30tài liệu, không thêm mục trùng, không thay kết quả/công thức/bảng/hình. Biên dịch main.tex bằng XeLaTeX/Tectonic, giữ .sty/.tex và figures. Tác giả để trống. Font Cambria nếu có, TeX Gyre Termes dự phòng.\n',encoding='utf8')
print('Added two citation positions; expanded both studies;30 unique references preserved')
