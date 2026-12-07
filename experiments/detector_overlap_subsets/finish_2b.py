"""Verify and present saved 2b statistics; no resampling or scoring."""
import csv
from fractions import Fraction
import json
from pathlib import Path
import shutil
import numpy as np
from analysis_2b import HERE, exact_mcnemar, sha


def f(x):
    return f'{x:.3f}'.replace('.', ',')


def ci(x):
    return '['+'; '.join(f(v) for v in x)+']'


def pv(x):
    return (f'{x:.3g}' if x < .001 else f'{x:.5f}').replace('.', ',')


def main():
    r=json.loads((HERE/'RESULT_2B.json').read_bytes())
    checks=json.loads((HERE/'CHECKS_2B.json').read_bytes())['checks']

    def check(name, condition):
        if not condition:raise AssertionError(name)
        checks.append(name)

    check('sealed code',r['code_sha256']==sha(HERE/'analysis_2b.py'))
    check('sealed prior result',r['prior_result_sha256']==sha(HERE/'RESULT.json'))
    check('sealed protocol',r['protocol_sha256']==sha(HERE/'PROTOCOL_2B.md'))
    check('sealed input',r['source_input_sha256']==sha(HERE/'PAIRED_INPUT.csv'))
    names={'O_CE43':'O sau CE seed43','O_SCST43':'O sau SCST seed43','M3_CE42':'M2 → Full CE seed42'}
    effects=[]
    for group, data in r['groups'].items():
        for pair,item in data['comparisons'].items():
            b,c=item['flags']['b'],item['flags']['c']; n=b+c
            # Independent floating-point recurrence for the conditional binomial tail.
            mass=2.**(-n);tail=mass
            for j in range(1,min(b,c)+1):
                mass*= (n-j+1)/j;tail+=mass
            check('independent binomial recurrence '+group+'/'+pair,abs(min(1,2*tail)-item['exact_mcnemar_two_sided'])<1e-13)
            check('exact p Fraction '+group+'/'+pair,Fraction(item['exact_p_fraction'])==exact_mcnemar(b,c))
            check('Holm not smaller '+group+'/'+pair,item['mcnemar_holm_six']>=item['exact_mcnemar_two_sided'])
            for transition in ('b','c'):
                id_list=item['flags'][transition+'_image_ids']
                check('IDs unique '+group+'/'+pair+'/'+transition,len(id_list)==len(set(id_list))==item['flags'][transition])
                effects.extend(dict(group=group,comparison=pair,coco_id=i,transition=transition,
                    before_flag=1 if transition=='b' else 0,after_flag=0 if transition=='b' else 1) for i in id_list)
    check('all transition records328',len(effects)==328)
    with (HERE/'B_C_IMAGE_IDS_2B.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=['group','comparison','coco_id','transition','before_flag','after_flag']);w.writeheader();w.writerows(effects)
    with (HERE/'MCNEMAR_2B.csv').open(encoding='utf-8-sig',newline='') as stream:
        table=list(csv.DictReader(stream))
    check('six tests exported',len(table)==6)
    for row in table:
        item=r['groups'][row['group']]['comparisons'][row['comparison']]
        check('CSV McNemar '+row['group']+'/'+row['comparison'],int(row['b_fixed'])==item['flags']['b'] and int(row['c_new'])==item['flags']['c'] and float(row['exact_p_two_sided'])==item['exact_mcnemar_two_sided'] and float(row['p_Holm6'])==item['mcnemar_holm_six'])
    with (HERE/'M2_FULL_EFFECTS_2B.csv').open(encoding='utf-8-sig',newline='') as stream:
        table=list(csv.DictReader(stream))
    check('six M2 Full metrics exported',len(table)==6)
    for row in table:
        item=r['groups'][row['group']]['comparisons']['M3_CE42']['metrics'][row['metric']]
        check('CSV M3 '+row['group']+'/'+row['metric'],float(row['Full_minus_M2'])==item['difference'] and [float(row['ci95_low']),float(row['ci95_high'])]==item['ci95_pointwise'])
    audit=r['same_CI_audit']
    check('O val discordant images disjoint',not audit['same_image_delta_vector'] and not audit['common_b_ids'] and not audit['common_c_ids'])
    lines=['# Hoàn tất 2b: McNemar, kiểm tra CI trùng và đối chứng M2–Full','',
        'Ngày 07/12/2026. Chỉ dùng 5.000 ID và điểm/số đếm đã lưu; không chạy mô hình, scorer, Java hoặc Kaggle. Kết quả trước được giữ nguyên.','',
        '## 1. Điểm O: số câu hết cờ, mới có cờ và McNemar chính xác','',
        'b: caption trước có cờ CHAIR, sau không có cờ. c: trước không có cờ, sau có cờ. Đây là thay đổi cờ đối tượng COCO, không xác nhận toàn câu đã đúng. So sánh O là D+C → D+C+O trong cùng checkpoint/candidate pool.','',
        '| Giai đoạn | Nhóm / n | b: hết cờ | c: mới có cờ | CHAIRs trước → sau (%) | ΔCHAIRs [CI95%], điểm % | p chính xác | p Holm (6) |',
        '|---|---|---:|---:|---|---|---:|---:|']
    for pair in ('O_CE43','O_SCST43'):
        for group,data in r['groups'].items():
            x=data['comparisons'][pair];m=x['metrics']['CHAIRs_percent'];flags=x['flags']
            lines.append('| '+names[pair]+' | '+group+' / '+str(x['images'])+' | '+str(flags['b'])+' | '+str(flags['c'])+' | '+f(m['before'])+' → '+f(m['after'])+' | '+f(m['difference'])+' '+ci(m['ci95_pointwise'])+' | '+pv(x['exact_mcnemar_two_sided'])+' | '+pv(x['mcnemar_holm_six'])+' |')
    lines += ['',
        'Ở val2017, cả CE và SCST có b=5, c=1: p=0,21875 hai phía (7/32), không đủ bằng chứng ở mức0,05. Trên train2017, hai p rất nhỏ và vẫn dưới0,05 sau Holm. Điều này không chứng minh hiệu ứng khác nhau giữa hai nhóm: các CI tương tác đã tính trước vẫn chứa0.','',
        '## 2. Vì sao hai khoảng tin cậy val2017 giống nhau?','',
        'Hai cặp cùng n=593, b=5, c=1, nên véc-tơ chênh lệch cờ sau−trước đều gồm5 giá trị−1, 1 giá trị+1 và587 giá trị0. Mỗi ảnh được lấy lại với xác suất1/593. Phân phối bootstrap biên của chênh lệch CHAIRs vì vậy giống hệt nhau, dù các ảnh mang giá trị−1/+1 khác nhau. Hai véc-tơ theo ID không đồng nhất.','',
        '- CE hết cờ: '+', '.join(map(str,r['groups']['val2017']['comparisons']['O_CE43']['flags']['b_image_ids']))+'.',
        '- CE mới có cờ: '+', '.join(map(str,r['groups']['val2017']['comparisons']['O_CE43']['flags']['c_image_ids']))+'.',
        '- SCST hết cờ: '+', '.join(map(str,r['groups']['val2017']['comparisons']['O_SCST43']['flags']['b_image_ids']))+'.',
        '- SCST mới có cờ: '+', '.join(map(str,r['groups']['val2017']['comparisons']['O_SCST43']['flags']['c_image_ids']))+'.','',
        'Các ID bất đồng của hai cặp không trùng nhau. Kiểm trực tiếp PMF bootstrap hữu hạn bằng chập593 phân phối {-1,0,+1} cho CI95% '+ci(audit['exact_finite_bootstrap_ci95_pp'])+' và CI99,1667% '+ci(audit['exact_finite_bootstrap_ci99_1667_pp'])+' điểm phần trăm, khớp kết quả trước. Đây là kiểm tra phân phối bootstrap đã dùng, không biến percentile CI thành khoảng bảo đảm độ phủ chính xác. McNemar là phép kiểm khác; không suy p từ việc CI vừa chạm0.','',
        '## 3. Đóng góp gộp M3: M2-only → Full sau CE','',
        'Cả hai seed42, decoder parallel3 lớp, CE10 epoch, lấy top1 beam; không SCST hoặc rerank. M2-only nguồn checkpoint245/TEST248, Full là CE42 best9 có SHA đã kiểm trong INPUT_MANIFEST.json. M2-only bỏ cả hai adapter M3, giữ M1/M2 và decoder.','',
        '| Nhóm / n | b: hết cờ | c: mới có cờ | Caption có cờ trước → sau | CHAIRs trước → sau (%) | ΔCHAIRs [CI95%], điểm % | p chính xác | p Holm (6) |',
        '|---|---:|---:|---|---|---|---:|---:|']
    for group,data in r['groups'].items():
        x=data['comparisons']['M3_CE42'];m=x['metrics']['CHAIRs_percent'];fl=x['flags']
        lines.append('| '+group+' / '+str(x['images'])+' | '+str(fl['b'])+' | '+str(fl['c'])+' | '+str(fl['both_flagged']+fl['b'])+' → '+str(fl['both_flagged']+fl['c'])+' | '+f(m['before'])+' → '+f(m['after'])+' | '+f(m['difference'])+' '+ci(m['ci95_pointwise'])+' | '+pv(x['exact_mcnemar_two_sided'])+' | '+pv(x['mcnemar_holm_six'])+' |')
    lines += ['', '| Nhóm | Thang đo | M2-only | Full | Full−M2 [CI95%] |','|---|---|---:|---:|---|']
    for group,data in r['groups'].items():
        for k,m in data['comparisons']['M3_CE42']['metrics'].items():
            lines.append('| '+group+' | '+k+' | '+f(m['before'])+' | '+f(m['after'])+' | '+f(m['difference'])+' '+ci(m['ci95_pointwise'])+' |')
    lines += ['',
        '**Đọc kết quả:** Trên593 ảnh, Full giảm ròng6 caption có cờ (29→23), CHAIRs giảm1,012 điểm phần trăm và CIDEr tăng1,012 điểm quan sát. Cả ba CI chênh lệch chứa0; p McNemar=0,26318. Chưa đủ bằng chứng xác nhận lợi ích M3 ở nhóm nhỏ, cũng không chứng minh M3 vô hiệu.','',
        'Trên4.407 ảnh, Full giảm ròng31 caption có cờ (206→175), CHAIRs giảm0,703 điểm phần trăm; p thô=0,03680 và CI95% CHAIRs loại0. Sau điều chỉnh Holm sáu phép kiểm, p=0,14720: kết quả không giữ ý nghĩa ở mức family-wise0,05. CI của CIDEr và CHAIRi vẫn chứa0. Không mô tả đây là bằng chứng mạnh cho tăng CIDEr hoặc giảm CHAIRi.','',
        '| Thang đo | (Full−M2 ở train2017) − (Full−M2 ở val2017) | CI95% pointwise |','|---|---:|---|']
    for k,m in r['M3_interaction'].items():lines.append('| '+k+' | '+f(m['difference_train_minus_val'])+' | '+ci(m['ci95_pointwise'])+' |')
    lines += ['',
        'Cả ba CI tương tác chứa0: chưa chứng minh mức thay đổi do thêm M3 khác nhau giữa hai nhóm. Nhóm593 có mức giảm CHAIRs quan sát lớn hơn nhóm4407, nhưng bất định cao hơn. Không được suy kết quả một nhóm có ý nghĩa, nhóm kia không thành bằng chứng tương tác.','',
        '## 4. Phương pháp, giới hạn và khuyến nghị','',
        'McNemar chính xác hai phía dùng X~Binomial(b+c,0,5), p=min(1,2·P[X≤min(b,c)]). Tính bằng tổng hệ số nhị thức/Fraction, không chi-square, mid-p hoặc one-sided. Đây là định nghĩa exact dùng binomial trong [tài liệu statsmodels](https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html), đã kiểm07/12/2026. Báo cả p thô và Holm cho sáu phép McNemar mới (4 O+2 M3); không sửa family sáu CI bootstrap của lượt trước. Đây là phân tích hồi cứu theo yêu cầu mới.','',
        '100.000 paired image bootstrap mỗi nhóm, PCG64 seed20261207/08, batch64; cùng draw cho các cấu hình. Mỗi CI95% là pointwise; không điều chỉnh đồng thời các CI CIDEr/CHAIRi. CIDEr giữ reference-IDF toàn TEST gốc; CHAIRi tính lại ratio-of-totals cho từng replicate. Bootstrap theo ảnh có điều kiện trên checkpoint đã chọn, không đo độ lệch qua seed. Thời gian tính thống kê '+f(r['CPU_seconds'])+' giây CPU.','',
        '593 ảnh val2017 không thuộc train2017 YOLO nhưng vẫn dùng đánh giá detector; chưa loại trừ tiền huấn luyện CLIP/UPT và khác biệt nội dung hai nhóm. M2-only49.239.288 so Full53.183.736 tham số trainable, chênh3.944.448; so sánh đánh giá đóng góp gộp M3 (adapter+vùng/hình học+chữ), không cô lập mask hoặc text, không matched-capacity. Khởi tạo phần giữ lại được guard M2 kiểm với constructor Full cùng seed; không đồng nhất điều đó với kiểm tra lại toàn checkpoint lịch sử. Historical Full dùng patch staging khác direct-H5 của M2.','',
        '**Khuyến nghị cho bài báo:** Giữ M3 như một thiết kế tích hợp prompt gắn vùng, báo cáo mức cải thiện quan sát và độ bất định. Phép tách593/4407 chưa cung cấp bằng chứng mạnh để khẳng định riêng M3 giảm ảo giác trên ảnh không thuộc tập huấn luyện detector. Với O, giảm cờ được xác nhận trên nhóm4407, chưa trên593; không kết luận O chỉ hoạt động nhờ giao ảnh. Không thêm huấn luyện hoặc điều chỉnh từ TEST trong lượt này; chưa sửa bản thảo.','',
        '## 5. Artifacts và kiểm tra','',
        '`MCNEMAR_2B.csv`: đủ6 dòng b/c/bốn ô bảng ghép cặp, p thô và Holm. `M2_FULL_EFFECTS_2B.csv`:6 dòng điểm/CI ba metric. `B_C_IMAGE_IDS_2B.csv`:328 bản ghi ảnh/chuyển cờ để truy vết. `RESULT_2B.json`: mọi số đếm, ID, CI, kiểm tra trùng CI và SHA đầu vào. Giữ nguyên RESULT.json/CSV của lượt trước.','',
        '6 unit tests số học PASS. SciPy không có sẵn, không cài thêm; sáu p thực được kiểm độc lập bằng recurrence nhị thức floating-point, khớp tổng Fraction. Các điểm/cờ/CI O cũ tái lập đúng, kiểm bốn ô/numerator/CSV/SHA và sao chép Downloads; chi tiết CHECKS_2B.json. Không kiểm lại ảnh thủ công hoặc chạy scorer.']
    (HERE/'RESULT_2B.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    files={}
    for name in ('RESULT_2B.md','MCNEMAR_2B.csv','M2_FULL_EFFECTS_2B.csv','B_C_IMAGE_IDS_2B.csv'):
        target=Path('C:/Users/leduc/Downloads')/('YOLO_overlap_'+name)
        shutil.copy2(HERE/name,target)
        check('Downloads SHA '+name,sha(HERE/name)==sha(target))
        files[name]=dict(path=str(target),sha256=sha(target))
    (HERE/'DELIVERY_2B.json').write_text(json.dumps(dict(files=files,models_executed=False,scorers_executed=False),indent=2)+'\n',encoding='utf-8')
    (HERE/'CHECKS_2B.json').write_text(json.dumps(dict(status='PASS',numerical_unit_tests_passed=6,checks_passed=len(checks),checks=checks,models_or_scorers_executed=False),indent=2)+'\n',encoding='utf-8')
    print('2b report, CSVs and Downloads complete;',len(checks),'checks + 6 unit tests PASS')


if __name__=='__main__':main()
