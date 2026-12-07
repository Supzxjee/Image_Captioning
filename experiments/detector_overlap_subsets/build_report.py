"""Verify grouped saved statistics and format the research report; no scoring."""
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil

HERE=Path(__file__).resolve().parent
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def number(v,d=3):return f'{v:.{d}f}'.replace('.',',')
def ci(values):return '['+number(values[0])+'; '+number(values[1])+']'


def main():
    r=read(HERE/'RESULT.json');manifest=read(HERE/'INPUT_MANIFEST.json');checks=[]
    def check(name,condition):
        if not condition:raise AssertionError(name)
        checks.append(name)
    check('paired CSV unchanged',sha(HERE/'PAIRED_INPUT.csv')==r['input_sha256']==manifest['input_sha256'])
    check('protocol locked before bootstrap',sha(HERE/'PROTOCOL.md')==r['protocol_sha256'])
    check('bootstrap code unchanged',sha(HERE/'bootstrap.py')==r['code_sha256'])
    check('100000 replicates and primary family6',r['replicates']==100000 and r['primary_family_size']==6)
    for a in r['arms']:
        subset=[r['groups'][g] for g in ('val2017','train2017')]
        counts={k:sum(s['metrics'][a]['counts'][k] for s in subset) for k in ('images','hallucinated_captions','hallucinated_mentions','object_mentions')}
        check('count partition '+a,counts==manifest['sources'][a]['full_TEST_counts'])
        for metric,old in [('CIDEr_x100','CIDEr'),('CHAIRs_percent','CHAIRs')]:
            got=sum(s['images']*s['metrics'][a][metric]['point'] for s in subset)/5000
            check('weighted partition '+a+'/'+metric,abs(got-manifest['sources'][a]['full_TEST_metrics'][old]*100)<1e-9)
        check('CHAIRi ratio partition '+a,abs(counts['hallucinated_mentions']/counts['object_mentions']-manifest['sources'][a]['full_TEST_metrics']['CHAIRi'])<1e-12)
        for g in ('val2017','train2017'):
            for k in ('CIDEr_x100','CHAIRs_percent','CHAIRi_percent'):
                m=r['groups'][g]['metrics'][a][k]
                check('finite interval '+a+'/'+g+'/'+k,all(math.isfinite(x) for x in [m['point'],*m['ci95_pointwise']]) and m['ci95_pointwise'][0]<=m['ci95_pointwise'][1])
    for g,data in r['groups'].items():
        for stage,stem in [('CE43','full_ce43'),('SCST43','full_scst43')]:
            contrast=data['comparisons_DCO_minus_DC'][stage];flags=contrast['paired_flags']
            check('paired counts '+g+'/'+stage,sum(flags.values())==data['images'])
            delta=100*(flags['DC_clear_DCO_flagged']-flags['DC_flagged_DCO_clear'])/data['images']
            check('paired CHAIRs effect '+g+'/'+stage,abs(delta-contrast['CHAIRs_percent']['difference'])<1e-12)
            for k in ('CIDEr_x100','CHAIRs_percent','CHAIRi_percent'):
                check('point contrast '+g+'/'+stage+'/'+k,abs(contrast[k]['difference']-(data['metrics'][stem+'_dco'][k]['point']-data['metrics'][stem+'_dc'][k]['point']))<1e-12)
            lo,hi=contrast['CHAIRs_percent']['ci99_1667_bonferroni_six'];l,h=contrast['CHAIRs_percent']['ci95_pointwise']
            check('adjusted CI contains pointwise CI '+g+'/'+stage,lo<=l<=h<=hi)
    with (HERE/'METRICS_BY_SPLIT.csv').open(encoding='utf-8-sig',newline='') as stream:table=list(csv.DictReader(stream))
    check('all66 metric rows exported',len(table)==len(r['arms'])*2*3==66)
    for row in table:
        actual=r['groups'][row['group']]['metrics'][row['arm']][row['metric']]
        check('CSV value '+row['group']+'/'+row['arm']+'/'+row['metric'],abs(float(row['point'])-actual['point'])<1e-10 and [float(row['ci95_low']),float(row['ci95_high'])]==actual['ci95_pointwise'])
    text=['# Kết quả theo giao ảnh huấn luyện detector','',
      '**Kết luận:** O vẫn giảm ròng 4 caption có cờ trên nhóm593 ở cả CE và SCST, nhưng CI95% chạm0 và CI điều chỉnh chứa0. Chưa đủ bằng chứng về lợi ích giảm ảo giác trên nhóm nhỏ này; cũng không chứng minh O mất tác dụng hoặc lợi ích chỉ do giao ảnh tiền huấn luyện. Tương tác hiệu ứng giữa hai nhóm không rõ ràng.','',
      'Hoàn tất07/12/2026. Phân tích11 cấu hình đã có, giữ 5000ID/caption/reference, không chạy captioner/scorer/Java/GPU/Kaggle. Nhóm val2017 gồm593 ảnh không thuộc train2017 chuẩn của YOLO; chúng vẫn là tập đánh giá detector, nên không gọi hoàn toàn sạch. Nhóm train2017 gồm4407 ảnh có giao tập huấn luyện detector. Các nguồn tiếp xúc khác như CLIP/UPT chưa được loại trừ.','',
      '## Điểm và khoảng tin cậy theo nhóm','',
      'Mỗi ô ghi điểm [CI95% pointwise]. CIDEr nhân100; CHAIRs/CHAIRi là%. CIDEr giữ nguyên reference IDF của toàn TEST; CHAIRi là tỷ lệ tổng mentions. Các khoảng cho từng cấu hình không phải CI cho chênh lệch giữa mô hình.','']
    for g,title in [('val2017','593 ảnh val2017: không thuộc train2017 của YOLO'),('train2017','4.407 ảnh train2017: giao tập huấn luyện YOLO')]:
        text += ['### '+title,'','| Cấu hình | CIDEr | CHAIRs (%) | CHAIRi (%) |','|---|---:|---:|---:|']
        for a in r['arms']:
            m=r['groups'][g]['metrics'][a]
            cells=[number(m[k]['point'])+' '+ci(m[k]['ci95_pointwise']) for k in ('CIDEr_x100','CHAIRs_percent','CHAIRi_percent')]
            text.append('| '+manifest['sources'][a]['label']+' | '+' | '.join(cells)+' |')
        text.append('')
    text += ['Baseline–M2–Full CE seed42 là nhóm so kiến trúc; Full CE/SCST seed43 dùng so rerank cùng lineage. Baseline SCST seed42 ghi bổ sung, không là đối chứng matched-seed cho Full SCST43. Full CE42 chưa có DC, Baseline/M2 chưa có các output rerank tương ứng: không tự sinh hoặc điền giá trị còn thiếu. Mỗi checkpoint có candidate pool riêng; D/DC/DCO trong một checkpoint dùng cùng5 ứng viên mỗi ảnh.','',
      '## Đóng góp O: D+C+O trừ D+C','',
      'CHAIR âm có lợi cho O; chênh lệch CHAIR là điểm phần trăm. Hai giai đoạn CE43/SCST43 dùng nguồn179/202, ứng viên183/202, kết quả DC225 và DCO183/223.','',
      '| Giai đoạn / nhóm | CHAIRs DC | CHAIRs DCO | Chênh lệch | CI95% | CI99,17% family6 | Sửa / phát sinh cờ |','|---|---:|---:|---:|---|---|---:|']
    effects=[]
    for stage,stem in [('CE43','full_ce43'),('SCST43','full_scst43')]:
        for g in ('val2017','train2017'):
            data=r['groups'][g];m=data['comparisons_DCO_minus_DC'][stage];s=m['CHAIRs_percent'];flags=m['paired_flags']
            text.append('| '+stage+' / '+g+' (n='+str(data['images'])+') | '+number(data['metrics'][stem+'_dc']['CHAIRs_percent']['point'])+' | '+number(data['metrics'][stem+'_dco']['CHAIRs_percent']['point'])+' | '+number(s['difference'])+' | '+ci(s['ci95_pointwise'])+' | '+ci(s['ci99_1667_bonferroni_six'])+' | '+str(flags['DC_flagged_DCO_clear'])+' / '+str(flags['DC_clear_DCO_flagged'])+' |')
            for k in ('CIDEr_x100','CHAIRs_percent','CHAIRi_percent'):
                effects.append(dict(stage=stage,group=g,images=data['images'],metric=k,**m[k]))
    text += ['',
      'Ở nhóm593: CE31→27 caption có cờ, SCST26→22; mỗi giai đoạn sửa5/phát sinh1. CI95% chạm0 không phải bằng chứng O không tác dụng. Sau điều chỉnh family6, cả hai CI là[−1,855;+0,337]điểm phần trăm. CHAIRi cũng có CI chứa0.','',
      '| Giai đoạn / nhóm | ΔCIDEr [CI95%] | ΔCHAIRi [CI95%] |','|---|---|---|']
    for stage in ('CE43','SCST43'):
        for g in ('val2017','train2017'):
            m=r['groups'][g]['comparisons_DCO_minus_DC'][stage]
            text.append('| '+stage+' / '+g+' | '+number(m['CIDEr_x100']['difference'])+' '+ci(m['CIDEr_x100']['ci95_pointwise'])+' | '+number(m['CHAIRi_percent']['difference'])+' '+ci(m['CHAIRi_percent']['ci95_pointwise'])+' |')
    text += ['',
      '## Hai nhóm có hiệu ứng khác nhau không?','',
      '| Giai đoạn | (DCO−DC ở train2017) − (DCO−DC ở val2017), CHAIRs pp | CI95% | CI99,17% |','|---|---:|---|---|']
    for stage,m in r['CHAIRs_interaction'].items():text.append('| '+stage+' | '+number(m['difference_train_minus_val'])+' | '+ci(m['ci95_pointwise'])+' | '+ci(m['ci99_1667_bonferroni_six'])+' |')
    text += ['',
      'Hai CI tương tác chứa0. Do đó không được suy từ “train2017 có CI loại0, val2017 không” rằng hiệu ứng chỉ tồn tại trên ảnh từng được detector học. Điểm ở nhóm nhỏ còn bất định; thành phần/nội dung ảnh hai nhóm cũng khác nhau nên phân tích này không định lượng tác động nhân quả của giao ảnh.','',
      '## Cách trình bày đóng góp sau phép kiểm tra','',
      '**Thu hẹp claim giảm ảo giác độc lập detector; không kết luận O mất tác dụng.** Cũng chưa nên chuyển thành claim riêng O làm tăng chất lượng caption trên nhóm593: CI của ΔCIDEr đều chứa0 (CE có điểm âm, SCST có điểm dương). Có thể nhấn mạnh thiết kế lựa chọn nhiều tín hiệu và đánh đổi chất lượng–tính nhất quán, rồi báo cáo hiệu quả có điều kiện.','',
      '> Đề xuất cơ chế xếp hạng chú thích kết hợp điểm của bộ giải mã, độ phù hợp ảnh–văn bản và tín hiệu nhất quán đối tượng để lựa chọn giữa các câu ứng viên. Đánh giá thực nghiệm phân tích đồng thời chất lượng chú thích và ảo giác đối tượng, làm rõ lợi ích bổ sung cũng như giới hạn phụ thuộc dữ liệu tiền huấn luyện của bộ phát hiện.','',
      '> Trên nhóm593 ảnh không thuộc train2017 của detector, việc bổ sung điểm đối tượng giảm CHAIRs quan sát ở cả hai checkpoint, nhưng khoảng tin cậy bootstrap chưa loại trừ chênh lệch bằng0. Vì vậy, nghiên cứu chưa khẳng định khả năng giảm ảo giác tổng quát độc lập với nguồn tiền huấn luyện detector.','',
      'Toàn bộ rerank CE42 trên nhóm593 tăng CIDEr quan sát122,187→125,109 nhưng CHAIRs3,879→4,216%; CE43 D→DCO cũng CHAIRs4,384→4,553%. SCST43 D→DCO giảm5,228→3,710% theo điểm quan sát. Không thể mô tả mọi cấu hình rerank là đồng thời tăng chất lượng và giảm ảo giác. Không chọn lại checkpoint/weights từ các subset. Đoạn trên là đề xuất câu chữ trong báo cáo kiểm tra, chưa sửa bản thảo/Word/LaTeX.','',
      '## Phương pháp, kiểm tra và khả năng tái lập','',
      '100.000 paired bootstrap/group, lấy mẫu theo ảnh có hoàn lại bằng multinomial counts, PCG64 seeds20261207/20261208; batch64. CIDEr là trung bình saved scores với IDF gốc giữ cố định; CHAIRs là mean(flag), CHAIRi là ratio-of-totals tính lại trong từng replicate. CI percentile95% pointwise; family chính gồm4 stratum-specific O-CHAIRs contrasts và2 tương tác, bổ sung Bonferroni99,1667% (độ phủ xấp xỉ bootstrap). Không p-value, không seed variance. Thống kê CPU '+number(r['CPU_statistics_seconds'],2)+'giây; không phải inference/training.','',
      'Năm unit tests PASS: pairing/row order/duplicates, counts, ratio-of-totals, denominator0, weighted-statistics khớp explicit repeated rows, deterministic batch invariance. Dữ liệu11 cấu hình khớp toàn bộ aggregateTEST ban đầu và cùng5000ID/references; group counts ghép lại đúng tử/mẫu số, không lấy trung bình CHAIRi. Các cache có sẵn được kiểmSHA; cache lịch sử CE42 rerank chỉ lưu metadata nhỏ nên đọc đúng5textmembers còn thiếu từ ZIP cũ sau khi xác minh SHA, rồi lưu cache cho các lượt sau.','',
      'Artifacts: `RESULT.json`, `INPUT_MANIFEST.json`, `PAIRED_INPUT.csv`, `METRICS_BY_SPLIT.csv`, `O_EFFECTS_BY_SPLIT.csv`, `CHECKS.json`, mã dựng dữ liệu/bootstrapping/unit tests. CSV paired đủ chạy lại thống kê mà không cần checkpoint hoặc scorer. Metadata SHA/chỉ số không xác minh tính đúng thị giác của từng cờ CHAIR; không suy luận quan hệ/thuộc tính/hành động từ CHAIR.']
    (HERE/'RESULT.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    with (HERE/'O_EFFECTS_BY_SPLIT.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['stage','group','images','metric','DCO_minus_DC','ci95_low','ci95_high','ci99_1667_low','ci99_1667_high'])
        for m in effects:writer.writerow([m['stage'],m['group'],m['images'],m['metric'],m['difference'],*m['ci95_pointwise'],*m.get('ci99_1667_bonferroni_six',['',''])])
    receipt=dict(status='SAVED_STATISTICS_AND_REPORT_CHECKS_PASS',checks_passed=len(checks),checks=checks,numerical_unit_tests_passed=5,models_or_metric_scorers_executed=False)
    (HERE/'CHECKS.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    files={}
    for name in ('RESULT.md','METRICS_BY_SPLIT.csv','O_EFFECTS_BY_SPLIT.csv'):
        target=Path('C:/Users/leduc/Downloads')/('YOLO_overlap_'+name)
        shutil.copy2(HERE/name,target);check('Downloads copy '+name,sha(HERE/name)==sha(target));files[name]=dict(path=str(target),sha256=sha(target))
    receipt['checks_passed']=len(checks)
    (HERE/'CHECKS.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (HERE/'DELIVERY.json').write_text(json.dumps(dict(files=files,models_executed=False,scorers_executed=False),indent=2)+'\n',encoding='utf-8')
    print('Report and',len(checks),'post-run checks PASS; five numerical unit tests already passed.',flush=True)


if __name__=='__main__':main()
