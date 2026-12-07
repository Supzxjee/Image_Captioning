"""Exact paired tests of saved flags; no model, scorer or bootstrap."""
import csv,json,shutil
from pathlib import Path
from analysis_2b import HERE,exact_mcnemar,holm,sha

def main():
    path=HERE/'PAIRED_INPUT.csv';manifest=json.loads((HERE/'INPUT_MANIFEST.json').read_bytes())
    assert sha(path)==manifest['input_sha256']
    with path.open(encoding='utf8') as f:table=list(csv.DictReader(f))
    assert len(table)==len({r['coco_id'] for r in table})==5000
    pairs=[('Baseline → Full','baseline_ce42','full_ce42_d'),('M2 → Full','m2_ce42','full_ce42_d'),('Full → Full + rerank','full_ce42_d','full_ce42_dco')]
    checks=['input SHA','5000 unique IDs'];rows=[];changed=[];fractions=[]
    for label,before,after in pairs:
        cells=dict(both_flagged=0,b=0,c=0,both_clear=0)
        for r in table:
            x=int(r[before+'_hallucinated_mentions'])>0;y=int(r[after+'_hallucinated_mentions'])>0
            k='both_flagged' if x and y else 'b' if x else 'c' if y else 'both_clear';cells[k]+=1
            if k in ('b','c'):changed.append(dict(comparison=label,coco_id=int(r['coco_id']),transition=k,detector_split=r['detector_split']))
        assert sum(cells.values())==5000
        b,c=cells['b'],cells['c'];p=exact_mcnemar(b,c);fractions.append(p)
        n=b+c;mass=2.**(-n);tail=mass
        for k in range(1,min(b,c)+1):mass*=(n-k+1)/k;tail+=mass
        assert abs(float(p)-min(1,2*tail))<1e-14
        checks.extend([label+' four cells',label+' independent binomial recurrence'])
        counts=[cells['both_flagged']+b,cells['both_flagged']+c]
        assert counts==[manifest['sources'][a]['full_TEST_counts']['hallucinated_captions'] for a in (before,after)]
        assert manifest['sources'][before]['seed']==manifest['sources'][after]['seed']==42
        checks.extend([label+' historic counts',label+' matched seed42'])
        rows.append(dict(comparison=label,before=before,after=after,images=5000,**cells,flagged_before=counts[0],flagged_after=counts[1],CHAIRs_before=counts[0]/50,CHAIRs_after=counts[1]/50,delta_pp=(c-b)/50,p_exact=float(p),p_exact_fraction=str(p)))
    for r,p in zip(rows,holm(fractions)):r.update(p_Holm3=float(p),significant_Holm05=p<.05)
    old=json.loads((HERE/'MCNEMAR_FULL5000.json').read_bytes())['rows'][0]
    assert all(rows[1][k]==old[k] for k in ('b','c','both_flagged','both_clear')) and rows[1]['p_exact']==old['exact_p']
    checks.append('M2 Full previous exact result reproduced')
    assert manifest['sources']['full_ce42_d']['checkpoint_sha256']==manifest['sources']['full_ce42_dco']['checkpoint_sha256']
    checks.append('Full rerank same checkpoint')
    result=dict(status='ARCHITECTURE_MCNEMAR_COMPLETE',date='2026-12-08',scope='CE seed42, fixed TEST5000; rerank DCO .3/.4/.3',rows=rows,checks=checks,checks_passed=len(checks),input_sha256=sha(path),protocol_sha256=sha(HERE/'PROTOCOL_ARCHITECTURE_MCNEMAR.md'),code_sha256=sha(Path(__file__)),sources={k:manifest['sources'][k] for k in ['baseline_ce42','m2_ce42','full_ce42_d','full_ce42_dco']},method='Exact two-sided binomial McNemar; Holm for these three requested comparisons; distinct from prior test families',model_scorer_bootstrap_run=False,limitations='Retrospective fixed captions, one seed, detector train overlap4407/val593, CHAIR annotation/lexicon noise; not isolated mask/text/capacity causal proof')
    (HERE/'MCNEMAR_ARCHITECTURE.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    for name,data in [('MCNEMAR_ARCHITECTURE.csv',rows),('MCNEMAR_ARCHITECTURE_CHANGED_IDS.csv',changed)]:
        with (HERE/name).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    lines=['# Việc7 — McNemar CHAIRs cho ba cặp mô hình','','Cùng TEST5000, CE seed42; Full+rerank là chính checkpointFull42 với DCO0,3/0,4/0,3. Không trộn với SCST hoặc seed43.','',
        'b: trước có cờ CHAIR, sau hết; c: trước không có cờ, sau có. “Sửa/phát sinh” chỉ nói theo nhãn CHAIR, không phải xác nhận người chấm.','',
        '| Cặp | CHAIRs trước → sau (%) | b | c | Δ điểm % | p exact hai phía | p Holm3 |','|---|---|---:|---:|---:|---:|---:|']
    for r in rows:lines.append(f"| {r['comparison']} | {r['CHAIRs_before']:.2f} → {r['CHAIRs_after']:.2f} | {r['b']} | {r['c']} | {r['delta_pp']:.2f} | {r['p_exact']:.8g} | {r['p_Holm3']:.8g} |")
    lines+=['','Tính p=min(1,2P[Binomial(b+c,0,5)≤min(b,c)]) bằng phân số chính xác; kiểm độc lập với recurrence nhị thức. Hiệu chỉnh Holm cho đúng ba cặp được yêu cầu trong lượt này, không ghi đè Holm3/Holm6 của các family trước. Các p ở đây vẫn là phân tích hồi cứu sau TEST.','',
        '## Diễn giải','']
    for r in rows:lines.append(f"- {r['comparison']}: giảm ròng {r['b']-r['c']} caption bị cờ; "+('có' if r['significant_Holm05'] else 'chưa có')+' ý nghĩa ở mức0,05 sau Holm3.')
    lines+=['','Kiểm định theo ảnh cho đầu ra cố định không chứng minh tính ổn định qua seed hoặc tách riêng tác dụng mask, embedding chữ hay số tham số. Full có thêm tham số soM2; rerank có detector;4407ảnh giao train2017 củaYOLO và593ảnh detector-validation vẫn là giới hạn. Các phân tích nhóm/CI trước giữ nguyên. Không suy p này cho CIDEr/CHAIRi hoặc mọi kiến trúc khác. Không tự sửa bản thảo.','',f'{len(checks)} checks PASS; helper exact/Holm kiểm lại bằng bộ6fixture có sẵn. Nguồn/SHA và4ô ghép trong JSON; danh sách b/c theoID trong CSV riêng. Không model/scorer/bootstrap/GPU.']
    (HERE/'MCNEMAR_ARCHITECTURE.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    for name in ['MCNEMAR_ARCHITECTURE.md','MCNEMAR_ARCHITECTURE.csv']:shutil.copyfile(HERE/name,Path('C:/Users/leduc/Downloads')/name)
    print(json.dumps(dict(rows=rows,checks=len(checks)),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
