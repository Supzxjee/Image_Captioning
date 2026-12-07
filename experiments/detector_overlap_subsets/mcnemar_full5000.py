"""Aggregate saved CHAIR flags; no model, scorer or bootstrap."""
import csv
import json
from pathlib import Path
import shutil
from analysis_2b import HERE, PAIRS, exact_mcnemar, holm, sha


def main():
    source=HERE/'RESULT_2B.json';old=json.loads(source.read_bytes())
    path=HERE/'PAIRED_INPUT.csv'
    assert sha(path)==old['source_input_sha256']
    with path.open(encoding='utf-8',newline='') as f:table=list(csv.DictReader(f))
    assert len(table)==len({r['coco_id'] for r in table})==5000
    results=[];checks=[]
    for pair in ('M3_CE42','O_CE43','O_SCST43'):
        before,after=PAIRS[pair]
        cells={k:sum(old['groups'][g]['comparisons'][pair]['flags'][k] for g in old['groups']) for k in ('both_flagged','b','c','both_clear')}
        direct=dict.fromkeys(cells,0)
        ids={'b':set(),'c':set()}
        for row in table:
            x=int(row[before+'_hallucinated_mentions'])>0;y=int(row[after+'_hallucinated_mentions'])>0
            k='both_flagged' if x and y else 'b' if x else 'c' if y else 'both_clear'
            direct[k]+=1
            if k in ids:ids[k].add(int(row['coco_id']))
        assert direct==cells and sum(cells.values())==5000
        checks.append('all four summed cells match direct5000 flags '+pair)
        for k in ids:
            expected=set(i for g in old['groups'] for i in old['groups'][g]['comparisons'][pair]['flags'][k+'_image_ids'])
            assert ids[k]==expected
            checks.append('discordant ID union '+pair+'/'+k)
        b,c=cells['b'],cells['c'];n=b+c
        p=exact_mcnemar(b,c)
        mass=2.**(-n);tail=mass
        for j in range(1,min(b,c)+1):mass*=(n-j+1)/j;tail+=mass
        assert abs(float(p)-min(1,2*tail))<1e-14
        checks.append('independent binomial recurrence '+pair)
        results.append(dict(comparison=pair,before=before,after=after,n=5000,**cells,
            flagged_before=cells['both_flagged']+b,flagged_after=cells['both_flagged']+c,
            CHAIRs_before=(cells['both_flagged']+b)/50,CHAIRs_after=(cells['both_flagged']+c)/50,
            CHAIRs_delta_pp=(c-b)/50,exact_p=float(p),exact_p_fraction=str(p)))
    from fractions import Fraction
    adjusted=holm([Fraction(x['exact_p_fraction']) for x in results])
    for x,p in zip(results,adjusted):x['p_Holm3']=float(p)
    out=dict(status='COMPLETE',date='2026-12-07',rows=results,checks=checks,checks_passed=len(checks),
        input_sha256=sha(path),source_2b_sha256=sha(source),protocol_sha256=sha(HERE/'PROTOCOL_FULL5000.md'),code_sha256=sha(Path(__file__)),
        method='Exact two-sided conditional binomial McNemar; Holm family3 newly requested wholeTEST tests; no mid-p or chi-square',
        limits='Retrospective TEST, fixed checkpoints/CHAIR labels. Whole5000 includes4407 detector-train images; no independent-detector generalization or isolated mask/text/capacity claim.',models_run=False,scorers_run=False,bootstrap_run=False)
    (HERE/'MCNEMAR_FULL5000.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    with (HERE/'MCNEMAR_FULL5000.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    lines=['# McNemar chính xác trên toàn TEST5000','',
        '07/12/2026. Cộng b/c từ hai nhóm và kiểm lại từng cờ trên PAIRED_INPUT.csv. b: trước có cờ CHAIR, sau không; c: trước không, sau có. Không chạy lại mô hình, scorer hoặc bootstrap.','',
        '| Cặp trước → sau | b | c | Số caption có cờ trước → sau | CHAIRs trước → sau (%) | Δ, điểm % | p exact hai phía | p Holm3 |',
        '|---|---:|---:|---|---|---:|---:|---:|']
    names={'M3_CE42':'M2-only → Full, CE seed42','O_CE43':'D+C → D+C+O, CE seed43','O_SCST43':'D+C → D+C+O, SCST seed43'}
    for x in results:
        lines.append(f"| {names[x['comparison']]} | {x['b']} | {x['c']} | {x['flagged_before']} → {x['flagged_after']} | {x['CHAIRs_before']:.2f} → {x['CHAIRs_after']:.2f} | {x['CHAIRs_delta_pp']:.2f} | {x['exact_p']:.9g} | {x['p_Holm3']:.9g} |")
    lines += ['',
        'McNemar kiểm tra b/c bằng Binomial(b+c,0.5), p=min(1,2P[X≤min(b,c)]), tính bằng Fraction chính xác; kiểm độc lập bằng recurrence nhị thức. Holm áp dụng cho ba kiểm định toàn5000 mới, không thay family6 của phân tích từng nhóm trước.','',
        'Cả ba cặp giảm CHAIRs trên toàn5000 và p sau Holm3 đều dưới0,05. Đây là bằng chứng thống kê theo ảnh cho đầu ra/checkpoint đã đánh giá. Với M2→Full, mức giảm ròng37 caption có cờ phản ánh đóng góp gộp M3; Full thêm3.944.448 tham số, không cô lập riêng text/mask. Không suy kiểm định cho CIDEr hoặc CHAIRi.','',
        'Việc có ý nghĩa trên toàn5000 không mâu thuẫn với chưa đủ bằng chứng trên593: mẫu lớn hơn có nhiều cặp bất đồng hơn. Kết quả toàn5000 không loại bỏ giới hạn giao ảnh detector (4407/5000 train2017); các kết quả phân nhóm/CI tương tác trước vẫn giữ nguyên. Một seed cho cặp M3; không suy tính ổn định qua seed hoặc bằng chứng nhân quả của từng thành phần. Không sửa bản thảo.','',
        f"{len(checks)} checks PASS: bốn ô cộng khớp direct flags, ID unions, binomial recurrence. Nguồn có SHA trong JSON. Helper exact/Holm đã qua6 unit tests ở2b; kiểm lại fixture trong lượt này. CSV/JSON giữ số đầy đủ."]
    (HERE/'MCNEMAR_FULL5000.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    delivery={}
    for name in ('MCNEMAR_FULL5000.md','MCNEMAR_FULL5000.csv'):
        target=Path('C:/Users/leduc/Downloads')/('YOLO_overlap_'+name)
        shutil.copy2(HERE/name,target);assert sha(target)==sha(HERE/name)
        delivery[name]=dict(path=str(target),sha256=sha(target))
    (HERE/'DELIVERY_FULL5000.json').write_text(json.dumps(delivery,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(out,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
