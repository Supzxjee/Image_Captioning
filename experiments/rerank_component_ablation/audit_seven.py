"""Read cached user-run scores/counts only; no official scorer or model."""
import csv,hashlib,json,math,shutil
from pathlib import Path
from complete_selection import choose,WEIGHTS
HERE=Path(__file__).resolve().parent;CACHE=HERE/'seven_review_cache'
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    checks=[]
    def check(name,ok):
        if not ok:raise AssertionError(name)
        checks.append(name)
    inventory=read(CACHE/'ZIP_INVENTORY.json')
    for x in inventory['files']:check('cache SHA '+x['name'],sha(CACHE/x['name'])==x['sha256'])
    result=read(CACHE/'result.json');snap=read(CACHE/'input_snapshot.json');receipt=read(CACHE/'source_receipt.json');asset=read(HERE/'COMPLETE_ASSET.json')
    check('snapshot seal',sha(CACHE/'input_snapshot.json')==asset['raw_sha256']==result['snapshot_sha256']==receipt['raw_sha256'])
    check('compressed seal',receipt['compressed_sha256']==asset['compressed_sha256'])
    check('run COMPLETE',read(CACHE/'run_status.json')['complete'] and result['status']=='SEVEN_POLICIES_COMPLETE')
    check('no model or weight tuning',result['models_run'] is False and result['weight_tuning'] is False)
    for name,h in receipt['source_sha256'].items():
        check('source embedded '+name,sha(CACHE/'source'/name)==h)
        check('source built '+name,h==read(HERE/'COMPLETE_BUILD.json')['source_sha256'][name])
    check('scorer identity',result['scorer_sha256']==receipt['source_sha256']['score_complete.py'])
    check('selector identity',result['selection_sha256']==receipt['source_sha256']['complete_selection.py'])
    check('weight identities',all(list(WEIGHTS[p])==result['weights'][p] for p in WEIGHTS))
    stats={};rows=[]
    for stage,data in snap['stages'].items():
        records={r['coco_id']:r for r in data['rows']};ids=set(records)
        check('5000 unique '+stage,len(records)==len(data['rows'])==5000)
        check('refs same cohort '+stage,{r['coco_id'] for r in data['references']}==ids)
        check('all seven policies '+stage,set(result['metrics'][stage])==set(WEIGHTS))
        stats[stage]={}
        for policy in WEIGHTS:
            caps=read(CACHE/stage/(policy+'_captions.json'));cap={r['image_id']:r['caption'] for r in caps}
            check('caption IDs '+stage+'/'+policy,len(caps)==len(cap)==5000 and set(cap)==ids)
            check('exact selection '+stage+'/'+policy,all(cap[i]==r['captions'][choose(r,policy)] for i,r in records.items()))
            raw=read(CACHE/stage/(policy+'_chair.json'));sent=raw['sentences'];seen={r['image_id'] for r in sent}
            check('CHAIR IDs '+stage+'/'+policy,len(sent)==5000 and seen==ids)
            check('CHAIR captions '+stage+'/'+policy,all(r['caption']==cap[r['image_id']] for r in sent))
            h=sum(len(r['mscoco_hallucinated_words']) for r in sent);g=sum(len(r['mscoco_generated_words']) for r in sent);flags=sum(bool(r['mscoco_hallucinated_words']) for r in sent)
            m=result['metrics'][stage][policy];phase=read(CACHE/stage/(policy+'_metrics.json'))
            check('finite metrics '+stage+'/'+policy,all(math.isfinite(v) for v in m.values()))
            check('CHAIR counts '+stage+'/'+policy,flags==phase['flags'] and h==phase['hallucinated_mentions'] and g==phase['object_mentions'] and abs(m['CHAIRs']-flags/5000)<1e-12 and abs(m['CHAIRi']-h/g)<1e-12)
            per=read(CACHE/stage/(policy+'_cider_per_image.json'))
            check('CIDEr mean '+stage+'/'+policy,len(per)==5000 and {r['coco_id'] for r in per}==ids and abs(sum(r['CIDEr'] for r in per)/5000-m['CIDEr'])<1e-10)
            check('phase metric equality '+stage+'/'+policy,phase['metrics']==m)
            if policy in data['historical']:check('historical controls '+stage+'/'+policy,all(abs(v-data['historical'][policy][k])<1e-7 for k,v in m.items()))
            stats[stage][policy]=dict(flags=flags,hallucinated_mentions=h,object_mentions=g,mean_words=sum(len(c.split()) for c in cap.values())/5000)
            rows.append(dict(stage=stage,policy=policy,**{k:100*v for k,v in m.items()}))
    with (CACHE/'metrics_x100.csv').open(encoding='utf-8-sig',newline='') as f:tab=list(csv.DictReader(f))
    check('CSV14 rows',len(tab)==14)
    for x in tab:
        m=result['metrics'][x['stage']][x['policy']]
        check('CSV cells '+x['stage']+'/'+x['policy'],all(abs(float(x[col])-100*m[k])<1e-10 for col,k in [('CIDEr','CIDEr'),('BLEU_4','BLEU_4'),('CHAIRs_percent','CHAIRs'),('CHAIRi_percent','CHAIRi')]))
    audit=dict(status='SEVEN_POLICIES_USER_RUN_AUDITED',date='2026-12-08',output_version=226,output_notebook='ducanh3/notebook7bc83c4c76 (continuing user context, not independently API-verified)',zip_sha256=inventory['zip_sha256'],metrics=result['metrics'],counts=stats,checkpoints={s:d['checkpoint'] for s,d in snap['stages'].items()},weights=result['weights'],checks_passed=len(checks),checks=checks,models_or_official_scorers_run_locally=False)
    (HERE/'RESULT_SEVEN_V226.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    lines=['# Việc 3 — bảy tổ hợp reranker, output v226','',
        'Hoàn tất 08/12/2026. Hai checkpoint Full seed43: CE179 và SCST epoch2 v202, mỗi checkpoint dùng cùng5000ảnh×5ứng viên. D: decoder, C: CLIP, O: nhất quán đối tượng theo detector. Các chỉ số nhân100; CHAIRs/i là%.','']
    for stage in result['metrics']:
        lines+=['## '+stage,'','| Tổ hợp | CIDEr | BLEU-4 | CHAIRs (%) | CHAIRi (%) |','|---|---:|---:|---:|---:|']
        for policy,m in result['metrics'][stage].items():lines.append('| '+policy+' | '+' | '.join(f'{100*m[k]:.3f}' for k in ('CIDEr','BLEU_4','CHAIRs','CHAIRi'))+' |')
        lines.append('')
    lines += ['## Diễn giải','',
        'Sau CE, D+C có CIDEr cao nhất124,458 nhưng CHAIRs4,58% cao hơn D4,06%. Thêm O thành DCO giảm CHAIRs xuống3,66%, đổi lại CIDEr giảm0,0944 điểm. O đơn đạt CHAIRs thấp nhất2,14% nhưng CIDEr119,775; O là điểm nhất quán hỗ trợ, không thay được điểm chất lượng câu.','',
        'Sau SCST, DCO có CIDEr cao nhất132,853; DO có BLEU4 cao nhất40,381 và CHAIRs3,78% thấp hơn DCO4,04%. O đơn tiếp tục CHAIRs thấp nhất2,52%, nhưng CIDEr130,639 thấp hơn DCO2,214 điểm. DCO không thắng mọi thang đo; không chọn lại trọng số hoặc tổ hợp theo TEST này.','',
        'Vai trò C phụ thuộc checkpoint và tổ hợp: CE D→DC tăngCIDEr2,474 nhưng tăngCHAIRs0,52pp; SCST D→DC CIDEr−0,040 và CHAIRs−0,48pp. SCST DO→DCO tăngCIDEr0,297 nhưng CHAIRs tăng0,26pp. Vì vậy không kết luận mọi thành phần luôn cải thiện độc lập. Đây là phân tích các chính sách với tỷ lệ cố định, không phải bằng chứng tối ưu các nhánh đôi.','',
        'DCO thể hiện sự đánh đổi chất lượng–nhất quán; giữ cấu hình đã khóa. Các kiểm định O-vs-DC trước vẫn áp dụng vì câu/mốc được tái lập; lượt này không bổ sung kiểm định ý nghĩa cho mọi cặp hoặc chọn phương pháp mới từ TEST. O dùng YOLO, không phải nhãn xác nhận đối tượng thật sự vắng mặt; giới hạn giao4407ảnh train2017 và nhóm593val2017 vẫn giữ.','',
        '## VALID và giới hạn bằng chứng','',
        'Không có sweep VALID mới trong ZIP này. Bảng HISTORICAL_VALID_GRID_V190.csv là66bộ×2arms CONTROL180/PROMPT60 cũ, TUNE2000/CHECK3000, chỉ giữ bộ0,3/0,4/0,3 theojointguards. Không gọi đó là chọn tối ưu trên CE179/SCST202 hoặc chứng minh nguồn gốc lựa chọn ban đầu. Không sửa lịch sử hoặc dùng TEST để lấp khoảng trống này.','',
        '## Kiểm tra','',
        f'{len(checks)} checks PASS:66textcacheSHA, source/snapshot/weights,14captioncohorts/exactselection, CHAIRcounts vàCIDErmean,6historicalcontrols,14CSVrows. BLEU4 là kết quả scorer người dùng chạy; local chỉ kiểmmetadata/nguồn và replaymốc, không chạy scorer/Java/model. ZIP complete=true, không failure.txt. Output v226 do người dùng xác nhận; owner/slug tiếp nối context, không tảiAPI để kiểm. Không sửa manuscript.']
    (HERE/'RESULT_SEVEN_V226.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    for src,name in [(HERE/'RESULT_SEVEN_V226.md','Rerank_7_to_hop_v226.md'),(CACHE/'metrics_x100.csv','Rerank_7_to_hop_v226.csv')]:shutil.copy2(src,Path('C:/Users/leduc/Downloads')/name)
    print('PASS',len(checks),'checks. Counts:',json.dumps(stats))

if __name__=='__main__':main()
