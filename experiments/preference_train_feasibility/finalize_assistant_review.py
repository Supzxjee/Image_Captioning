"""Host bookkeeping and draft-review UI only. No model/scorer/human judgments generated."""
from collections import Counter,defaultdict
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from audit_common import digest,read,save,sha,manual_outcome,wilson

HERE=Path(__file__).resolve().parent


def once(text,before,after):
    if text.count(before)!=1:raise ValueError('Unexpected review template: '+before[:70])
    return text.replace(before,after,1)


def finish():
    labels=read(HERE/'ASSISTANT_VISUAL_LABELS.json');freeze=read(HERE/'ASSISTANT_VISUAL_FREEZE.json')
    cache=HERE/'run1_review_cache';key=read(cache/'manual_key_DO_NOT_SHOW.json');manifest=read(cache/'manual_manifest.json')
    if sha(HERE/'ASSISTANT_VISUAL_LABELS.json')!=freeze['labels_sha256']:raise ValueError('Changed frozen judgments')
    if labels['review_sha256']!=manifest['review_sha256'] or [r['pair_id'] for r in labels['labels']]!=manifest['pair_ids']:
        raise ValueError('Wrong review scope/order')
    numeric=manual_outcome(labels['labels'],key);numeric_gate=numeric.pop('manual_gate')
    classes=defaultdict(Counter);comparisons=[]
    for r in labels['labels']:
        auto=key[r['pair_id']]
        outcome=r['choice'] if r['choice'] in ('tie','unclear') else 'matched' if r['choice']==auto['chosen_side'] else 'reversed'
        flagged=sorted({v['object'] for v in auto['rejected_flagged_objects']})
        for name in flagged:classes[name][outcome]+=1
        comparisons.append(dict(index=r['index'],pair_id=r['pair_id'],image_id=r['image_id'],choice=r['choice'],
             outcome=outcome,automatic_chosen_side=auto['chosen_side'],flagged_classes=flagged,
             confidence=r['confidence'],notes=r['notes']))
    counts=Counter(r['outcome'] for r in comparisons)
    if dict(counts)!=numeric['counts'] or len(comparisons)!=200:raise ValueError('Outcome accounting mismatch')
    # These are manually identified mechanisms from visible photos/text, not an automatic relabeling rule.
    reasons=dict(color_not_fruit=[54,62,76,166,170,171,182,190,198],
                 truck_bed_expression=[75,129,132],
                 stuffed_bear_or_representation=[6,27,30,88,143,167],
                 both_captions_have_object_error=[43,46,87])
    for name,indices in reasons.items():
        if not all(1<=i<=200 for i in indices):raise ValueError('Bad mechanism index')
    result=dict(status='ASSISTANT_VISUAL_REVIEW_COMPLETE_NOT_INDEPENDENT_HUMAN',output_version='ducanh3/notebook7bc83c4c76/224',
        n=200,counts=dict(counts),rates={k:counts[k]/200 for k in ('matched','reversed','tie','unclear')},
        match_Wilson_CI95=wilson(counts['matched'],200),reverse_Wilson_CI95=wilson(counts['reversed'],200),
        decisive_pairs=counts['matched']+counts['reversed'],
        conditional_agreement_among_decisive=counts['matched']/(counts['matched']+counts['reversed']),
        conditional_agreement_is_not_primary_denominator=True,
        numerical_thresholds_using_assistant_labels=numeric_gate,human_gate=None,
        human_gate_evaluated=False,independent_second_rater_evaluated=False,
        prior_key_exposure=True,independent_blind_rater=False,human_gold=False,user_confirmation_pending=True,
        confidence_counts=dict(Counter(r['confidence'] for r in comparisons)),
        by_flagged_class={name:dict(n=sum(v.values()),counts=dict(v)) for name,v in sorted(classes.items(),key=lambda x:(-sum(x[1].values()),x[0]))},
        mechanisms=reasons,comparisons=comparisons,
        labels_sha256=freeze['labels_sha256'],original_primary_HTML_sha256=sha(cache/'review_primary.html'),
        decision='Do not train directly on all857 pairs. Review/fix TRAIN label source before new GPU candidate generation. Keep official CHAIR evaluation unchanged.',
        limitations=['Assistant previously saw automatic keys; this is AI-assisted descriptive review, not independent human accuracy.',
                     'Tie includes equally supported captions and captions sharing errors; unclear includes cropped support surfaces/small objects/dark images.',
                     'Preference in object presence/type does not validate attributes, actions, spatial relations, grammar or complete caption truth.',
                     'Four reversed cases are medium/high-confidence assistant judgments requiring user verification, not proven annotation failures.',
                     'Absence of a visible object does not prove its real absence outside frame/occlusion.',
                     'Conditional90/94 agreement excludes106 ties/unclear and cannot replace90/200 in the registered threshold.'])
    save(HERE/'ASSISTANT_VISUAL_RESULT.json',result)
    seed={r['pair_id']:dict(pair_id=r['pair_id'],image_id=r['image_id'],choice=r['choice'],notes=r['notes'],user_verified=False) for r in labels['labels']}
    html=(cache/'review_primary.html').read_text(encoding='utf-8')
    html=once(html,'<title>Kiểm tra cặp chú thích TRAIN</title>','<title>Nhận xét trợ lý · 200 cặp TRAIN v224</title>')
    html=once(html,'Các câu chưa được chấm sẵn.','Trang này đã điền nhận xét ban đầu của trợ lý để bạn kiểm tra.')
    banner='''<p style="background:#fff2d4;padding:16px;border:1px solid #c89b34"><b>Bản nhận xét của trợ lý — cần người dùng kiểm tra.</b> Đã xem 200 ảnh, nhưng trợ lý từng tiếp xúc khóa tự động. Đây không phải nhãn người chấm mù độc lập. Trang gốc và 50 cặp dành cho người chấm thứ hai vẫn giữ trống. Nhận xét ưu tiên sự hiện diện/loại đối tượng; lỗi thuộc tính, hành động và vị trí ghi riêng.<br><b>Kết quả đối chiếu:</b> 90 cùng chiều, 4 ngược chiều, 63 tương đương, 43 không rõ. Không dùng 90/94 để thay tỷ lệ 90/200. Kiểm tra ưu tiên 4 cặp ngược: <a href="#case-69">69</a>, <a href="#case-92">92</a>, <a href="#case-116">116</a>, <a href="#case-145">145</a>.<br>Chỉ tích “Đã kiểm tra” sau khi tự xem ảnh và hai câu; có thể sửa lựa chọn/ghi chú rồi tải JSON. Nhãn trợ lý ban đầu được lưu riêng.</p>'''
    html=once(html,'<div id="cards"></div>',banner+'<div id="cards"></div>')
    before="const storage='preference-train/'+reviewSha+'/'+role;let answers={};try{answers=JSON.parse(localStorage.getItem(storage)||'{}')}catch(e){}"
    after="const storage='preference-train-assistant-v224/'+reviewSha+'/'+role;const seed="+json.dumps(seed,ensure_ascii=False).replace('<','\\u003c')+";let answers={...seed};try{answers={...seed,...JSON.parse(localStorage.getItem(storage)||'{}')}}catch(e){}"
    html=once(html,before,after)
    html=once(html,"textContent=rows.filter(r=>answers[r.pair_id]?.choice).length+'/'+rows.length",
              "textContent='Có nhãn '+rows.filter(r=>answers[r.pair_id]?.choice).length+'/'+rows.length+' · Người dùng đã kiểm '+rows.filter(r=>answers[r.pair_id]?.user_verified).length+'/'+rows.length")
    html=once(html,"const card=document.createElement('article');document.getElementById('cards').append(card);",
              "const card=document.createElement('article');card.id='case-'+(index+1);document.getElementById('cards').append(card);")
    before="function changed(){answers[r.pair_id]={pair_id:r.pair_id,image_id:r.image_id,choice:select.value,notes:notes.value};save()}select.onchange=changed;notes.oninput=changed;"
    after="const verified=document.createElement('input');verified.type='checkbox';verified.checked=answers[r.pair_id]?.user_verified===true;const label=document.createElement('label');label.append(verified,document.createTextNode('Đã kiểm tra ảnh và hai câu'));box.append(label);function changed(){answers[r.pair_id]={pair_id:r.pair_id,image_id:r.image_id,choice:select.value,notes:notes.value,user_verified:verified.checked};save()}select.onchange=changed;notes.oninput=changed;verified.onchange=changed;"
    html=once(html,before,after)
    html=once(html,"schema:'preference_train_labels_v1',review_sha256:",
              "schema:'preference_train_labels_v1',annotation_source:'user_review_of_assistant_draft',independent_blind_rater:false,prior_assistant_key_exposure:true,fully_user_verified:rows.every(r=>answers[r.pair_id]?.user_verified===true),review_sha256:")
    html=once(html,"a.download='preference_train_'+role+'_labels.json'","a.download='preference_train_v224_user_reviewed_assistant_labels.json'")
    target=HERE/'assistant_visual_review/assistant_review.html';target.write_text(html,encoding='utf-8')
    checks=[]
    def check(name,yes):
        if not yes:raise AssertionError(name)
        checks.append(name)
    check('200 complete unique records',len(labels['labels'])==200 and len({r['pair_id'] for r in labels['labels']})==200)
    check('one record per image',len({r['image_id'] for r in labels['labels']})==200)
    check('all choices/notes/confidence supplied',all(r['choice'] in ('A','B','tie','unclear') and r['notes'] and r['confidence'] in ('high','medium','low') for r in labels['labels']))
    check('explicit nonhuman/nonblind provenance',not labels['independent_blind_rater'] and not labels['human_labels_created'] and labels['prior_key_exposure'])
    check('frozen SHA preserved',sha(HERE/'ASSISTANT_VISUAL_LABELS.json')==freeze['labels_sha256'])
    check('counts sum200',sum(counts.values())==200 and counts['matched']==90 and counts['reversed']==4)
    check('not passing or evaluating human gate',result['human_gate'] is None and not result['numerical_thresholds_using_assistant_labels'])
    check('all200 UI seed entries',len(seed)==200 and all(not r['user_verified'] for r in seed.values()))
    check('no hidden automatic key in UI','automatic_chosen_side' not in html and 'cider_raw' not in html)
    script=html.split('<script>',1)[1].split('</script>',1)[0]
    with tempfile.TemporaryDirectory() as tmp:
        js=Path(tmp)/'review.js';js.write_text(script,encoding='utf-8')
        r=subprocess.run(['node','--check',str(js)],capture_output=True,text=True)
        check('prefilled review JavaScript syntax',r.returncode==0)
    downloads=Path('C:/Users/leduc/Downloads');files={}
    for source,name in [(target,'PREFERENCE_TRAIN5000_V224_ASSISTANT_REVIEW.html'),
                        (HERE/'ASSISTANT_VISUAL_LABELS.json','PREFERENCE_TRAIN5000_V224_ASSISTANT_LABELS.json')]:
        destination=downloads/name;shutil.copy2(source,destination)
        check('Downloads exact SHA '+name,sha(source)==sha(destination));files[name]=dict(path=str(destination),sha256=sha(destination))
    save(HERE/'ASSISTANT_VISUAL_DELIVERY.json',dict(files=files,checks=checks,checks_passed=len(checks),
          human_gold=False,independent_rater=False,models_or_scorers_run=False,browser_QA='pending'))
    print(json.dumps(dict(counts=dict(counts),match_rate=counts['matched']/200,conditional_agreement=result['conditional_agreement_among_decisive'],checks=len(checks)),ensure_ascii=False))


if __name__=='__main__':finish()
