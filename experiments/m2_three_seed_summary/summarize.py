"""Aggregate audited metrics across seeds, not across TEST images."""
from pathlib import Path
import json,statistics,csv,shutil
P=Path(__file__).resolve().parent;R=P.parents[1]
read=lambda p:json.loads(p.read_bytes())
results={42:read(R/'experiments/m2_ce_rerank/RESULT.json'),43:read(R/'experiments/m2_seed43_test_rerank/RESULT.json'),44:read(R/'experiments/m2_seed44_test_rerank/RESULT.json')}
roots={42:R/'.git/m2ce245/TEST',43:R/'.git/m2_ce43_test_rr_success',44:R/'.git/m2_ce44_test_rr_v2'}
rr={42:roots[42]/'rerank',43:roots[43]/'rerank',44:roots[44]/'rerank'}
reference=read(rr[42]/'test_references.json');vocabulary=read(roots[42]/'vocabulary.json');env=read(roots[42]/'environment.json');clip=read(rr[42]/'clip_assets.json')
inputs=lambda s:[(x['coco_id'],x['image_sha256'],x['detected']) for x in read(rr[s]/'inference_inputs.json')]
for seed,result in results.items():
 assert result['seed']==seed and result['images']==5000 and not result['training']
 assert result['selector']==results[42]['selector']
 assert read(rr[seed]/'test_references.json')==reference
 assert read(roots[seed]/'vocabulary.json')==vocabulary
 e=read(roots[seed]/'environment.json')
 for k in ['pycocoevalcap','java_archive_sha256','corenlp_archive_sha256','evaluator_files']:assert e[k]==env[k],(seed,k)
 c=read(rr[seed]/'clip_assets.json')
 for k in ['id','revision','files_sha256']:assert c[k]==clip[k]
 assert inputs(seed)==inputs(42)
 lock=read(roots[seed]/'test_lock.json');assert lock['beam_width']==5 and lock['max_new_tokens']==20 and not lock['length_normalization']
metrics=['BLEU_1','BLEU_4','METEOR','ROUGE_L','CIDEr','SPICE','CHAIRs','CHAIRi','Recall']
policies=['decoder_rank0','clip_object_fixed'];summary={}
for policy in policies:
 summary[policy]={}
 for k in metrics:
  values=[100*results[s]['metrics'][policy][k] for s in [42,43,44]]
  summary[policy][k]=dict(mean=statistics.mean(values),sample_std=statistics.stdev(values),values=values)
gains={k:[100*(results[s]['metrics']['clip_object_fixed'][k]-results[s]['metrics']['decoder_rank0'][k]) for s in [42,43,44]] for k in metrics}
report=dict(seeds=[42,43,44],split='Karpathy TEST5000',standard_deviation='sample, ddof=1, n=3 runs',
 summary=summary,paired_seed_gains={k:dict(mean=statistics.mean(v),sample_std=statistics.stdev(v),values=v) for k,v in gains.items()},
 checks=dict(same_references=True,same_vocabulary=True,same_scorer_assets=True,same_CLIP_assets=True,same_images_and_detections=True,same_beam_policy=True),
 caveat='Three M2 seeds only. Baseline+rerank currently has one seed. SD across seeds is not an image-bootstrap confidence interval.')
(P/'RESULT.json').write_text(json.dumps(report,indent=2))
with (P/'ALL_SEEDS_TEST.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=['seed','policy']+metrics);w.writeheader()
 for s in [42,43,44]:
  for p in policies:w.writerow(dict(seed=s,policy=p,**{k:100*results[s]['metrics'][p][k] for k in metrics}))
with (P/'MEAN_STD_TEST.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=['metric','M2_mean','M2_sample_std','M2_RR_mean','M2_RR_sample_std']);w.writeheader()
 for k in metrics:w.writerow(dict(metric=k,M2_mean=summary[policies[0]][k]['mean'],M2_sample_std=summary[policies[0]][k]['sample_std'],M2_RR_mean=summary[policies[1]][k]['mean'],M2_RR_sample_std=summary[policies[1]][k]['sample_std']))
lines=['# Kết quả M2 sau CE trên TEST qua ba seed 42, 43 và 44','', 'Các điểm chất lượng được nhân 100. CHAIR và recall được báo cáo theo phần trăm. Độ lệch chuẩn mẫu được tính trên ba lượt chạy, với mẫu số n−1=2, từ các giá trị chưa làm tròn.','', '| Seed | M2 CIDEr | M2 CHAIRs% | M2+RR CIDEr | M2+RR CHAIRs% |','|---|---:|---:|---:|---:|']
for s in [42,43,44]:
 a=results[s]['metrics']['decoder_rank0'];b=results[s]['metrics']['clip_object_fixed']
 lines.append(f"|{s}|{100*a['CIDEr']:.2f}|{100*a['CHAIRs']:.2f}|{100*b['CIDEr']:.2f}|{100*b['CHAIRs']:.2f}|")
lines+=['','| Độ đo | M2 mean±SD | M2+RR mean±SD |','|---|---:|---:|']
for k in metrics:
 a=summary[policies[0]][k];b=summary[policies[1]][k]
 lines.append(f"|{k}|{a['mean']:.2f} ± {a['sample_std']:.2f}|{b['mean']:.2f} ± {b['sample_std']:.2f}|")
lines+=['','Ba cấu hình đều được huấn luyện CE trong 10 epoch và chọn checkpoint theo CIDEr cao nhất trên VALID. Giải mã dùng FP32, beam size 5, tối đa 20 token và log-probability chưa chuẩn hóa theo độ dài. Rerank giữ trọng số D/C/O=0,3/0,4/0,3. Đã đối chiếu chú thích tham chiếu, vocabulary, bộ chấm, CLIP, SHA ảnh, dữ liệu detector và cấu hình beam. Không chạy lại mô hình hoặc bộ chấm trên máy local.','', 'Rerank tăng CIDEr, giảm CHAIRs và tăng recall ở cả ba seed. BLEU-4 giảm ở cả ba seed. Baseline hiện chưa có đủ ba seed để báo cáo độ lệch chuẩn tương ứng. Độ lệch chuẩn ở đây mô tả biến thiên giữa các seed, không phải khoảng tin cậy bootstrap theo ảnh.']
(P/'RESULT.md').write_text('\n'.join(lines),encoding='utf-8')
tex=['% TEST5000, CE seeds42/43/44, sample SD, all metrics x100','\\begin{tabular}{lrr}','\\hline','Độ đo & M2 & M2 + xếp hạng lại \\\\','\\hline']
for k in metrics:
 a=summary[policies[0]][k];b=summary[policies[1]][k];label=k.replace('_','-')
 tex.append(f"{label} & ${a['mean']:.2f} \\pm {a['sample_std']:.2f}$ & ${b['mean']:.2f} \\pm {b['sample_std']:.2f}$ \\\\")
tex+=['\\hline','\\end{tabular}'];(P/'TABLE.tex').write_text('\n'.join(tex),encoding='utf-8')
for name,out in [('RESULT.md','Ket_qua_M2_TEST_3_seed.md'),('ALL_SEEDS_TEST.csv','M2_TEST_3_seed_chi_tiet.csv'),('MEAN_STD_TEST.csv','M2_TEST_3_seed_trung_binh_do_lech_chuan.csv'),('TABLE.tex','Bang_M2_TEST_3_seed.tex')]:shutil.copy2(P/name,Path.home()/'Downloads'/out)
print((P/'RESULT.md').read_text(encoding='utf-8'))
