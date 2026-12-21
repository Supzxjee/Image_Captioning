"""User-run CPU checkpoint inspection; never execute on author's host."""
import csv, json, hashlib, html, math, sys
from pathlib import Path

def main(config):
    import torch
    from torch.nn import functional as F
    from bank_layers import Config, SemanticAggregation
    from bank_only_test_data import checkpoint, validate_checkpoint_state, CHECKPOINT_SHA
    torch.set_num_threads(2)
    out=Path(config['output']); root=Path(__file__).parent
    labels_path=root/'bank_words_corrected.json'
    if hashlib.sha256(labels_path.read_bytes()).hexdigest()!='cec76a0229f30361235a4b64e9712ac6bb2e79fc62a9241079a7af3fa95d13ac':
        raise ValueError('Lemma order/provenance changed')
    labels=json.loads(labels_path.read_text()); weights=checkpoint(config['checkpoint_root'])
    ck=torch.load(weights,map_location='cpu',weights_only=False);validate_checkpoint_state(ck)
    state=ck['model'];summary={};all_rows=[]
    with torch.no_grad():
        for kind,plural,size in [('noun','nouns',5269),('verb','verbs',1594)]:
            words=[x['word'] for x in labels[kind]]
            if len(words)!=size or len(set(words))!=size:raise ValueError('Invalid lemma list')
            bank=state['core.'+plural].float()
            module=SemanticAggregation(Config(vocab=10000)).eval()
            prefix='core.'+kind+'_agg.'
            module.load_state_dict({k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)},strict=True)
            p,a=module(bank);z=module.wb(bank)
            if tuple(a.shape)!=(size,150) or tuple(p.shape)!=(150,512):raise ValueError('Wrong shapes')
            for t in [bank,p,a,z]:
                if not torch.isfinite(t).all():raise ValueError('Nonfinite aggregation')
            # The original module softmax is FP32; inspect its error rather than
            # interpreting an over-strict reduction tolerance as an axis error.
            scores=module.mlp(module.wa(bank)).float()
            reference=scores.double().softmax(dim=0)
            diag=dict(kind=kind,shape=list(a.shape),
                max_sum_error_fp32=float((a.sum(0)-1).abs().max()),
                max_sum_error_fp64_reduction=float((a.double().sum(0)-1).abs().max()),
                reference_sum_error=float((reference.sum(0)-1).abs().max()),
                max_absolute_difference=float((a.double()-reference).abs().max()),
                relative_tolerance=1e-4,absolute_tolerance=1e-8,sum_tolerance=1e-4)
            (out/(kind+'_normalization_diagnostic.json')).write_text(json.dumps(diag,indent=2))
            print('Normalization diagnostic',json.dumps(diag),flush=True)
            if not torch.allclose(a.double(),reference,atol=1e-8,rtol=1e-4):
                raise ValueError('Native FP32 weights disagree with FP64 softmax on lemma axis; see diagnostic')
            if diag['max_sum_error_fp64_reduction']>1e-4 or diag['reference_sum_error']>1e-12:
                raise ValueError('Normalization error exceeds explicit bound; see diagnostic')
            if not torch.allclose(p,a.T@z,atol=1e-6,rtol=1e-6):raise ValueError('Aggregation identity failed')
            if (p.norm(dim=-1)<1e-12).any() or (z.norm(dim=-1)<1e-12).any():raise ValueError('Zero vectors cannot be interpreted with cosine')
            cosine=F.normalize(p,dim=-1)@F.normalize(z,dim=-1).T
            pp=F.normalize(p,dim=-1)@F.normalize(p,dim=-1).T
            entropy=-(a*a.clamp_min(1e-30).log()).sum(0)
            top=a.topk(10,dim=0);near=cosine.topk(10,dim=1)
            rows=[]
            for j in range(150):
                ids=top.indices[:,j].tolist(); ns=near.indices[j].tolist()
                row=dict(kind=kind,prototype=j+1,top10_mass=float(top.values[:,j].sum()),
                    normalized_entropy=float(entropy[j]/math.log(size)),effective_lemmas=float(entropy[j].exp()),
                    weight_top10=[dict(lemma=words[i],weight=float(a[i,j])) for i in ids],
                    cosine_top10=[dict(lemma=words[i],cosine=float(cosine[j,i])) for i in ns])
                rows.append(row);all_rows.append(row)
            pairs=[]
            for j in range(150):
                for k in range(j+1,150):
                    u=set(top.indices[:,j].tolist());v=set(top.indices[:,k].tolist())
                    pairs.append(dict(first=j+1,second=k+1,cosine=float(pp[j,k]),top10_jaccard=len(u&v)/len(u|v)))
            pairs.sort(key=lambda x:x['cosine'],reverse=True)
            (out/(kind+'_prototypes.json')).write_text(json.dumps(rows,ensure_ascii=False,indent=2))
            (out/(kind+'_redundancy.json')).write_text(json.dumps(pairs,indent=2))
            torch.save(dict(weights=a,prototypes=p,projected_bank=z,lemmas=words),out/(kind+'_aggregation.pt'))
            summary[kind]=dict(bank_size=size,prototypes=150,dimensions=512,
                mean_normalized_entropy=float((entropy/math.log(size)).mean()),
                mean_effective_lemmas=float(entropy.exp().mean()),mean_top10_mass=float(top.values.sum(0).mean()),
                distinct_top10_lemmas=len(set(top.indices.flatten().tolist())),
                mean_pairwise_cosine=sum(x['cosine'] for x in pairs)/len(pairs),most_similar_pair=pairs[0])
            print(kind,json.dumps(summary[kind]),flush=True)
    with (out/'prototypes.csv').open('w',encoding='utf-8-sig',newline='') as f:
        fields=['kind','prototype','normalized_entropy','effective_lemmas','top10_mass','weight_top10','cosine_top10']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for row in all_rows:
            row=dict(row)
            for name in ['weight_top10','cosine_top10']:row[name]=json.dumps(row[name],ensure_ascii=False)
            writer.writerow(row)
    esc=html.escape
    table=[]
    for row in all_rows:
        w=', '.join(x['lemma']+' ('+format(x['weight'],'.4f')+')' for x in row['weight_top10'])
        c=', '.join(x['lemma']+' ('+format(x['cosine'],'.3f')+')' for x in row['cosine_top10'])
        table.append('<tr><td>'+esc(row['kind'])+' '+str(row['prototype'])+'</td><td>'+esc(w)+'</td><td>'+esc(c)+'</td><td>'+format(row['normalized_entropy'],'.3f')+'</td><td>'+format(row['top10_mass'],'.3f')+'</td></tr>')
    (out/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>Learned aggregation</title><style>body{font:16px Arial;margin:24px}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:8px;vertical-align:top}th{position:sticky;top:0;background:#eef}</style><h1>Learned aggregation: all 300 prototypes</h1><p>Weights describe contribution after learned Wb projection. Cosine compares prototypes with projected lemma vectors, not original CLIP vectors. No topic labels or causal claims are assigned. Entropy near 1 means diffuse weights; top10 mass is not a quality score.</p><table><tr><th>Prototype</th><th>Top10 by aggregation weight</th><th>Top10 by projected-space cosine</th><th>Normalized entropy</th><th>Top10 mass</th></tr>'+''.join(table)+'</table>',encoding='utf-8')
    (out/'result.json').write_text(json.dumps(dict(status='AGGREGATION_INSPECTION_COMPLETE',checkpoint_sha256=CHECKPOINT_SHA,
        source='ducanh2403/2-vi-cai-kia-qua-nhieu/245',device='cpu',training=False,summary=summary,
        caveat='Descriptive full-bank analysis, not evidence of named topics or causal caption improvements.'),indent=2))

if __name__=='__main__':main(json.loads(Path(sys.argv[1]).read_text()))
