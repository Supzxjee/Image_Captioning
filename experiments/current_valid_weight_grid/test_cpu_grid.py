"""Synthetic evaluator mocks only; no official metrics, Torch or models."""
import gzip,hashlib,json,tempfile,types,sys,unittest
from pathlib import Path
from unittest.mock import patch
import score_grid as s

class Checks(unittest.TestCase):
    def test_guard_reasons(self):
        b={'x':dict(CIDEr=1,CHAIRs=.03,CHAIRi=.02,Recall=.5)}
        a={'x':dict(CIDEr=.9,CHAIRs=.04,CHAIRi=.02,Recall=.4)}
        self.assertEqual(s.guard_failures(a,b),{'x':['CIDEr decreases','Recall decreases','CHAIRs increases']})

    def test_end_to_end_mock_and_CHECK_after_lock(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);out=root/'out';cache=root/'chair.pkl';cache.write_bytes(b'cache')
            rows=[dict(coco_id=i,selected_rank=0,candidates=[dict(caption='person',decoder_score=1.,clip_score_normalized=1.,object_score=1.) for _ in range(5)]) for i in range(5000)]
            refs=[dict(coco_id=i,references=['person']*5) for i in range(5000)]
            arms={a:dict(records=rows,references=refs,checkpoint=dict(sha256=h)) for a,h in [('CE43','a51e7ec21be68aa1cda9e0805bd6248add6199914a5c262fce138988066051a5'),('SCST2_43','5373f5800109e8d24d56968a222f1b9424ceb119497a8e530212f76026de37cb')]}
            bundle=root/'data.gz';bundle.write_bytes(gzip.compress(json.dumps(dict(schema='current_VALID5000_candidates_v1',test_used=False,arms=arms)).encode()))
            real_sha=hashlib.sha256;digest=real_sha(bundle.read_bytes()).hexdigest();check_calls=[]
            class Tokenizer:
                def tokenize(self,x):return {k:[r['caption'] for r in v] for k,v in x.items()}
            class Cider:
                def compute_score(self,refs,hyp):
                    if len(refs)==3000:
                        assert (out/'selection_lock.json').exists();check_calls.append(True)
                    return 1.,[1.]*len(refs)
            class Bleu:
                def __init__(self,n):pass
                def compute_score(self,refs,hyp):return [.1,.2,.3,.4],[]
            class CHAIR:
                def compute_chair(self,path,*args):
                    caps=json.loads(Path(path).read_bytes())
                    return dict(sentences=[dict(r,mscoco_generated_words=['person'],mscoco_gt_words=['person'],mscoco_hallucinated_words=[]) for r in caps])
            modules={}
            for name,attr,value in [('pycocoevalcap.tokenizer.ptbtokenizer','PTBTokenizer',Tokenizer),('pycocoevalcap.cider.cider','Cider',Cider),('pycocoevalcap.bleu.bleu','Bleu',Bleu),('chair','CHAIR',CHAIR)]:
                m=types.ModuleType(name);setattr(m,attr,value);modules[name]=m
            def digest_mock(raw=b''):
                return types.SimpleNamespace(hexdigest=lambda:'73ce11225febb97df38c5bfad60b3ff6cc25852e9df9a1330673155b4be851c3') if raw==b'cache' else real_sha(raw)
            args=types.SimpleNamespace(bundle=bundle,sha256=digest,chair_cache=cache,output=out)
            with patch.dict(sys.modules,modules),patch.object(s.pickle,'load',return_value=CHAIR()),patch.object(s.hashlib,'sha256',side_effect=digest_mock):s.run(args)
            r=json.loads((out/'result.json').read_bytes())
            self.assertTrue(check_calls);self.assertEqual(r['status'],'CURRENT_VALID_WEIGHT_SWEEP_COMPLETE')
            self.assertEqual(r['retained_weights'],[.4,.3]);self.assertFalse(r['accepted'])
            self.assertEqual(len((out/'weight_grid_x100.csv').read_text(encoding='utf-8-sig').splitlines()),133)
            self.assertEqual(len((out/'CHECK_comparison_x100.csv').read_text(encoding='utf-8-sig').splitlines()),7)

if __name__=='__main__':unittest.main(verbosity=2)
