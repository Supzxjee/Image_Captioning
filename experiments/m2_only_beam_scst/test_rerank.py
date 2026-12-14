"""Stdlib/static tests only. No Torch, scorer, network or GPU execution."""
import copy,hashlib,json,sys,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
from build_rerank import P,NAME,literal,digest
old=json.loads((P/'M2_ONLY_V232_SEED43_BEAM_SCST2_VALID_TEST_2GPU.ipynb').read_bytes())
new=json.loads((P/NAME).read_bytes())
s=''.join(new['cells'][1]['source']);p=literal(s,'RERANK_PAYLOADS')
class Checks(unittest.TestCase):
 def test_packaging_and_training_unchanged(self):
  raw=(P/NAME).read_bytes();m=json.loads((P/'RERANK_BUILD.json').read_bytes())
  self.assertLess(len(raw),1000000);self.assertEqual(digest(raw),m['sha256'])
  self.assertEqual((Path('C:/Users/leduc/Downloads')/NAME).read_bytes(),raw)
  self.assertEqual(literal(s,'SOURCE_PAYLOADS'),literal(''.join(old['cells'][1]['source']),'SOURCE_PAYLOADS'))
  self.assertEqual(literal(s,'SOURCE_SHA256'),literal(''.join(old['cells'][1]['source']),'SOURCE_SHA256'))
  self.assertEqual(digest((P/'M2_ONLY_V232_SEED43_BEAM_SCST2_VALID_TEST_2GPU.ipynb').read_bytes()),'19e35b1de5cb809fb7576f3420a2aab4d4bfb63f011e3b3cf678382473833499')
  for c in new['cells']:
   if c['cell_type']=='code':
    for sep in ('','\n'):compile(sep.join(c['source']),'cell','exec')
  for k,v in p.items():
   self.assertEqual(digest(v.encode()),literal(s,'RERANK_SHA256')[k])
   if k.endswith('.py'):compile(v,k,'exec')
  self.assertIn('captioning/__init__.py',p)
 def test_fixed_selection_rules(self):
  package=types.ModuleType('rrfixture');package.__path__=[]
  obj=types.ModuleType('rrfixture.object_consistency');obj.__package__='rrfixture'
  scoring=types.ModuleType('rrfixture.multiscore_reranking');scoring.__package__='rrfixture'
  with patch.dict(sys.modules,{'rrfixture':package,'rrfixture.object_consistency':obj}):
   exec(p['captioning/object_consistency.py'],obj.__dict__)
   exec(p['captioning/multiscore_reranking.py'],scoring.__dict__)
  candidates=[dict(caption='a person',logprob=-i,clipscore=0.1) for i in range(5)]
  winner,details=scoring.rerank_multiscore(dict(candidates=candidates),[],.4,.3)
  self.assertEqual(winner['original_rank'],0)
  self.assertEqual(scoring._minmax([1,1]),[1.,1.])
  candidates[4]['clipscore']=1.
  winner,details=scoring.rerank_multiscore(dict(candidates=candidates),[],.4,.3)
  self.assertEqual(winner['original_rank'],4)
  with self.assertRaises(ValueError):scoring.rerank_multiscore(dict(candidates=candidates),[],.8,.3)
 def test_worker_beam_receipts_and_wrong_endpoint(self):
  module=types.ModuleType('fixture_data');module.__file__='/fixture/csa_per_caption_rerank_data.py'
  fake={
   'captioning':types.ModuleType('captioning'),
   'captioning.object_consistency':types.SimpleNamespace(index_detections=lambda x:x),
   'patch_beam':types.SimpleNamespace(text_from_ids=lambda ids,words:'a person'),
   'real_bank_data':types.SimpleNamespace(read=lambda p:None,save=lambda *x:None,sha=lambda p:'hash'),
   'test199_data':types.SimpleNamespace(DATA_SHA='dataset')}
  with patch.dict(sys.modules,fake):exec(p['csa_per_caption_rerank_data.py'],module.__dict__)
  inputs=[dict(coco_id=i) for i in range(5000)]
  files={'inference_inputs.json':inputs,'vocabulary.json':[]}
  top=dict(ids=[1],caption='a person',score=-1.)
  for rank in (0,1):
   files[f'worker{rank}.json']=dict(complete=True,images=2500,checkpoint_sha256='endpoint',beams_sha256='hash',caption_sha256='hash')
   files[f'beams_rank{rank}.json']=[dict(coco_id=i,candidates=[dict(ids=top['ids'],caption=top['caption'],logprob=top['score'])]*5) for i in range(rank,5000,2)]
   files[f'captions_rank{rank}.json']=[dict(coco_id=i,**top) for i in range(rank,5000,2)]
  module.read=lambda path:files[path.name]
  self.assertEqual(len(module.read_beams('/fixture/TEST_epoch2/rerank',dict(checkpoint_sha256='endpoint'))),5000)
  files['worker1.json']['checkpoint_sha256']='foreign'
  with self.assertRaises(ValueError):module.read_beams('/fixture/TEST_epoch2/rerank',dict(checkpoint_sha256='endpoint'))
 def test_flow_retains_top1_and_uses_same_endpoint(self):
  body=''.join(new['cells'][3]['source'])
  self.assertLess(body.index('rerank_input_preflight'),body.index("phase='training'"))
  self.assertLess(body.index("summary=dict(status='M2_ONLY_BEAM_SCST2_TOP1_COMPLETE'"),body.index("phase='TEST_rerank_setup'"))
  self.assertIn("checkpoint_sha256=result['endpoint_sha256']",body)
  self.assertEqual(body.count("evaluator,'worker','--config',config"),2) # VALID loop and TEST, no new caption inference
  self.assertIn("rerank_out=out/'rerank'",body)
  self.assertIn("new_caption_decoding=False",p['run_csa_per_caption_rerank.py'])
  policy=json.loads(p['RERANK_TEST_INPUTS.json'])['frozen_selector']
  self.assertEqual([policy[x+'_weight'] for x in ('decoder','clip','object')],[.3,.4,.3])
if __name__=='__main__':unittest.main(verbosity=2)
