"""Append to existing data contract; configure VALID without relaxing checkpoint checks."""
_original_shared_lock = shared.lock

def configure_valid(cfg):
    global VALID_IDS
    import hashlib
    if sha(cfg['dataset_json'])!=shared.DATA_SHA:raise ValueError('Changed Karpathy metadata')
    ds=read(cfg['dataset_json'])
    VALID_IDS=sorted(int(r['cocoid']) for r in ds['images'] if r['split']=='val')
    forbidden={int(r['cocoid']) for r in ds['images'] if r['split']=='test'}
    if len(VALID_IDS)!=5000 or len(set(VALID_IDS))!=5000 or set(VALID_IDS)&forbidden:raise ValueError('Wrong VALID cohort')
    def valid_lock():
        value=_original_shared_lock()
        value.update(expected_test_ids=VALID_IDS,test_id_sha256=hashlib.sha256(json.dumps(VALID_IDS,separators=(',',':')).encode()).hexdigest())
        return value
    def selected(ds,locked):
        rows=sorted((r for r in ds['images'] if r['split']=='val'),key=lambda r:int(r['cocoid']))
        if [int(r['cocoid']) for r in rows]!=locked['expected_test_ids']:raise ValueError('VALID row mismatch')
        return rows
    shared.lock=valid_lock;shared.selected_test_rows=selected

def prompt_inputs(cfg):
    configure_valid(cfg)
    inv=read(HERE/'FULL_PROMPT_FRESH_V175_RESULT.json')['transport_inventory']['cache_files']
    wanted={n:inv[n] for n in ('cache_receipt.json','cohort.json','prompt_links.jsonl','prompt_texts.json','prompt_embeddings.npy')}
    root=checked_root(cfg['prompt_test_root'],'cache_receipt.json',wanted)
    cohort=read(root/'cohort.json')
    if cohort['test'] or sorted(cohort['val'])!=VALID_IDS:raise ValueError('Wrong prompt175 VALID cohort')
    texts=read(root/'prompt_texts.json');vectors=np.load(root/'prompt_embeddings.npy',allow_pickle=False)
    if texts!=sorted(set(texts)) or vectors.shape!=(410,512) or vectors.dtype!=np.float32 or not np.isfinite(vectors).all():raise ValueError('Changed prompt175 text vectors')
    with (root/'prompt_links.jsonl').open(encoding='utf-8') as f:rows=[r for r in map(json.loads,f) if r['group']=='val']
    if len(rows)!=5000 or sorted(r['coco_id'] for r in rows)!=VALID_IDS:raise ValueError('Wrong VALID prompt links')
    return rows,texts,vectors,wanted
