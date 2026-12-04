import hashlib,importlib.util,json,math,os,shutil,tarfile,urllib.request,zipfile
from pathlib import Path
JRE_URL='https://github.com/adoptium/temurin8-binaries/releases/download/jdk8u472-b08/OpenJDK8U-jre_x64_linux_hotspot_8u472b08.tar.gz'
JRE_SHA='6f7fb5fd640a0fd00837344b0920cbc4b9b9284b50e66f33789e3b250446a16e'
def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))

def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def save(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(tmp, p)

def download(url, dest):
    print('Downloading:', url, flush=True)
    total = 0
    with urllib.request.urlopen(url, timeout=90) as r, Path(dest).open('wb') as f:
        while chunk := r.read(1024 * 1024):
            f.write(chunk)
            total += len(chunk)
            if total % (25 * 1024 * 1024) == 0:
                print('Downloaded', total // (1024 * 1024), 'MiB', flush=True)

def environment(out):
    from importlib.metadata import version
    if version('pycocoevalcap') != '1.2':
        raise ValueError('Expected pycocoevalcap==1.2')
    assets = out / 'assets'
    assets.mkdir()
    archive = assets / 'java8.tar.gz'
    download(JRE_URL, archive)
    if sha(archive) != JRE_SHA:
        raise ValueError('Changed pinned Java8 asset')
    with tarfile.open(archive) as t:
        t.extractall(assets / 'jre', filter='data')
    java = list((assets / 'jre').rglob('bin/java'))
    if len(java) != 1:
        raise ValueError('Missing pinned Java executable')
    spice_dir = Path(importlib.util.find_spec('pycocoevalcap.spice.spice').origin).parent
    lib = spice_dir / 'lib'
    lib.mkdir(exist_ok=True)
    archive = assets / 'corenlp.zip'
    download('https://downloads.cs.stanford.edu/nlp/software/stanford-corenlp-full-2015-12-09.zip', archive)
    if sha(archive)!='c3e8f129d56cbcd9747ee6615736fb4bc023c5ea550e50465fdf3138fdb9a187':raise ValueError('Changed Stanford3.6 archive')
    for suffix in ('.jar', '-models.jar'):
        name = 'stanford-corenlp-3.6.0' + suffix
        member = 'stanford-corenlp-full-2015-12-09/' + name
        with zipfile.ZipFile(archive) as z, z.open(member) as src, (lib / name).open('wb') as dst:
            shutil.copyfileobj(src, dst)
    package = spice_dir.parent
    save(out / 'environment.json', dict(pycocoevalcap=version('pycocoevalcap'), java=str(java[0]),
        java_archive_sha256=JRE_SHA, corenlp_archive_sha256=sha(archive),
        corenlp_version='3.6.0', model_digest_pinned_independently=False,
        evaluator_files={str(p.relative_to(package)): sha(p) for p in sorted(package.rglob('*'))
                         if p.is_file() and p.suffix in ('.py', '.jar', '.gz')}))

def java_path(out):
    env = read(out / 'environment.json')
    os.environ['PATH'] = str(Path(env['java']).parent) + os.pathsep + os.environ['PATH']
    os.environ['JAVA_HOME'] = str(Path(env['java']).parent.parent)

def checked_point(value, length, scores):
    value = float(value)
    if not math.isfinite(value) or len(scores) != length:
        raise ValueError('Nonfinite metric or incomplete per-image coverage')
    return value

def smoke(out):
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.meteor.meteor import Meteor
    from pycocoevalcap.spice.spice import Spice
    tok = PTBTokenizer()
    refs = tok.tokenize({1: [dict(caption='a person riding a bicycle on a road')]})
    hyp = tok.tokenize({1: [dict(caption='a person riding a bicycle on a road')]})
    points = {'Bleu_1': float(Bleu(4).compute_score(refs, hyp)[0][0])}
    for name, factory in [('METEOR', Meteor), ('SPICE', Spice)]:
        scorer = factory()
        try:
            point, scores = scorer.compute_score(refs, hyp)
            points[name] = checked_point(point, 1, scores)
            if points[name] <= 0:
                raise ValueError('Exact-match smoke has no positive score: ' + name)
        finally:
            del scorer
    save(out / 'smoke.json', dict(passed=True, scores=points))
    print('Actual CPU PTB/BLEU/METEOR/SPICE smoke PASS', points, flush=True)
