"""Build the CPU-only diagnostic; leave both training notebooks unchanged."""
import ast
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
def main():
    source=(ROOT/'cache_header_probe.py').read_text(encoding='utf-8')
    tests=(ROOT/'test_cache_header_probe.py').read_text(encoding='utf-8')
    for name,code in [('cache_header_probe.py',source),('test_cache_header_probe.py',tests)]:
        tree=ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node,ast.Import):
                assert all(n.name.split('.')[0] not in {'torch','transformers','accelerate'} for n in node.names)
            if isinstance(node,ast.ImportFrom):
                assert (node.module or '').split('.')[0] not in {'torch','transformers','accelerate'}
    code='''import hashlib, subprocess, sys, tempfile
from pathlib import Path
SOURCE=Path(tempfile.mkdtemp(prefix='b32-cache-header-cpu-'))
'''
    for name,body in [('cache_header_probe.py',source),('test_cache_header_probe.py',tests)]:
        sha=hashlib.sha256(body.encode()).hexdigest()
        code+=f'body={body!r}\nassert hashlib.sha256(body.encode()).hexdigest()=={sha!r}\n(SOURCE/{name!r}).write_text(body,encoding="utf-8")\n'
    code+='''subprocess.run([sys.executable,'-u',str(SOURCE/'test_cache_header_probe.py')],cwd=SOURCE,check=True,timeout=60)
subprocess.run([sys.executable,'-u',str(SOURCE/'cache_header_probe.py')],cwd=SOURCE,check=True,timeout=600)
'''
    compile(code,'probe_notebook','exec')
    intro='''# Kiểm tra cache visual — CPU, không train

Chọn **Accelerator: None**. Chỉ gắn hai Dataset `vuthetam/clip-trainval-features-mscoco-2014` và `vuthetam/mscoco-2014`. Không cần TEST, Secret/API hoặc Internet.

Notebook in metadata thực của TRAIN/VALID: model_id, các khóa/attrs, shape/dtype, namespace IDs và kiểm tra 3 feature rows/file. Không sao chép full cache, không tải/chạy mô hình và không train. Shape chỉ cho biết tương thích, không tự chứng minh model sinh cache.

Gửi `/kaggle/working/b32_cache_header_cpu_probe_review.zip` sau khi xong. Nếu lỗi đọc một file, report vẫn lưu lỗi và thử file còn lại. Chưa sửa hoặc bỏ guard của hai notebook train.
'''
    nb=dict(cells=[dict(cell_type='markdown',metadata={},source=intro.splitlines(True)),
        dict(cell_type='code',metadata={},source=code.splitlines(True),execution_count=None,outputs=[])],
        metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
                      language_info=dict(name='python',version='3.13')),
        nbformat=4,nbformat_minor=5)
    dest=ROOT/'B32_CACHE_HEADER_CPU_PROBE.ipynb'
    dest.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    print(dest.name,hashlib.sha256(dest.read_bytes()).hexdigest())

if __name__=='__main__':main()
