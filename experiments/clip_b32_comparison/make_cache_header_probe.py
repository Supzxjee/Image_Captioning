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
    code='''print('B32 CPU SETUP START', flush=True)
import hashlib, subprocess, sys, tempfile, threading, time
from pathlib import Path
SOURCE=Path(tempfile.mkdtemp(prefix='b32-cache-header-cpu-'))
'''
    for name,body in [('cache_header_probe.py',source),('test_cache_header_probe.py',tests)]:
        sha=hashlib.sha256(body.encode()).hexdigest()
        code+=f'body={body!r}\nassert hashlib.sha256(body.encode()).hexdigest()=={sha!r}\n(SOURCE/{name!r}).write_text(body,encoding="utf-8")\n'
    code+='''def run_cpu(script, timeout):
    print('START:',script,'timeout:',timeout,'seconds',flush=True)
    stopped=threading.Event()
    started=time.monotonic()
    def heartbeat():
        while not stopped.wait(20):
            print('CPU process active:',script,round(time.monotonic()-started),'seconds; no model/train',flush=True)
    thread=threading.Thread(target=heartbeat,daemon=True)
    thread.start()
    try:
        subprocess.run([sys.executable,'-u',str(SOURCE/script)],cwd=SOURCE,check=True,timeout=timeout)
    finally:
        stopped.set()
        thread.join(timeout=1)
run_cpu('test_cache_header_probe.py',60)
run_cpu('cache_header_probe.py',600)
'''
    compile(code,'probe_notebook','exec')
    intro='''# Kiểm tra cache visual — CPU, không train

Chọn **Accelerator: None**. Chỉ gắn hai Dataset `vuthetam/clip-vit-b32-trainval-v-features-mscoco-14` và `vuthetam/mscoco-2014`. Không cần TEST, Secret/API hoặc Internet. BảnV3 dùng DatasetB32 đúng user vừa sửa; probe cũ đọc nhầm DatasetB16.

Notebook in metadata thực của TRAIN/VALID: model_id, các khóa/attrs, shape/dtype, namespace IDs và kiểm tra 3 feature rows/file. Không sao chép full cache, không tải/chạy mô hình và không train. Shape chỉ cho biết tương thích, không tự chứng minh model sinh cache.

Chạy cell đầu riêng trong editor để kiểm tra kernel: phải thấy `B32 CPU KERNEL START`. Cell sau mới đọc dữ liệu, có log tiến độ/heartbeat20giây. Nếu chưa thấy dòng đầu thì chưa có bằng chứng kernel đã thực thi cell; thay notebook không giải quyết được nguyên nhân ở trước thời điểm này. Không cần chờ Save Version để kiểm tra cell đầu.

Gửi `/kaggle/working/b32_actual_cache_header_cpu_probe_review.zip` sau khi xong. Nếu lỗi đọc một file, report vẫn lưu lỗi và thử file còn lại. Chưa sửa hoặc bỏ guard của hai notebook train.
'''
    bootstrap="print('B32 CPU KERNEL START — no dataset access yet', flush=True)\n"
    assert isinstance(ast.parse(bootstrap).body[0],ast.Expr)
    nb=dict(cells=[dict(cell_type='markdown',metadata={},source=intro.splitlines(True)),
        dict(cell_type='code',metadata={},source=bootstrap.splitlines(True),execution_count=None,outputs=[]),
        dict(cell_type='code',metadata={},source=code.splitlines(True),execution_count=None,outputs=[])],
        metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
                      language_info=dict(name='python',version='3.13')),
        nbformat=4,nbformat_minor=5)
    dest=ROOT/'B32_CACHE_HEADER_CPU_PROBE_V3.ipynb'
    dest.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    print(dest.name,hashlib.sha256(dest.read_bytes()).hexdigest())

if __name__=='__main__':main()
