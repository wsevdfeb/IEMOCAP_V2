"""放到舊專案旁，或將完整 IEMOCAP_full_release 資料夾放到本目錄。"""
import os,sys,subprocess,urllib.request,shutil
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
from corpus import load
def fetch(repo,name,dest):
    p=Path(dest)
    if p.exists():return
    print('下載',dest,flush=True)
    url='https://huggingface.co/'+repo+'/'+name
    urllib.request.urlretrieve(url,dest+'.part')
    os.replace(dest+'.part',dest)
def run(script):
    subprocess.run([sys.executable,script],check=True)
if __name__=='__main__':
    if len(load())!=5531:
        raise SystemExit('請確認 IEMOCAP_full_release 裡包含 Session1 至 Session5 的逐句 WAV、文字和情緒標註。')
    q='onnx-community/Qwen2.5-0.5B-Instruct/resolve/22942cb7d7ba4cc81bb4673549ca4d4614469b5e'
    fetch(q,'tokenizer.json','tokenizer.json')
    fetch(q,'onnx/model_q4.onnx','model.onnx')
    from acoustic import extract
    import numpy as np
    np.save('m.npy',extract(load().wav))
    for script in ['sound.py','embed.py','primary.py']:run(script)
