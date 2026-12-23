from pathlib import Path
import re
import pandas as pd
root=next((p for p in [Path('IEMOCAP_full_release'),Path('../IEMOCAP_full_release'),Path('../IEMOCAP_Project/IEMOCAP_full_release')] if (p/'Session1').exists()), Path('IEMOCAP_full_release'))
classes=['ang','hap','sad','neu']

def load():
    texts,labels={},{}
    for p in root.glob('Session*/dialog/transcriptions/Ses*.txt'):
        for line in p.read_text(encoding='latin1').splitlines():
            match=re.match(r'(Ses\S+)\s+\[.*?\]:\s*(.+)',line)
            if match:
                texts[match[1]]=match[2].strip()
    for p in root.glob('Session*/dialog/EmoEvaluation/Ses*.txt'):
        for line in p.read_text(encoding='latin1').splitlines():
            if line.startswith('['):
                _,key,label,*_=line.split('\t')
                if label in classes+['exc']:
                    labels[key]=label
    rows=[]
    for k,v in sorted(labels.items()):
        session=int(k[3:5])
        wav=root/f'Session{session}'/'sentences'/'wav'/k.rsplit('_',1)[0]/(k+'.wav')
        if not wav.exists() or k not in texts: raise ValueError(k)
        rows.append((k,session,v,'hap' if v=='exc' else v,texts[k],wav))
    return pd.DataFrame(rows,columns=['id','session','original','label','text','wav'])
if __name__=='__main__':
    print(load().groupby(['session','original']).size())
