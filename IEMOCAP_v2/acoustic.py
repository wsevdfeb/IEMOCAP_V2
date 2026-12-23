import numpy as np
from scipy.io.wavfile import read
from scipy.fft import rfft, dct
from pathlib import Path

# 25 ms 分框，每 10 ms 取一框。40 個 Mel 濾波器。
hz=700*(10**(np.linspace(0,np.log10(1+8000/700),42))-1)
f=np.linspace(0,8000,257)
bank=np.array([np.maximum(0,np.minimum((f-a)/(b-a),(c-f)/(c-b))) for a,b,c in zip(hz,hz[1:],hz[2:])],dtype='f')
def features(path):
    rate,y=read(path)
    assert rate==16000 and y.ndim==1
    x=y.astype('f')/32768
    frames=np.lib.stride_tricks.sliding_window_view(x,400)[::160]
    energy=np.log(np.mean(frames**2,1)+1e-10)
    zcr=np.mean(np.diff(np.signbit(frames),axis=1),1)
    power=abs(rfft(frames*np.hanning(400).astype('f'),512))**2
    mel=np.log(power@bank.T+1e-8)
    mfcc=dct(mel,norm='ortho')[:,:16]
    delta=np.gradient(mfcc,axis=0)
    spec=np.column_stack([mfcc,delta,energy,zcr])
    return np.r_[np.log(len(x)/rate),spec.mean(0),spec.std(0),np.percentile(spec,[10,90],axis=0).ravel()]

def extract(paths):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return np.array([features(p) for p in paths])
