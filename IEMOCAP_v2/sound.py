from corpus import *
import numpy as np, opensmile
from scipy.io.wavfile import read
from multiprocessing import Pool
def init():
    global sm
    sm=opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,feature_level=opensmile.FeatureLevel.Functionals)
def process(p):
    rate,x=read(p)
    return sm.process_signal(x.astype('f')/32768,rate).values[0]
if __name__=='__main__':
    with Pool(3,initializer=init) as pool:
        rows=[]
        for i,x in enumerate(pool.imap(process,load().wav,chunksize=12)):
            rows.append(x)
            if i%500==0:print(i,flush=True)
        np.save('s.npy',rows)
