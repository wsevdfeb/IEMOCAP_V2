import pandas as pd,numpy as np
from pathlib import Path
from sklearn.metrics import f1_score
p=Path(__file__).resolve().parent/'main_results'
def check():
    truth=pd.read_csv(p/'predictions.csv',index_col=0)
    assert len(truth)==1241 and truth.index.is_unique
    a,b,c=[pd.read_csv(p/(k+'5.csv'),index_col=0).loc[truth.index] for k in ['Audio','Words','Qwen']]
    for name,scores in [('Audio',a),('Words',b),('Qwen',c),('WithoutLLM',.5*a+.5*b),('Fusion',.4*a+.3*b+.3*c)]:
        pred=scores.idxmax(axis=1)
        assert (pred==truth[name]).all()
        correct=(pred==truth.label).sum()
        print(name,correct,round(correct/len(pred),5),round(f1_score(truth.label,pred,average='macro'),5))
if __name__=='__main__':check()
