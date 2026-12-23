"""依 Session 4 驗證集決定融合權重，最後只在 Session 5 評估。"""
from corpus import *
import numpy as np
from itertools import product
from sklearn.metrics import confusion_matrix,classification_report
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,Normalizer
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
D=load()
assert len(D)==5531 and D.id.is_unique
out=Path('main_results')
out.mkdir(exist_ok=True)
def classify(name,x,model):
    for session in [4,5]:
        tr=D.session<session
        val=D.session==session
        model.fit(x[tr],D.label[tr])
        p=pd.DataFrame(model.predict_proba(x[val]),columns=model.classes_,index=D.id[val])[classes]
        p.to_csv(out/f'{name}{session}.csv')
        print(name,session,(p.idxmax(axis=1).values==D.label[val].values).mean(),flush=True)
def lr(c):
    return LogisticRegression(C=c,max_iter=1000,class_weight='balanced')
def fit(key):
    if key=='Audio':
        x=np.column_stack([np.load('m.npy'),np.load('s.npy')])
        classify(key,x,make_pipeline(SimpleImputer(),StandardScaler(),SVC(C=3,class_weight='balanced',probability=True,random_state=42)))
    if key=='Words':
        classify(key,D.text,make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True),lr(3)))
    if key=='RoBERTa':
        classify(key,np.load('r.npy'),make_pipeline(StandardScaler(),lr(1)))
    if key=='Qwen':
        classify(key,np.load('q.npy').astype(float),make_pipeline(StandardScaler(),Normalizer(),lr(10)))
keys=['Audio','Words','Qwen']
def read(session):
    ids=D.id[D.session==session]
    return np.array([pd.read_csv(out/f'{k}{session}.csv',index_col=0).loc[ids,classes].values for k in keys])
def score(truth,p):
    cm=confusion_matrix(truth,np.array(classes)[p.argmax(1)],labels=classes)
    return (2*cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean()
def compare():
    a=read(4)
    weights=[]
    for w in product(range(11),repeat=len(keys)):
        if sum(w)!=10 or w[0]==0:continue
        weights.append([*w,score(D.label[D.session==4],np.einsum('i,ijk->jk',w,a))])
    grid=pd.DataFrame(weights,columns=keys+['F1']).sort_values('F1',ascending=False,kind='stable')
    grid.to_csv(out/'validation.csv',index=False)
    test=D[D.session==5].copy()
    b=read(5)
    methods=dict(zip(keys,b))
    for title,subset in [('WithoutLLM',grid.Qwen==0),('Fusion',grid.Qwen>0)]:
        w=grid[subset].iloc[0][keys].values/10
        print(title,w)
        methods[title]=np.einsum('i,ijk->jk',w,b)
    summary=[]
    for key,p in methods.items():
        assert np.allclose(p.sum(1),1)
        test[key]=np.array(classes)[p.argmax(1)]
        r=classification_report(test.label,test[key],labels=classes,output_dict=True,zero_division=0)
        summary.append([key,r['accuracy'],r['macro avg']['f1-score'],r['macro avg']['recall'],(test.label==test[key]).sum()])
        cm=confusion_matrix(test.label,test[key],labels=classes)
        pd.DataFrame(cm,index=classes,columns=classes).to_csv(out/f'{key}_matrix.csv')
    t=pd.DataFrame(summary,columns=['Method','Accuracy','Macro_F1','UAR','Correct'])
    print(t)
    t.to_csv(out/'summary.csv',index=False)
    test.drop(columns=['text','wav']).to_csv(out/'predictions.csv',index=False)
if __name__=='__main__':
    for k in keys:fit(k)
    compare()
