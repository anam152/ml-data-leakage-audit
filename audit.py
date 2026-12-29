"""Controlled overlap experiment. Run in an empty output directory."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score,
                             roc_auc_score,confusion_matrix,roc_curve)
from xgboost import XGBClassifier
from threadpoolctl import threadpool_limits

X,digit=load_digits(return_X_y=True)
X=X/16.0  # fixed pixel range, no fitted normalization
y=digit%2
ids=np.arange(len(y))
models={'Logistic regression':LogisticRegression(max_iter=2000),
        'Random forest':RandomForestClassifier(n_estimators=100,random_state=42,n_jobs=1),
        'XGBoost':XGBClassifier(n_estimators=100,max_depth=4,learning_rate=.1,
                                tree_method='hist',random_state=42,n_jobs=1)}
metrics=[]; predictions=[]; checks=[]; membership=[]
def audit(train,test):
    by_id=np.intersect1d(train,test)
    seen={X[i].tobytes() for i in train}
    by_content=[i for i in test if X[i].tobytes() in seen]
    return by_id,by_content

def run(split,train,test,seed):
    # Add a stratified half of the test images. Keep the evaluation panel fixed.
    exposed,_=train_test_split(test,train_size=.5,stratify=digit[test],random_state=seed)
    bad=np.r_[train,exposed]
    fixed=bad[~np.isin(bad,test)]
    assert np.array_equal(fixed,train)
    for i in ids:
        membership.append([split,i,'train' if i in train else 'test',int(i in exposed)])
    for state,tr in [('Baseline',train),('Leaked',bad),('Repaired',fixed)]:
        overlap,content=audit(tr,test)
        expected=len(exposed) if state=='Leaked' else 0
        assert len(overlap)==len(content)==expected
        checks.append([split,state,len(tr),len(test),len(overlap),len(content)])
        for name,model in models.items():
            model.fit(X[tr],y[tr])
            p=model.predict_proba(X[test])[:,1]
            h=(p>=.5).astype(int)
            m=[fn(y[test],h) for fn in [accuracy_score,precision_score,recall_score,f1_score]]
            metrics.append([split,state,name,*m,roc_auc_score(y[test],p)])
            for i,a,b in zip(test,h,p):
                predictions.append([split,state,name,i,digit[i],y[i],a,b,int(i in exposed)])
with threadpool_limits(limits=1):
    run(0,*train_test_split(ids,test_size=.2,stratify=digit,random_state=42),42)
    for k,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=73).split(X,digit),1):
        run(k,tr,te,100+k)
cols=['accuracy','precision','recall','f1','auc']
def save(rows,names,file):
    df=pd.DataFrame(rows,columns=names)
    df.to_csv(file+'.csv',index=False)
    return df
save(checks,'split state train test shared_ids shared_pixels'.split(),'checks')
save(membership,'split id original_partition injected_in_leaked_run'.split(),'splits')
M=save(metrics,['split','state','model']+cols,'scores')
P=save(predictions,'split state model id digit actual predicted probability selected'.split(),'predictions')
assert len(M)==54
assert P[P.split>0].groupby(['model','state','id']).size().eq(1).all()
pair=P.pivot(index=['split','model','id'],columns='state',values='probability')
assert np.allclose(pair.Baseline,pair.Repaired)
cv=M[M.split>0]
avg=cv.groupby(['model','state'])[cols].agg(['mean','std'])
avg.to_csv('cv_summary.csv')
delta=cv.pivot(index='split',columns=['model','state'],values='accuracy')
D=pd.DataFrame({n:100*(delta[n].Leaked-delta[n].Repaired) for n in models})
D.to_csv('paired_change_pp.csv')
print(M[M.split==0].round(4).to_string(index=False))
print(avg.accuracy,D.round(3),D.mean(),D.std())
