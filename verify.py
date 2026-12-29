import pandas as pd
import numpy as np
p=pd.read_csv('predictions.csv')
m=pd.read_csv('scores.csv')
assert len(m)==54 and len(p)==19413
for row in m.itertuples():
    a=p[(p.split==row.split)&(p.model==row.model)&(p.state==row.state)]
    assert a.id.is_unique and (a.actual==a.digit%2).all()
    y=a.actual==1
    h=a.probability>=.5
    assert (h==a.predicted).all()
    tp=(y&h).sum()
    pos=y.sum()
    auc=(a.probability.rank()[y].sum()-pos*(pos+1)/2)/(pos*(~y).sum())
    assert np.allclose([(h==y).mean(),tp/h.sum(),tp/pos,2*tp/(pos+h.sum()),auc],
                       [row.accuracy,row.precision,row.recall,row.f1,row.auc])
print('Verified 270 scores from 19,413 prediction records.')

from sklearn.datasets import load_digits
X,digits=load_digits(return_X_y=True)
s=pd.read_csv('splits.csv')
checks=pd.read_csv('checks.csv')
assert len(s)==1797*6 and len(checks)==18
assert m.groupby(['split','state','model']).ngroups==54
for k,part in s.groupby('split'):
    assert sorted(part.id)==list(range(1797))
    test=set(part.id[part.original_partition=='test'])
    tr=set(part.id[part.original_partition=='train'])
    extra=set(part.id[part.injected_in_leaked_run==1])
    assert extra<=test and len(extra)==len(test)//2
    for state in ['Baseline','Leaked','Repaired']:
        train=tr|extra if state=='Leaked' else tr
        c=checks[(checks.split==k)&(checks.state==state)].iloc[0]
        pixels={X[i].tobytes() for i in train}
        assert len(train)==c.train and len(test)==c.test
        assert len(train&test)==c.shared_ids==c.shared_pixels==sum(X[i].tobytes() in pixels for i in test)
        for _,rows in p[(p.split==k)&(p.state==state)].groupby('model'):
            assert set(rows.id)==test and (rows.digit==digits[rows.id]).all()
            assert (rows.selected==rows.id.isin(extra)).all()
assert s[(s.split>0)&(s.original_partition=='test')].id.nunique()==1797
wide=p.pivot(index=['split','model','id'],columns='state',values='probability')
assert np.allclose(wide.Baseline,wide.Repaired,atol=1e-10,rtol=0)
cv=m[m.split>0]
a=cv.groupby(['model','state'])[['accuracy','precision','recall','f1','auc']].agg(['mean','std'])
pd.testing.assert_frame_equal(a,pd.read_csv('cv_summary.csv',header=[0,1],index_col=[0,1]),atol=1e-10,rtol=0)
t=cv.pivot(index='split',columns=['model','state'],values='accuracy')
d=pd.read_csv('paired_change_pp.csv',index_col=0)
for name in d:
    assert np.allclose(d[name],100*(t[name].Leaked-t[name].Repaired))
print('Split manifests, labels, repair probabilities and CV summaries verified.')
