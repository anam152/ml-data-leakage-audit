from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix,roc_curve
P=pd.read_csv('predictions.csv')
M=pd.read_csv('scores.csv')
D=pd.read_csv('paired_change_pp.csv',index_col=0)
names=list(D)
ink='#10283c';teal='#00776d';rust='#ad462a'
plt.rcParams.update({'text.color':ink,'axes.spines.top':False,'axes.spines.right':False,'font.size':10,'pdf.fonttype':42})
def page(i,title):
    f=plt.figure(figsize=(8.5,11))
    txt(f,.08,.94,'MODEL VALIDATION     /     HANDWRITTEN DIGITS                                      0'+str(i)+'    /    03',10,teal,True)
    txt(f,.08,.875,title,22,ink,True)
    txt(f,.08,.04,'INDEPENDENT PORTFOLIO STUDY     /     PYTHON     •     AI-ASSISTED IMPLEMENTATION',8)
    return f
def txt(f,x,y,s,z=11,c=ink,b=False):
    f.text(x,y,s,fontsize=z,color=c,weight='bold' if b else 'normal',linespacing=1.55)
def finish(f):
    pdf.savefig(f);plt.close(f)
with PdfPages('Leakage_Audit.pdf') as pdf:
    f=page(1,'When test images enter training')
    txt(f,.08,.78,'Two tree models scored higher with overlapping data. Logistic regression\nscored slightly lower. A score increase alone cannot diagnose leakage.',12)
    txt(f,.08,.71,'MEAN ACCURACY   /   FIVE MATCHED FOLDS',10,teal,True)
    for j,h in enumerate(['Model','Repaired','Leaked','Change¹','SD¹']):
        txt(f,[.08,.41,.56,.70,.84][j],.665,h,10,ink,True)
    for i,n in enumerate(names):
        a=M[(M.split>0)&(M.model==n)].groupby('state').accuracy.mean()
        for j,h in enumerate([n,f'{a.Repaired:.2%}',f'{a.Leaked:.2%}',f'{D[n].mean():+.2f}',f'{D[n].std():.2f}']):
            txt(f,[.08,.41,.56,.70,.84][j],.62-i*.043,h,10,teal if j==3 else ink,j==3)
    txt(f,.08,.485,'¹ Leaked minus repaired, in percentage points. SD is the sample deviation of paired changes.',9)
    ax=f.add_axes([.35,.245,.54,.19]);ax.axvline(0,color=ink,lw=1)
    for i,n in enumerate(names):
        ax.scatter(D[n],i+np.linspace(-.18,.18,5),color=teal,s=36)
    ax.set_yticks(range(3),names);ax.invert_yaxis();ax.set_xlabel('Accuracy change per fold (percentage points)')
    ax.grid(axis='x',alpha=.15)
    txt(f,.08,.142,'DECISION',10,teal,True)
    txt(f,.08,.083,'Reject the contaminated scores. Report results only after removing shared images,\nrefitting the models and checking the split again. The original scores were recovered.',10)
    finish(f)
    f=page(2,'What changed on the holdout?')
    txt(f,.08,.81,'The same 360 images were scored each time. The leaked run exposed 180 of them\nto the model during training. Odd digits are positive. The decision threshold is 0.5.',10.5)
    for i,n in enumerate(names):
        x=.085+i*.3
        txt(f,x,.746,n,10,ink,True)
        ax=f.add_axes([x,.53,.23,.19])
        for j,state in enumerate(['Repaired','Leaked']):
            a=P[(P.split==0)&(P.model==n)&(P.state==state)]
            u,v,_=roc_curve(a.actual,a.probability)
            ax.plot(u,v,color=[teal,rust][j],linestyle=['-','--'][j])
            b=f.add_axes([x,.295-j*.205,.21,.15])
            cm=confusion_matrix(a.actual,a.predicted)
            b.imshow(cm,cmap='Blues',vmin=0,vmax=185)
            for (r,k),count in np.ndenumerate(cm):
                b.text(k,r,str(count),ha='center',va='center',color='white' if count>90 else ink)
            b.set_xticks([0,1],['Even','Odd']);b.set_yticks([0,1],['Even','Odd'])
            b.set_title(state,fontsize=10,color=[teal,rust][j])
        ax.set(xlim=(-.03,1.03),ylim=(-.03,1.03),xlabel='False positive rate')
        if i==0: ax.set_ylabel('True positive rate')
        ax.tick_params(labelsize=8)
    txt(f,.08,.78,'ROC curves   /   solid teal = repaired     •     dashed orange = leaked     •     curves overlap near 1',9,teal)
    txt(f,.08,.475,'Confusion matrices    /    Rows show actual parity. Columns show predicted parity.',10,ink,True)
    finish(f)
    f=page(3,'How to reproduce the audit')
    for i,(title,body) in enumerate([
    ('01    Data and task','Load 1,797 handwritten 8 × 8 images from scikit-learn. Divide pixel values by 16.\nMap digit labels to even (0) and odd (1). Only the 64 pixels enter the classifiers.\nThis is an image-level test. It cannot establish performance on unseen writers.'),
    ('02    Split before fitting','Use an 80/20 holdout (seed 42) and separately run five shuffled folds (seed 73)\non the full dataset. Stratify by digit. These views share data and are not independent\nreplications. Use fixed model settings throughout.'),
    ('03    Introduce and repair overlap','In each split, add half the test images, rounded down, to training by stratified\nsampling. Keep test rows unchanged. Check both row IDs and exact pixel bytes.\nRemove overlapping IDs, verify zero matches and fit each model again.'),
    ('04    Read the results','All 18 contaminated fits had shared images. Baseline and repaired predictions\nagreed across the three classifiers. The contaminated sets were also larger, so the\ncomparison does not isolate overlap from the effect of extra training examples.'),
    ('05    Limits and handoff','The fold changes describe one partitioning of one dataset. No significance claim\nis made. Exact matching misses similar images. For deployment, group by source\nwhen possible, then test once on a fresh set after model selection.')]):
        txt(f,.08,.80-i*.14,title,12,teal,True);txt(f,.08,.72-i*.14,body,10.3)
    txt(f,.08,.095,'Source   /   E. Alpaydin & C. Kaynak, Optical Recognition of Handwritten Digits, UCI.\nscikit-learn load_digits subset    •    doi.org/10.24432/C50P49',9)
    finish(f)
f=plt.figure(figsize=(10,7.5),facecolor=ink)
txt(f,.09,.86,'MACHINE LEARNING   /   VALIDATION AUDIT',15,'#64daca',True)
txt(f,.09,.61,'Does data leakage\nalways raise accuracy?',36,'white',True)
ax=f.add_axes([.32,.23,.58,.29],facecolor=ink)
ax.axvline(0,color='white',alpha=.5)
for i,n in enumerate(names):
    v=D[n].mean()
    ax.barh(i,v,color='#64daca' if v>0 else '#ffbc80',height=.48)
    ax.text(max(v,0)+.05,i,f'{v:+.2f}',va='center',fontsize=15,color='white')
ax.set_yticks(range(3),names,fontsize=13);ax.set_xlim(-.25,2.15);ax.tick_params(colors='white',length=0);ax.set_xticks([]);ax.spines[:].set_visible(False)
txt(f,.09,.1,'Mean accuracy change in percentage points   /   5 folds   /   1,797 images',13,'white')
f.savefig('Leakage_Cover.png',dpi=160);plt.close(f)
