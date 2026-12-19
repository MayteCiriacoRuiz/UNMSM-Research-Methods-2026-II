"""Pilot v2 (metadata of 89 Facilita requests): explains why several models gave a balanced accuracy of exactly 0.50.
Re-run on 19 Dec 2026 with the original code; only the input path and the outputs were added.
Usage: python pilot_v2_explained.py ../08_dataset/facilita_requests.csv"""
import sys, pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, confusion_matrix
d=pd.read_csv(sys.argv[1])
d['sent']=pd.to_datetime(d.sent_date); d['month']=d.sent.dt.to_period('M').astype(str)
d['court_or_office']=d.court_or_office.fillna('NA')
d['attended']=(d.status=='ATENDIDO').astype(int)
d['redirected']=d.response_type.str.contains('Deriv',na=False).astype(int)
cl=d[d.days_to_close.notna()].copy(); med=cl.days_to_close.median(); cl['slow']=(cl.days_to_close>med).astype(int)
tasks={'A. Request attended (n=89)':(d,'attended'),'B. Redirected to another office (n=89)':(d,'redirected'),f'C. Slow closing > median {med:.0f} days (n={len(cl)})':(cl,'slow')}
feat=['entity','court_or_office','month']
mk={'Majority class':lambda s:DummyClassifier(strategy='most_frequent'),
'Logistic regression':lambda s:LogisticRegression(max_iter=1000,class_weight='balanced',random_state=s),
'SVM (RBF)':lambda s:SVC(class_weight='balanced',probability=True,random_state=s),
'Decision tree':lambda s:DecisionTreeClassifier(max_depth=3,class_weight='balanced',random_state=s),
'Random forest':lambda s:RandomForestClassifier(200,class_weight='balanced',min_samples_leaf=3,random_state=s),
'Gradient boosting':lambda s:GradientBoostingClassifier(random_state=s)}
rows=[];cms={}
for tn,(df,t) in tasks.items():
    X=df[feat];y=df[t].values;g=df.court_or_office.values
    for n,m in mk.items():
        B=[];A=[];P=[];CM=np.zeros((2,2),int)
        for s in range(5):
            oof=np.zeros(len(df),int);pp=np.zeros(len(df))
            for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=s).split(X,y,g):
                p=Pipeline([('p',ColumnTransformer([('c',OneHotEncoder(handle_unknown='ignore'),feat)])),('m',m(s))]).fit(X.iloc[tr],y[tr])
                oof[te]=p.predict(X.iloc[te]);pp[te]=p.predict_proba(X.iloc[te])[:,1]
            B.append(balanced_accuracy_score(y,oof));P.append(oof.mean())
            A.append(roc_auc_score(y,pp) if len(set(pp))>1 else 0.5);CM+=confusion_matrix(y,oof,labels=[0,1])
        rows.append((tn,n,round(y.mean(),2),round(np.mean(B),3),round(np.std(B),3),round(np.mean(A),3),round(np.std(A),3),round(np.mean(P),2)))
        cms[(tn,n)]=(CM/5).round(1)
r=pd.DataFrame(rows,columns=['task','model','positive_rate','bal_acc','bal_acc_sd','auc','auc_sd','predicted_positive_rate'])
r.to_csv('pilot_results_v2.csv',index=False)
pd.set_option('display.width',200);print(r.to_string(index=False))
with open('pilot_v2_confusion_matrices.txt','w') as fh:
    for (tn,n),v in cms.items(): fh.write(f'{tn} | {n} | rows true [0,1], cols predicted [0,1] (mean of 5 seeds): {v.tolist()}\n')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
task='A. Request attended (n=89)'; show=['Gradient boosting','SVM (RBF)','Logistic regression']
fig,axs=plt.subplots(1,3,figsize=(13,4.6))
for ax,n in zip(axs,show):
    cm=cms[(task,n)]; ax.imshow(np.zeros_like(cm),cmap='Greys',vmin=0,vmax=1)
    for i in range(2):
        for j in range(2): ax.text(j,i,f'{cm[i,j]:g}',ha='center',va='center',fontsize=20,color='black')
    ax.set_xticks([0,1],['not attended','attended'],color='black'); ax.set_yticks([0,1],['not attended','attended'],color='black')
    ax.set_xlabel('Predicted',color='black'); ax.set_ylabel('True',color='black')
    ba=r[(r.task==task)&(r.model==n)].bal_acc.iloc[0]
    ax.set_title(f'{n}\nbalanced accuracy {ba:.2f}',color='black',fontsize=12)
    for s in ax.spines.values(): s.set_color('black')
    ax.set_xticks([0.5],minor=True); ax.set_yticks([0.5],minor=True); ax.grid(which='minor',color='black',lw=1); ax.tick_params(which='minor',length=0)
fig.suptitle('Pilot v2 (metadata, 89 requests): every request predicted as "attended" (mean of 5 seeds)',color='black',fontsize=13)
fig.tight_layout(); fig.savefig('pilot_v2_confusion_matrix.png',dpi=200,facecolor='white')
