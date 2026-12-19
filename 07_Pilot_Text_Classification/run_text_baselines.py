"""Document-type classification baselines on REAL administrative documents.
Usage: python run_text_baselines.py labeled_documents_TO_LABEL.csv   (after you fill label_doc_type)
Labels come from a human (you), not from an LLM. Reports mean ± SD over 5 seeds, grouped CV by entity,
train–validation gap, and a confusion matrix. Use DEMO=1 to test the pipeline with RANDOM labels (never report those)."""
import sys, os, re, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
here=os.path.dirname(os.path.abspath(__file__))
d=pd.read_csv(sys.argv[1] if len(sys.argv)>1 else os.path.join(here,'labeled_documents_TO_LABEL.csv'))
d['text']=[open(os.path.join(here,'texts_masked',f'{i}.txt')).read() for i in d.doc_id]
if os.environ.get('DEMO'): d['label_doc_type']=np.random.RandomState(0).choice(['carta','nota','informe','excel'],len(d))
d=d[d.label_doc_type.notna() & (d.label_doc_type!='')]
print('n labelled =',len(d)); print(d.label_doc_type.value_counts().to_string())
X=d.text.values; y=d.label_doc_type.values; g=d.entity.values
vec=lambda: TfidfVectorizer(sublinear_tf=True,ngram_range=(1,2),min_df=2,max_features=5000)
M={'Majority class':lambda s:DummyClassifier(strategy='most_frequent'),
'Naive Bayes':lambda s:MultinomialNB(),
'Logistic regression':lambda s:LogisticRegression(max_iter=2000,class_weight='balanced',random_state=s),
'Linear SVM':lambda s:LinearSVC(class_weight='balanced',random_state=s),
'Decision tree':lambda s:DecisionTreeClassifier(max_depth=6,class_weight='balanced',random_state=s),
'Random forest':lambda s:RandomForestClassifier(300,class_weight='balanced',random_state=s),
'Gradient boosting':lambda s:GradientBoostingClassifier(random_state=s)}
rows=[]
for n,m in M.items():
    F=[];A=[];G=[];CM=0
    for s in range(5):
        oof=np.empty(len(d),dtype=object);tr_acc=[]
        for tr,te in StratifiedGroupKFold(3,shuffle=True,random_state=s).split(X,y,g):
            p=Pipeline([('v',vec()),('m',m(s))]).fit(X[tr],y[tr]); oof[te]=p.predict(X[te]); tr_acc.append(accuracy_score(y[tr],p.predict(X[tr])))
        F.append(f1_score(y,oof,average='macro')); A.append(accuracy_score(y,oof)); G.append(np.mean(tr_acc)-A[-1])
    rows.append((n,np.mean(F),np.std(F),np.mean(A),np.mean(G)))
r=pd.DataFrame(rows,columns=['model','macro_F1','sd','accuracy','train_val_gap']).round(3); print(r.to_string(index=False)); r.to_csv(os.path.join(here,'text_baselines_results.csv'),index=False)
