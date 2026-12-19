"""Cohen's kappa between YOUR labels and the AI second annotator (or a human annotator). Usage: python compute_kappa.py labeled_documents_TO_LABEL.csv AI_labels_second_annotator.csv"""
import sys,pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix
a=pd.read_csv(sys.argv[1]);b=pd.read_csv(sys.argv[2]);m=a.merge(b,on='doc_id');m=m[m.label_doc_type.notna()&(m.label_doc_type!='')]
k=cohen_kappa_score(m.label_doc_type,m.ai_label);print('n =',len(m),' kappa =',round(k,3),' raw agreement =',round((m.label_doc_type==m.ai_label).mean(),3))
print(pd.crosstab(m.label_doc_type,m.ai_label))
print('Disagreements:');print(m[m.label_doc_type!=m.ai_label][['doc_id','label_doc_type','ai_label','ai_note']].to_string(index=False))
