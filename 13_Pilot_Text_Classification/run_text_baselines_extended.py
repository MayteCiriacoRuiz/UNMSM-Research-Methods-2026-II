"""Extended version of run_text_baselines.py (same 7 models, same TF-IDF, same 5 seeds, same grouped 3-fold CV by entity).
Adds: balanced accuracy, train-validation gap in accuracy AND macro-F1 (mean ± SD), per-model confusion matrix (seed 0),
and an optional validity control that masks document-type words in the text.
Usage:
  python run_text_baselines_extended.py LABELED_CSV TEXTS_DIR OUT_PREFIX [--mask-type-words]
Labels come from the human annotator (column label_doc_type). Only the text is used as input (source_file is NOT used)."""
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
from sklearn.metrics import f1_score, accuracy_score, balanced_accuracy_score, confusion_matrix

csv_path, texts_dir, out = sys.argv[1], sys.argv[2], sys.argv[3]
MASK = '--mask-type-words' in sys.argv
# Validity control: every occurrence (title and body) of these document-type words is replaced by a neutral token.
TYPE_WORDS = re.compile(r'\b(nota\s+informativa|notas?\s+informativas?|memor[aá]ndum(?:\s+m[uú]ltiple)?|memorandos?|memorandums?|memos?|'
                        r'oficios?(?:\s+m[uú]ltiple)?|cartas?|informes?(?:\s+t[eé]cnicos?)?|notas?)\b', re.IGNORECASE)

d = pd.read_csv(csv_path)
d['text'] = [open(os.path.join(texts_dir, f'{i}.txt'), encoding='utf-8').read() for i in d.doc_id]
if MASK:
    d['n_masked'] = [len(TYPE_WORDS.findall(t)) for t in d.text]
    d['text'] = [TYPE_WORDS.sub(' TIPODOC ', t) for t in d.text]
    print('type words masked: total =', int(d.n_masked.sum()), '| docs with >=1 =', int((d.n_masked > 0).sum()))
d = d[d.label_doc_type.notna() & (d.label_doc_type != '')].reset_index(drop=True)
print('n labelled =', len(d)); print(d.label_doc_type.value_counts().to_string())
X = d.text.values; y = d.label_doc_type.values; g = d.entity.values
classes = sorted(set(y))
vec = lambda: TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_features=5000)
M = {'Majority class': lambda s: DummyClassifier(strategy='most_frequent'),
     'Naive Bayes': lambda s: MultinomialNB(),
     'Logistic regression': lambda s: LogisticRegression(max_iter=2000, class_weight='balanced', random_state=s),
     'Linear SVM': lambda s: LinearSVC(class_weight='balanced', random_state=s),
     'Decision tree': lambda s: DecisionTreeClassifier(max_depth=6, class_weight='balanced', random_state=s),
     'Random forest': lambda s: RandomForestClassifier(300, class_weight='balanced', random_state=s),
     'Gradient boosting': lambda s: GradientBoostingClassifier(random_state=s)}
rows = []; cms = {}
for n, m in M.items():
    F, A, BA, GA, GF = [], [], [], [], []
    for s in range(5):
        oof = np.empty(len(d), dtype=object); tr_acc = []; tr_f1 = []
        for tr, te in StratifiedGroupKFold(3, shuffle=True, random_state=s).split(X, y, g):
            p = Pipeline([('v', vec()), ('m', m(s))]).fit(X[tr], y[tr]); oof[te] = p.predict(X[te])
            pt = p.predict(X[tr]); tr_acc.append(accuracy_score(y[tr], pt)); tr_f1.append(f1_score(y[tr], pt, average='macro'))
        f = f1_score(y, oof, average='macro'); a = accuracy_score(y, oof)
        F.append(f); A.append(a); BA.append(balanced_accuracy_score(y, oof)); GA.append(np.mean(tr_acc) - a); GF.append(np.mean(tr_f1) - f)
        if s == 0: cms[n] = pd.DataFrame(confusion_matrix(y, oof, labels=classes), index=['true_' + c for c in classes], columns=['pred_' + c for c in classes])
    rows.append((n, np.mean(F), np.std(F), np.mean(BA), np.std(BA), np.mean(A), np.mean(GA), np.std(GA), np.mean(GF), np.std(GF)))
r = pd.DataFrame(rows, columns=['model', 'macro_F1_mean', 'macro_F1_sd', 'balanced_acc_mean', 'balanced_acc_sd', 'accuracy_mean',
                                'gap_acc_train_minus_val', 'gap_acc_sd', 'gap_macroF1_train_minus_val', 'gap_macroF1_sd']).round(3)
print(r.to_string(index=False)); r.to_csv(out + '_results.csv', index=False)
with open(out + '_confusion_matrices_seed0.txt', 'w', encoding='utf-8') as fh:
    for n, cm in cms.items(): fh.write(f'== {n} (out-of-fold, seed 0) ==\n{cm.to_string()}\n\n')
best = r.loc[r.macro_F1_mean.idxmax(), 'model']; print('\nBest by mean macro-F1:', best); print(cms[best].to_string())
