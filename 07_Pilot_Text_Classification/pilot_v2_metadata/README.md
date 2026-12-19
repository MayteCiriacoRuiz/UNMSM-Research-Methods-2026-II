# Pilot v2: why several models gave exactly 0.50

Data: `08_dataset/facilita_requests.csv` (metadata of 89 Facilita requests; 65 attended). Features: entity, court or office, month. Task A: predict whether a request was attended. Grouped 5-fold cross-validation by office, 5 seeds.

Result: gradient boosting, SVM, logistic regression, decision tree and the majority class predict "attended" for all 89 requests (confusion matrix 0 / 24 / 0 / 65). With 73% attended, that gives a balanced accuracy of exactly 0.50; AUC 0.46–0.52. The metadata carry almost no signal, which is why the pilot moved to document text (folder above).

| File | Content |
| --- | --- |
| `pilot_v2_explained.py` | Original code; re-run on 19 Dec 2026 with the input path as an argument and the matrices saved |
| `pilot_results_v2.csv` | Balanced accuracy, AUC and predicted-positive rate for 3 tasks and 6 models (identical to the first run) |
| `pilot_v2_confusion_matrices.txt` | Confusion matrices for every task and model (mean of 5 seeds) |
| `pilot_v2_confusion_matrix.png` | Task A matrices for gradient boosting, SVM and logistic regression |

Run: `python pilot_v2_explained.py ../../08_dataset/facilita_requests.csv`
