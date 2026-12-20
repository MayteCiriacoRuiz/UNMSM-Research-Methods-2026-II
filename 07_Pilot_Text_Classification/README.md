# 07 Pilot: document-type classification on real documents (19 Dec 2026)

Corpus: 67 real administrative documents received in replies to the author's access-to-information requests (Ley 27806), 2024–2026.
Task: classify each document as carta, nota_memo, informe, hoja_calculo or otro. Labels: all 67 by the author (gold standard).
Second annotator: an AI model, declared as such (not a human).

## Executed notebook with all figures
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MayteCiriacoRuiz/UNMSM-Research-Methods-2026-II/blob/main/07_Pilot_Text_Classification/pilot_results_notebook.ipynb)

`pilot_results_notebook.ipynb` holds the saved outputs of a full local run (kappa, 7 models, train vs validation, confusion matrix, masked control, pilot v2). The rerun reproduced the stored CSV files exactly. The document texts are not public, so in Colab the model sections load the stored results instead of retraining; kappa and pilot v2 run from public files. Figures are in `figures/`.

## Files
| File | Content |
| --- | --- |
| `pilot_results_notebook.ipynb` / `figures/` | Executed notebook and the 5 figures (PNG) |
| `text_models_per_seed.csv` / `text_models_ci95.csv` | Macro-F1 per seed and 95% confidence intervals (t, 4 df); same for `control_masked_*` |
| `requirements.txt` | Pinned versions used for the executed run |
| `extract_doc_dates.py` / `doc_dates.csv` | Document dates taken from the texts (53 of 67 dated) |
| `date_split_results.csv` | Temporal hold-out: train up to 13 Jun 2025, test from 17 Jun 2025 |
| `llm_zero_shot_reference.csv` | The declared AI second annotator's labels scored as a zero-shot LLM reference (not a scripted run) |
| `labels_para_github.csv` | doc_id, entity, file type, pages and the author's label (no text) |
| `AI_labels_second_annotator_67.csv` | Labels of the declared AI second annotator, with confidence and note |
| `compute_kappa.py` / `kappa_results.txt` | Cohen's kappa author vs AI: 0.807, raw agreement 0.866, n = 67 |
| `run_text_baselines.py` / `text_baselines_results.csv` | Original script: TF-IDF + 7 models, grouped 3-fold CV by entity, 5 seeds |
| `run_text_baselines_extended.py` | Same experiment + balanced accuracy, train–validation gaps (mean ± SD), confusion matrices, and `--mask-type-words` validity control |
| `text_models_results.csv` / `text_models_confusion_matrices_seed0.txt` | Results on full text |
| `control_masked_results.csv` / `control_masked_confusion_matrices_seed0.txt` | Results with document-type words masked (168 occurrences in 54 documents) |

## Key results (macro-F1, mean ± SD over 5 seeds)
- Random forest 0.696 ± 0.041 (best); majority class 0.115 ± 0.003.
- Over/underfitting: accuracy gap train − validation 0.26–0.59; decision tree largest (0.585); Naive Bayes reaches only 0.63 macro-F1 on training folds.
- Validity control: random forest 0.681 ± 0.037 with type words masked.
See the model card in `Model Card Datasheet and Reproducibility/`.

## Reproduce
```
python run_text_baselines_extended.py LABELED_CSV TEXTS_DIR text_models
python run_text_baselines_extended.py LABELED_CSV TEXTS_DIR control_masked --mask-type-words
python compute_kappa.py LABELED_CSV AI_labels_second_annotator_67.csv
```
The masked texts (`texts_masked/`) are not published yet: personal IDs, e-mails and phones are masked, but some officials' names remain and must be checked first.
