# Statistical rigor and reproducibility (executed in the pilot, 19–20 Dec 2026)

Everything marked **Done** ran in the pilot of folder [`07_Pilot_Text_Classification`](../07_Pilot_Text_Classification) (67 real documents, 5 document types, labels by the author). **Partly done** and **Pending** say exactly what is missing.

| Item | Status | What was run / evidence |
| --- | --- | --- |
| Split before preprocessing | Done | TF-IDF sits inside the scikit-learn `Pipeline`, so it is fitted on each training fold only |
| Leakage across institutions | Done | `StratifiedGroupKFold(3)` grouped by entity: no institution appears in both training and validation |
| No test labels used for tuning | Done | Fixed hyperparameters, no tuning on validation folds |
| No LLM-labelled ground truth | Done | All 67 labels by the author; the AI was only a declared second annotator (Cohen's kappa 0.807, raw agreement 0.866) |
| Fixed seeds, several runs | Done | Seeds 0–4 × 3 folds: each document is predicted out-of-fold 5 times |
| Mean ± SD | Done | `text_models_results.csv` (random forest macro-F1 0.696 ± 0.041; this SD uses ddof = 0, the 95% CI below uses ddof = 1) |
| 95% confidence intervals | Done | `text_models_ci95.csv`, from the 5 per-seed values (sample SD, t with 4 df): random forest 0.639–0.754, gradient boosting 0.618–0.660, majority class 0.111–0.120. They describe variation across seeds, not across documents |
| Baselines (at least four or five, incl. gradient boosting) | Done | 7: majority class, Naive Bayes, logistic regression, linear SVM, decision tree, random forest, gradient boosting |
| Non-agentic LLM baseline | Partly done | Zero-shot reference: the declared AI second annotator's labels scored against the author's, macro-F1 0.839, balanced accuracy 0.819, n = 67 (`llm_zero_shot_reference.csv`). One unscripted pass with no recorded prompt or model version, so it is not repeatable. A scripted run with a fixed model version, prompt and seeds is pending: no LLM API was available in the execution environment |
| Contamination risk of base models | Partly done | The 7 baselines have no pretrained weights (trained from scratch on each fold), so contamination does not apply to them. For the LLM reference it cannot be ruled out: the model version and its training cutoff were not recorded. The documents are private replies dated May 2024 – Feb 2026 (`doc_dates.csv`) |
| Overfitting / underfitting | Done | Train vs validation gap in accuracy and macro-F1; figure `figures/fig3_train_vs_validation.png` |
| Validity control | Done | Document-type words masked (168 in 54 documents): random forest 0.681 ± 0.037 |
| Pinned dependencies | Done | `07_Pilot_Text_Classification/requirements.txt` |
| README with exact commands | Done | `07_Pilot_Text_Classification/README.md` |
| Run logs | Done | Executed notebook `pilot_results_notebook.ipynb` with all outputs saved; a full local rerun reproduced the stored CSV files exactly |
| Test on a clean runtime | Done (Colab itself pending) | Fresh clone + new virtual environment with only the pinned versions: notebook ran with 0 errors in public mode (as in Colab) and in full mode; all outputs byte-identical (`clean_environment_run_log.txt`). A run inside Google Colab itself is not yet done |
| Date split | Done | Temporal hold-out on the 53 dated documents: train up to 13 Jun 2025 (n = 32), test from 17 Jun 2025 (n = 21; no hoja_calculo, only 1 informe and 1 otro). Random forest macro-F1 0.592 ± 0.032, majority class 0.182 (`date_split_results.csv`). The small test set makes these numbers unstable |

## Lesson from the author's audit of a published system
The documented install did not run, there were no seeds, and the baselines were copied from other papers (folder `06_Reproducibility_Audit`). The pilot avoids all three: pinned versions, fixed seeds, and baselines run on the same data and folds.

## Practical notes
- The executed version is `07_Pilot_Text_Classification/pilot_results_notebook.ipynb` (Open in Colab badge in its README).
- `09_Experiments_Plan/baselines_TEMPLATE.ipynb` remains a template for the next stage: it runs only in demo mode with random data and reports no results.
- If scores are low, check first: data cleaning, label noise, class imbalance, overfitting/underfitting.
