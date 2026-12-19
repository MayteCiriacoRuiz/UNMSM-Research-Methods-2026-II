# Experiment protocol

Update 19 Dec 2026: the pilot was run on 67 real documents. Results, code and data are in [07_Pilot_Text_Classification](../07_Pilot_Text_Classification). The plan below is the original design.

1. Unit of analysis: one document; pilot sample; justify power before running.
2. Gold standard: 30–50 documents labelled by people (author + external expert, to be confirmed); kappa on about 20.
3. Baselines (proposal, to confirm; the professor asked for many algorithms): rules; TF-IDF + logistic regression; SVM; decision tree; random forest; gradient boosting / XGBoost; non-agentic LLM; single-agent RAG; deep learning only if it helps. Template: `baselines_TEMPLATE.ipynb` (no results inside).
4. Proposed system: extraction, RAG, verification and traceability agents.
5. Metrics: precision and recall reported separately; span-level attribution; abstention; cost and latency.
6. Bias: by institution, region and document type.
7. Seeds: several runs per document; mean ± SD and confidence interval; number of runs fixed in advance.
8. Success thresholds: define before running (TODO).

9. Low accuracy checklist: data-cleaning audit, label noise (kappa), class imbalance, train vs validation gap (over/underfitting), leakage between folds.
