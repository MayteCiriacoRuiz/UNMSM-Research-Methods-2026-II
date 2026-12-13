# Statistical rigor and reproducibility (plan, not executed)

- Data leakage: split by document before any preprocessing; no test labels used for tuning; no LLM-labelled ground truth; report contamination risk of base models.
- Seeds and runs: fixed seeds; several runs per document; report mean ± SD and confidence intervals.
- Baselines: at least four to five, including gradient boosting and a non-agentic LLM.
- Reproducibility: pinned dependencies, README with exact commands, run logs; tested on a clean Colab runtime.
- Lesson from the author's audit of a published system: documented install did not run; no seeds; baselines copied from other papers.

## Practical notes
- Use `09_Experiments_Plan/baselines_TEMPLATE.ipynb`: grouped cross-validation, several seeds, mean ± SD, 95% CI, train vs validation gap. It runs in demo mode with random data only to test the code; it reports no results.
- If scores are low, check first: data cleaning, label noise, class imbalance, overfitting/underfitting.
