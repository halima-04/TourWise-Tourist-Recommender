# Report outline (map to the brief)

1. **Problem and objective:** users, items, interactions, goal (README, notebook intro).
2. **Dataset:** source, citation, size, cleaning/filters, what is synthetic and why (`cleaning_report.json`, DATA_DICTIONARY).
3. **EDA:** sparsity, long tail, user activity, themes, countries, map, rating distribution (`reports/figures/`).
4. **Method:** split, baseline, content-based, item-kNN, SVD, hybrid, tuning on validation.
5. **Evaluation:** `reports/results_ranking.csv` (HR/NDCG/MRR + coverage, novelty, ILD, head share, Gini), `results_rating.csv` (MAE/RMSE).
6. **Example Top-10 lists:** notebook section 12 with explanations.
7. **Discussion:** cold start, sparsity, diversity/novelty, popularity bias, privacy, fairness, explainability.
8. **Prototype:** Streamlit screenshots (existing traveller, new traveller).
9. **Limitations and future work.**
10. **References:** Yang et al. (2015) NationTelescope, JNCA 55; course material.
