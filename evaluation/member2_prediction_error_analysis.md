# Member 2 — Prediction Evaluation and Error Analysis

## Scope and methodology

Six selected historical Bahrain season-opening cases (2022–2024) were evaluated using the reproduced MS1 Random Forest, fitted preprocessor, eight pre-race inputs, local SHAP and LIME, and Neo4j historical context. The classification threshold was 0.5. Actual finishes were evaluation labels, not model features. All four previous-season-to-date standings inputs are zero in these season-opening cases; this design avoids inventing unavailable standings but limits coverage. The sample is not representative of generalization performance.

## Results

| Case | Driver / race | Model probability | Predicted / actual podium | Finish | LIME R² | LIME local estimate | Absolute gap (pp) |
|---|---|---:|---|---:|---:|---:|---:|
| PRED001 | Charles Leclerc / 2022 Bahrain Grand Prix | 0.8828 | 1 / 1 | 1 | 0.827 | 0.5498 | 33.30 |
| PRED002 | Max Verstappen / 2022 Bahrain Grand Prix | 0.8542 | 1 / 0 | 19 | 0.827 | 0.5497 | 30.46 |
| PRED003 | Max Verstappen / 2023 Bahrain Grand Prix | 0.8985 | 1 / 1 | 1 | 0.827 | 0.5499 | 34.87 |
| PRED004 | Oscar Piastri / 2023 Bahrain Grand Prix | 0.0192 | 0 / 0 | 20 | 0.215 | 0.0361 | 1.69 |
| PRED005 | Carlos Sainz / 2024 Bahrain Grand Prix | 0.7736 | 1 / 1 | 3 | 0.826 | 0.5687 | 20.49 |
| PRED006 | Logan Sargeant / 2024 Bahrain Grand Prix | 0.0486 | 0 / 0 | 20 | 0.214 | 0.0362 | 1.24 |

All six completed. TP=3, TN=2, FP=1, FN=0; accuracy 5/6 (83.33%), podium precision 75%, recall 100%, F1 85.71%, specificity 66.67%. Both predicted classes are demonstrated. These descriptive metrics are not population estimates.

## Incorrect prediction: PRED002

Max Verstappen, 2022 Bahrain: predicted podium probability 0.8542, actual finish P19. SHAP baseline 0.29642; grid P2 contributes +0.43736 and qualifying gap 0.13582% contributes +0.11374. Historical context reports five podiums in the previous five entries, but this context is not a model input. The model cannot directly observe unexpected in-race events. The supplied evaluation does not establish the specific cause of the finish; do not invent one. No model tuning is justified by this single error.

## Explanation validation

SHAP absolute reconstruction residuals are all below 0.00000325 (maximum 0.000003244); local additivity is satisfied within numerical tolerance. This verifies reconstruction, not causality or predictive calibration. Grid is the largest absolute local contribution in all six cases. Global sampled importance also ranks grid first (0.195880), then previous driver points (0.046393). The missing-gap indicator is grouped with qualifying gap.

LIME weighted local R² averages 0.623. Four cases are near 0.827, two near 0.215. Even the high-R² cases show substantial pointwise probability errors (20–35 percentage points). Mean absolute pointwise gap is 20.34 percentage points. LIME is an approximate supplementary explanation, not the actual model probability. Use SHAP as primary attribution and disclose LIME limitations; do not adjust the model to force agreement. Similar discretized rules across cases are consistent with shared feature bins, not proof of a bug or identical predictions.

## Graph context and integration limitations

All cases contain historical context; the rookie case PRED004 has zero prior career entries, and all season-opening constructor contexts have no same-season historical records. This is expected. Graph facts are explanatory context, not model features. Actual finish is included in evaluation bundles; omit it from prospective prediction prompts to avoid leaking the answer. Serialized explanation_plot is null in all six cases; this is compatible with a non-serialized figure but does not establish that the frontend renders it. Verify rendering and separate LIME output in team integration. Verify arbitrary user inputs and non-opening races before claiming broader coverage.

## Reproduction provenance and unresolved issues

Original fitted artifacts were not found in local files, fetched Git history or saved Kaggle outputs (only execution log). Original Random Forest training was rerun with unchanged intended methodology: 200 trees, max_depth=7, balanced class weights, random_state=42, 24,109 training rows, 1,200 validation rows and 1,359 test rows. Export environment: sklearn 1.6.1, NumPy 2.1.3, Pandas 2.3.3. Reproduced validation PR-AUC 0.713765, test PR-AUC 0.647495, test ROC-AUC 0.925673, accuracy 0.837380, F1 0.623509. Previously recorded approximate MS1 PR-AUC values 0.721 / 0.6666 differ; cause unverified. Do not describe recovered model as identical. Course staff approval for rerunning training remains unconfirmed. Global SHAP summary was recomputed on 200 sampled training observations, with the masker automatically subsampling its background to 100; not the original saved MS1 summary.
