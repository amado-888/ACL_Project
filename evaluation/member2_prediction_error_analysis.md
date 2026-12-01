# Member 2 — Final prediction evaluation and error analysis

## Scope

Seven selected historical cases executed using the reproduced MS1 Random Forest,
matching fitted preprocessing, eight pre-race inputs, threshold 0.5, SHAP, LIME
and Neo4j pre-race context. Six Bahrain season openers (2022–2024) belong to the
original test era; the later-round 2019 German GP belongs to the validation era.
Actual finishing positions are evaluation labels, not features. The sample is
functional, selected and too small for population-level performance claims.

## Results

| Case | Driver / race | Podium probability | Predicted / actual | Finish | LIME R² | Absolute surrogate gap (pp) |
|---|---|---:|---|---:|---:|---:|
| PRED001 | Leclerc / Bahrain 2022 | 0.8828 | 1 / 1 | 1 | 0.827 | 33.30 |
| PRED002 | Verstappen / Bahrain 2022 | 0.8542 | 1 / 0 | 19 | 0.827 | 30.46 |
| PRED003 | Verstappen / Bahrain 2023 | 0.8985 | 1 / 1 | 1 | 0.827 | 34.87 |
| PRED004 | Piastri / Bahrain 2023 | 0.0192 | 0 / 0 | 20 | 0.215 | 1.69 |
| PRED005 | Sainz / Bahrain 2024 | 0.7736 | 1 / 1 | 3 | 0.826 | 20.49 |
| PRED006 | Sargeant / Bahrain 2024 | 0.0486 | 0 / 0 | 20 | 0.214 | 1.24 |
| PRED007 | Hamilton / Germany 2019 | 0.9678 | 1 / 0 | 9 | 0.834 | 20.08 |

| Scope | Correct | TP | TN | FP | FN | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Test era | 5/6 | 3 | 2 | 1 | 0 | 83.33% | 75% | 100% | 85.71% |
| Validation era | 0/1 | 0 | 0 | 1 | 0 | 0% | 0% | Undefined | 0% |
| Combined | 5/7 | 3 | 2 | 2 | 0 | 71.43% | 60% | 100% | 75% |

Both predicted classes represented. Wrong predictions are evaluation outcomes,
not software execution failures. Validation-era result is not independent test evidence.

## Incorrect predictions

- PRED002: Verstappen predicted podium at 85.42%, actual P19. Earlier local
  evaluation showed baseline 0.29642, grid P2 contribution +0.43736 and qualifying
  gap 0.13582% contribution +0.11374. Historical context reported five podiums in
  the previous five entries; context is not a model input.
- PRED007: Hamilton predicted podium at 96.78%, actual P9. Historical input
  reconstruction used grid 1, gap 0%, prior driver points 223, constructor points
  407, driver wins 7, constructor wins 9, age 34.6 and home indicator 0. This case
  exercises nonzero prior standings and is validation-era, not test-era.

The inputs cannot directly observe future in-race events. The evaluation does not
establish the particular causes of these finishes. Do not invent them or tune the
model on these selected examples.

## Explanation validation

Maximum absolute local SHAP reconstruction residual across seven cases:
0.000003244432246918283 (tolerance 0.00001). All seven passed. Validation establishes
additivity, not causal validity or predictive calibration.

Corrected global mean absolute SHAP importance (probability units), after merging
the missing-gap indicator into the raw gap feature:

| Rank | Feature | Reproduced model importance |
|---:|---|---:|
| 1 | grid | 0.175005 |
| 2 | gap_to_pole_pct | 0.047113 |
| 3 | prev_driver_points | 0.039022 |
| 4 | prev_constructor_wins | 0.029548 |
| 5 | prev_driver_wins | 0.015140 |
| 6 | driver_age | 0.011632 |
| 7 | prev_constructor_points | 0.008388 |
| 8 | is_home_race | 0.001433 |

All 1,359 test rows were explained, with seed 42 and a 200-row training reference
background, explicitly preserved by Independent(max_samples=200). TreeSHAP was
interventional. Eight rows exceeded the 1e-5 reconstruction tolerance and were
recomputed using Exact SHAP with the same masker and class-1 probability function.
Final maximum residual was approximately 3.245e-6. The live explainer also includes
this fallback; the seven local cases did not trigger it. Original saved MS1 chart
visually agrees with the eight ranks; exact original numeric values are unavailable.
Do not equate reproduced values with the original fitted model's values.

LIME R² is near 0.83 in five cases and near 0.215 in two. Even high-R² cases show
pointwise probability gaps of 20–35 percentage points. Use SHAP as the primary
attribution and LIME as a qualified supplementary surrogate. Similar discretized
rules can arise from shared bins, not identical predictions. Do not use LIME's
estimate as the model's actual probability.

## Context and integration

Season-opening standings are zero; PRED007 tests later-round reconstruction.
The rookie PRED004 has zero prior career entries. Graph facts are separate from
model features. Actual finish may be included for historical evaluation, but must
be excluded from prospective prediction prompts. Frontend rendering of the live
figure and structured LIME output is still to be verified; serialization omits the
figure by design. Dialogue fixtures and integrated stage error classification are
pending. Live gold rows were captured for 39 QA cases.

## Model provenance

Original fitted model and preprocessing were unavailable (zero-byte placeholders;
no recovered artifacts in checked Git history or saved Kaggle outputs). Original
RF training was rerun outside the application: 200 trees, max_depth=7, balanced
class weights, seed 42; 24,109 training, 1,200 validation and 1,359 test rows.
Export environment: sklearn 1.6.1, NumPy 2.1.3, Pandas 2.3.3. Reproduced validation
PR-AUC 0.713765 and test PR-AUC 0.647495 differ from recorded original approximate
0.721 and 0.6666. Reproduced test ROC-AUC 0.925673, accuracy 0.837380, F1 0.623509.
Cause of discrepancy unverified. This is a reproduced model, not the recovered
original fitted artifact. TA approval remains unconfirmed. No additional training
occurred during SHAP correction or application inference.
