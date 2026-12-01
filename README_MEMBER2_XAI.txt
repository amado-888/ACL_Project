MS3 Member 2 — XAI runtime guide (final standalone validation)

See README_MEMBER2_FINAL.md for setup, integration and model provenance.
See evaluation/member2_prediction_error_analysis.md for final metrics and limitations.

Required trusted artifacts in models/:
  podium_model.joblib
  preprocessor.joblib
  xai_training_reference.csv
  global_shap_summary.json
  prediction_config.json

The original fitted artifacts were unavailable. The RF and preprocessor were
reproduced outside the app; exact identity is not established and course staff
approval remains unconfirmed. No model fitting takes place during inference.

Run in .venv-ms3 with Neo4j running:
  python -m evaluation.eval_prediction_explanations --live
  python -m evaluation.eval_error_analysis --live-gold

Seven live cases completed, both predicted classes represented; five correct.
Six test-era cases are reported separately from the one validation-era case.

Integration:
  from prediction.explainer import predict_with_explanations
  bundle, local = predict_with_explanations(driver, race, values, context)

bundle is the shared PredictionBundle. local includes probability, SHAP baseline,
contributions, LIME rules, R², surrogate estimate and Matplotlib figure. Pass
LIME separately where needed and render the live figure, not its JSON null.

SHAP: transform original raw training reference using the saved preprocessor;
select 200 rows with np.random.default_rng(42), without replacement; use
Independent masker max_samples=200, interventional TreeSHAP, podium class
probability, merge missing-gap contribution into qualifying gap. Check local
accuracy to absolute tolerance 1e-5; use Exact SHAP with the same masker and
probability function when TreeSHAP fails the check, then validate again.
Global summary uses the full 1,359-row test set, not sampled training rows.
Eight global rows required Exact SHAP. All seven live local checks passed;
these local cases did not exercise the fallback.

LIME: all transformed training rows, seed 42, categorical missing-gap and home
race columns, 5,000 perturbations. It is a supplementary surrogate, not the
model probability or a causal explanation. Report R² and pointwise discrepancy.
