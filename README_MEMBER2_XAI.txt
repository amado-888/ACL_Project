MS3 Member 2 — Explanation update

Extract this archive into ACL_Project. Only prediction/explainer.py is replaced;
the evaluation script and this README are new. Existing shared schemas, predictor,
bundle, model artifacts and other members' files are unchanged.

Run in .venv-ms3:
  python -m evaluation.eval_prediction_explanations --smoke

This runs real SHAP and LIME on a disposable synthetic test classifier in memory.
It does NOT train, replace or evaluate the MS1 model. No synthetic artifacts are saved.
The smoke check covers present and missing qualifying gaps, eight-feature mapping,
SHAP additivity and plot generation. It requires shap, lime, sklearn, matplotlib,
pandas, numpy and joblib. If needed install missing dependencies in .venv-ms3.

When the original MS1 artifacts are recovered, the models folder must contain:
  podium_model.joblib          saved fitted classifier, binary predict_proba
  preprocessor.joblib          saved matching fitted MS1 ColumnTransformer
  xai_training_reference.csv   original full-history raw X_train (<=2018), ordered
                              exactly as prediction.feature_specs.FEATURE_NAMES,
                              no targets or identifiers, missing gaps retained
  global_shap_summary.json     nonempty JSON array of verified MS1 global SHAP
                              finding strings for the selected model

If the original live Kaggle variables become available, export X_train with
X_train[FEATURE_NAMES].to_csv(..., index=False), replacing FEATURE_NAMES with
its literal ordered list from feature_specs.py. Do not rerun training without
permission. Do not substitute test cases or the current KG for training reference.
The RF artifact pair should reproduce the original full-history MS1 inference;
verify model identity, versions, fitted preprocessor and held-out metrics first.
The existing predictor expects sklearn predict_proba; a Keras NN would require
an adapter and the matching scaler, and is not supported by this batch.

Run only after recovering and verifying those files, with Neo4j running:
  python -m evaluation.eval_prediction_explanations --live

Writes evaluation/prediction_evaluation_results.json; reports classifications,
SHAP residuals, LIME R^2, local surrogate prediction and rules. Requires >=5 cases
and both predicted classes, not merely both actual classes. A wrong prediction
is an evaluation outcome, not a software test failure. Review error cases and
LIME fidelity; neither explanation is causal.

Integration interface:
  from prediction.explainer import predict_with_explanations
  bundle, local = predict_with_explanations(driver, race, values, context)
  # bundle is the existing shared PredictionBundle; local contains SHAP baseline,
  # LIME rules, R^2, local prediction and combined Matplotlib figure.
  # Pass LIME structured results separately if the narrator needs them.
  # context = get_prediction_context(driver_id, constructor_id, race_id)

SHAP uses the original MS1 reference protocol: sample 200 training rows with seed
42, transform with the saved preprocessor, explain the podium probability, sum
the missing-gap indicator contribution into the raw qualifying-gap feature and
verify additivity. LIME uses all transformed training rows, seed 42, categorical
missing-gap and home-race columns, and 5000 samples for live explanations.
RF uses interventional TreeSHAP; other compatible binary estimators use exact
probability-space SHAP (not the original LR log-odds explanation).

Verification in the assistant environment: syntax passed; actual SHAP synthetic
checks passed with a stub at the LIME boundary, because lime is not installed
there. Full real-LIME smoke test and original-model inference remain pending.
