ACL MS3 MEMBER 2 — INTEGRATION UPDATE

This ZIP overlays only Member 2 files from the uploaded project snapshot.
Before extracting, back up or commit your current files. If any teammate has
edited a listed file since the snapshot, merge changes rather than overwrite.
Extract into ACL_Project, NOT into a new nested package folder.

Changed files:
  retrieval/cypher_templates.py
  retrieval/retriever.py
  retrieval/prediction_context.py
  prediction/feature_builder.py
  prediction/historical_features.py (new)
  prediction/bundle.py (new)
  evaluation/eval_member2_integration.py (new)
  evaluation/test_sets/prediction_cases.json (previously empty)
  evaluation/member2_error_analysis.md (new)

No changes to other members' preprocessing, shared schemas, app or LLM code.
No database schema changes, model training, or model artifacts included.

RUN FROM PROJECT ROOT:
  source .venv-ms3/bin/activate
  python -m evaluation.eval_retrieval
  python -m evaluation.eval_csv_validation
  python -m evaluation.eval_member2_integration --live

The integration runner also works without --live using mocks and local CSVs.
In the preparation sandbox: Python compilation passed; the existing 39 routes
and parameter sets passed against a mocked client; 14 invalid requests rejected;
follow-up/filter, six historical case preparation, leakage/context safeguards,
and mock inference/bundle tests passed. Independent CSV validation passed 39/39.
The sandbox had no Neo4j driver installed or local Neo4j DB. Mock test execution
used a temporary import stub (not included in this ZIP); your installed real
Neo4j driver is used locally. Live Cypher changes have NOT been executed here.

The six cases in prediction_cases.json have verified historical outcomes, not
actual model predictions. They're all season openers to avoid falsely inventing
standings data. Later-round historical input calculation requires the original
standings CSVs. The saved model, fitted preprocessor, training reference data,
and global SHAP findings remain missing. Do not claim live XAI or inference
completion. See evaluation/member2_error_analysis.md for findings and limitations.
