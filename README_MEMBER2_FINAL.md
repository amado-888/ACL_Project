# Milestone 3 — Member 2 handover

Branch: `ms3_baseet`. Standalone implementation and five validation commands completed on 1 December 2026. Team integration and final submission remain pending.

## Deliverables

- 32 parameterized Cypher templates across eight graph intents, with bounded results or aggregation, named result columns, input validation, graph paths where applicable, and empty-result/scope handling. Existing KG schema retained.
- Saved Random Forest inference, matching fitted preprocessing, eight raw feature specifications, historical feature reconstruction and pre-race KG context.
- Global and local SHAP, local LIME, combined explanation figure and shared prediction bundle.
- Retrieval, independent CSV, integration, prediction and error-analysis evaluations; live gold rows and dialogue fixtures.

## Retrieval library

| Intent | Templates |
|---|---|
| DRIVER_PERFORMANCE | `driver_season_summary`, `driver_season_podiums`, `driver_wins_at_circuit`, `driver_average_finish_at_circuit` |
| CONSTRUCTOR_PERFORMANCE | `constructor_season_points`, `constructor_reliability`, `constructor_season_wins`, `constructor_season_podiums` |
| HEAD_TO_HEAD | `teammate_comparison`, `constructor_comparison`, `driver_season_comparison`, `driver_race_comparison` |
| RACE_AND_CIRCUIT_FACTS | `race_podium`, `circuit_location`, `race_venue`, `driver_race_result` |
| QUALIFYING_AND_GRID | `driver_pole_positions`, `race_grid_gains`, `race_qualifying_top_three`, `driver_race_qualifying` |
| PIT_STOPS_AND_STRATEGY | `fastest_pit_stop`, `driver_average_pit_stop`, `driver_race_pit_stops`, `driver_season_pit_stops` |
| SEASON_AND_HISTORY | `season_points_leader`, `season_wins_leader`, `driver_constructor_changes`, `season_constructor_points_leader` |
| RETIREMENTS_AND_DNFS | `driver_dnfs`, `constructor_dnfs`, `constructor_retirement_reasons`, `driver_retirement_reasons` |

The remaining system intents are PODIUM_PREDICTION and OUT_OF_SCOPE. Handle out-of-scope and clarification turns before retrieval. Examples of multi-hop retrieval include driver results linked to races and circuits, team results linked to seasons, and teammate comparisons through race/constructor associations. Multi-entity comparisons include driver pairs and constructor pairs. Exact template novelty relative to MS2 should be checked in the combined submission audit.

## Setup and validation

From project root, activate the project environment (`.venv-ms3` for the Member 2 setup), install dependencies from `requirements-member2.txt` and start the imported Neo4j KG. Configure the connection using the project's `.env` or `config.txt` mechanism; never commit credentials. Keep source CSVs in the expected project locations, including `driver_standings.csv` and `constructor_standings.csv` at project root.

Required files in `models/`:

- `podium_model.joblib`: fitted binary Random Forest.
- `preprocessor.joblib`: fitted matching ColumnTransformer.
- `xai_training_reference.csv`: 24,109 raw training rows, eight ordered features, missing gaps retained, no labels or identifiers.
- `global_shap_summary.json`: recomputed global importance findings for the reproduced model; not an exact export of the original MS1 summary.
- `prediction_config.json`: inference configuration, threshold 0.5.

Load only trusted joblib artifacts. No classifier training occurs inside the application. The separate redundant `training_reference.joblib` is not required for runtime.

```bash
python -m evaluation.eval_retrieval
python -m evaluation.eval_csv_validation
python -m evaluation.eval_member2_integration --live
python -m evaluation.eval_prediction_explanations --live
python -m evaluation.eval_error_analysis --live-gold
```

Reported results: 39/39 retrieval cases (36 factual, 3 empty); 39/39 independent CSV checks; 14 invalid requests rejected before DB access; integration, historical preparation, follow-up reuse and leakage checks passed; seven real prediction cases completed (five correct); live gold captured for 39 QA cases. These are selected development/regression cases, not an unbiased held-out QA benchmark or end-to-end LLM accuracy.

## Model features

Ordered raw inputs (see `prediction/feature_specs.py` for authoritative ranges and defaults):

| Feature | Historical computation |
|---|---|
| `grid` | Starting grid from the target race entry; MS1 maps zero to 20. |
| `gap_to_pole_pct` | Percentage difference between driver's best qualifying time and fastest qualifying time; missing pace remains missing. |
| `prev_driver_points` | Driver's points from the latest prior round of the same season. |
| `prev_constructor_points` | Constructor's points from the latest prior round of the same season. |
| `prev_driver_wins` | Driver's wins from the latest prior round of the same season. |
| `prev_constructor_wins` | Constructor's wins from the latest prior round of the same season. |
| `driver_age` | Age on race date, days divided by 365.25, rounded to one decimal. |
| `is_home_race` | Driver nationality and circuit country matching using the MS1 mapping. |

Round-one standings are zero. Later rounds use the original standings CSVs, not GP-result point sums; missing or inconsistent historical standings must not be silently invented. Only prior standings enter the model. Target finishing position is read separately for evaluation. Historical replay uses known pre-race information; future races require known or explicitly hypothetical inputs. Manual input limits are engineering guardrails, not guarantees of model validity; defaults and out-of-distribution inputs should be disclosed.

The fitted preprocessor imputes missing qualifying gap with 25 and adds a missing indicator, producing nine transformed inputs. The model returns class-1 podium probability with threshold 0.5. The KG context is separate from model features.

## Integration contract

Use the existing shared schemas without changing their structure. See `retrieval/retriever.py`, `retrieval/prediction_context.py`, `prediction/historical_features.py`, `prediction/explainer.py` for concrete signatures.

```python
from retrieval.retriever import retrieve
from prediction.explainer import predict_with_explanations

result = retrieve(intent, entities, question=question)
# On a genuine follow-up with the same metric:
result = retrieve(intent, updated_entities, template_name=last_template,
                  question=question)

bundle, local = predict_with_explanations(driver, race, values, context)
```

- Member 1: resolve intent and entities, clarify ambiguity, reject unsupported scope and route predictions separately.
- Member 4: cache last successful template/intent/entities; reuse only for compatible follow-ups and update changed race/year IDs. Display defaults, empty states, warnings, probability, threshold and explanation figure. `PredictionBundle.to_dict()` does not serialize the Matplotlib figure; render the live figure separately.
- Members 3/4: consume returned rows, graph data, `is_empty` and `scope_note`; do not invent missing facts. Use structured SHAP contributions and pass LIME rules, R² and surrogate estimate separately if needed. Never present attribution as causation. Do not expose actual finish to prospective prediction prompts.
- Build prediction context through `get_prediction_context(driver_id, constructor_id, race_id)` using only information before the target race. Use historical inputs and outcome helpers separately for evaluation.

Unsupported or conflicting scopes should prompt clarification rather than silently broaden the question. Ambiguous entity names and compound requests need upstream handling.

## XAI and provenance

See `evaluation/member2_prediction_error_analysis.md` for final results and limitations and `evaluation/member2_error_analysis.md` for retrieval limitations. The original fitted artifacts were unavailable; the RF was reproduced outside the application using the original notebook training procedure. Original recorded metrics differ from the reproduced metrics; identity is not established and TA approval remains unconfirmed. Do not claim exact recovery or unconditional compliance with the original-artifact requirement.

Global SHAP was recomputed on all 1,359 test rows using the original 200-row training background protocol, seed 42 and explicit independent masker. Eight TreeSHAP reconstruction failures were repaired with Exact SHAP; local inference has the equivalent checked fallback. All eight feature ranks agree with the original saved RF chart by visual comparison (original chart shares are approximate). No extra model fitting occurred during SHAP correction.

## Remaining team work

- Confirm course staff acceptance of reproduced artifacts or recover original fitted artifacts.
- Run dialogue fixtures end to end with Members 1 and 4; check actual intent/entity routing, ambiguity, follow-ups, out-of-scope, empty responses and prediction inputs.
- Verify Member 3 narration and Member 4 graph/explanation rendering, including LIME limitations and prospective outcome exclusion.
- Use integrated turn logs for stage-by-stage error classification and LLM factuality evaluation; complete required qualitative rating sheet and combined report.
- Complete combined README, requirements audit (including novelty against MS2), merge and final `Milestone3` submission branch. Current branch remains `ms3_baseet`.

No standalone test results establish full application correctness. The main team README is intentionally not replaced by this handover.
