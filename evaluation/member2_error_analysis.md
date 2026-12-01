# Member 2 — Retrieval and prediction preparation: error analysis

## Scope and evidence

- Knowledge graph QA: 39/39 Neo4j regression checks passed after the final compliance update (36 factual, 3 empty).
- Independent source-data validation: 39/39 passed using the nine MS2 CSV files, without Neo4j. The CSV validator was also rerun successfully while preparing this update.
- These checks measure correctness for the selected deterministic templates and gold rows, not end-to-end intent recognition, entity extraction or LLM answer accuracy. The QA cases are development/regression cases, not a randomly sampled held-out benchmark.
- The additional checks use a mocked database to test routing, validation and interface behavior, and use actual CSV rows for historical feature preparation. Final live Neo4j integration checks passed, including circuit filters, race pit averages, historical cutoff, combined context, rookie and unknown race.

## Observed issues and remaining limitations

| Area | Evidence / issue | Handling | Remaining limitation |
|---|---|---|---|
| Pit stop interpretation | Hamilton 2021: 47 positive duration records; mean 214.7706 s, median 22.69 s, min 15.432 s, max 2048.376 s. Five longest durations exceed 1000 s. | Preserve all records; scope notes explain recorded durations are not stationary tire-change times. Race-average query uses positive durations. | Source alone cannot establish the cause of long records. Do not call them confirmed red-flag periods or delete them arbitrarily. |
| Points scope | The graph contains GP results, not sprint-result or official championship-standing tables. | Label sums as GP-result points; use original standings CSVs for model inputs. | Official standings may differ. |
| Team changes | 2020–21 query returned Renault→Alpine, Racing Point→Aston Martin, and Russell's temporary Mercedes appearance among seven recorded association differences. | Explicitly explain constructor IDs, rebranding and temporary appearances. | Cannot distinguish permanent transfers without further business rules and data. |
| DNF definition | Queries count `positionText = 'R'` (e.g. Mercedes 2021: 5). | Retain definition and disclose it. | DNS, DSQ, nonclassified and other statuses are not included as DNFs by this definition. |
| Qualifying versus grid | First qualifier is not necessarily the actual grid pole. | Scope note distinguishes qualifying from starting grid; separate grid gains query. | No universal treatment of sprint/penalty-related changes. |
| Grid gains | Positive improvements only, excluding zero/pit-lane grid and missing classified finish; alphabetical tie break. | Scope note added. | No positive gain produces no row; ties do not list every joint leader. |
| Missing records | Three regression cases returned no rows; rookie context returned zero career races and unavailable averages. | Return `is_empty`; validate unknown prediction-context IDs so an invalid race is not mistaken for a rookie. | No matching pit-stop record can mean missing coverage, not necessarily zero real stops. |
| Year filters | Old circuit templates used an upper cutoff only, ignoring supplied lower bound. | Add lower-bound filter, one-season and open-ended support; reject ranges for unsupported templates. | Live integration checks passed; arbitrary natural-language scope remains an integration concern. |
| Race-specific routing | Old routing could use season-average or global fastest pit-stop query for a named driver/race, or return the whole podium for a named driver's result. | Route driver/race requests to specific templates; add race-average duration field. Reject incompatible explicit race/season scope. | Natural-language coverage remains keyword-based; unsupported scopes should lead to clarification. |
| Invalid IDs and entity counts | Old paths could select the first of multiple constructors/circuits or accept malformed IDs. | Validate positive integer IDs, date ranges, conflicting race/season metadata, and entity counts where needed. | Valid-looking but nonexistent IDs in general QA may still return no rows; entity extractor should clarify them. |
| Partial comparisons | One of two requested entities may have no matching rows. | Add a scope warning for one-row driver/team comparisons. | No canonical missing-entity field exists in the shared schema; consumers must honor the scope note. |
| Follow-up queries | A short follow-up such as “And in 2020?” may lack the original metric keyword. | Retain explicit template-name override; test reuse with updated entities. | Member 4 must cache last successful template and Member 1 must resolve/inherit entities. Don't reuse old raceId for a changed year. |
| Keyword routing | A generic “Compare Hamilton and Bottas in 2020” retains teammate semantics from previous regression cases. | Use explicit requested metric or teammate wording where possible; validate inputs. | Ambiguous questions and compound requests need clarification or additional intent/template work. |
| Prediction inputs | MS1 expects eight features; missing standings cannot safely be inferred from GP point sums. | Reconstruct historical inputs, use round-one zero baseline, require original standings files for later rounds; add strict validation option. | Original standings CSVs are now included; full historical feature parity across all rows has not been established. |
| Model artifacts | Original fitted model, preprocessor and SHAP summary were found to be zero-byte placeholders. | Reproduce the original RF outside the app, export fitted artifacts and test live inference and explanations. | Original identity and course staff approval remain unconfirmed; metrics differ. See final prediction error analysis. |

## Prediction evaluation preparation

Seven historical cases completed live inference and SHAP/LIME: six 2022–2024 Bahrain season openers (test era), plus Hamilton at the 2019 German GP (validation era). Both predicted classes are represented. Five of six test-era cases and five of seven combined cases were correct. The later-round case exercises nonzero previous standings. These selected examples are functional tests, not an unbiased generalization estimate. See the final prediction evaluation report for numerical results and limitations.

Feature inputs use only race/team/grid identifiers, qualifying pace, demographics and lagged standings. The target finishing order is fetched by a separate evaluation function. Mutation tests verify that changing target-result points, finishing order, laps or status leaves inputs unchanged, and a synthetic standings test verifies that target/future standings values are excluded. Historical replay is not a future-race forecasting system: future grids and qualifying values must be provided when known or entered as explicitly hypothetical inputs.

## Team integration checklist

- Member 1: finish intent classifiers and route clarification/out-of-scope before `retrieve`. Verify current implementation in combined end-to-end tests; current teammate code was not independently inspected in this documentation update.
- Member 4: cache the last successful `RetrievalResult.template_name` and intent alongside resolved entities. On a genuine follow-up, call `retrieve(intent, updated_entities, template_name=last_template, question=...)`. For a different metric, select a new template. Incompatible scope should prompt clarification, not reuse stale parameters. Verify current app implementation during integration.
- Members 3 and 4: consume `RetrievalResult.rows`, `graph_data`, `is_empty`, and `scope_note`; do not invent a response to empty records. Use `PredictionBundle` class labels `Podium`/`Not Podium`. Empty explanation arrays mean no explanations were provided; do not display them as successful XAI.
- Member 2: standalone live inference and explanations completed on reproduced artifacts; retain provenance limitations and seek course staff approval. Assist with integrated turn-log evaluation.

## Reproduction commands (project root)

```bash
source .venv-ms3/bin/activate
python -m evaluation.eval_retrieval
python -m evaluation.eval_csv_validation
python -m evaluation.eval_member2_integration --live
python -m evaluation.eval_prediction_explanations --live
python -m evaluation.eval_error_analysis --live-gold
```

Standalone tests passed; they do not establish end-to-end application correctness. Dialogue fixtures remain pending with Members 1 and 4. Live gold rows were captured for 39 QA cases. Intent/entity/LLM error classification requires integrated turn logs; no unobserved failures are claimed.
