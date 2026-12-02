"""Summarize observed prediction failures; optionally collect live QA gold rows.
Dialogue fixtures require the integrated application; never count unrun cases as passes.
"""
import argparse
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent

def prediction_report():
    rows = json.loads((ROOT / 'prediction_evaluation_results.json').read_text())
    groups = {'all': rows, 'test-era': [r for r in rows if int(r['race'][:4]) >= 2022],
              'validation-era': [r for r in rows if 2019 <= int(r['race'][:4]) <= 2021]}
    report = {}
    for name, cases in groups.items():
        if not cases: continue
        matrix = Counter((r['actual_class'], r['predicted_class']) for r in cases)
        report[name] = dict(total=len(cases), correct=sum(r['correct'] for r in cases),
            tp=matrix[1,1], tn=matrix[0,0], fp=matrix[0,1], fn=matrix[1,0],
            max_abs_shap_residual=max(abs(r['shap_residual']) for r in cases),
            cases=[dict(id=r['id'], correct=r['correct'], lime_r2=r['lime_r2'],
                        lime_probability_error=abs(r['probability']-r['lime_local_probability'])) for r in cases])
    return report

def live_gold():
    from shared.intents import Intent
    from shared.schemas import ExtractedEntities, YearRange
    from retrieval.retriever import retrieve
    cases = json.loads((ROOT / 'test_sets/qa_test_set.json').read_text())
    records = []
    for c in cases:
        entities = dict(c['entities'])
        if entities.get('year_range'): entities['year_range'] = YearRange(**entities['year_range'])
        result = retrieve(Intent(c['intent']), ExtractedEntities(**entities), template_name=c['expected_template'])
        records.append(dict(id=c['id'], question=c['question'], intent=c['intent'], entities=c['entities'],
                            template=result.template_name, cypher=result.cypher, params=result.params,
                            rows=result.rows, is_empty=result.is_empty, scope_note=result.scope_note))
    (ROOT / 'qa_live_gold.json').write_text(json.dumps(records, indent=2, default=str))
    return len(records)

def main():
    p = argparse.ArgumentParser(); p.add_argument('--live-gold', action='store_true'); args=p.parse_args()
    report=prediction_report(); print(json.dumps(report, indent=2))
    print('Dialogue fixtures: pending end-to-end execution with Members 1 and 4.')
    print('Intent/entity/LLM error classification requires integrated turn logs; no unobserved failures invented.')
    if args.live_gold: print(f'Live gold rows captured for {live_gold()} QA cases.')

if __name__ == '__main__': main()
