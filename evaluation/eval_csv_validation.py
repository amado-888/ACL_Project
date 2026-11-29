"""Independent QA reference calculation from MS2 CSVs; no Neo4j imports."""
import argparse, json, math
from pathlib import Path
import pandas as pd

def validate(root, cases_path):
    def load(name):
        return pd.read_csv(root / (name + '.csv'), na_values=[r'\N'])
    races, drivers, teams, circuits, statuses = map(load, ['races','drivers','constructors','circuits','status'])
    drivers['Driver'] = drivers.forename + ' ' + drivers.surname
    names = drivers.set_index('driverId').Driver.to_dict()
    team_names = teams.set_index('constructorId').name.to_dict()
    r = load('results').merge(races[['raceId','year','circuitId','name']], on='raceId',validate='many_to_one').merge(statuses,on='statusId',validate='many_to_one')
    r['Driver'] = r.driverId.map(names); r['Constructor'] = r.constructorId.map(team_names)
    p = load('pit_stops').merge(races[['raceId','year']],on='raceId',validate='many_to_one'); p['Driver']=p.driverId.map(names)
    q = load('qualifying').merge(races[['raceId','year']],on='raceId',validate='many_to_one'); q['Driver']=q.driverId.map(names)
    def answer(case):
        e=case['entities']; t=case['expected_template']; ds=[x['driverId'] for x in e.get('drivers',[])]; cs=[x['constructorId'] for x in e.get('constructors',[])]; ci=[x['circuitId'] for x in e.get('circuits',[])]; year=e.get('season'); rid=(e.get('race') or {}).get('raceId'); yr=e.get('year_range',{})
        def subset(df):
            if ds: df=df[df.driverId.isin(ds)]
            if cs: df=df[df.constructorId.isin(cs)]
            if year is not None: df=df[df.year==year]
            if rid is not None: df=df[df.raceId==rid]
            return df
        a=subset(r); b=subset(p) if not cs else p; z=subset(q) if not cs else q
        def stats(g): return dict(Points=float(g.points.sum()),Wins=int(g.position.eq(1).sum()),Podiums=int(g.position.isin([1,2,3]).sum()))
        if t in ['driver_season_summary','driver_season_podiums','constructor_season_points','constructor_season_wins','constructor_season_podiums']:
            return [stats(a)] if len(a) else []
        if t in ['driver_wins_at_circuit','driver_average_finish_at_circuit']:
            a=a[(a.circuitId==ci[0]) & (a.year<=yr['end'])];
            if t.endswith('average_finish_at_circuit'): a=a[a.position.notna()]
            if a.empty:return []
            return [dict(Driver=names[ds[0]],Circuit=circuits.set_index('circuitId').loc[ci[0],'name'],Entries=len(a),Classified_Entries=len(a),Average_Finish=round(a.position.mean(),2),**stats(a))]
        if t=='constructor_reliability':
            a=a[a.year.between(yr['start'],yr['end'])]; return [dict(Reliability=float((a.status.eq('Finished')|a.status.str.startswith('+')).mean()))] if len(a) else []
        if t=='teammate_comparison':
            if yr.get('start') is not None:a=a[a.year>=yr['start']]
            if yr.get('end') is not None:a=a[a.year<=yr['end']]
            j=a[a.driverId==ds[0]].merge(a[a.driverId==ds[1]],on=['raceId','constructorId'],suffixes=('_1','_2'))
            return [dict(Shared_Races=g.raceId.nunique(),Driver1_Ahead=int((g.positionOrder_1<g.positionOrder_2).sum()),Driver2_Ahead=int((g.positionOrder_2<g.positionOrder_1).sum())) for _,g in j.groupby('constructorId')]
        if t in ['constructor_comparison','driver_season_comparison','season_points_leader','season_wins_leader','season_constructor_points_leader']:
            key='Constructor' if t in ['constructor_comparison','season_constructor_points_leader'] else 'Driver'; rows=[{key:k,**stats(g)} for k,g in a.groupby(key)]; metric='Wins' if t=='season_wins_leader' else 'Points'; rows.sort(key=lambda x:(-x[metric],x[key]));return rows[:1] if t.startswith('season_') else rows
        if t=='driver_race_comparison' or t=='driver_race_result': return [dict(Driver=x.Driver,Finishing_Position=x.position,Points=x.points) for x in a.sort_values('positionOrder').itertuples()]
        if t=='race_podium': return [dict(Position=x.position,Driver=x.Driver) for x in a[a.position.isin([1,2,3])].sort_values('position').itertuples()]
        if t in ['circuit_location','race_venue']:
            if t=='race_venue': ci=races.loc[races.raceId==rid,'circuitId'].tolist()
            return [dict(Circuit=x.name,Location=x.location,Country=x.country) for x in circuits[circuits.circuitId.isin(ci)].itertuples()]
        if t=='race_grid_gains':
            a=a[(a.grid>0)&a.position.notna()&(a.grid>a.position)].copy();a['gain']=a.grid-a.position;return [dict(Driver=x.Driver,Positions_Gained=x.gain) for x in a.sort_values(['gain','Driver'],ascending=[False,True]).head(1).itertuples()]
        if t=='driver_pole_positions':return [dict(Poles=int(z.position.eq(1).sum()))] if len(z) else []
        if t in ['race_qualifying_top_three','driver_race_qualifying']:
            if t=='race_qualifying_top_three': z=z[z.position.isin([1,2,3])]
            return [dict(Driver=x.Driver,Qualifying_Position=x.position) for x in z.sort_values('position').itertuples()]
        if t=='fastest_pit_stop':return [dict(Driver=x.Driver,Milliseconds=x.milliseconds) for x in b[b.milliseconds>0].sort_values('milliseconds').head(1).itertuples()]
        if t in ['driver_average_pit_stop','driver_season_pit_stops','driver_race_pit_stops']:
            if t!='driver_race_pit_stops':b=b[b.milliseconds>0]
            return [dict(Total_Pit_Stops=len(b),Average_Duration_Seconds=round(b.milliseconds.mean()/1000,2),Fastest_Stop_Seconds=b.milliseconds.min()/1000,Longest_Stop_Seconds=b.milliseconds.max()/1000)] if len(b) else []
        if t in ['driver_dnfs','constructor_dnfs']:return [dict(DNFs=int(a.positionText.eq('R').sum()),Total_Entries=len(a))] if len(a) else []
        if t in ['driver_retirement_reasons','constructor_retirement_reasons']:return [dict(Reason=k,Occurrences=len(g)) for k,g in a[a.positionText.eq('R')].groupby('status')]
        if t=='driver_constructor_changes':
            j=r[r.year==yr['start']][['Driver','Constructor']].drop_duplicates().merge(r[r.year==yr['end']][['Driver','Constructor']].drop_duplicates(),on='Driver',suffixes=('_old','_new'));return [dict(Driver=x.Driver,Previous_Constructor=x.Constructor_old,New_Constructor=x.Constructor_new) for x in j[j.Constructor_old!=j.Constructor_new].itertuples()]
        raise ValueError(t)
    def match(row,expected):
        return all(k in row and (math.isclose(float(row[k]),v,rel_tol=1e-6,abs_tol=1e-9) if isinstance(v,(int,float)) else row[k]==v) for k,v in expected.items())
    cases=json.loads(cases_path.read_text()); results=[]
    for c in cases:
        try:
            rows=answer(c); expected=c.get('expected'); ok=not rows if c.get('expected_empty') else bool(rows) and (all(any(match(row,x) for row in rows) for x in expected) and len(rows)==len(expected) if isinstance(expected,list) else any(match(row,expected) for row in rows)); print(f"{'PASS' if ok else 'FAIL'} {c['id']}");
            if not ok:print(' Expected:',expected,'\n Actual:',rows)
            results.append(ok)
        except Exception as ex:print('ERROR',c['id'],ex);results.append(False)
    print(f'CSV validation: {sum(results)}/{len(results)} passed')
    h=p[(p.driverId==1)&(p.year==2021)&(p.milliseconds>0)].copy();print('Hamilton 2021 recorded pit durations (seconds):', (h.milliseconds/1000).describe().to_dict()); print(h.nlargest(5,'milliseconds')[['raceId','lap','stop','milliseconds']].to_string(index=False))
    return all(results)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--data',type=Path,default=Path('.'));parser.add_argument('--cases',type=Path,default=Path('evaluation/test_sets/qa_test_set.json'));args=parser.parse_args();raise SystemExit(0 if validate(args.data,args.cases) else 1)
