import json,csv
p='results/experiments/project_comparison.json'; d=json.load(open(p,encoding='utf-8')); print('days',d.get('days'),'seed',d.get('base_seed'),'rival',d.get('rival_enabled')); print('risk',d.get('risk_route_comparison')); 
for cfg,s in d['configurations'].items():
 print(cfg, 'ontime',s['on_time_rate']['count'],s['on_time_rate']['n'],s['on_time_rate']['rate'],s['on_time_rate']['low'],s['on_time_rate']['high'],'cost',s['total_route_cost']['mean'],s['total_route_cost']['low'],s['total_route_cost']['high'],'inter',s['rival_interceptions']['mean'],s['rival_interceptions']['low'],s['rival_interceptions']['high'])
e=json.load(open('results/experiments/llm_project_evaluation.json',encoding='utf-8')); print('llm eval avg',sum(c.get('response_time_seconds',0) for c in e['cases'])/len(e['cases']));
for c in e['cases'][:10]: print(c['id'],c['prompt'],c['expected_tools'],c['actual_tools'],c['actual_arguments'],c['passed'],c.get('response','')[:70])
with open('results/tables/project_daily_trials.csv',encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f));
print('sample day row', {k:rows[-1][k] for k in ['configuration','day','schedule_success','schedule_assignment','disruptions']})
