import csv,json
for f in ['results/tables/project_daily_trials.csv','results/tables/project_scheduling_trials.csv']:
 with open(f,encoding='utf-8-sig',newline='') as h:
  r=list(csv.DictReader(h)); print(f,len(r)); print(r[-1])
with open('results/experiments/llm_project_evaluation.json',encoding='utf-8') as h:
 d=json.load(h)
 for c in d['cases'][:20]: print(c)
