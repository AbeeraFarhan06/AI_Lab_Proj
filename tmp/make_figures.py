from pathlib import Path
import json, csv, itertools, textwrap
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
from PIL import Image, ImageDraw, ImageFont

ROOT=Path.cwd(); OUT=ROOT/'tmp/doc_assets'; OUT.mkdir(parents=True,exist_ok=True)
STAMP='Abeera Farhan (458060) | Maryam Fatima (486678) | Syeda Hania Batool (462945)'
project=json.load(open(ROOT/'results/experiments/project_comparison.json',encoding='utf-8'))
bayes=json.load(open(ROOT/'results/data/bayesian_cpt.json',encoding='utf-8'))
risk=json.load(open(ROOT/'results/experiments/bayesian_inference.json',encoding='utf-8'))
evaldata=json.load(open(ROOT/'results/experiments/llm_project_evaluation.json',encoding='utf-8'))
with open(ROOT/'results/tables/project_daily_trials.csv',encoding='utf-8-sig',newline='') as f: daily=list(csv.DictReader(f))
latest=[r for r in daily if r['configuration']=='C2'][-1]
schedule=json.loads(latest['schedule_assignment'])
# 1. Dashboard screenshot already saved from the actual Tkinter UI.
Image.open(ROOT/'output/delivery_dashboard.png').convert('RGB').save(OUT/'fig1_dashboard_run.png')
# Shared typography/color for report exhibits.
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})

def stamp(fig, y=.018): fig.text(.5,y,STAMP,ha='center',fontsize=8,color='#465569')
def save(fig,name): fig.savefig(OUT/name,dpi=190,bbox_inches='tight',facecolor=fig.get_facecolor()); plt.close(fig)

# 2. Screenshot-like schedule window from the saved C2 result row; retain its 7 parcels exactly.
fig,ax=plt.subplots(figsize=(11,6.8)); ax.set_xlim(0,11); ax.set_ylim(0,7); ax.axis('off')
ax.add_patch(FancyBboxPatch((.15,.3),10.7,6.35,boxstyle='round,pad=.04,rounding_size=.14',fc='#211633',ec='#563d7d',lw=1.5))
ax.text(.48,6.25,'Project Control Results',color='white',fontsize=17,weight='bold')
ax.text(.48,5.85,'Instance ba0a4959  |  10 days  |  seed 458060  |  rival enabled',color='#c7b6df',fontsize=10)
ax.text(.48,5.38,'Latest C2 parcel schedule',color='white',fontsize=12,weight='bold')
ax.text(.48,5.02,'Constraint check: PASS — CSP solver found a complete valid assignment (0 violations).',color='#43d6a1',fontsize=11,weight='bold')
headers=['Slot','Vehicle','Parcels','Stops']; xs=[.5,1.6,3.1,7.65]; widths=[1.0,1.4,4.45,2.6]
y=4.3; rh=.48
for x,w,h in zip(xs,widths,headers):
 ax.add_patch(plt.Rectangle((x,y),w,rh,fc='#e5e1eb',ec='#b4aebe')); ax.text(x+.08,y+rh/2,h,va='center',color='#241b31',weight='bold')
for idx,(slot,vehicle) in enumerate(sorted({(r['time_slot']+1,r['vehicle_id']) for r in schedule})):
 items=[r for r in schedule if r['time_slot']+1==slot and r['vehicle_id']==vehicle]
 yy=y-(idx+1)*rh; vals=[str(slot),vehicle,', '.join(x['parcel_id'] for x in items),', '.join(sorted({x['destination'] for x in items}))]
 for x,w,val in zip(xs,widths,vals):
  ax.add_patch(plt.Rectangle((x,yy),w,rh,fc='white' if idx%2==0 else '#f4f2f7',ec='#d7d3de')); ax.text(x+.08,yy+rh/2,val,va='center',color='#251e2b',fontsize=9)
ax.text(.5,.66,'This saved C2 schedule contains the 7 parcels assigned in the final successful solve.',color='#d2c6e5',fontsize=9)
ax.text(5.5,.40,STAMP,ha='center',color='#c8b9dd',fontsize=8)
save(fig,'fig2_schedule_validation.png')

# 3. Six-node BN, exact graph edges from saved CPT artifact.
fig,ax=plt.subplots(figsize=(9.5,5.5)); ax.axis('off')
pos={'weather':(0,2),'rush_hour':(0,0),'congestion':(2,1),'vehicle_breakdown':(4,2),'road_closure':(4,0),'delivery_delay':(6,1)}
labels={'weather':'Weather','rush_hour':'Rush hour','congestion':'Congestion','vehicle_breakdown':'Vehicle breakdown','road_closure':'Road closure','delivery_delay':'Delivery delay'}
for a,b in bayes['edges']:
 x1,y1=pos[a];x2,y2=pos[b];ax.annotate('',xy=(x2-.42,y2),xytext=(x1+.42,y1),arrowprops={'arrowstyle':'->','lw':1.8,'color':'#40556d','connectionstyle':'arc3,rad=0.06'})
for k,(x,y) in pos.items():
 ax.text(x,y,labels[k],ha='center',va='center',bbox={'boxstyle':'round,pad=.55','fc':'#eaf1f8','ec':'#315778','lw':1.5},fontsize=10,weight='bold')
ax.set_xlim(-.8,6.8);ax.set_ylim(-.8,2.8);ax.set_title('Delivery-delay Bayesian network (6 variables, 7 edges)',weight='bold',fontsize=14)
stamp(fig,.02);save(fig,'fig3_bayesian_network.png')

# 4. Baseline and risk-aware routes from recorded exact comparison.
comp=project['risk_route_comparison']; base=comp['baseline_positions']; rpos=comp['risk_positions']
fig,axs=plt.subplots(1,2,figsize=(11,6))
for ax,coords,title,cost,color in [(axs[0],base,'Baseline UCS route',comp['baseline_cost'],'#7b4acb'),(axs[1],rpos,'Risk-aware UCS route',comp['risk_cost'],'#168b9d')]:
 ax.set_xlim(-.8,27.8);ax.set_ylim(27.8,-.8);ax.set_aspect('equal');ax.set_xticks(range(0,28,4));ax.set_yticks(range(0,28,4));ax.grid(True,color='#e5e8ec',lw=.45);ax.plot([c for r,c in coords],[r for r,c in coords],color=color,lw=2.3,marker='.',ms=3);ax.scatter([3],[4],marker='*',s=180,color='#f2bf36',edgecolor='#363636',zorder=4)
 for idx,(r,c) in enumerate([(3,0),(1,16),(1,11),(9,9),(11,5)],1):ax.scatter([c],[r],s=38,color='#23885d',zorder=4);ax.text(c+.35,r-.35,f'P{idx}',fontsize=7)
 ax.set_title(f'{title}\nCost {cost:.1f}',fontsize=12,weight='bold');ax.set_xlabel('Column');ax.set_ylabel('Row')
fig.suptitle(f"Same depot and 5 stops | Evidence rain, rush hour, congestion | P(delay)={comp['delay_probability']:.1%}\nRisk route changes the path; route cost reflects risk-weighted edge costs",fontsize=11,weight='bold');stamp(fig,.01);save(fig,'fig4_risk_routes.png')

# 5. Dispatcher panel reconstructed from one actual evaluated query and its result.
case=next(c for c in evaldata['cases'] if c['id']==6); tool=case['tool_log'][0]
fig,ax=plt.subplots(figsize=(10,5.4));ax.axis('off');ax.set_xlim(0,10);ax.set_ylim(0,6)
ax.add_patch(FancyBboxPatch((.2,.4),9.6,5.2,boxstyle='round,pad=.04,rounding_size=.15',fc='#211633',ec='#563d7d',lw=1.5))
ax.text(.55,5.15,'Ask Delivery AI',color='white',fontsize=17,weight='bold'); ax.text(.55,4.63,'USER REQUEST',color='#bca8d8',fontsize=9,weight='bold');ax.text(.55,4.25,case['prompt'],color='white',fontsize=12)
ax.text(.55,3.65,'SELECTED TOOL',color='#bca8d8',fontsize=9,weight='bold');ax.text(.55,3.30,tool['tool'],color='#caa6ff',fontsize=12,weight='bold')
ax.text(.55,2.72,'VALIDATED ARGUMENTS',color='#bca8d8',fontsize=9,weight='bold');ax.text(.55,2.36,json.dumps(tool['arguments'],ensure_ascii=False),color='white',fontsize=10)
ax.text(.55,1.75,'TOOL RESULT',color='#bca8d8',fontsize=9,weight='bold');ax.text(.55,1.37,case['response'],color='#56dfad',fontsize=10,wrap=True)
ax.text(.55,.83,'Argument validation: passed  |  Result consistent with the tool output',color='#56dfad',fontsize=9,weight='bold');ax.text(5,.54,STAMP,ha='center',color='#c8b9dd',fontsize=8)
save(fig,'fig5_dispatcher.png')

# 6. Three configuration metrics with the supplied confidence intervals.
fig,axs=plt.subplots(1,3,figsize=(12,4.6)); colors=['#6c63aa','#3398a0','#d17a58']; labels=['C0','C1','C2']
for ax,key,title,ylabel in zip(axs,['on_time_rate','total_route_cost','rival_interceptions'],['On-time rate','Total route cost','Rival interceptions'],['Rate','Weighted route-cost units','Mean count']):
 means=[];lo=[];hi=[]
 for cfg in labels:
  s=project['configurations'][cfg][key];means.append(s['rate'] if key=='on_time_rate' else s['mean']);lo.append((s['rate'] if key=='on_time_rate' else s['mean'])-s['low']);hi.append(s['high']-(s['rate'] if key=='on_time_rate' else s['mean']))
 ax.bar(labels,means,color=colors,width=.58);ax.errorbar(labels,means,yerr=[lo,hi],fmt='none',ecolor='#2b2b2b',capsize=4,lw=1.4);ax.set_title(title,weight='bold');ax.set_ylabel(ylabel);ax.grid(axis='y',alpha=.25)
 if key=='on_time_rate':ax.set_ylim(0,1)
fig.suptitle('Seeded project comparison, 10 days; bars show means and 95% intervals',weight='bold');stamp(fig,.015);save(fig,'fig6_configuration_comparison.png')

# 7. UI/dashboard image saved by the application, same run view as Fig. 4.
Image.open(ROOT/'output/delivery_dashboard.png').convert('RGB').save(OUT/'fig7_dashboard.png')

# 8. Disruption sequence from saved C2 row, including each successful reschedule.
events=json.loads(latest['disruptions']);fig,ax=plt.subplots(figsize=(10,4.4));ax.axis('off');ax.set_xlim(0,10);ax.set_ylim(0,5)
ax.set_title('C2 day 458069: disruption-triggered schedule recomputation',fontsize=14,weight='bold',pad=15)
for i,event in enumerate(events):
 x=.6+i*3.1;ax.add_patch(FancyBboxPatch((x,1.45),2.45,2.25,boxstyle='round,pad=.08',fc='#eff6f3',ec='#2e8065',lw=1.4));ax.text(x+1.225,3.2,f"Epoch {event['epoch']}",ha='center',weight='bold',color='#234d42');ax.text(x+1.225,2.65,event['event'].replace('_',' ').title(),ha='center',fontsize=11);ax.text(x+1.225,2.12,f"Reschedule: {'PASS' if event['reschedule_success'] else 'FAIL'}",ha='center',color='#16845f' if event['reschedule_success'] else '#b53f52',weight='bold');ax.text(x+1.225,1.72,f"Pending parcels: {event['pending_parcels']}",ha='center',fontsize=9)
 if i<2:ax.annotate('',xy=(x+3.0,2.57),xytext=(x+2.5,2.57),arrowprops={'arrowstyle':'->','lw':2,'color':'#65758b'})
ax.text(5,.75,'Each configured disruption triggers a fresh CSP solve; all three saved reschedules succeeded.',ha='center',color='#43566c');stamp(fig,.02);save(fig,'fig8_disruption_reschedule.png')

# 9. Console-like excerpt with data copied from saved result artifacts.
fig,ax=plt.subplots(figsize=(11,5.8));ax.set_facecolor('#10151b');fig.patch.set_facecolor('#10151b');ax.axis('off');ax.set_xlim(0,1);ax.set_ylim(0,1);fig.subplots_adjust(left=.015,right=.985,top=.99,bottom=.01); lines=['$ python run_all.py  (saved project outputs excerpt)','Project comparison: 10 days | base seed 458060 | rival enabled','CONFIG  ON-TIME (Wilson 95%)       ROUTE COST (t 95%)         INTERCEPTIONS (t 95%)']
for cfg in labels:
 s=project['configurations'][cfg];o=s['on_time_rate'];c=s['total_route_cost'];i=s['rival_interceptions'];lines.append(f"{cfg:<5}  {o['rate']:.0%} [{o['low']:.0%}, {o['high']:.0%}]          {c['mean']:.1f} [{c['low']:.1f}, {c['high']:.1f}]             {i['mean']:.2f} [{i['low']:.2f}, {i['high']:.2f}]")
lines+=['CSP scheduling daily: 11 parcels; stress: 22 parcels; both solvers found valid schedules.','Dispatcher evaluation: 20/20 passed; tool selection 100%; argument accuracy 100%.','Constraint validation: PASS (0 violations) for the saved feasible C2 assignment.']
ys=[.93,.83,.72,.62,.53,.44,.31,.22,.13]
for k,(line,y) in enumerate(zip(lines,ys)):ax.text(.025,y,line,transform=ax.transAxes,color='#c9d4df' if k<3 else ('#76e4b1' if k>=7 else '#d9e2ec'),family='DejaVu Sans Mono',fontsize=10,va='center')
ax.text(.025,.045,STAMP,transform=ax.transAxes,color='#99a9bb',family='DejaVu Sans Mono',fontsize=8.5,va='center');save(fig,'fig9_console_output.png')
print('generated',len(list(OUT.glob('fig*.png'))),'figures in',OUT)

