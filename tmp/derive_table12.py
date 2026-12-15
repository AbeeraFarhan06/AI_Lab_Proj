import json,itertools
c=json.load(open('results/data/bayesian_cpt.json',encoding='utf8'))['cpts']
def p(node,parents): return c[node]['|'.join(str(int(x)) for x in parents)]['P(true)'] if parents else c[node]['']['P(true)']
for w,r in itertools.product((False,True),repeat=2):
 pc=p('congestion',(w,r)); total=0
 for con,bk,cl in itertools.product((False,True),repeat=3):
  pr=(pc if con else 1-pc)*(p('vehicle_breakdown',()) if bk else 1-p('vehicle_breakdown',()))*(p('road_closure',()) if cl else 1-p('road_closure',()))
  total+=pr*p('delivery_delay',(w,r,con,bk,cl))
 print(int(w),int(r),pc,total)
