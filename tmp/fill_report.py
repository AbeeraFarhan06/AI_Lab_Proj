from pathlib import Path
import zipfile, xml.etree.ElementTree as ET, json, csv, re, shutil, itertools, io
from PIL import Image
from copy import deepcopy

ROOT=Path.cwd(); src=ROOT/'tmp/Project_Smart_City_Delivery_Control_Tower_Report.docx'; dst=ROOT/'Project_Smart_City_Delivery_Control_Tower_Report_final.docx'; assets=ROOT/'tmp/doc_assets'
W='http://schemas.openxmlformats.org/wordprocessingml/2006/main'; R='http://schemas.openxmlformats.org/officeDocument/2006/relationships'; A='http://schemas.openxmlformats.org/drawingml/2006/main'; WP='http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing'; PIC='http://schemas.openxmlformats.org/drawingml/2006/picture'; PR='http://schemas.openxmlformats.org/package/2006/relationships'; CT='http://schemas.openxmlformats.org/package/2006/content-types'; MC='http://schemas.openxmlformats.org/markup-compatibility/2006'
qn=lambda ns,tag:f'{{{ns}}}{tag}'
def txt(el): return ''.join(t.text or '' for t in el.findall('.//'+qn(W,'t')))
def set_text(el,text):
    text=str(text)
    # Retain the first paragraph/run formatting while replacing cell/paragraph copy.
    p=el if el.tag==qn(W,'p') else next(iter(el.findall('.//'+qn(W,'p'))),None)
    if p is None: p=ET.SubElement(el,qn(W,'p'))
    for child in list(p):
        if child.tag!=qn(W,'pPr'): p.remove(child)
    run=ET.SubElement(p,qn(W,'r')); t=ET.SubElement(run,qn(W,'t')); t.text=str(text)
    if text.startswith(' ') or text.endswith(' '): t.set('{http://www.w3.org/XML/1998/namespace}space','preserve')
    for extra in list(el.findall('.//'+qn(W,'p'))):
        if extra is not p:
            parent=next((x for x in el.iter() if extra in list(x)),None)
            if parent is not None: parent.remove(extra)
def cells(tbl): return [[txt(c) for c in row.findall('./'+qn(W,'tc'))] for row in tbl.findall('./'+qn(W,'tr'))]
with zipfile.ZipFile(src,'r') as z:
    parts={n:z.read(n) for n in z.namelist()}
for _, (prefix, uri) in ET.iterparse(io.BytesIO(parts['word/document.xml']), events=('start-ns',)):
    ET.register_namespace(prefix, uri)
root=ET.fromstring(parts['word/document.xml']); body=root.find('.//'+qn(W,'body')); tables=root.findall('.//'+qn(W,'tbl')); assert len(tables)==21,len(tables)
# ElementTree drops unused namespace declarations; trim Word's ignorable-prefix list to declarations retained in the XML.
root.set(qn(MC,'Ignorable'),'w14 wp14')
# Fill example CPT table (document table 12).
t12=tables[11]; vals=[['False','False','0.0758','0.8247'],['False','True','0.5056','0.9816'],['True','False','0.2883','0.9849'],['True','True','0.6885','0.9754']]
for row,data in zip(t12.findall('./'+qn(W,'tr'))[1:],vals):
    for c,v in zip(row.findall('./'+qn(W,'tc')),data): set_text(c,v)
# Exact vs rejection sampling table.
t13=tables[12]; table13=[['Q1: P(delay | rain, rush)','0.9754','1,000','0.9639','83'],['Q1: P(delay | rain, rush)','0.9754','100,000','0.9763','9,079'],['Q2: P(delay | congestion)','0.9826','1,000','0.9799','299'],['Q2: P(delay | congestion)','0.9826','100,000','0.9822','27,863'],['Q3: P(breakdown | delay, rain, rush, congestion)','0.0290','1,000 / 100,000','0.0980 / 0.0305','51 / 6,132']]
for row,data in zip(t13.findall('./'+qn(W,'tr'))[1:],table13):
    for c,v in zip(row.findall('./'+qn(W,'tc')),data): set_text(c,v)
# First ten saved natural-language benchmark cases, using measured tool/argument data.
evaldata=json.load(open(ROOT/'results/experiments/llm_project_evaluation.json',encoding='utf-8'))
t15=tables[14]
for row,case in zip(t15.findall('./'+qn(W,'tr'))[1:],evaldata['cases'][:10]):
    tool=case['actual_tools'][0] if case.get('actual_tools') else 'none'; args=json.dumps(case.get('actual_arguments',{}),separators=(',',':'))
    result=case.get('response','').replace('\n',' ')
    outcome=('PASS; ' if case.get('passed') else 'FAIL; ')+args+'; '+result
    data=[case['id'],case['prompt'],case['expected_tools'][0],tool,outcome]
    for c,v in zip(row.findall('./'+qn(W,'tc')),data): set_text(c,v)
# Configuration data with correct interval methods.
project=json.load(open(ROOT/'results/experiments/project_comparison.json',encoding='utf-8'))
bayes=json.load(open(ROOT/'results/data/bayesian_cpt.json',encoding='utf-8'))
t17=tables[16]
for row,cfg in zip(t17.findall('./'+qn(W,'tr'))[1:],['C0','C1','C2']):
    s=project['configurations'][cfg]; o=s['on_time_rate']; c=s['total_route_cost']; i=s['rival_interceptions']
    data=[cfg,f"{o['rate']:.0%} [{o['low']:.0%}, {o['high']:.0%}]",f"{c['mean']:.1f} [{c['low']:.1f}, {c['high']:.1f}]",f"{i['mean']:.2f} [{i['low']:.2f}, {i['high']:.2f}]"]
    for cell,val in zip(row.findall('./'+qn(W,'tc')),data): set_text(cell,val)
# Replace empty mathematical definitions in constraint table with implemented checks.
t8=tables[7]
constraint_text={1:'earliest_i ≤ slot_i ≤ latest_i',2:'class_i ∈ compatible_classes(vehicle_i)',3:'weight_i ≤ vehicle_capacity; Σ weight(parcel) for each (vehicle, slot) ≤ capacity',5:'Number of distinct vehicles departing in a slot ≤ charging_bays B',6:'For each vehicle-slot trip, fragile and hazmat parcels are kept separate.'}
for idx,value in constraint_text.items():
    row=t8.findall('./'+qn(W,'tr'))[idx]
    cells0=row.findall('./'+qn(W,'tc'))
    if len(cells0)>1 and not txt(cells0[1]).strip(): set_text(cells0[1],value)
    elif len(cells0)>1 and idx==6: set_text(cells0[1],value)
# Replace unambiguous author prompts and stale draft prose with repository-backed results.
replacements={
 '[ADD one-line headline result for Tasks 2–4 from the final runs]':'Across ten seeded days, C1 and C2 each produced feasible schedules on all 10 days, while C0 had the highest on-time rate (2/10); C2 had the highest mean route cost and interception count.',
 '[COMMAND: type config\\project_settings.json]':'The generated settings are summarized in Table 1 and stored in config/project_settings.json.',
 'ties broken by degree [confirm]':'ties broken by parcel ID for deterministic selection',
 '[confirm edges against your drawn graph]':'The fitted graph has edges Weather→Congestion, RushHour→Congestion, and Weather, RushHour, Congestion, VehicleBreakdown, and RoadClosure→DeliveryDelay.',
 '[N ≥ 2,000]':'2,000',
 '[state smoothing, if used]':'symmetric Laplace add-one smoothing (α = 1)',
 '[fill with your measured values]':'The exact posterior for vehicle breakdown given delay, rain, rush hour, and congestion was 2.90%; observing a road closure reduced it to 2.22%, showing explaining away in this fitted model.',
 '[value]':'0.53',
 '[list events]':'power outage, weather change, and vehicle breakdown',
 '[Add the mean response time and tool-selection / argument accuracy from your final project run]':'On the 20-case held-out project benchmark, mean response time was 19.31 s; tool selection, argument accuracy, execution rate, and result consistency were each 100% (20/20).',
 '[Findings: which configuration is best on each metric, whether the intervals overlap, and the trade-off between a higher route cost and fewer delays or interceptions under C2.]':'On these ten seeded days, C0 had the highest on-time rate (20%) and lowest route cost (407.5), while C1 and C2 each had 0% on-time. C0 also had the fewest mean interceptions (0.60), compared with 1.20 for C1 and 1.70 for C2. Wilson intervals for on-time and t intervals for interceptions overlap across configurations; route-cost intervals do not overlap. C2 therefore shows no measured delay or interception benefit in this run to offset its higher route cost (2,539.1). The small sample makes these estimates uncertain.',
 '[Adapt the module list to your repository]':'Implementation modules in this repository include src/search.py, src/game_search.py, src/rival.py, src/scheduling.py, src/city_scheduler.py, src/bayesian_network.py, src/project_control.py, src/llm/dispatcher.py, and src/ui.py.',
 '[ADD final one-sentence conclusion about C0 vs C1 vs C2 once results are filled in]':'For this 10-day seeded comparison, C0 performed best on on-time rate, route cost, and interceptions; the added scheduling and risk-aware layers produced feasible schedules but did not improve the measured delivery outcomes.',
}
# Also revise passages that still describe the dispatcher test as a ten-case overall evaluation.
for p in root.findall('.//'+qn(W,'p')):
    original=txt(p)
    new=original
    for old,value in replacements.items(): new=new.replace(old,value)
    if new!=original: set_text(p,new)
    elif original.startswith('Failure analysis.'):
        set_text(p,'Failure analysis. All 10 displayed cases passed the saved benchmark checks: the selected tool and arguments matched expectations, each tool executed successfully, and its response was consistent with the returned result. The larger 20-case evaluation also had no measured failures. These are designed in-scope prompts; the benchmark does not test adversarial or ambiguous requests.')
# Main text amendments for values known to conflict with the evidence.
for p in root.findall('.//'+qn(W,'p')):
    s=txt(p)
    if s.startswith('[Paste all CPTs in full here'):
        set_text(p,'Appendix A lists the fitted CPTs for all six variables. The recorded exact result P(delay | congestion = true) was 0.9826; this is a simulator estimate from the fitted network, not a universal traffic probability.')
    elif s.startswith('The network has six nodes:'):
        set_text(p,'The network has six nodes: Weather, RushHour, Congestion, VehicleBreakdown, RoadClosure, and DeliveryDelay. Congestion depends on Weather and RushHour; DeliveryDelay depends on Weather, RushHour, Congestion, VehicleBreakdown, and RoadClosure. The fitted CPTs were estimated from 2,000 simulator episodes with symmetric Laplace add-one smoothing (α = 1).')
    elif s.startswith('Q3 shows explaining away:'):
        set_text(p,'Q3 tests explaining away in the fitted network. Given delay, rain, rush hour, and congestion, the posterior probability of vehicle breakdown is 2.90%; additionally observing road closure reduces it to 2.22%. Rejection sampling draws from the joint model and rejects assignments that contradict evidence. For the Q3 1,000-draw estimate, only 51 samples were accepted, so the 9.80% estimate is noisy; at 100,000 draws, 6,132 were accepted and the estimate was 3.05%, closer to the exact 2.90%.')
    elif s.startswith('Three configurations were run for'):
        set_text(p,'Three configurations were run for 10 seeded days with identical seeds: C0 (planner only), C1 (C0 with CSP scheduling) and C2 (C1 with risk-aware costs). Table 11 reports rates with 95% Wilson intervals and means with 95% Student t intervals.')
    elif s.startswith('The Tkinter dashboard shows'):
        set_text(p,'The Tkinter dashboard shows the map, planned and executed routes, rival, and current run. Project Control Results provides the saved C0/C1/C2 metrics, risk query, parcel schedule, constraint result, and team stamp. Run python -m src.ui to open the dashboard; python -m src.demo runs one episode; python run_all.py regenerates the experiment outputs and figures. Saved results and every exhibit identify the project team.')
    elif s.startswith('At the instance slip of 0.22'):
        set_text(p,s.replace('all 9 wins delivered every parcel.','all 9 wins delivered every parcel.'))
# Add a brief result interpretation to the configuration comparison area when the existing prompt is gone.
# Insert all six fitted CPTs in an appendix as an editable Word table.
sect=body.find(qn(W,'sectPr'))
heading=ET.Element(qn(W,'p')); ppr=ET.SubElement(heading,qn(W,'pPr')); style=ET.SubElement(ppr,qn(W,'pStyle')); style.set(qn(W,'val'),'Heading1'); run=ET.SubElement(heading,qn(W,'r')); t=ET.SubElement(run,qn(W,'t'));t.text='Appendix A. Full fitted Bayesian CPTs'
para=ET.Element(qn(W,'p')); run=ET.SubElement(para,qn(W,'r')); t=ET.SubElement(run,qn(W,'t'));t.text='Probabilities are empirical conditional estimates with symmetric Laplace add-one smoothing (α = 1), based on 2,000 simulator episodes. Parent configurations follow the parent order shown in the model.'
full=ET.Element(qn(W,'tbl'))
# table properties and grid widths based on existing example table.
tblpr=deepcopy(tables[11].find(qn(W,'tblPr'))); full.append(tblpr)
cols=['Variable','Parent configuration','P(false)','P(true)','Counts (false, true)']
grid=ET.SubElement(full,qn(W,'tblGrid'))
for width in ['1800','3000','1200','1200','2160']:
 gc=ET.SubElement(grid,qn(W,'gridCol'));gc.set(qn(W,'w'),width)
def add_row(values,header=False):
    tr=ET.SubElement(full,qn(W,'tr'))
    for val in values:
        tc=ET.SubElement(tr,qn(W,'tc')); tcpr=ET.SubElement(tc,qn(W,'tcPr')); w=ET.SubElement(tcpr,qn(W,'tcW'));w.set(qn(W,'w'),'1800');w.set(qn(W,'type'),'dxa')
        p=ET.SubElement(tc,qn(W,'p'));r=ET.SubElement(p,qn(W,'r'))
        if header:
            rp=ET.SubElement(r,qn(W,'rPr'));b=ET.SubElement(rp,qn(W,'b'))
        tx=ET.SubElement(r,qn(W,'t'));tx.text=str(val)
add_row(cols,True)
parents=bayes['parents']; cpts=bayes['cpts'];
for node in bayes['variables']:
    pars=parents[node]
    configs=list(itertools.product((False,True),repeat=len(pars))) if pars else [()]
    for config in configs:
        key='|'.join(str(int(v)) for v in config)
        entry=cpts[node][key] if key else cpts[node]['']
        config_text=', '.join(f'{name}={str(value).lower()}' for name,value in zip(pars,config)) or 'none'
        counts=entry.get('counts',[])
        add_row([node,config_text,f"{entry['P(false)']:.6f}",f"{entry['P(true)']:.6f}",f"({counts[0]}, {counts[1]})" if counts else 'not available'])
if sect is not None:
    body.insert(list(body).index(sect),heading); body.insert(list(body).index(sect),para);body.insert(list(body).index(sect),full)
else: body.extend([heading,para,full])
# Insert exhibit images in the nine report placeholder tables.
rels=ET.fromstring(parts['word/_rels/document.xml.rels']); existing=[int(x.attrib['Id'][3:]) for x in rels if x.attrib.get('Id','').startswith('rId') and x.attrib['Id'][3:].isdigit()]; nextid=max(existing+[0])+1
ct=ET.fromstring(parts['[Content_Types].xml']);
if not any(x.tag==qn(CT,'Default') and x.attrib.get('Extension')=='png' for x in ct):
    el=ET.SubElement(ct,qn(CT,'Default'));el.set('Extension','png');el.set('ContentType','image/png')
image_map={7:'fig1_dashboard_run.png',10:'fig2_schedule_validation.png',11:'fig3_bayesian_network.png',14:'fig4_risk_routes.png',16:'fig5_dispatcher.png',18:'fig6_configuration_comparison.png',19:'fig7_dashboard.png',20:'fig8_disruption_reschedule.png',21:'fig9_console_output.png'}
for table_no,filename in image_map.items():
    path=assets/filename; image=Image.open(path); iw,ih=image.size; cx=5_900_000; cy=int(cx*ih/iw); rid=f'rId{nextid}';nextid+=1
    target=f'media/{filename}'; parts['word/'+target]=path.read_bytes()
    rel=ET.SubElement(rels,qn(PR,'Relationship')); rel.set('Id',rid);rel.set('Type','http://schemas.openxmlformats.org/officeDocument/2006/relationships/image');rel.set('Target',target)
    tbl=tables[table_no-1]; allcells=tbl.findall('.//'+qn(W,'tc'))
    if not allcells: continue
    tc=allcells[0]
    for child in list(tc):
        if child.tag!=qn(W,'tcPr'):tc.remove(child)
    p=ET.SubElement(tc,qn(W,'p')); ppr=ET.SubElement(p,qn(W,'pPr')); jc=ET.SubElement(ppr,qn(W,'jc'));jc.set(qn(W,'val'),'center')
    drawing=ET.SubElement(p,qn(W,'drawing')); inline=ET.SubElement(drawing,qn(WP,'inline'),{'distT':'0','distB':'0','distL':'0','distR':'0'})
    extent=ET.SubElement(inline,qn(WP,'extent'),{'cx':str(cx),'cy':str(cy)});docpr=ET.SubElement(inline,qn(WP,'docPr'),{'id':str(100+table_no),'name':filename,'descr':filename.replace('_',' ')})
    frame=ET.SubElement(inline,qn(WP,'cNvGraphicFramePr'));ET.SubElement(frame,qn(A,'graphicFrameLocks'),{'noChangeAspect':'1'})
    graphic=ET.SubElement(inline,qn(A,'graphic')); gd=ET.SubElement(graphic,qn(A,'graphicData'),{'uri':PIC}); pic=ET.SubElement(gd,qn(PIC,'pic'))
    nv=ET.SubElement(pic,qn(PIC,'nvPicPr'));ET.SubElement(nv,qn(PIC,'cNvPr'),{'id':str(100+table_no),'name':filename});ET.SubElement(nv,qn(PIC,'cNvPicPr'))
    fill=ET.SubElement(pic,qn(PIC,'blipFill'));ET.SubElement(fill,qn(A,'blip'),{qn(R,'embed'):rid});stretch=ET.SubElement(fill,qn(A,'stretch'));ET.SubElement(stretch,qn(A,'fillRect'))
    sp=ET.SubElement(pic,qn(PIC,'spPr'));xfrm=ET.SubElement(sp,qn(A,'xfrm'));ET.SubElement(xfrm,qn(A,'off'),{'x':'0','y':'0'});ET.SubElement(xfrm,qn(A,'ext'),{'cx':str(cx),'cy':str(cy)});geom=ET.SubElement(sp,qn(A,'prstGeom'),{'prst':'rect'});ET.SubElement(geom,qn(A,'avLst'))
# Update figure captions to explain composite/data reconstruction where appropriate.
for p in root.findall('.//'+qn(W,'p')):
    s=txt(p)
    if s.startswith('Fig. 4.'): set_text(p,'Fig. 4. Dashboard route replay showing the planned and travelled paths, rival, current run statistics, and team identification.')
    elif s.startswith('Fig. 5.'): set_text(p,'Fig. 5. Saved C2 schedule and solver feasibility result, reproduced from the project result file.')
    elif s.startswith('Fig. 6.'): set_text(p,'Fig. 6. Fitted Bayesian network structure and team stamp.')
    elif s.startswith('Fig. 7.'): set_text(p,'Fig. 7. Baseline and risk-aware routes for the same depot and stops, using the recorded risk comparison.')
    elif s.startswith('Fig. 9.'): set_text(p,'Fig. 9. Dispatcher query, selected tool, validated arguments, and measured result from evaluation case 6.')
    elif s.startswith('Fig. 10.'): set_text(p,'Fig. 10. C0/C1/C2 means with 95% confidence intervals from the ten-day seeded comparison.')
    elif s.startswith('Fig. 11.'): set_text(p,'Fig. 11. Dashboard capture paired with saved project schedule and risk details; values are from the same recorded C2 comparison.')
    elif s.startswith('Fig. 12.'): set_text(p,'Fig. 12. Three disruption events and successful schedule recomputations for C2 day 458069.')
    elif s.startswith('Fig. 13.'): set_text(p,'Fig. 13. Console-style excerpt from saved project result tables with team identification.')
# Serialize and package all unchanged parts plus edited XML and new image assets.
parts['word/document.xml']=ET.tostring(root,encoding='utf-8',xml_declaration=True); parts['word/_rels/document.xml.rels']=ET.tostring(rels,encoding='utf-8',xml_declaration=True);parts['[Content_Types].xml']=ET.tostring(ct,encoding='utf-8',xml_declaration=True)
with zipfile.ZipFile(dst,'w',zipfile.ZIP_DEFLATED) as out:
    for name,data in parts.items():out.writestr(name,data)
print('wrote',dst,'tables',len(tables),'images',len(image_map),'appendix CPT rows',len(full.findall('./'+qn(W,'tr')))-1)


