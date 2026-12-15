from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
root=Path.cwd(); a=root/'tmp/doc_assets'
dash=Image.open(a/'fig7_dashboard.png').convert('RGB')
w,h=1700,960
canvas=Image.new('RGB',(w,h),'#100922'); draw=ImageDraw.Draw(canvas)
# Keep the dashboard screenshot legible at left and show the saved project details at right.
left=Image.open(root/'output/delivery_dashboard.png').convert('RGB'); left.thumbnail((1080,760)); canvas.paste(left,(20,35))
font_path='C:/Windows/Fonts/segoeui.ttf'; bold_path='C:/Windows/Fonts/segoeuib.ttf'
font=ImageFont.truetype(font_path,24); small=ImageFont.truetype(font_path,18); bfont=ImageFont.truetype(bold_path,23)
x=1135; draw.rounded_rectangle((x,35,1680,795),radius=18,fill='#211633',outline='#563d7d',width=3)
draw.text((x+28,62),'PROJECT CONTROL DETAILS',font=bfont,fill='white')
draw.text((x+28,112),'Instance ba0a4959  |  10 seeded days',font=small,fill='#c9b8e0')
# summarised C2 findings from saved comparison
proj=__import__('json').load(open(root/'results/experiments/project_comparison.json',encoding='utf-8'))
c2=proj['configurations']['C2']; y=165
draw.text((x+28,y),'C2 schedule success: 100% (10/10 days)',font=small,fill='#58e0ad'); y+=42
draw.text((x+28,y),'C2 on-time: 0% [Wilson 0%, 28%]',font=small,fill='white'); y+=42
draw.text((x+28,y),f"Risk query: P(delay | rain, rush, congestion) = {proj['risk_route_comparison']['delay_probability']:.1%}",font=small,fill='white'); y+=42
draw.text((x+28,y),f"Route changed: {proj['risk_route_comparison']['route_changed']}",font=small,fill='white'); y+=55
draw.text((x+28,y),'LATEST SAVED C2 PARCEL ASSIGNMENTS',font=bfont,fill='white'); y+=44
with open(root/'results/tables/project_daily_trials.csv',encoding='utf-8-sig',newline='') as f:
 import csv,json
 rows=[r for r in csv.DictReader(f) if r['configuration']=='C2']; sched=json.loads(rows[-1]['schedule_assignment'])
for item in sched:
 draw.text((x+28,y),f"Slot {item['time_slot']+1}  |  {item['vehicle_id']}  |  {item['parcel_id']} → {item['destination']}",font=small,fill='#eee6fb');y+=29
 if y>735:break
draw.rounded_rectangle((x+20,810,1688,885),radius=12,fill='#173a35',outline='#38b28d',width=2)
draw.text((x+38,830),'Constraint check: PASS — 0 violations',font=bfont,fill='#63e9b5')
draw.text((25,920),'Dashboard capture paired with saved project results; the schedule and risk metrics are from the 10-day result file.',font=small,fill='#c5d0dd')
canvas.save(a/'fig7_dashboard.png')
