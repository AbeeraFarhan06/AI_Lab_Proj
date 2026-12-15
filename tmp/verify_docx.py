import zipfile,xml.etree.ElementTree as E,re
p='Project_Smart_City_Delivery_Control_Tower_Report_completed.docx';z=zipfile.ZipFile(p);bad=z.testzip();root=E.fromstring(z.read('word/document.xml'));n={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
pars=[''.join(t.text or '' for t in p.findall('.//w:t',n)) for p in root.findall('.//w:p',n)]
print('zip_check',bad,'images',len([x for x in z.namelist() if x.startswith('word/media/')]),'tables',len(root.findall('.//w:tbl',n)))
for i,p in enumerate(pars):
 if '[' in p and (']' in p or 'SCREENSHOT' in p): print('PLACEHOLDER',i,p[:260])
for i,t in enumerate(root.findall('.//w:tbl',n),1):
 if i in [8,12,13,15,17]:
  print('TABLE',i)
  for row in t.findall('./w:tr',n)[:3]: print(' | '.join(''.join(x.text or '' for x in c.findall('.//w:t',n)) for c in row.findall('./w:tc',n)))
rels=E.fromstring(z.read('word/_rels/document.xml.rels')); ids={x.attrib['Id'] for x in rels}; broken=[]
for blip in root.findall('.//{http://schemas.openxmlformats.org/drawingml/2006/main}blip'):
 rid=blip.attrib.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed');
 if rid not in ids: broken.append(rid)
print('broken_image_relationships',broken)
