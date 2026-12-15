import zipfile,xml.etree.ElementTree as E
z=zipfile.ZipFile('Project_Smart_City_Delivery_Control_Tower_Report_completed.docx');r=E.fromstring(z.read('word/document.xml'));n={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
for i,tbl in enumerate(r.findall('.//w:tbl',n),1):
 for row in tbl.findall('./w:tr',n):
  vals=[''.join(t.text or '' for t in c.findall('.//w:t',n)) for c in row.findall('./w:tc',n)]
  if any('[ ]' in x or '[your' in x or '[ ]'==x.strip() for x in vals):print(i,vals)
