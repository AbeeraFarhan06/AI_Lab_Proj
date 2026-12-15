import zipfile,xml.etree.ElementTree as E
z=zipfile.ZipFile('Project_Smart_City_Delivery_Control_Tower_Report_completed.docx');r=E.fromstring(z.read('word/document.xml'));n={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
for i,p in enumerate(r.findall('.//w:p',n)):
 s=''.join(t.text or '' for t in p.findall('.//w:t',n))
 if any(k in s.lower() for k in ['[ ]','[your','[paste','[add','[fill','[confirm','[command','insert here','[value]','[list','[adapt']): print(i,s)
