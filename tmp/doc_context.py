import zipfile,xml.etree.ElementTree as E
p='tmp/Project_Smart_City_Delivery_Control_Tower_Report.docx'; z=zipfile.ZipFile(p); r=E.fromstring(z.read('word/document.xml')); n={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}; body=r.find('w:body',n)
def tx(x): return ''.join(t.text or '' for t in x.findall('.//w:t',n))
for i,x in enumerate(list(body)):
 if x.tag.endswith('}tbl'):
  print('\nTABLE BLOCK',sum(1 for y in list(body)[:i+1] if y.tag.endswith('}tbl')),'PREV',tx(list(body)[i-1])[:300] if i else '', 'NEXT',tx(list(body)[i+1])[:300] if i+1<len(body) else '')
