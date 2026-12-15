import zipfile, xml.etree.ElementTree as E
p='tmp/Project_Smart_City_Delivery_Control_Tower_Report.docx'; z=zipfile.ZipFile(p); root=E.fromstring(z.read('word/document.xml')); ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
def tx(el): return ''.join(t.text or '' for t in el.findall('.//w:t',ns))
for i,t in enumerate(root.findall('.//w:tbl',ns),1):
 print('\nTABLE',i)
 for row in t.findall('./w:tr',ns): print(' | '.join(tx(c) for c in row.findall('./w:tc',ns)))
