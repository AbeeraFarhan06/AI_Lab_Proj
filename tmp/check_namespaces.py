import zipfile,re
x=zipfile.ZipFile('Project_Smart_City_Delivery_Control_Tower_Report_final.docx').read('word/document.xml').decode('utf-8'); start=x.index('<w:document'); root=x[start:x.index('>',start)+1]; m=re.search('mc:Ignorable="([^"]+)"',root); print(root); print('ignorable',m.group(1),'defined',[(p,('xmlns:'+p+'=') in root) for p in m.group(1).split()])
