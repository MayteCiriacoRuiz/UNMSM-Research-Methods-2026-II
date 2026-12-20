"""Extracts each document date from the masked texts (digital-signature date first, then a written date, then dd/mm/yyyy).
Usage: python extract_doc_dates.py TEXTS_DIR labels_para_github.csv AI_labels_second_annotator_67.csv doc_dates.csv
Only the dates are written; no text leaves the machine."""
import re, os, sys, pandas as pd
T=sys.argv[1]; lab=pd.read_csv(sys.argv[2]); ai=pd.read_csv(sys.argv[3])
M={'enero':1,'febrero':2,'marzo':3,'abril':4,'mayo':5,'junio':6,'julio':7,'agosto':8,'setiembre':9,'septiembre':9,'octubre':10,'noviembre':11,'diciembre':12}
r1=re.compile(r'Fecha:\s*(\d{1,2})[./](\d{1,2})[./](20\d\d)')
r2=re.compile(r'(\d{1,2})\s+de\s+('+'|'.join(M)+r')\s+(?:de|del)\s+(20\d\d)',re.I)
r3=re.compile(r'\b(\d{1,2})/(\d{1,2})/(20\d\d)\b')
rows=[]
for i in lab.doc_id:
    t=open(os.path.join(T,f'{i}.txt'),encoding='utf-8').read()[:4000]
    d=None;src=None
    m=r1.search(t)
    if m: d=(int(m[3]),int(m[2]),int(m[1]));src='signature'
    else:
        m=r2.search(t)
        if m: d=(int(m[3]),M[m[2].lower()],int(m[1]));src='text'
        else:
            m=r3.search(t)
            if m: d=(int(m[3]),int(m[2]),int(m[1]));src='numeric'
    fn=ai.set_index('doc_id').source_file[i]; y=re.search(r'(202[3-6])',fn)
    rows.append((i,f'{d[0]:04d}-{d[1]:02d}-{d[2]:02d}' if d else '',src or '',y[1] if y else ''))
o=pd.DataFrame(rows,columns=['doc_id','doc_date','date_source','year_in_filename'])
print(o.date_source.replace('', 'none').value_counts().to_string()); print(o.to_string())
o.to_csv(sys.argv[4],index=False)
