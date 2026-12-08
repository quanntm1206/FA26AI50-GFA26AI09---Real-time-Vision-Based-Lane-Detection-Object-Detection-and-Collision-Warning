import docx, sys
from docx.table import Table
from docx.text.paragraph import Paragraph
d=docx.Document(sys.argv[1]); out=open(sys.argv[2],'w',encoding='utf-8')
ti=0; pi=0
for el in d.element.body.iterchildren():
    tag=el.tag.split('}')[1]
    if tag=='p':
        p=Paragraph(el,d); pi+=1
        if 'graphicData' in el.xml: out.write(f'[IMAGE p{pi}]\n')
        if not p.text.strip(): continue
        s=p.style.name
        pre='#'*int(s.split()[-1])+' ' if s.startswith('Heading') and s.split()[-1].isdigit() else ''
        out.write(f'{pre}{p.text}  <!--p{pi} {s}-->\n\n')
    elif tag=='tbl':
        t=Table(el,d); ti+=1; out.write(f'<!--TABLE {ti}-->\n')
        for r in t.rows:
            cells=[]; prev=None
            for c in r.cells:
                if c._tc is prev: continue
                prev=c._tc; cells.append(c.text.replace('\n',' / '))
            out.write('| '+' | '.join(cells)+' |\n')
        out.write('\n')
