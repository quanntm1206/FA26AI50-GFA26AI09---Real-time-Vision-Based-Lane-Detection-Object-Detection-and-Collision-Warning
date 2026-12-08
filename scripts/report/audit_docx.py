import docx, sys, json, re, collections
from docx.shared import Pt
from docx.oxml.ns import qn
path, out = sys.argv[1], sys.argv[2]
d = docx.Document(path)
rep = {}
rep['sections'] = [dict(w=round(s.page_width.cm,2), h=round(s.page_height.cm,2), l=round(s.left_margin.cm,2), r=round(s.right_margin.cm,2), t=round(s.top_margin.cm,2), b=round(s.bottom_margin.cm,2), orient=str(s.orientation),
  header=' | '.join(p.text for p in s.header.paragraphs if p.text.strip())[:120], footer=' | '.join(p.text for p in s.footer.paragraphs if p.text.strip())[:120],
  footer_has_page_field=('PAGE' in s.footer._element.xml)) for s in d.sections]
# styles
def sf(st):
    f=st.font; pf=st.paragraph_format
    return dict(font=f.name, size=f.size.pt if f.size else None, bold=f.bold, line=pf.line_spacing, before=pf.space_before.pt if pf.space_before else None, after=pf.space_after.pt if pf.space_after else None, align=str(pf.alignment))
used=collections.Counter(p.style.name for p in d.paragraphs)
rep['styles_used']={n:(c, sf(d.styles[n])) for n,c in used.most_common()}
# theme/default font
rpr=d.styles.element.find(qn('w:docDefaults'))
rep['docDefaults']=__import__("lxml.etree").etree.tostring(rpr).decode()[:800] if rpr is not None else None
# run-level overrides
fonts=collections.Counter(); sizes=collections.Counter(); ex=collections.defaultdict(list)
for i,p in enumerate(d.paragraphs):
    for r in p.runs:
        if not r.text.strip(): continue
        fn=r.font.name or p.style.font.name or '(inherit)'; sz=(r.font.size or p.style.font.size); sz=sz.pt if sz else '(inherit)'
        fonts[fn]+=len(r.text); sizes[(p.style.name,sz)]+=len(r.text)
        if r.font.name and len(ex[r.font.name])<3: ex[r.font.name].append((i,p.text[:60]))
rep['run_fonts_chars']=fonts.most_common(); rep['font_examples']=ex
rep['style_size_chars']=[(k[0],k[1],v) for k,v in sizes.most_common(40)]
# table fonts
tf=collections.Counter()
for t in d.tables:
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                for r in p.runs:
                    if r.text.strip(): tf[(r.font.name or p.style.font.name, (r.font.size.pt if r.font.size else (p.style.font.size.pt if p.style.font.size else None)), p.style.name)]+=len(r.text)
rep['table_fonts']=[(str(k),v) for k,v in tf.most_common(15)]
# fields: TOC etc
body=d.element.body.xml
rep['fields']={k:body.count(k) for k in ['TOC \o','TOC \h \z \c','TOC \c','SEQ Table','SEQ Figure','REF _Ref','PAGEREF','HYPERLINK','CITATION','ADDIN ZOTERO','ADDIN EN.CITE']}
# captions
caps=[(i,p.style.name,p.text[:100]) for i,p in enumerate(d.paragraphs) if re.match(r'^\s*(Table|Figure|Bảng|Hình)\s*\d',p.text)]
rep['captions']=caps
rep['caption_styles']=collections.Counter(c[1] for c in caps)
nums=collections.defaultdict(list)
for _,_,t in caps:
    m=re.match(r'^\s*(Table|Figure)\s*([\d\.]+)',t)
    if m: nums[m.group(1)].append(m.group(2))
rep['caption_numbers']=nums
rep['empty_paras']=sum(1 for p in d.paragraphs if not p.text.strip())
rep['n_tables']=len(d.tables); rep['n_inline_images']=len(d.inline_shapes)
rep['img_sizes_cm']=[(round(s.width.cm,1),round(s.height.cm,1)) for s in d.inline_shapes]
rep['core']=dict(title=d.core_properties.title, author=d.core_properties.author, last_mod=d.core_properties.last_modified_by)
json.dump(rep,open(out,'w',encoding='utf-8'),ensure_ascii=False,indent=1,default=str)
