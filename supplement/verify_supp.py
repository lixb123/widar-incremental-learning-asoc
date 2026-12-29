"""Check the finished paper supplement. Pass --contact to render a private layout preview."""
from pathlib import Path
import pymupdf as fitz
import re
import sys
from PIL import Image, ImageDraw
p=Path(__file__).resolve().parent
pdf=fitz.open(p/'Supplementary.pdf')
assert len(pdf)==11
blocks=[]
tables=[]
for i,page in enumerate(pdf,1):
    txt=page.get_text()
    ids=list(map(int,re.findall(r'Table S(\d+)\.',txt)))
    tables.extend(ids)
    spans=[s for b in page.get_text('dict')['blocks'] if b['type']==0 for l in b['lines'] for s in l['spans'] if s['text'].strip()]
    assert all(s['bbox'][0]>51 and s['bbox'][2]<546 for s in spans),i
    bottom=max(s['bbox'][3] for s in spans if s['bbox'][1]<794)
    assert bottom<795
    print(i,ids,round(bottom),len(txt))
    assert '??' not in txt and 'file:///' not in txt
    if '--contact' in sys.argv:
        pix=page.get_pixmap(matrix=fitz.Matrix(.57,.57),alpha=False)
        blocks.append(Image.frombytes('RGB',(pix.width,pix.height),pix.samples))
assert tables==list(range(1,14)),tables
if blocks:
    w,h=blocks[0].size
    img=Image.new('RGB',(4*(w+5),3*(h+5)),(221,223,224))
    for j,image in enumerate(blocks): img.paste(image,((j%4)*(w+5),(j//4)*(h+5)))
    img.save(p/'layout-check.png')
assert not re.search(r'Overfull|Underfull|LaTeX Warning|Undefined control sequence', (p/'Supplementary.log').read_text(errors='ignore'))
print('PASS all pages, table order and margins')
