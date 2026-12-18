from pathlib import Path
import re
import html
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'output' / '奶龙与奶蛙生成实验说明.md'
OUT = ROOT / 'output' / 'pdf' / '奶龙与奶蛙生成实验说明.pdf'
OUT.parent.mkdir(parents=True, exist_ok=True)
pdfmetrics.registerFont(TTFont('CJK', 'C:/Windows/Fonts/msyh.ttc'))
pdfmetrics.registerFont(TTFont('CJK-Bold', 'C:/Windows/Fonts/msyhbd.ttc'))
pdfmetrics.registerFontFamily('CJK', normal='CJK', bold='CJK-Bold', italic='CJK', boldItalic='CJK-Bold')

styles = {
    'title': ParagraphStyle('Title', fontName='CJK-Bold', fontSize=22, leading=29, spaceAfter=8, textColor=colors.black),
    'meta': ParagraphStyle('Meta', fontName='CJK', fontSize=9, leading=14, spaceAfter=16, textColor=colors.HexColor('#52606D')),
    'h': ParagraphStyle('Heading', fontName='CJK-Bold', fontSize=13, leading=19, spaceBefore=13, spaceAfter=7, keepWithNext=True, textColor=colors.black),
    'body': ParagraphStyle('Body', fontName='CJK', fontSize=10, leading=16, spaceAfter=7, wordWrap='CJK', textColor=colors.HexColor('#18212A')),
    'bullet': ParagraphStyle('Bullet', fontName='CJK', fontSize=10, leading=15.5, spaceAfter=5, leftIndent=12, firstLineIndent=-10, wordWrap='CJK'),
    'ref': ParagraphStyle('Reference', fontName='CJK', fontSize=9, leading=13.5, spaceAfter=2, leftIndent=12, firstLineIndent=-10, wordWrap='CJK'),
    'cell': ParagraphStyle('Cell', fontName='CJK', fontSize=9.3, leading=14, wordWrap='CJK'),
    'head': ParagraphStyle('TableHead', fontName='CJK-Bold', fontSize=9.3, leading=14, wordWrap='CJK', textColor=colors.white),
}

def inline(text):
    text = html.escape(text)
    text = re.sub(r'\[([^\]]+)\]\((https?://[^)]+)\)', lambda m: '<link href="'+m.group(2)+'" color="#245A81"><u>'+m.group(1)+'</u></link>', text)
    return text

def para(text, style='body'):
    return Paragraph(inline(text), styles[style])

width = A4[0] - 104

def make_table(lines):
    rows = [[s.strip() for s in line.strip().strip('|').split('|')] for line in lines]
    rows = [r for r in rows if not all(re.fullmatch(r'[-: ]+', c) for c in r)]
    n = len(rows[0])
    if n == 4:
        widths = [width*.34, width*.22, width*.22, width*.22]
    elif n == 3:
        if rows[0][0] == '分数': widths = [width*.12, width*.44, width*.44]
        else: widths = [width*.20, width*.49, width*.31]
    else:
        widths = [width*.24, width*.76]
    data = [[para(c, 'head' if i==0 else 'cell') for c in row] for i,row in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1, hAlign='LEFT')
    cmd = [('BACKGROUND',(0,0),(-1,0),colors.HexColor('#243D50')),
           ('GRID',(0,0),(-1,-1),.5,colors.HexColor('#D9D9D9')),
           ('VALIGN',(0,0),(-1,-1),'MIDDLE'),
           ('LEFTPADDING',(0,0),(-1,-1),9),('RIGHTPADDING',(0,0),(-1,-1),9),
           ('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7)]
    for i in range(1,len(rows)):
        if i%2==0: cmd.append(('BACKGROUND',(0,i),(-1,i),colors.HexColor('#F1F5F7')))
    t.setStyle(TableStyle(cmd))
    return t

def footer(canvas, doc):
    canvas.setTitle('奶龙与奶蛙生成实验说明')
    canvas.setAuthor('大学英语研究小组')
    canvas.saveState()
    canvas.setFont('CJK', 8)
    canvas.setFillColor(colors.HexColor('#64717D'))
    canvas.drawString(52, 28, '大学英语小组研究项目')
    canvas.drawRightString(A4[0]-52, 28, str(doc.page))
    canvas.restoreState()

story=[]
lines=SRC.read_text(encoding='utf-8').splitlines()
i=0
while i < len(lines):
    line=lines[i].strip()
    if not line:
        i+=1; continue
    if line == '<!-- pagebreak -->':
        story.append(PageBreak()); i+=1; continue
    if line.startswith('|'):
        batch=[]
        while i<len(lines) and lines[i].strip().startswith('|'):
            batch.append(lines[i]); i+=1
        story.extend([make_table(batch),Spacer(1,9)])
        continue
    if line.startswith('# '): story.append(para(line[2:], 'title'))
    elif line.startswith('## '): story.append(para(line[3:], 'h'))
    elif line.startswith('大学英语小组研究项目讨论稿'): story.append(para(line,'meta'))
    elif line.startswith('- '): story.append(para('• '+line[2:], 'ref' if line.startswith('- [') else 'bullet'))
    elif re.match(r'^\d+\. ',line): story.append(para(line,'bullet'))
    else: story.append(para(line))
    i+=1

doc=SimpleDocTemplate(str(OUT),pagesize=A4,rightMargin=52,leftMargin=52,topMargin=42,bottomMargin=47,title='奶龙与奶蛙生成实验说明',author='大学英语研究小组')
doc.build(story,onFirstPage=footer,onLaterPages=footer)
reader=PdfReader(OUT)
print('PDF:',OUT)
print('Pages:',len(reader.pages))
for i,page in enumerate(reader.pages,1):
    t=page.extract_text()
    print(f'Page {i}: {len(t)} chars; '+t[:40].replace('\n',' '))
assert len(reader.pages)==5, 'Unexpected page spill'
assert all(len(p.extract_text())>250 for p in reader.pages)
print('Content checks passed')
