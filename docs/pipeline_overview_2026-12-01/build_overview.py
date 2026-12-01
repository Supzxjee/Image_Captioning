"""Editable compact overview; diagram export only, no models or scorers."""
from pathlib import Path
import base64
import hashlib
import html
import json
import math
import xml.etree.ElementTree as ET
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import ImageReader

ROOT = Path(__file__).resolve().parent
W, H = 1525, 475
INK, BORDER, BLUE, PEACH = '#29343D', '#74818C', '#ECF2F8', '#FCE9D9'
PHOTO = Path('C:/Users/leduc/Downloads/input_image_I.jpg')
NODES = [
    ('image',25,195,110,105,[], 'white',False),
    ('visual',185,195,175,105,[('Visual',28),('encoding',28),('CLIP ViT-B/16',24)],BLUE,True),
    ('m2',410,195,190,105,[('M2',29),('Bank–visual',27),('alignment',27)],BLUE,True),
    ('m3',650,195,205,105,[('M3',29),('Prompt–visual',27),('alignment',27)],PEACH,True),
    ('decoder',905,195,180,105,[('Transformer',27),('Decoder',27)],BLUE,True),
    ('rerank',1135,195,170,105,[('Caption',27),('reranking',27)],BLUE,True),
    ('caption',1355,195,140,105,[('Final',28),('caption',28)],'white',False),
    ('train',185,35,175,75,[('TRAIN',27),('captions',27)],'white',False),
    ('m1',410,20,190,105,[('M1',29),('Semantic bank',26),('construction',26)],BLUE,True),
    ('prompts',630,360,245,90,[('Object–relation',27),('prompt encoding',27)],BLUE,True),
    ('evidence',1125,375,190,60,[('Image I +',25),('YOLO labels',25)],'white',False),
]
EDGES = [
    ('image','visual',[(135,247.5),(185,247.5)]),
    ('visual','m2',[(360,247.5),(410,247.5)]),
    ('m2','m3',[(600,247.5),(650,247.5)]),
    ('m3','decoder',[(855,247.5),(905,247.5)]),
    ('decoder','rerank',[(1085,247.5),(1135,247.5)]),
    ('rerank','caption',[(1305,247.5),(1355,247.5)]),
    ('train','m1',[(360,72.5),(410,72.5)]),
    ('m1','m2',[(505,125),(505,195)]),
    ('image','prompts',[(80,300),(80,405),(630,405)]),
    ('prompts','m3',[(752.5,360),(752.5,300)]),
    ('evidence','rerank',[(1220,375),(1220,300)]),
]


def validate():
    for source,target,points in EDGES:
        for (ax,ay),(bx,by) in zip(points,points[1:]):
            assert ax==bx or ay==by, 'non-orthogonal connector'
            for name,x,y,w,h,*_ in NODES:
                if ay==by and y<ay<y+h:
                    assert max(min(ax,bx),x)>=min(max(ax,bx),x+w),(source,target,name)
                if ax==bx and x<ax<x+w:
                    assert max(min(ay,by),y)>=min(max(ay,by),y+h),(source,target,name)
        for name,(px,py) in ((source,points[0]),(target,points[-1])):
            _,x,y,w,h,*_=next(n for n in NODES if n[0]==name)
            assert x<=px<=x+w and y<=py<=y+h
            assert px in (x,x+w) or py in (y,y+h)
    for name,x,y,w,h,lines,*_ in NODES:
        assert sum(size for _,size in lines)+4*max(0,len(lines)-1)<h
        for label,size in lines:
            assert pdfmetrics.stringWidth(label,'TimesNR',size)<=w-14,(name,label)


def build():
    pdfmetrics.registerFont(TTFont('TimesNR','C:/Windows/Fonts/times.ttf'))
    pdfmetrics.registerFont(TTFont('TimesNRBold','C:/Windows/Fonts/timesbd.ttf'))
    validate()
    scale=(169/25.4*72)/W
    pdf=canvas.Canvas(str(ROOT/'Pipeline_overview.pdf'),pagesize=(W*scale,H*scale))
    pdf.setTitle('Compact image captioning pipeline')
    pdf.scale(scale,scale)
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
         '<defs><marker id="a" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto" markerUnits="userSpaceOnUse"><path d="M0,0 L9,4 L0,8Z" fill="#37434D"/></marker></defs>',
         '<rect width="100%" height="100%" fill="white"/>']
    mx=ET.Element('mxfile',host='app.diagrams.net')
    diagram=ET.SubElement(mx,'diagram',name='Compact overview',id='overview')
    model=ET.SubElement(diagram,'mxGraphModel',page='1',pageWidth=str(W),pageHeight=str(H),grid='1',gridSize='5')
    root=ET.SubElement(model,'root');ET.SubElement(root,'mxCell',id='0');ET.SubElement(root,'mxCell',id='1',parent='0')
    for name,x,y,w,h,lines,fill,rounded in NODES:
        radius=10 if rounded else 0
        color='#BD895F' if name=='m3' else BORDER
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}" stroke="{color}" stroke-width="1.8"/>')
        pdf.setFillColor(fill);pdf.setStrokeColor(color);pdf.setLineWidth(1.8)
        pdf.roundRect(x,H-y-h,w,h,radius,stroke=1,fill=1)
        label=''.join(f'<div style="font-size:{size}px;line-height:1.12;">{html.escape(text)}</div>' for text,size in lines)
        cell=ET.SubElement(root,'mxCell',id=name,parent='1',vertex='1',value=label,style=f'rounded={int(rounded)};arcSize=12;whiteSpace=wrap;html=1;fontFamily=Times New Roman;fontColor={INK};align=center;verticalAlign=middle;fillColor={fill};strokeColor={color};strokeWidth=1.8;spacing=4;')
        ET.SubElement(cell,'mxGeometry',x=str(x),y=str(y),width=str(w),height=str(h),**{'as':'geometry'})
        total=sum(size for _,size in lines)+4*max(0,len(lines)-1);cursor=y+(h-total)/2
        for label,size in lines:
            cursor+=size
            svg.append(f'<text x="{x+w/2}" y="{cursor-3}" text-anchor="middle" font-family="Times New Roman,serif" font-size="{size}" fill="{INK}">{html.escape(label)}</text>')
            pdf.setFillColor(INK);pdf.setFont('TimesNR',size);pdf.drawCentredString(x+w/2,H-cursor+3,label)
            cursor+=4
    data=base64.b64encode(PHOTO.read_bytes()).decode()
    svg.append(f'<image x="29" y="199" width="102" height="73" preserveAspectRatio="xMidYMid meet" href="data:image/jpeg;base64,{data}"/>')
    svg.append(f'<text x="80" y="291" text-anchor="middle" font-family="Times New Roman,serif" font-size="24" fill="{INK}">Image I</text>')
    pdf.drawImage(ImageReader(str(PHOTO)),29,H-272,102,73,preserveAspectRatio=True,anchor='c')
    pdf.setFillColor(INK);pdf.setFont('TimesNR',24);pdf.drawCentredString(80,H-291,'Image I')
    cell=ET.SubElement(root,'mxCell',id='input_photo',parent='image',vertex='1',style=f'shape=image;imageAspect=1;image=data:image/jpeg,{data};strokeColor=none;')
    ET.SubElement(cell,'mxGeometry',x='4',y='4',width='102',height='73',**{'as':'geometry'})
    cell=ET.SubElement(root,'mxCell',id='input_label',parent='image',vertex='1',value='Image I',style=f'text;html=1;align=center;fontFamily=Times New Roman;fontSize=24;fontColor={INK};strokeColor=none;fillColor=none;')
    ET.SubElement(cell,'mxGeometry',x='0',y='78',width='110',height='27',**{'as':'geometry'})
    for idx,(source,target,points) in enumerate(EDGES):
        path='M'+' L'.join(f'{x},{y}' for x,y in points)
        svg.append(f'<path d="{path}" fill="none" stroke="#37434D" stroke-width="2" marker-end="url(#a)"/>')
        pdf.setStrokeColor('#37434D');pdf.setLineWidth(2)
        q=pdf.beginPath();q.moveTo(points[0][0],H-points[0][1])
        for x,y in points[1:]:q.lineTo(x,H-y)
        pdf.drawPath(q)
        (ax,ay),(bx,by)=points[-2:];dx,dy=bx-ax,by-ay;norm=math.hypot(dx,dy);ux,uy=dx/norm,dy/norm
        arrow=[(bx,by),(bx-9*ux+4*uy,by-9*uy-4*ux),(bx-9*ux-4*uy,by-9*uy+4*ux)]
        q=pdf.beginPath();q.moveTo(arrow[0][0],H-arrow[0][1])
        for x,y in arrow[1:]:q.lineTo(x,H-y)
        q.close();pdf.setFillColor('#37434D');pdf.drawPath(q,fill=1,stroke=0)
        cell=ET.SubElement(root,'mxCell',id=f'e{idx}',parent='1',edge='1',source=source,target=target,style='edgeStyle=none;html=1;rounded=0;endArrow=block;endFill=1;strokeColor=#37434D;strokeWidth=2;')
        g=ET.SubElement(cell,'mxGeometry',relative='1',**{'as':'geometry'})
        for key,point in (('sourcePoint',points[0]),('targetPoint',points[-1])):ET.SubElement(g,'mxPoint',x=str(point[0]),y=str(point[1]),**{'as':key})
        if len(points)>2:
            arr=ET.SubElement(g,'Array',**{'as':'points'})
            for x,y in points[1:-1]:ET.SubElement(arr,'mxPoint',x=str(x),y=str(y))
        # Explicit boundary ports prevent draw.io from re-routing on import.
        ports=[]
        for name,(px,py),prefix in ((source,points[0],'exit'),(target,points[-1],'entry')):
            _,x,y,w,h,*_=next(n for n in NODES if n[0]==name)
            ports.extend([f'{prefix}X={(px-x)/w}',f'{prefix}Y={(py-y)/h}',f'{prefix}Dx=0',f'{prefix}Dy=0',f'{prefix}Perimeter=0'])
        cell.set('style',cell.get('style')+';'.join(ports)+';')
    svg.append('</svg>');(ROOT/'Pipeline_overview.svg').write_text('\n'.join(svg),encoding='utf-8')
    ET.indent(mx);ET.ElementTree(mx).write(ROOT/'Pipeline_overview.drawio',encoding='utf-8',xml_declaration=True)
    pdf.showPage();pdf.save()
    record={'status':'STATIC_PASS_VISUAL_REVIEW_PENDING','nodes':len(NODES),'connectors':len(EDGES),'all_connectors_orthogonal':True,'unrelated_box_crossings':0,'text_fits_all_blocks':True,'paper_width_mm':169,'minimum_module_label_pt':24*scale,'image_sha256':hashlib.sha256(PHOTO.read_bytes()).hexdigest(),'formal_manuscript_modified':False,'model_or_scorer_executed':False}
    (ROOT/'CHECKS.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('11 nodes, 11 connectors; editable XML + SVG and vector PDF exported.')


if __name__=='__main__':build()
