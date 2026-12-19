from pathlib import Path
import base64, json, math, re, html
import xml.etree.ElementTree as E
from PIL import Image, ImageDraw, ImageFont

R=Path(__file__).parent
COL={'data':('#F7F7F7','#666666'),'frozen':('#D6E5F7','#789AC2'),'learn':('#ffe6cc','#d79b00'),'bank':('#d5e8d4','#82b366'),'plain':('#FFFFFF','#666666'),'frame':('#FFFFFF','#666666'),'text':('#FFFFFF','#FFFFFF')}
PAGES=[]
def page(name,w,h):
 p={'name':name,'w':w,'h':h,'nodes':{},'edges':[]};PAGES.append(p);return p
def box(p,id,x,y,w,h,text,kind='plain',size=22):p['nodes'][id]={'x':x,'y':y,'w':w,'h':h,'text':text,'kind':kind,'size':size}
def edge(p,s,t,sp=(1,.5),tp=(0,.5),via=()):p['edges'].append({'s':s,'t':t,'sp':sp,'tp':tp,'via':via})

p=page('01 - Pipeline',1800,650)
box(p,'off',30,55,890,200,'','frame')
box(p,'offlabel',290,10,370,40,'Offline preparation','text',26)
box(p,'train',65,120,210,75,'TRAIN captions','data')
box(p,'build',345,115,260,85,'Semantic Bank\nConstruction','frozen')
box(p,'bank',690,100,190,115,'Noun–Verb Datastore\nBₙ, Bᵥ','bank')
box(p,'image',65,350,190,155,'Input image I','image')
box(p,'enc',325,390,205,90,'CLIP Vision\nEncoder','frozen')
box(p,'fusion',650,390,270,90,'Visual–Semantic\nAlignment','learn')
box(p,'dec',1010,380,230,110,'Transformer Decoder\nBeam search, K = 5','learn')
box(p,'rank',1320,390,190,90,'Caption\nReranking')
box(p,'out',1590,390,175,90,'Final caption','data')
box(p,'evidence',1250,555,330,75,'Image–text match\nObject consistency','data')
for s,t in [('train','build'),('build','bank'),('image','enc'),('enc','fusion'),('fusion','dec'),('dec','rank'),('rank','out')]:edge(p,s,t)
edge(p,'bank','fusion',(.5,1),(.5,0));edge(p,'evidence','rank',(.5,0),(.5,1))

p=page('02 - M1',2370,410)
box(p,'frame',20,65,2325,310,'','frame');box(p,'title',700,10,970,40,'Semantic Bank Construction — Offline','text',28)
items=[('cap',60,190,220,'TRAIN captions\n\nA person riding\na bicycle.','data'),('pos',310,205,230,'POS Tagging +\nLemmatization\nspaCy','plain'),('filter',595,210,210,'Filter + Deduplicate\nFrequency ≥ 5','plain'),('lemma',860,200,230,'Noun / Verb lemmas\nperson, bicycle;\nride, …','data'),('prompt',1150,175,380,'Semantic prompts\n\na photo of a bicycle\na photo contains\nthe action of ride','data'),('enc',1600,200,240,'CLIP Text Encoder\nFrozen','frozen'),('bank',2100,200,200,'Noun–Verb Datastore\nBₙ, Bᵥ','bank')]
for id,x,y,w,txt,k in items:box(p,id,x,y,w,140 if id!='prompt' else 190,txt,k)
# Align centres of the seven objects on one horizontal axis.
for n in p['nodes'].values():
 if n['kind'] not in ['frame','text']:n['y']=230-n['h']/2
for a,b in zip([i[0] for i in items],[i[0] for i in items][1:]):edge(p,a,b)
box(p,'norm',1845,175,250,35,'L₂ normalization','text',20)

p=page('03 - M2',1780,1140)
box(p,'bank',790,20,260,120,'Noun–Verb Datastore\nBₙ, Bᵥ','bank')
box(p,'agg_n',370,205,205,90,'Learned\nAggregation','learn')
box(p,'pn',630,205,190,90,'Noun prototypes\nPₙ','data')
box(p,'agg_v',1290,205,205,90,'Learned\nAggregation','learn')
box(p,'pv',1550,205,190,90,'Verb prototypes\nPᵥ','data')
edge(p,'bank','agg_n',(0,.5),(.5,0),[(472.5,80)]);edge(p,'bank','agg_v',(1,.5),(.5,0),[(1392.5,80)])
box(p,'bn_label',570,45,120,30,'Bₙ','text',20);box(p,'bv_label',1170,45,120,30,'Bᵥ','text',20)
edge(p,'agg_n','pn');edge(p,'agg_v','pv')
box(p,'vin',20,480,160,85,'Visual features\nV','data')
for i,(x,title) in enumerate([(240,'Object Alignment 1'),(750,'Object Alignment 2'),(1260,'Relation Alignment')]):
 box(p,f'frame{i}',x-20,420,480,585,'','frame')
 box(p,f'title{i}',x-20,425,480,35,title,'text',25)
 box(p,f'sa{i}',x,470,205,115,'Self-attention\nAdd & Norm + FFN','learn',21)
 box(p,f'rw{i}',x+260,475,175,105,'Cosine\nReweighting','learn',22)
 box(p,f'ca{i}',x,700,205,115,'Cross-attention\nAdd & Norm + FFN','learn',21)
 box(p,f'g{i}',x,900,205,80,'Gated Fusion','learn')
 edge(p,f'sa{i}',f'ca{i}',(.5,1),(.5,0));edge(p,f'ca{i}',f'g{i}',(.5,1),(.5,0))
 edge(p,f'sa{i}',f'g{i}',(0,.5),(0,.5),[(x-14,527.5),(x-14,940)])
 edge(p,f'rw{i}',f'ca{i}',(.5,1),(1,.5),[(x+347.5,757.5)])
 box(p,f'tlabel{i}',x+355,635,60,30,['T₁','T₂','Tᵣ'][i],'text',20)
 box(p,f'mem{i}',x+10,1040,185,85,['V₁','Object memory\nVₒ','Relation memory\nVᵣ'][i],'data')
 edge(p,f'g{i}',f'mem{i}',(.5,1),(.5,0))
edge(p,'vin','sa0')
edge(p,'vin','rw0',(.5,0),(.25,0),[(100,345),(543.75,345)])
edge(p,'pn','rw0',(.5,1),(.5,0),[(725,325),(587.5,325)])
for i,x in [(1,750),(2,1260)]:
 # One explicit visual-memory fork supplies self-attention and cosine reweighting.
 edge(p,f'mem{i-1}',f'sa{i}',(1,.5),(.5,0),[(x-55,1082.5),(x-55,360),(x+102.5,360)])
 edge(p,f'mem{i-1}',f'rw{i}',(1,.5),(.25,0),[(x-55,1082.5),(x-55,360),(x+303.75,360)])
edge(p,'rw0','rw1',(1,.5),(.5,0),[(695,527.5),(695,315),(1097.5,315)])
box(p,'t1pass',860,280,90,30,'T₁','text',20)
edge(p,'pv','rw2',(.5,1),(.5,0),[(1645,330),(1607.5,330)])


def anchor(n,port):return (n['x']+n['w']*port[0],n['y']+n['h']*port[1])
PAGES=PAGES[2:]
for pp in PAGES:
 for nn in pp['nodes'].values():
  for old,new in [('Bₙ','B_n'),('Bᵥ','B_v'),('Pₙ','P_n'),('Pᵥ','P_v'),('T₁','T_1'),('T₂','T_2'),('Tᵣ','T_r'),('V₁','V_1'),('Vₒ','V_o'),('Vᵣ','V_r')]:nn['text']=nn['text'].replace(old,new)
mx=E.Element('mxfile',host='app.diagrams.net',type='device',version='26.0.0')
counts=[]
for j,p in enumerate(PAGES):
 dia=E.SubElement(mx,'diagram',id=f'page{j}',name=p['name'])
 model=E.SubElement(dia,'mxGraphModel',dx='1500',dy='900',grid='1',gridSize='10',guides='1',tooltips='1',connect='1',arrows='1',fold='1',page='1',pageScale='1',pageWidth=str(p['w']),pageHeight=str(p['h']),math='0',shadow='0')
 rt=E.SubElement(model,'root');E.SubElement(rt,'mxCell',id='0');E.SubElement(rt,'mxCell',id='1',parent='0')
 # Frames first, edges second, foreground objects last.
 order=[(id,n) for id,n in p['nodes'].items() if n['kind']=='frame']
 order += [(id,n) for id,n in p['nodes'].items() if n['kind']!='frame']
 for id,n in order:
  kind=n['kind'];fill,stroke=COL.get(kind,COL['plain'])
  st=f'whiteSpace=wrap;html=0;fontFamily=Arial;fontSize={n["size"]};fillColor={fill};strokeColor={stroke};strokeWidth=1.5;align=center;verticalAlign=middle;spacing=8;'
  if kind in ['learn','frozen','plain']:st+='rounded=1;arcSize=12;'
  if kind=='bank':st+='shape=cylinder3;boundedLbl=1;backgroundOutline=1;size=20;'
  if kind=='frame':st+='dashed=1;dashPattern=8 6;fillColor=none;'
  if kind=='text':st+='strokeColor=none;fillColor=none;'
  if kind=='image':
   b64=base64.b64encode((R/'input.jpg').read_bytes()).decode()
   st=f'shape=image;imageAspect=1;aspect=fixed;image=data:image/jpeg,{b64};fontFamily=Arial;fontSize=22;verticalLabelPosition=bottom;verticalAlign=top;'
  value=html.escape(n['text']).replace('\n','<br>')
  value=re.sub(r'([BPVT])_([nvor12])',r'\1<sub>\2</sub>',value)
  st=st.replace('html=0','html=1')
  c=E.SubElement(rt,'mxCell',id=id,value=value,style=st,vertex='1',parent='1')
  E.SubElement(c,'mxGeometry',x=str(n['x']),y=str(n['y']),width=str(n['w']),height=str(n['h']),**{'as':'geometry'})
 for i,ed in enumerate(p['edges']):
  sp,tp=ed['sp'],ed['tp'];st=f'edgeStyle=orthogonalEdgeStyle;rounded=0;html=0;endArrow=block;endFill=1;strokeWidth=1.7;exitX={sp[0]};exitY={sp[1]};exitDx=0;exitDy=0;entryX={tp[0]};entryY={tp[1]};entryDx=0;entryDy=0;'
  c=E.SubElement(rt,'mxCell',id=f'edge{i}',style=st,edge='1',parent='1',source=ed['s'],target=ed['t']);g=E.SubElement(c,'mxGeometry',relative='1',**{'as':'geometry'})
  if ed['via']:
   a=E.SubElement(g,'Array',**{'as':'points'})
   for x,y in ed['via']:E.SubElement(a,'mxPoint',x=str(x),y=str(y))
 counts.append({'page':p['name'],'vertices':len(p['nodes']),'connectors':len(p['edges'])})
E.indent(mx);E.ElementTree(mx).write(R/'M2_Visual_Semantic_Fusion.drawio',encoding='utf-8',xml_declaration=True)

# A layout preview from the same objects, independent of any draw.io installation.
for p in PAGES:
 img=Image.new('RGB',(p['w'],p['h']),'white');d=ImageDraw.Draw(img)
 def node(n):
  x,y,w,h=n['x'],n['y'],n['w'],n['h'];k=n['kind'];fill,stroke=COL.get(k,COL['plain'])
  if k=='frame':
   for a in range(int(x),int(x+w),18):d.line((a,y,min(a+10,x+w),y),fill=stroke,width=2);d.line((a,y+h,min(a+10,x+w),y+h),fill=stroke,width=2)
   for a in range(int(y),int(y+h),18):d.line((x,a,x,min(a+10,y+h)),fill=stroke,width=2);d.line((x+w,a,x+w,min(a+10,y+h)),fill=stroke,width=2)
  elif k=='image':
   im=Image.open(R/'input.jpg');im.thumbnail((int(w),int(h-25)));img.paste(im,(int(x+(w-im.width)/2),int(y)));d.text((x+w/2,y+h-24),n['text'],font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',22),fill='black',anchor='mt');return
  elif k=='bank':
   d.rectangle((x,y+18,x+w,y+h-18),fill=fill);d.arc((x,y+h-36,x+w,y+h),0,180,fill=stroke,width=2);d.line((x,y+18,x,y+h-18),fill=stroke,width=2);d.line((x+w,y+18,x+w,y+h-18),fill=stroke,width=2);d.ellipse((x,y,x+w,y+36),fill=fill,outline=stroke,width=2)
  elif k!='text':d.rounded_rectangle((x,y,x+w,y+h),radius=12 if k in ['learn','frozen','plain'] else 0,fill=fill,outline=stroke,width=2)
  if k!='frame':d.multiline_text((x+w/2,y+h/2),n['text'],font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',n['size']),fill='black',anchor='mm',align='center',spacing=5)
 for n in p['nodes'].values():
  if n['kind']=='frame':node(n)
 for ed in p['edges']:
  pts=[anchor(p['nodes'][ed['s']],ed['sp']),*ed['via'],anchor(p['nodes'][ed['t']],ed['tp'])]
  # Orthogonal default path for non-aligned endpoints.
  if len(pts)==2 and pts[0][0]!=pts[1][0] and pts[0][1]!=pts[1][1]:pts.insert(1,(pts[1][0],pts[0][1]))
  d.line(pts,fill='black',width=2)
  (x0,y0),(x,y)=pts[-2:];ang=math.atan2(y-y0,x-x0);d.polygon([(x,y),(x-12*math.cos(ang-.4),y-12*math.sin(ang-.4)),(x-12*math.cos(ang+.4),y-12*math.sin(ang+.4))],fill='black')
 for n in p['nodes'].values():
  if n['kind']!='frame':node(n)
 img.thumbnail((1800,1200));img.save(R/(p['name'][:2]+'_drawio_preview.png'))

tree=E.parse(R/'M2_Visual_Semantic_Fusion.drawio')
assert len(tree.findall('diagram'))==1
for dia in tree.findall('diagram'):
 cells=dia.findall('.//mxCell');ids={c.get('id') for c in cells};assert len(ids)==len(cells)
 for c in cells:
  if c.get('edge')=='1':assert c.get('source') in ids and c.get('target') in ids
assert 'Noun bank' not in E.tostring(mx,encoding='unicode')
(R/'DRAWIO_CHECKS.json').write_text(json.dumps({'pages':counts,'native_editable':True,'embedded_images':1,'xml_and_endpoints':'PASS','render_preview':'Pillow from shared layout; draw.io renderer not installed'},indent=2),encoding='utf-8')
print(json.dumps(counts))
