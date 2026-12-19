from pathlib import Path
import subprocess
import pymupdf as fitz

ROOT=Path(__file__).parent
PRE=r'''\documentclass[tikz,border=9pt]{standalone}
\usepackage{fontspec}\setmainfont{Times New Roman}
\usepackage{graphicx,amsmath,amssymb}\hyphenpenalty=10000\exhyphenpenalty=10000
\usetikzlibrary{arrows.meta,fit,backgrounds,shapes.geometric}
\definecolor{blue}{HTML}{D6E5F7}
\definecolor{blueline}{HTML}{789AC2}
\definecolor{orange}{HTML}{FFE7CC}
\definecolor{orangeline}{HTML}{C69A41}
\definecolor{green}{HTML}{DDECD4}
\definecolor{greenline}{HTML}{87AC6F}
\begin{document}
\begin{tikzpicture}[>=Stealth,
 b/.style={draw=black!65,line width=.8pt,rounded corners=4pt,minimum height=13mm,text width=29mm,align=center,inner sep=5pt,font=\large},
 frozen/.style={b,fill=blue,draw=blueline},
 learn/.style={b,fill=orange,draw=orangeline},
 data/.style={b,rounded corners=0pt,fill=black!3},
 bank/.style={cylinder,shape border rotate=90,aspect=.23,draw=greenline,fill=green,minimum height=17mm,minimum width=29mm,align=center,font=\large},
 a/.style={->,line width=.9pt,shorten >=1pt},
 frame/.style={draw=black!65,dashed,line width=.8pt,inner sep=5mm,rounded corners=0pt},
 tag/.style={font=\small,text=black!65,align=center}]
'''
END='\n\\end{tikzpicture}\n\\end{document}\n'

main=r'''
\node[data,text width=28mm] (im) at (0,0) {\includegraphics[width=27mm]{input.jpg}\\Input image $I$};
\node[frozen] (enc) at (4,0) {CLIP Vision\\Encoder};
\node[learn,text width=37mm] (fuse) at (9,0) {Visual--Semantic\\Alignment};
\node[learn] (dec) at (14,0) {Transformer\\Decoder\\{\small Beam search, $K=5$}};
\node[b,fill=white] (rr) at (18,0) {Caption\\Reranking};
\node[data,text width=27mm] (out) at (22,0) {Final\\caption};
\foreach \s/\t in {im/enc,enc/fuse,fuse/dec,dec/rr,rr/out}\draw[a](\s)--(\t);



\node[data] (train) at (0,3.7) {TRAIN captions};
\node[frozen,text width=35mm] (build) at (4.2,3.7) {Semantic Bank\\Construction};
\node[bank] (bn) at (8.5,3.7) {Noun bank};
\node[bank] (bv) at (12.4,3.7) {Verb bank};
\draw[a](train)--(build);
\draw[a](build.east)--(bn.west);
\draw[a](build.north)--++(0,.9)-|(bv.north);
\draw[a](bn.south)--++(0,-.55)-|(fuse.north west);
\draw[a](bv.south)--++(0,-.9)-|(fuse.north east);
\begin{scope}[on background layer]
\node[frame,fit=(train)(build)(bn)(bv),label={[font=\large]above:Offline preparation}] {};
\end{scope}
\node[data,text width=42mm] (evid) at (18,-2.4) {Image--text match\\Object consistency};
\draw[a](evid)--(rr);
\node[tag] at (4,-1.4) {Frozen encoder};
\node[tag] at (11.5,-1.4) {Trainable captioning model};
'''

m1=r'''
\node[data,text width=40mm,minimum height=23mm] (cap) at (0,0) {TRAIN captions\\\rule{35mm}{.3pt}\\\textit{A person riding a bicycle.}};
\node[b,text width=35mm] (pos) at (5,0) {POS Tagging +\\Lemmatization\\{\small spaCy}};
\node[b,text width=31mm] (filter) at (9.3,0) {Filter + Deduplicate\\{\small Frequency $\geq5$}};
\draw[a](cap)--(pos);\draw[a](pos)--(filter);
\node[data,text width=34mm] (n) at (13.8,2) {Noun lemmas\\\textit{person, bicycle, \ldots}};
\node[data,text width=34mm] (v) at (13.8,-2) {Verb lemmas\\\textit{ride, stand, \ldots}};
\draw[a](filter.east)--++(.45,0)|-(n.west);
\draw[a](filter.east)--++(.45,0)|-(v.west);
\node[data,text width=48mm,minimum height=20mm] (np) at (19.2,2) {Object prompts\\\rule{42mm}{.3pt}\\\textit{a photo of a bicycle}};
\node[data,text width=48mm,minimum height=20mm] (vp) at (19.2,-2) {Verb prompts\\\rule{42mm}{.3pt}\\\textit{a photo contains the action of ride}};
\draw[a](n)--(np);\draw[a](v)--(vp);
\node[frozen,text width=32mm,minimum height=22mm] (enc) at (25,0) {CLIP Text\\Encoder\\{\small Frozen}};
\draw[a](np.east)--++(.6,0)|-([yshift=3mm]enc.west);
\draw[a](vp.east)--++(.6,0)|-([yshift=-3mm]enc.west);
\node[bank] (bn) at (32,2) {Noun bank\\$B_n$};
\node[bank] (bv) at (32,-2) {Verb bank\\$B_v$};
\draw[a]([yshift=3mm]enc.east)--++(.6,0)|-node[pos=.83,above,font=\small]{$L_2$ normalization}(bn.west);
\draw[a]([yshift=-3mm]enc.east)--++(.6,0)|-node[pos=.83,above,font=\small]{$L_2$ normalization}(bv.west);
\begin{scope}[on background layer]
\node[frame,fit=(cap)(pos)(filter)(n)(v)(np)(vp)(enc)(bn)(bv),label={[font=\Large]above:Semantic Bank Construction -- Offline}] {};
\end{scope}
'''

m2=r'''
\node[bank] (bn) at (2,4) {Noun bank $B_n$};
\node[learn] (na) at (6,4) {Learned\\Aggregation};
\node[data,text width=24mm] (pn) at (10,4) {Noun\\prototypes $P_n$};
\draw[a](bn)--(na);\draw[a](na)--(pn);
\node[bank] (bv) at (18,4) {Verb bank $B_v$};
\node[learn] (va) at (22,4) {Learned\\Aggregation};
\node[data,text width=24mm] (pv) at (26,4) {Verb\\prototypes $P_v$};
\draw[a](bv)--(va);\draw[a](va)--(pv);
\node[data,text width=22mm] (vin) at (-2,0) {Visual\\features $V$};
\foreach \x/\title/\u/\t in {3/Object Alignment 1/V/T_1,12/Object Alignment 2/V_1/T_2,21/Relation Alignment/V_o/T_r}{
 \node[learn,text width=29mm,minimum height=20mm] (sa\x) at (\x,0) {Self-attention\\{\small Add \& Norm + FFN}};
 \node[learn,text width=29mm,minimum height=18mm] (rw\x) at (\x+3.8,0) {Cosine\\Reweighting};
 \node[learn,text width=29mm,minimum height=20mm] (ca\x) at (\x,-3) {Cross-attention\\{\small Add \& Norm + FFN}};
 \node[learn,text width=29mm] (g\x) at (\x,-5.7) {Gated Fusion};
 \draw[a](sa\x)--(ca\x);\draw[a](ca\x)--(g\x);
 \draw[a](rw\x.south)|-node[pos=.22,right,font=\small]{$\t$}(ca\x.east);
 \draw[a](sa\x.west)--++(-.5,0)|-(g\x.west);
 \begin{scope}[on background layer]
 \node[frame,fit=(sa\x)(rw\x)(ca\x)(g\x),label={[font=\Large]above:\title}] (f\x) {};
 \end{scope}
}
\draw[a](vin)--(sa3);
\draw[a](vin.north)--++(0,1.7)-|(rw3.north);
\draw[a](pn.south)--++(0,-.65)-|(rw3.north);
\node[data,text width=21mm] (v1) at (3,-8) {$V_1$};
\node[data,text width=26mm] (vo) at (12,-8) {Object memory\\$V_o$};
\node[data,text width=26mm] (vr) at (21,-8) {Relation memory\\$V_r$};
\draw[a](g3)--(v1);\draw[a](g12)--(vo);\draw[a](g21)--(vr);
\draw[a](v1.east)--++(4.6,0)--++(0,9.6)-|(sa12.north);
\draw[a](12,1.6)-|(rw12.north);
\draw[a](vo.east)--++(4.6,0)--++(0,9.6)-|(sa21.north);
\draw[a](21,1.6)-|(rw21.north);
\draw[a](rw3.east)--++(.45,0)--++(0,2.35)-|node[pos=.6,above,font=\small]{$T_1$}(rw12.north);
\draw[a](pv.south)--++(0,-.65)-|(rw21.north);
\node[tag] at (16.5,-9.4) {$V_o$ and $V_r$ feed the two decoder cross-attention branches separately.};
\node[tag] at (7,-9.4) {Orange: trainable blocks};
'''

for name,body in [('01_pipeline',main),('02_M1',m1),('03_M2',m2)]:
    (ROOT/(name+'.tex')).write_text(PRE+body+END,encoding='utf-8')
    subprocess.run([r'C:\KhoaLuanTotNghiep\BaiBao\tools\tectonic.exe',name+'.tex'],cwd=ROOT,check=True,capture_output=True)
    d=fitz.open(ROOT/(name+'.pdf'))
    d[0].get_pixmap(matrix=fitz.Matrix(2,2)).save(ROOT/(name+'.png'))
    print(name,d[0].rect)
