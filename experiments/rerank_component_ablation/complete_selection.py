"""Seven locked policies on saved features only; no reference access."""
import math
WEIGHTS={'D':(1,0,0),'C':(0,1,0),'O':(0,0,1),'DC':(3/7,4/7,0),'DO':(.5,0,.5),'CO':(0,4/7,3/7),'DCO':(.3,.4,.3)}

def choose(row,policy):
    w=WEIGHTS[policy];features=row['features']
    if len(features)!=5 or any(len(f)!=3 or any(not math.isfinite(v) for v in f) for f in features):raise ValueError('Need five finite D/C/O triples')
    return max(range(5),key=lambda i:(sum(a*b for a,b in zip(w,features[i])),-i))
