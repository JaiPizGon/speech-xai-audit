import sys; sys.path.insert(0,'src'); import numpy as np
from sxa import mdvr,audio
P=[]
for r in mdvr.index('data/mdvr','ReadText'):
    x,sr=audio.load_raw(r['path']); x=audio.resample(x-x.mean(),sr); n,h=400,160
    fr=np.lib.stride_tricks.sliding_window_view(x,n)[::h]; db=10*np.log10((fr**2).mean(1)+1e-12); P.append(np.percentile(db,[1,5,10,25,50,75,95]))
print('median over files of pct 1,5,10,25,50,75,95',np.median(P,0).round(1)); print('range p95-p5',np.round(np.percentile([p[6]-p[1] for p in P],[0,25,50,75,100]),1))
