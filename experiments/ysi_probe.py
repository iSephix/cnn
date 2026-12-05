"""Experimental Ysi structural substrate. Run: python experiments/ysi_probe.py.
Not an ARC solver change. The same leaf is used throughout to isolate topology.
"""
import functools, hashlib, time, json
T=((1,2,3,4,5),(2,-1,4,-3,3),(3,-4,-1,2,4),(4,3,-2,-1,2),(5,4,2,3,2))
P=2**31-1
X=(2,3,5,7,11)
def mul(a,b,table=T,p=None):
    c=[0]*len(a)
    for i,x in enumerate(a):
        for j,y in enumerate(b):
            t=table[i][j]
            c[abs(t)-1]+=(1 if t>0 else -1)*x*y
    return tuple(z%p if p else z for z in c)
@functools.lru_cache(None)
def trees(n):
    if n==1:return (None,)
    return tuple((a,b) for k in range(1,n) for a in trees(k) for b in trees(n-k))
@functools.lru_cache(None)
def encode(t,mode):
    if t is None:return {'ysi':X,'mod':X,'quat':X[:4],'hash':b'x','real':2}[mode]
    a,b=(encode(s,mode) for s in t)
    if mode=='ysi':return mul(a,b)
    if mode=='mod':return mul(a,b,p=P)
    if mode=='quat':return mul(a,b,tuple(tuple(r[:4]) for r in T[:4]))
    if mode=='real':return a*b
    return hashlib.blake2b(a+b,digest_size=16).digest() if t[0] is not None and t[1] is not None else hashlib.blake2b(bytes([len(a)])+a+bytes([len(b)])+b,digest_size=16).digest()
def run(n=11):
    results={}
    for mode in ('real','quat','ysi','mod','hash'):
        start=time.perf_counter(); unique=[]
        for k in range(1,n+1):
            unique.append(len({encode(t,mode) for t in trees(k)}))
        results[mode]={'unique_by_degree':unique,'seconds':time.perf_counter()-start}
    print(json.dumps(results,indent=2))
def learning():
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import balanced_accuracy_score
    for mode in ['ysi','mod','hash']:
        def dataset(ns):
            f=[];y=[]
            for n in ns:
                for t in trees(n):
                    v=list(encode(t,mode))
                    if mode=='ysi':
                        v=np.array(v,dtype=float);v=v/np.linalg.norm(v)
                    f.append(v);y.append(int(t[0] is None))
            return f,y
        a,b=dataset(range(4,9));c,d=dataset(range(9,12))
        m=make_pipeline(StandardScaler(),LogisticRegression(class_weight='balanced',max_iter=1000))
        m.fit(a,b);print(mode,balanced_accuracy_score(d,m.predict(c)))
if __name__=='__main__':
    import sys
    run()
    if '--learning' in sys.argv:learning()
