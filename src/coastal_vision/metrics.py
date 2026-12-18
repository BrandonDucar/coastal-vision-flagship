import numpy as np
def confusion(y,p,C):
    m=np.zeros((C,C),dtype=int)
    for a,b in zip(y,p): m[a,b]+=1
    return m
def report(y,p,labels,proba=None,names=None):
    y,p=np.asarray(y),np.asarray(p); C=len(labels); m=confusion(y,p,C); per={}
    for i,l in enumerate(labels):
        tp=m[i,i]; fp=m[:,i].sum()-tp; fn=m[i].sum()-tp
        pr=tp/(tp+fp) if tp+fp else 0.0; rc=tp/(tp+fn) if tp+fn else 0.0
        per[l]={"precision":round(float(pr),4),"recall":round(float(rc),4),
                "f1":round(float(2*pr*rc/(pr+rc)) if pr+rc else 0.0,4),"support":int(m[i].sum())}
    r={"n":int(len(y)),"accuracy":round(float((y==p).mean()),4),
       "macro_f1":round(float(np.mean([v["f1"] for v in per.values()])),4),
       "per_class":per,"confusion_matrix":m.tolist(),"labels":list(labels)}
    if proba is not None:
        conf=np.asarray(proba).max(1); correct=(y==p).astype(float); bins=[]; ece=0.0
        for lo in np.arange(0,1,0.2):
            s=(conf>=lo)&(conf<lo+0.2 if lo<0.8 else conf<=1.0)
            if s.sum():
                bins.append({"bin":f"{lo:.1f}-{lo+0.2:.1f}","n":int(s.sum()),
                             "mean_confidence":round(float(conf[s].mean()),4),
                             "accuracy":round(float(correct[s].mean()),4)})
                ece+=s.mean()*abs(conf[s].mean()-correct[s].mean())
        r["expected_calibration_error"]=round(float(ece),4); r["reliability_bins"]=bins
        r["log_loss"]=round(float(-np.mean(np.log(np.maximum(np.asarray(proba)[np.arange(len(y)),y],1e-12)))),4)
    if names is not None:
        r["failure_cases"]=[{"file":names[i],"true":labels[y[i]],"predicted":labels[p[i]],
            **({"confidence":round(float(np.asarray(proba)[i].max()),4)} if proba is not None else {})}
            for i in range(len(y)) if y[i]!=p[i]]
    return r
def stratified_split(y,test_frac=0.30,seed=7):
    rng=np.random.default_rng(seed); tr,te=[],[]
    for c in np.unique(y):
        idx=np.where(y==c)[0]; rng.shuffle(idx)
        k=max(1,round(len(idx)*test_frac)); te+=list(idx[:k]); tr+=list(idx[k:])
    return np.array(sorted(tr)),np.array(sorted(te))
def stratified_folds(y,k=3,seed=7):
    rng=np.random.default_rng(seed); folds=[[] for _ in range(k)]
    for c in np.unique(y):
        idx=np.where(y==c)[0]; rng.shuffle(idx)
        for i,x in enumerate(idx): folds[i%k].append(x)
    return [np.array(sorted(f)) for f in folds]
