"""Softmax regression (Adam, L2, class weights) and a kNN baseline, in numpy."""
from __future__ import annotations
import json, numpy as np

class SoftmaxRegression:
    def __init__(self,l2=1.0,lr=0.01,epochs=500,seed=7):
        self.l2,self.lr,self.epochs,self.seed=l2,lr,epochs,seed
    def fit(self,X,y,labels):
        self.labels=list(labels); self.mu=X.mean(0); self.sd=X.std(0); self.sd[self.sd<1e-8]=1
        Z=(X-self.mu)/self.sd; n,d=Z.shape; C=len(labels)
        rng=np.random.default_rng(self.seed)
        W=rng.normal(0,0.01,(d,C)); b=np.zeros(C)
        counts=np.bincount(y,minlength=C).astype(float)
        w=(n/(C*np.maximum(counts,1)))[y]; w=w/w.mean()   # balanced class weights
        Y=np.eye(C)[y]; mW,vW=np.zeros_like(W),np.zeros_like(W); mb,vb=np.zeros_like(b),np.zeros_like(b); self.loss_history=[]
        for t in range(1,self.epochs+1):
            S=Z@W+b; S-=S.max(1,keepdims=True); P=np.exp(S); P/=P.sum(1,keepdims=True)
            if t%100==0 or t==1:
                self.loss_history.append(float(-np.mean(w*np.log(np.maximum(P[np.arange(n),y],1e-12)))+self.l2/n*np.sum(W*W)/2))
            G=(P-Y)*w[:,None]/n; gW=Z.T@G+self.l2/n*W; gb=G.sum(0)
            for par,g,m,v in ((W,gW,mW,vW),(b,gb,mb,vb)):
                m[:]=0.9*m+0.1*g; v[:]=0.999*v+0.001*g*g
                par[:]-=self.lr*(m/(1-0.9**t))/(np.sqrt(v/(1-0.999**t))+1e-8)
        self.W,self.b=W,b; return self
    def predict_proba(self,X):
        S=((X-self.mu)/self.sd)@self.W+self.b; S-=S.max(1,keepdims=True)
        P=np.exp(S); return P/P.sum(1,keepdims=True)
    def predict(self,X): return self.predict_proba(X).argmax(1)
    def save(self,path,meta=None):
        np.savez(path,W=self.W,b=self.b,mu=self.mu,sd=self.sd,
                 labels=np.array(self.labels),meta=np.array(json.dumps(meta or {})))
    @classmethod
    def load(cls,path):
        z=np.load(path,allow_pickle=False); o=cls()
        o.W,o.b,o.mu,o.sd=z["W"],z["b"],z["mu"],z["sd"]
        o.labels=list(z["labels"]); o.meta=json.loads(str(z["meta"])); return o

class KNN:
    def __init__(self,k=3): self.k=k
    def fit(self,X,y,labels):
        self.labels=list(labels); self.mu=X.mean(0); self.sd=X.std(0); self.sd[self.sd<1e-8]=1
        self.Z=(X-self.mu)/self.sd; self.y=y; return self
    def predict(self,X):
        Z=(X-self.mu)/self.sd; out=[]
        for z in Z:
            idx=np.argsort(np.sum((self.Z-z)**2,1))[:self.k]
            out.append(np.bincount(self.y[idx],minlength=len(self.labels)).argmax())
        return np.array(out)
