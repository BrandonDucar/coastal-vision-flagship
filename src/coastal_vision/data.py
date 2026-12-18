import os, numpy as np
from PIL import Image, ImageDraw, ImageFilter
from .features import load_array, extract

LABELS=["ai_food_character_scene","marine_ai_scene","photographic_food_closeup"]
SYNTH_LABELS=["checker_texture","diagonal_stripes","horizontal_bars","scattered_discs"]

def load_real(root="data/real"):
    paths,ys=[],[]
    for i,l in enumerate(LABELS):
        for f in sorted(os.listdir(os.path.join(root,l))):
            if f.endswith(".jpg"): paths.append(os.path.join(root,l,f)); ys.append(i)
    arrays=[load_array(p) for p in paths]
    return paths,arrays,np.array(ys)

def augment(a,rng):
    """Train-only augmentations. Counted as augmentations, never as samples."""
    outs=[a[:,::-1].copy()]                                     # horizontal flip
    outs.append(np.clip(a*rng.uniform(0.85,1.15)+rng.uniform(-0.05,0.05),0,1))  # exposure
    outs.append(np.roll(a,(int(rng.integers(-4,5)),int(rng.integers(-4,5))),(0,1))) # shift
    return outs

def features_for(arrays): return np.stack([extract(a) for a in arrays])

def train_matrix(arrays,y,idx,seed=7,augment_train=True):
    rng=np.random.default_rng(seed); X=[arrays[i] for i in idx]; Y=list(y[idx]); n_aug=0
    if augment_train:
        for i in idx:
            for a in augment(arrays[i],rng): X.append(a); Y.append(y[i]); n_aug+=1
    return features_for(X),np.array(Y),n_aug

def synthetic(n_per_class=150,seed=42,size=64):
    """Procedural benchmark, CLEARLY synthetic. Colour is drawn from the same
    distribution for every class so colour alone cannot solve it; noise, blur
    and occlusion are applied. Proves the pipeline at scale, nothing about
    real-world accuracy."""
    rng=np.random.default_rng(seed); arrays,ys=[],[]
    for c,label in enumerate(SYNTH_LABELS):
        for _ in range(n_per_class):
            fg=tuple(rng.integers(40,230,3)); bg=tuple(rng.integers(40,230,3))
            im=Image.new("RGB",(size,size),bg); d=ImageDraw.Draw(im)
            if label=="scattered_discs":
                for _ in range(rng.integers(5,13)):
                    x,y,r=rng.integers(0,size,2).tolist()+[int(rng.integers(4,13))]
                    d.ellipse([x-r,y-r,x+r,y+r],fill=fg)
            elif label=="horizontal_bars":
                h=int(rng.integers(4,11))
                for y in range(int(rng.integers(0,h)),size,2*h): d.rectangle([0,y,size,y+h],fill=fg)
            elif label=="checker_texture":
                s=int(rng.integers(6,15))
                for i in range(0,size,s):
                    for j in range(0,size,s):
                        if (i//s+j//s)%2: d.rectangle([i,j,i+s,j+s],fill=fg)
            else:
                w=int(rng.integers(3,9)); step=int(rng.integers(10,20))
                for o in range(-size,size,step): d.line([o,size,o+size,0],fill=fg,width=w)
            if rng.random()<0.4:  # occlusion
                x,y=rng.integers(0,size-16,2); d.rectangle([x,y,x+16,y+16],fill=tuple(rng.integers(0,255,3)))
            if rng.random()<0.4: im=im.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.5,1.6))))
            a=np.asarray(im,dtype=np.float32)/255
            a=np.clip(a+rng.normal(0,rng.uniform(0,0.06),a.shape),0,1).astype(np.float32)
            arrays.append(a); ys.append(c)
    return arrays,np.array(ys)
