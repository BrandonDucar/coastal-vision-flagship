"""Classical computer-vision features, implemented in numpy (no OpenCV/sklearn).

Every descriptor here is written from first principles so the maths is
inspectable and the dependency surface is numpy + Pillow only.
"""
from __future__ import annotations
import numpy as np
from PIL import Image

SIZE = 64

def load_array(path, size=SIZE):
    """Load as float32 RGB in [0,1], resized square.

    Original aspect ratio is deliberately NOT retained as a feature: in the
    bundled dataset marine scenes are landscape and food scenes portrait, so
    aspect would be a trivial leakage shortcut, not vision.
    """
    with Image.open(path) as im:
        im = im.convert("RGB").resize((size, size), Image.LANCZOS)
        return np.asarray(im, dtype=np.float32) / 255.0

def to_gray(a): return a @ np.array([0.299, 0.587, 0.114], dtype=np.float32)

def rgb_to_hsv(a):
    r,g,b = a[...,0],a[...,1],a[...,2]
    mx, mn = a.max(2), a.min(2); c = mx-mn
    h = np.zeros_like(mx); nz = c > 1e-9
    idx = nz & (mx==r); h[idx] = ((g-b)[idx]/c[idx]) % 6
    idx = nz & (mx==g); h[idx] = (b-r)[idx]/c[idx] + 2
    idx = nz & (mx==b); h[idx] = (r-g)[idx]/c[idx] + 4
    h /= 6.0
    s = np.where(mx>1e-9, c/np.maximum(mx,1e-9), 0)
    return np.stack([h,s,mx],2)

def _hist(x, bins, lo=0.0, hi=1.0, weights=None):
    h,_ = np.histogram(x, bins=bins, range=(lo,hi), weights=weights)
    h = h.astype(np.float64); return h/(h.sum()+1e-12)

def color_histograms(a):
    hsv = rgb_to_hsv(a)
    # Hue weighted by saturation: grey pixels have meaningless hue.
    parts = [_hist(a[...,i].ravel(),8) for i in range(3)]
    parts += [_hist(hsv[...,0].ravel(),12,weights=hsv[...,1].ravel()),
              _hist(hsv[...,1].ravel(),8), _hist(hsv[...,2].ravel(),8)]
    return np.concatenate(parts)

def gradients(gray):
    p = np.pad(gray,1,mode="edge")
    gx = (p[:-2,2:]+2*p[1:-1,2:]+p[2:,2:] - p[:-2,:-2]-2*p[1:-1,:-2]-p[2:,:-2])/8
    gy = (p[2:,:-2]+2*p[2:,1:-1]+p[2:,2:] - p[:-2,:-2]-2*p[:-2,1:-1]-p[:-2,2:])/8
    return gx, gy

def hog(gray, cells=4, bins=6):
    """Histogram of Oriented Gradients (unsigned), L2-normalised per cell."""
    gx,gy = gradients(gray); mag=np.hypot(gx,gy); ang=np.arctan2(gy,gx)%np.pi
    h,w = gray.shape; out=[]
    for i in range(cells):
        for j in range(cells):
            ys,xs = slice(i*h//cells,(i+1)*h//cells), slice(j*w//cells,(j+1)*w//cells)
            v,_ = np.histogram(ang[ys,xs],bins=bins,range=(0,np.pi),weights=mag[ys,xs])
            out.append(v/(np.linalg.norm(v)+1e-9))
    return np.concatenate(out)

def lbp_histogram(gray):
    """Uniform Local Binary Patterns: 10 bins (9 uniform + 1 non-uniform)."""
    p=np.pad(gray,1,mode="edge"); c=p[1:-1,1:-1]
    neigh=[p[:-2,:-2],p[:-2,1:-1],p[:-2,2:],p[1:-1,2:],p[2:,2:],p[2:,1:-1],p[2:,:-2],p[1:-1,:-2]]
    bits=np.stack([(n>=c).astype(np.int32) for n in neigh])  # 8,H,W
    transitions=np.sum(bits!=np.roll(bits,1,axis=0),axis=0)
    ones=np.sum(bits,axis=0)
    code=np.where(transitions<=2, ones, 9)
    return _hist(code.ravel(),10,0,10)

def laplacian_variance(gray):
    p=np.pad(gray,1,mode="edge")
    lap=p[:-2,1:-1]+p[2:,1:-1]+p[1:-1,:-2]+p[1:-1,2:]-4*p[1:-1,1:-1]
    return float(lap.var())

def flat_stats(a):
    q=(np.clip(a,0,0.999)*8).astype(np.int32)
    codes=(q[...,0]*64+q[...,1]*8+q[...,2]).ravel()
    _,counts=np.unique(codes,return_counts=True)
    gray=to_gray(a); gx,gy=gradients(gray); mag=np.hypot(gx,gy)
    return {"dominant_color_share":float(counts.max()/codes.size),
            "distinct_quantized_colors":int(len(counts)),
            "flat_pixel_fraction":float((mag<0.02).mean()),
            "edge_density":float((mag>0.10).mean())}

def exposure_stats(a):
    g=to_gray(a)
    return {"mean_luma":float(g.mean()),"luma_std":float(g.std()),
            "clipped_dark":float((g<0.02).mean()),"clipped_bright":float((g>0.98).mean()),
            "p05":float(np.percentile(g,5)),"p95":float(np.percentile(g,95))}

def extract(a):
    """Fixed-length feature vector. Layout is versioned in FEATURE_LAYOUT."""
    gray=to_gray(a); gx,gy=gradients(gray); mag=np.hypot(gx,gy)
    ang=np.arctan2(gy,gx)%np.pi
    fs, es = flat_stats(a), exposure_stats(a)
    scalars=np.array([fs["dominant_color_share"],fs["distinct_quantized_colors"]/512,
        fs["flat_pixel_fraction"],fs["edge_density"],es["mean_luma"],es["luma_std"],
        es["clipped_dark"],es["clipped_bright"],np.log1p(laplacian_variance(gray)*1e4)/10,
        float(mag.mean()),float(mag.std())],dtype=np.float64)
    # 2x2 spatial colour means keep coarse layout (sky over sea etc.)
    h,w,_=a.shape
    spatial=np.concatenate([a[i*h//2:(i+1)*h//2,j*w//2:(j+1)*w//2].reshape(-1,3).mean(0)
                            for i in range(2) for j in range(2)])
    return np.concatenate([color_histograms(a),hog(gray),lbp_histogram(gray),
        _hist(ang.ravel(),6,0,np.pi,weights=mag.ravel()),spatial,scalars]).astype(np.float64)

FEATURE_LAYOUT={"color_histograms":52,"hog_4x4x6":96,"uniform_lbp":10,
                "edge_orientation":6,"spatial_2x2_rgb":12,"scalars":11}  # total 187

def phash(a, hash_size=8):
    """DCT perceptual hash (64-bit) on luma."""
    g=to_gray(a) if a.ndim==3 else a
    im=Image.fromarray((np.clip(g,0,1)*255).astype(np.uint8)).resize((32,32),Image.LANCZOS)
    x=np.asarray(im,dtype=np.float64)
    n=32; k=np.arange(n)
    dct=np.cos((2*k[None,:]+1)*k[:,None]*np.pi/(2*n)); dct[0]*=1/np.sqrt(2)
    coeff=(dct@x@dct.T)[:hash_size,:hash_size]
    bits=coeff>np.median(coeff)
    return int("".join("1" if b else "0" for b in bits.ravel()),2)

def hamming(x,y): return bin(x^y).count("1")

def motion(a,b,threshold=0.08):
    """Frame differencing: fraction of pixels that actually changed."""
    d=np.abs(to_gray(a)-to_gray(b))
    return {"changed_pixel_fraction":float((d>threshold).mean()),
            "mean_abs_diff":float(d.mean()),"p99_abs_diff":float(np.percentile(d,99))}
