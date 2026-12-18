import argparse, json, os, sys
import numpy as np
from .data import LABELS, load_real, features_for, train_matrix
from .features import load_array, extract, phash, hamming
from .model import SoftmaxRegression
from .pipeline import evaluate_real, evaluate_synthetic
from .qa import qa_image, MODEL_VERSION

def main(argv=None):
    ap=argparse.ArgumentParser(prog="coastal-vision"); sub=ap.add_subparsers(dest="cmd",required=True)
    for name in ("train","evaluate","demo"):
        p=sub.add_parser(name); p.add_argument("--data",default="data/real"); p.add_argument("--out",default="artifacts")
    p=sub.add_parser("classify"); p.add_argument("image"); p.add_argument("--model",default="artifacts/model.npz")
    p=sub.add_parser("qa"); p.add_argument("image"); p.add_argument("--compare")
    p=sub.add_parser("dedupe"); p.add_argument("dir"); p.add_argument("--threshold",type=int,default=6)
    a=ap.parse_args(argv)
    if a.cmd in ("train","evaluate","demo"):
        os.makedirs(a.out,exist_ok=True)
        real,clf,(paths,arrays,y,tr,te)=evaluate_real(a.data)
        if a.cmd=="evaluate":
            out={"real":real,"synthetic":evaluate_synthetic()}
            json.dump(out,open(f"{a.out}/metrics.json","w"),indent=1); print(json.dumps(out,indent=1)); return 0
        if a.cmd=="train":
            # final model refit on ALL real data (test metrics stay from the split above)
            X,Y,n_aug=train_matrix(arrays,y,np.arange(len(y)))
            final=SoftmaxRegression(l2=3.0).fit(X,Y,LABELS)
            final.save(f"{a.out}/model.npz",{"version":MODEL_VERSION,"real_n":int(len(y)),
                "augmentations":int(n_aug),"note":"refit on all real data; reported metrics are from held-out split"})
            json.dump(real,open(f"{a.out}/real_metrics.json","w"),indent=1)
            print(f"saved {a.out}/model.npz  real_n={len(y)} augmentations={n_aug} held-out accuracy={real['softmax_test']['accuracy']}"); return 0
        from .demo import contact_sheet, confusion_image
        proba=clf.predict_proba(features_for([arrays[i] for i in te]))
        contact_sheet([paths[i] for i in te],y[te],proba.argmax(1),proba.max(1),LABELS,f"{a.out}/demo_predictions.png")
        confusion_image(real["softmax_test"]["confusion_matrix"],LABELS,f"{a.out}/confusion_matrix.png")
        print(f"wrote {a.out}/demo_predictions.png and {a.out}/confusion_matrix.png"); return 0
    if a.cmd=="classify":
        m=SoftmaxRegression.load(a.model); p=m.predict_proba(extract(load_array(a.image))[None])[0]
        print(json.dumps({"image":a.image,"predicted":m.labels[int(p.argmax())],
            "probabilities":{l:round(float(x),4) for l,x in zip(m.labels,p)},
            "model":m.meta},indent=1)); return 0
    if a.cmd=="qa":
        r=qa_image(a.image,compare=a.compare); print(json.dumps(r,indent=1,default=str))
        return 1 if r["flags"] else 0
    if a.cmd=="dedupe":
        files=[os.path.join(r,f) for r,_,fs in os.walk(a.dir) for f in fs if f.lower().endswith((".jpg",".png"))]
        hs={f:phash(load_array(f)) for f in sorted(files)}; pairs=[]
        ks=list(hs)
        for i in range(len(ks)):
            for j in range(i+1,len(ks)):
                d=hamming(hs[ks[i]],hs[ks[j]])
                if d<=a.threshold: pairs.append({"a":ks[i],"b":ks[j],"hamming":d})
        print(json.dumps({"scanned":len(ks),"near_duplicate_pairs":pairs},indent=1)); return 0
if __name__=="__main__": sys.exit(main())
