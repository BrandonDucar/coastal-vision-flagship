import numpy as np
from .data import LABELS,SYNTH_LABELS,load_real,synthetic,features_for,train_matrix
from .model import SoftmaxRegression,KNN
from .metrics import report,stratified_split,stratified_folds

def evaluate_real(root="data/real",seed=7,l2=3.0):
    paths,arrays,y=load_real(root)
    tr,te=stratified_split(y,0.30,seed)          # split BEFORE augmentation
    Xtr,ytr,n_aug=train_matrix(arrays,y,tr,seed)
    Xte=features_for([arrays[i] for i in te])
    clf=SoftmaxRegression(l2=l2,seed=seed).fit(Xtr,ytr,LABELS)
    proba=clf.predict_proba(Xte)
    knn=KNN(3).fit(Xtr,ytr,LABELS)
    # 3-fold CV (augmentation inside each training fold only)
    cv=[]
    for f in stratified_folds(y,3,seed):
        tri=np.array([i for i in range(len(y)) if i not in set(f.tolist())])
        Xf,yf,_=train_matrix(arrays,y,tri,seed)
        m=SoftmaxRegression(l2=l2,seed=seed).fit(Xf,yf,LABELS)
        cv.append(report(y[f],m.predict(features_for([arrays[i] for i in f])),LABELS)["accuracy"])
    return {"dataset":"REAL pipeline thumbnails, eye-curated labels",
      "real_n_total":int(len(y)),"real_n_per_class":{l:int((y==i).sum()) for i,l in enumerate(LABELS)},
      "train_real":int(len(tr)),"test_real":int(len(te)),"train_augmentations":int(n_aug),
      "split":"stratified 70/30 seed=7, before augmentation, pHash-deduped, aspect ratio excluded",
      "softmax_test":report(y[te],proba.argmax(1),LABELS,proba,[paths[i] for i in te]),
      "knn3_test":report(y[te],knn.predict(Xte),LABELS),
      "majority_baseline_accuracy":round(float(max((y[te]==i).mean() for i in range(len(LABELS)))),4),
      "cv3_accuracy_folds":cv,"cv3_accuracy_mean":round(float(np.mean(cv)),4),
      "cv3_accuracy_std":round(float(np.std(cv)),4),
      "loss_history":[round(x,4) for x in clf.loss_history]}, clf, (paths,arrays,y,tr,te)

def evaluate_synthetic(n_per_class=150,seed=42):
    arrays,y=synthetic(n_per_class,seed)
    tr,te=stratified_split(y,0.25,seed)
    Xtr=features_for([arrays[i] for i in tr]); Xte=features_for([arrays[i] for i in te])
    clf=SoftmaxRegression(l2=1.0,seed=seed).fit(Xtr,y[tr],SYNTH_LABELS)
    proba=clf.predict_proba(Xte); knn=KNN(3).fit(Xtr,y[tr],SYNTH_LABELS)
    return {"dataset":"SYNTHETIC procedural benchmark (NOT real-world evidence)",
      "synthetic_n_total":int(len(y)),"per_class":n_per_class,
      "train":int(len(tr)),"test":int(len(te)),
      "softmax_test":report(y[te],proba.argmax(1),SYNTH_LABELS,proba),
      "knn3_test":report(y[te],knn.predict(Xte),SYNTH_LABELS)}
