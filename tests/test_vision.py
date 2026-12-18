import os, sys, tempfile, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","src"))
import numpy as np
from PIL import Image, ImageFilter
from coastal_vision.features import *
from coastal_vision.model import SoftmaxRegression, KNN
from coastal_vision.metrics import report, stratified_split, stratified_folds
from coastal_vision.data import synthetic, features_for, augment
from coastal_vision.qa import qa_image

R=np.random.default_rng(0)
class Features(unittest.TestCase):
    def setUp(self): self.a=R.random((64,64,3)).astype(np.float32)
    def test_dim_and_finite(self):
        v=extract(self.a); self.assertEqual(len(v),sum(FEATURE_LAYOUT.values())); self.assertTrue(np.isfinite(v).all())
    def test_hsv_primaries(self):
        a=np.array([[[1,0,0],[0,1,0],[0,0,1],[1,1,1]]],dtype=np.float32); h=rgb_to_hsv(a)[0]
        self.assertAlmostEqual(h[0,0],0,3); self.assertAlmostEqual(h[1,0],1/3,3)
        self.assertAlmostEqual(h[2,0],2/3,3); self.assertEqual(h[3,1],0)
    def test_hog_vertical_edge(self):
        g=np.zeros((64,64),np.float32); g[:,32:]=1
        v=hog(g).reshape(16,6); self.assertGreater(v[:,0].max(),0.9)  # gradient is horizontal
    def test_lbp_flat_is_uniform(self):
        h=lbp_histogram(np.full((32,32),0.5,np.float32)); self.assertAlmostEqual(h[8],1.0)
    def test_blur_reduces_laplacian(self):
        im=Image.fromarray((self.a*255).astype(np.uint8))
        b=np.asarray(im.filter(ImageFilter.GaussianBlur(3)),dtype=np.float32)/255
        self.assertLess(laplacian_variance(to_gray(b)),laplacian_variance(to_gray(self.a))/5)
    def test_phash_near_duplicate(self):
        self.assertLessEqual(hamming(phash(self.a),phash(np.clip(self.a*1.05,0,1))),6)
        self.assertGreater(hamming(phash(self.a),phash(R.random((64,64,3)).astype(np.float32))),6)
    def test_motion(self):
        self.assertEqual(motion(self.a,self.a)["changed_pixel_fraction"],0)
        self.assertGreater(motion(self.a,1-self.a)["changed_pixel_fraction"],0.5)
    def test_exposure_clipping(self):
        self.assertEqual(exposure_stats(np.zeros((8,8,3),np.float32))["clipped_dark"],1.0)
class Model(unittest.TestCase):
    def test_softmax_learns_and_probabilities_sum(self):
        rng=np.random.default_rng(1); X=np.vstack([rng.normal(m,0.5,(40,6)) for m in (-3,0,3)])
        y=np.repeat([0,1,2],40); c=SoftmaxRegression(l2=0.1).fit(X,y,list("abc"))
        self.assertGreater((c.predict(X)==y).mean(),0.95)
        np.testing.assert_allclose(c.predict_proba(X).sum(1),1,atol=1e-9)
        self.assertLess(c.loss_history[-1],c.loss_history[0])
    def test_save_load(self):
        X=R.normal(size=(30,4)); y=np.repeat([0,1,2],10)
        c=SoftmaxRegression(epochs=50).fit(X,y,list("abc"))
        with tempfile.TemporaryDirectory() as d:
            c.save(f"{d}/m.npz",{"v":1}); m=SoftmaxRegression.load(f"{d}/m.npz")
            np.testing.assert_allclose(c.predict_proba(X),m.predict_proba(X)); self.assertEqual(m.meta,{"v":1})
    def test_knn(self):
        X=np.array([[0.],[0.1],[10.],[10.1]]); k=KNN(1).fit(X,np.array([0,0,1,1]),list("ab"))
        self.assertEqual(list(k.predict(np.array([[0.05],[9.9]]))),[0,1])
class MetricsData(unittest.TestCase):
    def test_report(self):
        r=report([0,0,1,1],[0,1,1,1],["a","b"],np.array([[.9,.1],[.4,.6],[.2,.8],[.1,.9]]),list("wxyz"))
        self.assertEqual(r["accuracy"],0.75); self.assertEqual(r["confusion_matrix"],[[1,1],[0,2]])
        self.assertEqual(len(r["failure_cases"]),1); self.assertIn("expected_calibration_error",r)
    def test_stratified_no_overlap(self):
        y=np.repeat([0,1,2],[16,36,21]); tr,te=stratified_split(y)
        self.assertFalse(set(tr)&set(te)); self.assertEqual(len(tr)+len(te),len(y))
        folds=stratified_folds(y,3); self.assertEqual(sorted(np.concatenate(folds).tolist()),list(range(len(y))))
    def test_synthetic_deterministic_and_balanced(self):
        a,y=synthetic(5,seed=3); b,_=synthetic(5,seed=3)
        self.assertEqual(len(a),20); np.testing.assert_array_equal(a[0],b[0])
    def test_augment_count(self): self.assertEqual(len(augment(R.random((64,64,3)).astype(np.float32),R)),3)
    def test_qa_never_says_passed_and_receipt_hashed(self):
        with tempfile.TemporaryDirectory() as d:
            p=f"{d}/black.png"; Image.new("RGB",(64,64),(0,0,0)).save(p)
            r=qa_image(p); self.assertEqual(r["verdict"],"flagged")
            self.assertIn("near_black_frame",r["flags"]); self.assertEqual(len(r["receipt_sha256"]),64)
            self.assertNotIn("passed",r["verdict"])
if __name__=="__main__": unittest.main()
