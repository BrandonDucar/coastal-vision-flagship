"""Visual QA gate for a content pipeline. Verdict is never 'passed':
automation flags known failure shapes; a human/agent still looks."""
import hashlib, json, os
from .features import load_array, to_gray, laplacian_variance, flat_stats, exposure_stats, phash, hamming, motion

MODEL_VERSION="coastal-vision-1.0.0"
# Thresholds are deliberately extreme-only. Measured on the bundled samples,
# the genuine rendered scene is FLATTER than the text card (flat fraction
# 0.904 vs 0.875, dominant share 0.537 vs 0.443 at 256px) -- pixel statistics
# alone cannot catch a flat template, the original framecheck lesson. Motion
# does separate them (see artifacts/qa_samples.json).
TH={"blur_laplacian_var_below":0.0005,"flat_fraction_above":0.95,"dominant_above":0.55,
    "clipped_above":0.35,"dark_mean_below":0.05,"static_changed_below":0.01,"duplicate_hamming_at_most":6}

def qa_image(path, compare=None, known_hashes=None):
    a=load_array(path,256); g=to_gray(a); fs,es=flat_stats(a),exposure_stats(a)
    blur=laplacian_variance(g); h=phash(a); flags=[]
    if blur<TH["blur_laplacian_var_below"]: flags.append("possibly_blurry_or_flat")
    if fs["flat_pixel_fraction"]>TH["flat_fraction_above"] and fs["dominant_color_share"]>0.35: flags.append("flat_template_suspect")
    if fs["dominant_color_share"]>TH["dominant_above"]: flags.append("single_color_dominant")
    if es["clipped_dark"]>TH["clipped_above"] or es["clipped_bright"]>TH["clipped_above"]: flags.append("exposure_clipping")
    if es["mean_luma"]<TH["dark_mean_below"]: flags.append("near_black_frame")
    mot=None
    if compare:
        mot=motion(a,load_array(compare,256))
        if mot["changed_pixel_fraction"]<TH["static_changed_below"]: flags.append("static_or_near_static")
    dupes=[]
    for name,other in (known_hashes or {}).items():
        d=hamming(h,other)
        if d<=TH["duplicate_hamming_at_most"]: dupes.append({"file":name,"hamming":d})
    if dupes: flags.append("near_duplicate")
    receipt={"file":os.path.basename(path),"model_version":MODEL_VERSION,
      "content_sha256":hashlib.sha256(open(path,'rb').read()).hexdigest(),
      "phash":hex(h),"verdict":"flagged" if flags else "no-automated-flags","flags":flags,
      "features":{"laplacian_variance":blur,**fs,**es},
      "motion_vs_compare":mot,"near_duplicates":dupes,"thresholds":TH,
      "note":"no-automated-flags is not a pass; frames still need a look."}
    receipt["receipt_sha256"]=hashlib.sha256(
        json.dumps(receipt,sort_keys=True,default=str).encode()).hexdigest()
    return receipt
