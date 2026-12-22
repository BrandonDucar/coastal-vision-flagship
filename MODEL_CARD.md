# Model card — coastal-vision 1.0.0

**Task.** Route Coastal Freeze Co. content thumbnails into three known lanes
(ai_food_character_scene / marine_ai_scene / photographic_food_closeup) and
flag visual-QA failure shapes before publishing. Not a general classifier,
not for people, faces, identity, or safety decisions.

**Model.** 187-dim hand-built features (colour histograms, HOG, uniform LBP,
edge orientation, spatial colour, blur/exposure/flatness scalars) -> standardised
softmax regression, Adam (lr 0.01, 500 epochs), L2=3.0, balanced class weights.
kNN-3 baseline reported alongside. No pretrained weights, no external data, $0.

**Data.** 73 real pipeline thumbnails (16/36/21), eye-curated labels,
pHash-deduped, provenance + SHA-256 in `data/manifest.json`. Beach camera
frame and flat text-card are QA samples only (too few/correlated to train on).
No family/people photos. Synthetic benchmark (600 procedural) reported
separately and never blended.

**Metrics.** Held-out (22): accuracy 0.864, macro-F1 0.819, ECE 0.088,
log-loss 0.283. 3-fold CV 0.822 ± 0.021. kNN 0.773, majority 0.500.
Synthetic test (152): 0.901. Full per-class, reliability bins and failure
cases in `artifacts/metrics.json`.

**Known failures / risks.** Closed-set: OOD beach frame -> food closeup at
0.989. Food-vs-food is the error boundary. Series palette sharing makes CV
optimistic. Single curator. QA pixel statistics cannot catch flat templates
(measured: real scene flatter than text card); motion + a human look do.
Verdict wording is `no-automated-flags`, never "passed".

**Thresholds.** QA thresholds are extreme-only and recorded in every receipt
(`src/coastal_vision/qa.py`); blur Laplacian-variance < 0.0005 at 256px,
flat fraction > 0.95, clipping > 0.35, static < 1% changed pixels,
duplicate pHash Hamming <= 6.

## Reproducing the reported metrics

```bash
pip install .
coastal-vision evaluate   # writes artifacts/metrics.json
python -m unittest discover -s tests
```
