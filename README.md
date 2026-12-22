# Coastal Vision

**Classical computer vision, written from first principles in numpy — no OpenCV, no scikit-learn, no pretrained model — doing a real job: routing and QA-gating the visual content of Coastal Freeze Co., a freeze-dried food business in Jupiter, Florida.**

HOG, uniform LBP, HSV/RGB histograms, DCT perceptual hashing, Laplacian blur, frame-difference motion, and a softmax regression trained with Adam are all implemented here directly, so every step of the maths is inspectable. Dependencies: numpy + Pillow.

![Held-out predictions](artifacts/demo_predictions.png)

## Results — real data (never blended with synthetic)

73 real pipeline thumbnails, **labels eye-curated from a contact sheet** (directory labels turned out to be dirty — see below), pHash-deduplicated, stratified 70/30 split **before** augmentation, aspect ratio deliberately excluded as a feature.

| class | real N | test N | precision | recall | F1 |
|---|---|---|---|---|---|
| ai_food_character_scene | 16 | 5 | 0.750 | 0.600 | 0.667 |
| marine_ai_scene | 36 | 11 | 0.917 | 1.000 | 0.957 |
| photographic_food_closeup | 21 | 6 | 0.833 | 0.833 | 0.833 |

- **Softmax held-out accuracy 0.864 (19/22), macro-F1 0.819, log-loss 0.283, ECE 0.088**
- kNN-3 baseline on the same features/split: **0.773** · majority baseline: **0.500**
- 3-fold CV accuracy: **0.822 ± 0.021** (0.840 / 0.792 / 0.833) — the number to trust more than the single split
- Train: 51 real + 153 augmentations (flip / exposure / shift), counted as augmentations, never as samples
- All 3 failures are listed in `artifacts/metrics.json` and visible in red above: a red pumpkin AI scene read as marine (0.84), a sandwich-summit AI scene read as a food closeup (0.78), and a strawberry-and-knife photo read as an AI scene (0.69). The food-vs-food boundary is the hard one; marine is essentially solved by colour+layout, which is exactly why the headline accuracy should not be oversold.

![Confusion matrix](artifacts/confusion_matrix.png)

**Small-N honesty:** 22 test images means one image is 4.5 accuracy points. This is a working router for one pipeline's known content lanes, not a general image classifier. Out-of-distribution proof: a real beach camera frame is classified `photographic_food_closeup` at **0.989 confidence** — closed-set softmax has no "none of these", and that failure is documented rather than hidden.

## Results — synthetic benchmark (separate, and not real-world evidence)

600 procedural images (checker / diagonal stripes / horizontal bars / scattered discs, 150 each), colour drawn from the *same* distribution for every class so colour alone cannot solve it, with noise, blur and occlusion. Test N=152: **softmax 0.901 accuracy, macro-F1 0.902, ECE 0.059**; kNN-3 0.803. This proves the feature+training pipeline at scale. It says nothing about real images.

## The data work was the interesting part

- **Directory labels were wrong.** The `anthro/` folder's thumbnails are mostly photographic food closeups (the source photo, not the animated character); two marine thumbnails are pure black frames. Training on folder names would have produced a confident, meaningless number. Every label here was assigned by looking at the image.
- **Classes were designed around what exists.** Real beach camera frames (6, highly correlated, one shoot) and the flat text-card (1 video) are far too few to be classifier classes, so they are bundled as QA-gate samples only. No family or people photos are used anywhere; ambiguous/equipment/people frames were excluded (`data/manifest.json` records every exclusion, source SHA-256 and pHash).
- **Leakage guards:** pHash near-duplicate dropped before splitting (the same paleta photo appeared twice, Hamming 4); split before augmentation; augmentation inside CV training folds only; **aspect ratio excluded** — marine scenes are landscape and food portrait, so aspect alone would have been a trivial shortcut that looks like vision.

## Visual QA gate

Born from a real incident (see [framecheck](https://dreamnet.ink)): flat text-card renders shipped to social feeds as blank screens because "verified" was a bare flag. The gate flags blur, exposure clipping, near-black frames, extreme flatness, near-duplicates (pHash) and static motion, and emits a hash-sealed receipt (content SHA-256, model version, features, thresholds). The verdict is **`no-automated-flags`, never "passed"** — frames still need a look.

Measured on the bundled samples (`artifacts/qa_samples.json`), and the lesson is counter-intuitive: **the genuine rendered scene is flatter than the text card** (flat-pixel fraction 0.904 vs 0.875, dominant-colour share 0.537 vs 0.443 at 256px), so pixel statistics alone cannot catch a flat template. Motion does separate them: text card 0.27% of pixels changed between t=7s and t=13s (flagged `static_or_near_static`) vs 1.40% for the scene.

## Architecture

```
image ─► 64x64 ─► features.py ── 187-dim vector
                    ├─ colour: RGB hists + saturation-weighted hue, S, V   (52)
                    ├─ HOG 4x4 cells x 6 unsigned orientations, L2/cell    (96)
                    ├─ uniform LBP (10) · edge orientation (6)
                    ├─ 2x2 spatial RGB means (12) · blur/exposure/flat scalars (11)
                 ─► model.py ──── softmax regression, Adam, L2, balanced
                                  class weights, standardised features
                                  (+ kNN baseline)
QA lane: 256px ─► qa.py ──────── flags + hash-sealed receipt JSON
```

## Use

```bash
pip install .
coastal-vision evaluate                 # real + synthetic metrics -> artifacts/metrics.json
coastal-vision train                    # refit on all real data -> artifacts/model.npz
coastal-vision classify path/to.jpg
coastal-vision qa frame.jpg --compare frame_later.jpg   # exit 1 if flagged
coastal-vision dedupe data/real
coastal-vision demo                     # regenerate the images above
python -m unittest discover -s tests    # 16 tests, no pytest needed
```

## Limitations

73 real images from one business's pipeline; single curator, no inter-annotator agreement; series variants (e.g. dolphin episodes) share palettes, so CV is optimistic versus truly unseen series; closed-set, no OOD rejection yet (the beach-frame failure above); 64px classical features will lose to a CNN on anything general — the point is a dependency-light, inspectable router+gate that runs anywhere for $0. Next steps: OOD threshold on max-probability/energy, series-grouped CV, and growing the food classes, which are where the errors live.

MIT © 2026 Brandon Ducar. See `MODEL_CARD.md` and `data/manifest.json`.

## Contributing

Issues and pull requests are welcome. Please run the test suite
(`python -m unittest discover -s tests`) before opening a pull request, and
keep changes dependency-light — the project runs on numpy + Pillow only.

## Citation

If you reference this work, please cite the repository: Brandon Ducar,
*Coastal Vision* (2026), https://github.com/BrandonDucar/coastal-vision-flagship
— metrics and data provenance live in `MODEL_CARD.md` and `data/manifest.json`.
