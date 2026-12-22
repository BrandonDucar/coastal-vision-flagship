# Usage

Install:

```bash
pip install .
```

Commands:

- `coastal-vision evaluate` — real + synthetic metrics -> `artifacts/metrics.json`
- `coastal-vision train` — refit on all real data -> `artifacts/model.npz`
- `coastal-vision classify path/to.jpg` — route one image
- `coastal-vision qa frame.jpg --compare frame_later.jpg` — visual QA gate (exit 1 if flagged)
- `coastal-vision dedupe data/real` — pHash near-duplicate scan
- `coastal-vision demo` — regenerate the demo images

See `README.md` for the pipeline diagram and `MODEL_CARD.md` for metrics,
known failures, and thresholds.
