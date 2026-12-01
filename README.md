# sparse-panel-modelling

Smooth levels from sparse, gappy panels, on hourly PM2.5 and PM10 from 12 Beijing stations. This repo holds
everything for the blog post [Smooth Levels from Sparse, Gappy Panels](https://huggingface.co/blog/prteek/sparse-panel-modelling)
on Hugging Face: the write-up, the code it runs, and the Hugging Face artefacts built from the same code.

**Blog:** https://huggingface.co/blog/prteek/sparse-panel-modelling · **Live app:** https://huggingface.co/spaces/prteek/sparse-panel-demo · **Model:** https://huggingface.co/prteek/sparse-panel-demo · **Data:** https://huggingface.co/datasets/prteek/sparse-panel-demo

## Common tasks

```bash
uv sync                                                    # library + app + blog + dev groups

QUARTO_PYTHON=.venv/bin/python quarto render blog/index.qmd # blog markdown + assets/ figures (~1 min; downloads data on first run)
uv run python -m sparse_panel.cv                           # re-run the blog's CV (slow; rewrites results/)

uv run python dataset/precompute.py                        # demo tables in outputs/ (~20 s)
uv run python space/app.py                                 # app on http://127.0.0.1:7860
uv run hf publish -m "message" space                       # publish (targets: dataset, space, model; default all)

uv run pytest -q
```

## Publishing from CI

Pushes to `main` publish to Hugging Face through `.github/workflows/` (each can also be run by hand), using the
`HF_TOKEN` repository secret:

- `publish-space.yml`: when `space/` changes; uploads the app and waits until the Space runs it
  (restarting it once if the upload didn't trigger a rebuild)
- `publish-model.yml`: when `sparse_panel/model.py` or `model/` changes; runs the example, then uploads
- `publish-dataset.yml`: when the dataset card changes; uploads the card only. The tables are rebuilt with
  `precompute.py` and published by hand (`uv run hf publish -m "message" dataset`), so the published predictions
  stay exactly the ones fitted and checked locally.

The blog's sparse data depends on the order the station files are stacked in, which is pinned in
`sparse_panel.data.BLOG_STATION_ORDER`; the test fails if the data stops matching.

Project notes for the blog post, the demo and the repo: `overview.txt` (why, objectives, metrics, baseline,
bottleneck, files), `telemetry.txt` (what was tried and decided, and why), `todolist.txt` (what's next).

Data: Beijing Multi-Site Air Quality, Song Chen (2017), UCI Machine Learning Repository, CC BY 4.0.
