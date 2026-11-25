"""Gradio app: compare estimators of a smooth level on sparse, gappy air-quality data.

Reads the tables written by dataset/precompute.py: from DATA_DIR if set, else from an outputs/ folder
next to the app (on the Space) or at the repo root (run from the repo), otherwise from the Hugging Face dataset
HF_DATASET.
"""
import json
import os
from pathlib import Path

import gradio as gr
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

pio.templates.default = "ggplot2"

HF_DATASET = "prteek/sparse-panel-demo"
BLOG_URL = "https://huggingface.co/blog/prteek/sparse-panel-modelling"
LABEL_NOTES = {
    "regular": "About 1.2 hours a day, with two 20–60 day gaps per pollutant.",
    "sparse": "Thinned to 40% of the regular stations' hours.",
    "very sparse": "As regular, then only 15% of the observed days kept.",
    "long gap": "As regular, but the two gaps are 90–120 days long.",
    "dropped series": "One pollutant removed entirely; each panel shows the dropped one. "
                      "The joint network can rebuild it from the station's other pollutant.",
}
STYLE = {
    "joint": dict(color="#1f77b4", width=2),
    "single-target": dict(color="#9467bd", width=1.5, dash="dash"),
    "±15-day mean": dict(color="#ff7f0e", width=1.2),
}
DAY_TYPES = ["all", "observed", "unobserved", "gap"]
TRUTH_COLOR = "#2ca02c"  # visible on light and dark themes


def load() -> dict:
    here = Path(__file__).resolve().parent
    candidates = ([Path(os.environ["DATA_DIR"])] if "DATA_DIR" in os.environ
                  else [here / "outputs", here.parent / "outputs"])
    root = next((c for c in candidates if c.exists()), None)
    if root is None:
        from huggingface_hub import snapshot_download

        root = Path(snapshot_download(HF_DATASET, repo_type="dataset", allow_patterns=["*.parquet", "meta.json"]))
    tables = {f.stem: pd.read_parquet(f) for f in root.glob("*.parquet")}
    tables["meta"] = json.loads((root / "meta.json").read_text())
    return tables


def gap_spans(dates: pd.Series):
    d = dates.sort_values()
    block = (d.diff().dt.days != 1).cumsum()
    return d.groupby(block).agg(["min", "max"]).itertuples(index=False)


def figure(t: dict, rows: pd.DataFrame) -> go.Figure:
    titles = [f"{r.station} · {r.pollutant} ({r.area})" for r in rows.itertuples()]
    fig = make_subplots(rows=len(rows), cols=1, shared_xaxes=True, subplot_titles=titles, vertical_spacing=0.06)
    readings, preds = t["readings"], t["predictions"]
    for i, r in enumerate(rows.itertuples(), 1):
        sel = lambda d: d[(d["station"] == r.station) & (d["pollutant"] == r.pollutant)]
        first = i == 1
        s = sel(readings)
        fig.add_trace(go.Scatter(x=s["date"], y=s["value"], mode="markers", name="sparse readings",
                                 marker=dict(size=3 + 1.5 * s["n"], color="rgba(128,128,128,0.45)"),
                                 legendgroup="readings", showlegend=first), row=i, col=1)
        tr = sel(t["truth"])
        fig.add_trace(go.Scatter(x=tr["date"], y=tr["value"], mode="lines", name="31-day MA (truth)",
                                 line=dict(color=TRUTH_COLOR, width=2.5), legendgroup="truth", showlegend=first),
                      row=i, col=1)
        for name, style in STYLE.items():
            p = sel(preds[preds["estimator"] == name])
            fig.add_trace(go.Scatter(x=p["date"], y=p["pred"], mode="lines", name=name, line=style,
                                     legendgroup=name, showlegend=first), row=i, col=1)
        # after the traces: plotly skips shapes on subplots that have no traces yet
        for a, b in gap_spans(sel(t["gaps"])["date"]):
            fig.add_vrect(x0=a, x1=b, fillcolor="gold", opacity=0.25, line_width=0, layer="below", row=i, col=1)
        fig.update_yaxes(type="log", title_text="µg/m³", row=i, col=1)
    height, top = 260 * len(rows) + 110, 100
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=top, b=10), hovermode="x unified",
                      # legend sits in the top margin, clear of the first subplot title
                      legend=dict(orientation="h", y=1 + 45 / (height - top - 10), yanchor="bottom", x=0))
    return fig


def error_table(m: pd.DataFrame) -> str:
    """Markdown table, one row per day type and a column per estimator (narrow enough for the side column)."""
    tab = m.pivot_table(index="day_type", columns="estimator", values="error")
    days = m.groupby("day_type")["days"].max()
    best = tab.idxmin(axis=1)
    lines = ["| day type | " + " | ".join(STYLE) + " |", "|:--|" + "--:|" * len(STYLE)]
    for d in [c for c in DAY_TYPES if c in tab.index]:
        cells = [f"**{tab.loc[d, e]:.3f}**" if e == best[d] else f"{tab.loc[d, e]:.3f}" for e in STYLE]
        lines.append(f"| {d} ({days[d]:,}) | " + " | ".join(cells) + " |")
    return "\n".join(lines)


T = load()
# the error table in the narrow left column: compact, numbers on one line
CSS = """
#side table { font-size: 0.95em; }
#side th, #side td { padding: 4px 6px; }
#side td:not(:first-child) { white-space: nowrap; }
"""


def view(label: str, pollutant: str):
    group = T["labels"][T["labels"]["label"] == label]
    if label == "dropped series":
        pollutant = "dropped"
        rows = group.assign(pollutant=group["dropped"])
    else:
        rows = group.assign(pollutant=pollutant)
    m = T["metrics"][(T["metrics"]["label"] == label) & (T["metrics"]["pollutant"] == pollutant)]
    note = f"### {label.capitalize()} stations\n{LABEL_NOTES[label]} Shaded: gap blocks."
    return note, figure(T, rows), error_table(m), gr.update(visible=label != "dropped series")


with gr.Blocks(title="Sparse panel demo") as demo:
    gr.Markdown(
        "# Smooth levels from sparse, gappy data\n"
        "Hourly PM2.5 and PM10 from 12 Beijing monitoring stations are thinned to about 1.2 hourly readings a day, as in the "
        "blog post, with gaps; each station group is degraded further in its own way. "
        "Three estimators try to recover the slow underlying level: a **joint network** that models both "
        "pollutants together, the same network fitted to **one pollutant at a time**, and a **±15-day mean** of the "
        f"readings. The truth is the 31-day moving average of the full data. Method and discussion: [blog post]({BLOG_URL})."
    )
    with gr.Row(equal_height=False):
        with gr.Column(scale=2, min_width=360, variant="panel", elem_id="side"):
            label = gr.Dropdown(list(LABEL_NOTES), value="regular", label="Station group")
            pollutant = gr.Radio(["PM2.5", "PM10"], value="PM2.5", label="Pollutant")
            note = gr.Markdown()
            gr.Markdown("**Error against the 31-day MA** (mean absolute log error; 0.15 ≈ 15%)")
            table = gr.Markdown()
            gr.Markdown("Best in bold; day counts in brackets. observed: days with a reading · unobserved: no "
                        "reading, outside the gaps · gap: inside a gap block")
            gr.Markdown("Data: Beijing Multi-Site Air Quality, UCI Machine Learning Repository (CC BY 4.0). "
                        "Labels are assigned once with a fixed seed: each degraded group has one urban and one "
                        "suburban station.")
        with gr.Column(scale=5):
            plot = gr.Plot(show_label=False)

    outputs = [note, plot, table, pollutant]
    for control in (label, pollutant):
        control.change(view, [label, pollutant], outputs)
    demo.load(view, [label, pollutant], outputs)

if __name__ == "__main__":
    demo.launch(css=CSS)
