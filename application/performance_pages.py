"""Artifact-backed scientific pages. No training or evaluation is launched."""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter, ImageOps
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

try:
    from .project_data import (LABELS, PINKS, dashboard_data, external_catalog,
                               load_evaluation, load_manifest, metric_row, read_csv)
except ImportError:
    from project_data import (LABELS, PINKS, dashboard_data, external_catalog,
                              load_evaluation, load_manifest, metric_row, read_csv)


def _source(name: str) -> str:
    return {"BUSBRA": "BUS-BRA", "GLOBAL": "Global"}.get(name, name)


def _percent(value) -> str:
    return f"{float(value) * 100:.2f}%" if value is not None and pd.notna(value) else "Unavailable"


def _chart(fig, key: str, height: int | None = None):
    # Streamlit's Plotly theme formats title.text; an omitted value becomes
    # the visible word "undefined" in the browser. Keep untitled charts empty.
    if fig.layout.title.text is None:
        fig.update_layout(title_text="")
    fig.update_layout(colorway=PINKS, font=dict(family="Inter, Arial, sans-serif", color="#252334"),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=15, r=15, t=45, b=20), height=height,
                      legend_title_text="", hovermode="closest")
    st.plotly_chart(fig, width="stretch", key=key, config={"displaylogo": False})


def _pretty_table(frame: pd.DataFrame, rates=None) -> pd.DataFrame:
    result = frame.copy()
    if "Source" in result:
        result["Source"] = result.Source.map(_source)
    rates = rates or ["Dice", "IoU", "Precision", "Recall", "PixelAccuracy", "Accuracy",
                      "BalancedAccuracy", "Specificity", "F1", "MacroF1", "AUC", "FPR", "MalignantRecall"]
    for name in rates:
        if name in result:
            result[name] = pd.to_numeric(result[name], errors="coerce").map(
                lambda x: f"{x * 100:.2f}%" if pd.notna(x) else "—")
    return result


def _show_confusion(evaluation: dict, key: str):
    matrices = evaluation["confusions"]
    if not matrices:
        st.info("No saved confusion matrix is available for this cohort.")
        return
    st.subheader("Three-class confusion matrix")
    left, right = st.columns([2, 1])
    source = left.selectbox("Confusion matrix dataset", list(matrices), format_func=_source,
                            key=f"{key}_cm_source")
    mode = right.radio("Display", ["Image counts", "Row-normalized (%)"],
                       key=f"{key}_cm_mode")
    frame = matrices[source].apply(pd.to_numeric, errors="coerce").fillna(0)
    if frame.empty:
        st.info("The matrix file is empty.")
        return
    counts = frame.to_numpy(dtype=float)
    denominator = counts.sum(axis=1, keepdims=True)
    normalized = np.divide(counts * 100, denominator, out=np.zeros_like(counts), where=denominator != 0)
    values = counts if mode == "Image counts" else normalized
    labels = [[str(int(v)) if mode == "Image counts" else f"{v:.1f}%" for v in row] for row in values]
    fig = go.Figure(go.Heatmap(z=values, x=list(frame.columns), y=list(frame.index),
                              colorscale=[[0, "#FFF5F8"], [1, "#AD1457"]],
                              text=labels, texttemplate="%{text}",
                              customdata=counts, hovertemplate="Actual %{y}<br>Predicted %{x}<br>Images %{customdata:.0f}<extra></extra>"))
    fig.update_xaxes(title="Predicted class")
    fig.update_yaxes(title="Actual class", autorange="reversed")
    _chart(fig, f"{key}_confusion", 390)
    good, total = int(np.trace(counts)), int(counts.sum())
    a, b, c = st.columns(3)
    a.metric("Correct predictions", good)
    b.metric("Incorrect predictions", total - good)
    c.metric("Three-class accuracy", _percent(good / total if total else None))
    recall = pd.DataFrame({"Actual class": frame.index, "Images": denominator.ravel().astype(int),
                           "Recall": [f"{counts[i, i] / denominator[i, 0] * 100:.2f}%"
                                      if denominator[i, 0] else "No reference images"
                                      for i in range(len(frame))]})
    st.dataframe(recall, hide_index=True, width="stretch")
    errors = [(int(counts[i, j]), str(frame.index[i]), str(frame.columns[j]))
              for i in range(len(frame)) for j in range(len(frame.columns)) if i != j and counts[i, j] > 0]
    if errors:
        count, actual, prediction = max(errors)
        st.caption(f"Largest error group: {count} {actual} images predicted {prediction}.")
    st.caption("BUS-BRA has no normal reference images. An empty normal row does not estimate normal-class performance.")


def _show_roc(evaluation: dict, key: str):
    curves = evaluation["rocs"]
    available = {source: frame for source, frame in curves.items()
                 if not frame.empty and {"Task", "FPR", "TPR"}.issubset(frame.columns)}
    if not available:
        st.info("ROC curves are unavailable. No curve is synthesized from an AUC value.")
        return
    st.subheader("ROC curves from saved image-level scores")
    names = {"malignancy_known_lesions": "Malignancy · known lesions",
             "presence_raw": "Presence · raw score", "presence_fused": "Presence · after fusion"}
    tasks = sorted(set().union(*(set(frame.Task) for frame in available.values())))
    task = st.selectbox("ROC task", tasks, format_func=lambda x: names.get(x, x), key=f"{key}_roc_task")
    sources = [source for source, frame in available.items() if frame.Task.eq(task).any()]
    selected = st.multiselect("Compare datasets", sources, default=sources,
                              format_func=_source, key=f"{key}_roc_sources")
    compare_presence = task.startswith("presence_") and st.toggle(
        "Compare raw presence with presence after fusion", value=True, key=f"{key}_roc_presence_compare")
    selected_tasks = ["presence_raw", "presence_fused"] if compare_presence else [task]
    fig = go.Figure()
    for source in selected:
        for selected_task in selected_tasks:
            points = available[source][available[source].Task.eq(selected_task)]
            if points.empty:
                continue
            auc = metric_row(evaluation["classification"], source, Task=selected_task).get("AUC")
            label = _source(source) + (" · raw" if selected_task == "presence_raw" else
                                       " · fused" if selected_task == "presence_fused" else "")
            label += f" · AUC {float(auc):.4f}" if auc is not None and pd.notna(auc) else ""
            fig.add_trace(go.Scatter(x=points.FPR, y=points.TPR, mode="lines", name=label,
                                     line=dict(width=2.5, dash="dash" if selected_task == "presence_fused" else "solid"),
                                     hovertemplate="FPR %{x:.3f}<br>TPR %{y:.3f}<extra>%{fullData.name}</extra>"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Reference", mode="lines",
                             line=dict(color="#94A3B8", dash="dash"), hoverinfo="skip"))
    fig.update_xaxes(title="False positive rate", range=[0, 1])
    fig.update_yaxes(title="True positive rate", range=[0, 1])
    _chart(fig, f"{key}_roc", 420)
    st.caption("These are empirical ROC points. Presence after rule-based fusion is a score, not a calibrated clinical probability.")


def _render_evaluation(evaluation: dict, key: str):
    st.caption(evaluation["label"] + " · " + evaluation["protocol"])
    if not evaluation["available"]:
        st.info("External evaluation pending" if evaluation["cohort"] == "external" else "Evaluation artifacts are not available.")
        st.caption("This view refreshes automatically when the saved CSV/JSON artifacts appear or change.")
        return
    if not evaluation["matching_frozen"]:
        st.warning("The saved configuration does not match the current frozen recipe. Treat this as a historical cohort result.")
    seg, cls, end = evaluation["segmentation"], evaluation["classification"], evaluation["end_to_end"]
    sg = metric_row(seg, Pathology="all lesions")
    eg = metric_row(end)
    cg = metric_row(cls, Task="malignancy_known_lesions")
    presence = metric_row(cls, Task="presence_fused")
    norm = metric_row(evaluation["normals"])
    cards = st.columns(4)
    for card, title, value in zip(cards,
                                  ["Lesion Dice", "Three-class accuracy", "Malignancy AUC", "Normal classification specificity"],
                                  [sg.get("Dice"), eg.get("Accuracy"), cg.get("AUC"), presence.get("Specificity")]):
        card.metric(title, _percent(value))
    st.subheader("Segmentation")
    if not seg.empty:
        sources = list(seg.Source.unique())
        source = st.selectbox("Segmentation dataset", sources, index=sources.index("GLOBAL") if "GLOBAL" in sources else 0,
                               format_func=_source, key=f"{key}_seg_source")
        sub = seg[seg.Source.eq(source)].copy()
        long = sub.melt(id_vars=["Pathology"], value_vars=[c for c in ["Dice", "IoU", "Precision", "Recall"] if c in sub],
                        var_name="Metric", value_name="Value")
        long["Value (%)"] = long.Value * 100
        _chart(px.bar(long, x="Pathology", y="Value (%)", color="Metric", barmode="group", range_y=[0, 100]),
               f"{key}_seg_bar", 340)
        st.dataframe(_pretty_table(seg), hide_index=True, width="stretch")
        st.caption("Dice and IoU are image-level averages over lesion images only. Miss means zero overlap; Dice below 50% highlights poor masks even when some overlap exists. Pixel accuracy is influenced by background pixels.")
    if not evaluation["normals"].empty:
        st.markdown("**Normal-image segmentation is evaluated separately**")
        st.dataframe(_pretty_table(evaluation["normals"]), hide_index=True, width="stretch")
        st.caption("A nonempty predicted mask on a normal image is a segmentation false detection. This differs from normal classification specificity.")
    st.subheader("Classification tasks")
    if not cls.empty:
        task_labels = {"malignancy_known_lesions": "Benign / malignant · known lesions",
                       "presence_raw": "Lesion presence · raw", "presence_fused": "Lesion presence · fused"}
        task = st.selectbox("Classification task", list(cls.Task.unique()), format_func=lambda v: task_labels.get(v, v),
                             key=f"{key}_cls_task")
        st.dataframe(_pretty_table(cls[cls.Task.eq(task)]), hide_index=True, width="stretch")
        st.caption("The benign/malignant task assumes a lesion is present. Its accuracy and recall are not the complete Normal / Benign / Malignant system results.")
    st.markdown("**Complete three-class system**")
    st.dataframe(_pretty_table(end), hide_index=True, width="stretch")
    _show_confusion(evaluation, key)
    _show_roc(evaluation, key)
    with st.expander("Saved evaluation data and provenance"):
        st.write(evaluation["protocol"])
        st.caption("Values come from the saved artifacts; validation scalar metrics are reconstructed from saved predictions and pixel counts.")
        st.download_button("Download cohort predictions CSV", evaluation["predictions"].to_csv(index=False).encode("utf-8"),
                            f"{evaluation['cohort']}{'_filtered' if evaluation['filtered'] else ''}_predictions.csv",
                            "text/csv", key=f"{key}_download")


def render_performance(root: str | Path):
    st.title("Model Performance")
    st.write("Explore the frozen system's recorded results, with task definitions and evaluation cohorts kept explicit.")
    tabs = st.tabs(["Validation", "Internal Test", "External Test", "Dataset Comparison"])
    evaluations = [load_evaluation(root, "validation"), load_evaluation(root, "internal"),
                   load_evaluation(root, "external"), load_evaluation(root, "external", True)]
    with tabs[0]:
        _render_evaluation(evaluations[0], "perf_validation")
    with tabs[1]:
        _render_evaluation(evaluations[1], "perf_internal")
    with tabs[2]:
        filtered = st.radio("External evaluation cohort", ["Original release · 683 images", "Filtered cohort · 679 images"],
                             key="perf_external_cohort", horizontal=True).startswith("Filtered")
        _render_evaluation(evaluations[3] if filtered else evaluations[2], "perf_external_filtered" if filtered else "perf_external_original")
        st.caption("The filtered cohort excludes four images whose nonempty reference masks have unverified native alignment. It must not be reported as the full 683-image evaluation.")
    with tabs[3]:
        rows = []
        for evaluation in evaluations:
            if not evaluation["available"]:
                continue
            for _, row in evaluation["segmentation"].iterrows():
                if str(row.Pathology).lower() == "all lesions":
                    rows.append({"Cohort": evaluation["label"], "Dataset": _source(row.Source),
                                 "Metric": "Lesion Dice", "Value (%)": float(row.Dice) * 100, "Images": int(row.Images)})
            for _, row in evaluation["end_to_end"].iterrows():
                rows.append({"Cohort": evaluation["label"], "Dataset": _source(row.Source),
                             "Metric": "Three-class accuracy", "Value (%)": float(row.Accuracy) * 100, "Images": int(row.Images)})
        if rows:
            frame = pd.DataFrame(rows)
            metric = st.radio("Comparison metric", list(frame.Metric.unique()), horizontal=True, key="perf_comparison_metric")
            _chart(px.bar(frame[frame.Metric.eq(metric)], x="Dataset", y="Value (%)", color="Cohort", barmode="group",
                          hover_data=["Images"], range_y=[0, 100]), "perf_comparison", 410)
            st.dataframe(frame, hide_index=True, width="stretch")
            st.caption("Cohorts have different sample composition. Validation guided selection; internal testing was previously consulted. External results, when available, are reported independently.")
        else:
            st.info("No comparable saved results are available.")


@st.cache_data(show_spinner=False)
def _read_image(path: str, size: int, mtime: int) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB")).copy()


def image_array(path: Path) -> np.ndarray:
    stat = path.stat()
    return _read_image(str(path), stat.st_size, stat.st_mtime_ns).copy()


def _saved_example(evaluation: dict, row: pd.Series):
    sample = str(row.SampleID).zfill(4)
    folder = Path(evaluation["examples_dir"])
    paths = [folder / f"{sample}_{name}.png" for name in ("image", "truth", "pred")]
    if not all(path.is_file() for path in paths):
        return None
    image, truth, pred = [image_array(path) for path in paths]
    if not (image.shape[:2] == truth.shape[:2] == pred.shape[:2]):
        return None
    return image, truth[..., 0] > 0, pred[..., 0] > 0


def _zoomable(image: np.ndarray, key: str, height: int = 370):
    fig = px.imshow(image, binary_string=True)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(title_text="", dragmode="pan", margin=dict(l=0, r=0, t=0, b=0), height=height)
    st.plotly_chart(fig, width="stretch", key=key,
                    config={"scrollZoom": True, "displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]})


def _border(mask: np.ndarray) -> np.ndarray:
    image = Image.fromarray(mask.astype(np.uint8) * 255)
    eroded = np.asarray(image.filter(ImageFilter.MinFilter(3))) > 0
    return mask & ~eroded


def render_segmentation_lab(root: str | Path):
    st.title("Segmentation Lab")
    st.write("Inspect the actual image, annotation and saved prediction from the frozen evaluation. Zoom with the mouse wheel and drag to pan.")
    cohort = st.radio("Saved example cohort", ["Internal test", "External original", "External filtered"],
                       horizontal=True, key="lab_cohort")
    evaluation = load_evaluation(root, "internal" if cohort == "Internal test" else "external", cohort == "External filtered")
    if not evaluation["available"] or evaluation["predictions"].empty:
        st.info("External evaluation pending" if cohort != "Internal test" else "Saved segmentation examples are unavailable.")
        return
    frame = evaluation["predictions"].copy()
    if "SampleID" not in frame:
        st.info("This cohort has no aligned saved example identifiers.")
        return
    left, middle, right = st.columns(3)
    source = left.selectbox("Dataset", ["All", *sorted(frame.Source.unique())], format_func=_source, key="lab_dataset")
    if source != "All":
        frame = frame[frame.Source.eq(source)]
    pathology = middle.selectbox("Reference class", ["All", *sorted(frame.Pathology.unique())], key="lab_class")
    if pathology != "All":
        frame = frame[frame.Pathology.eq(pathology)]
    mode = right.selectbox("Example ranking", ["All examples", "Best masks", "Median masks", "Worst masks", "Normal images"], key="lab_rank")
    if mode == "Normal images":
        frame = frame[frame.Pathology.eq("normal")]
    elif mode != "All examples":
        frame = frame[frame.Pathology.ne("normal")].sort_values(["Dice", "Image"])
        if mode == "Best masks":
            frame = frame.iloc[::-1].head(15)
        elif mode == "Worst masks":
            frame = frame.head(15)
        else:
            midpoint = len(frame) // 2
            frame = frame.iloc[max(0, midpoint - 7):midpoint + 8]
    if frame.empty:
        st.info("No examples match these filters.")
        return
    frame = frame.reset_index(drop=True)
    selected = st.selectbox("Saved example", list(range(len(frame))),
                             format_func=lambda i: f"Example {str(frame.iloc[i].SampleID).zfill(4)} · {_source(frame.iloc[i].Source)} · {frame.iloc[i].Pathology}" +
                             (f" · Dice {frame.iloc[i].Dice * 100:.1f}%" if pd.notna(frame.iloc[i].get("Dice")) else " · normal reference"),
                             key="lab_example")
    row = frame.iloc[selected]
    example = _saved_example(evaluation, row)
    if example is None:
        st.warning("The aligned image / ground-truth / prediction triplet is missing. No replacement is generated.")
        return
    image, truth, pred = example
    native_path = Path(str(row.Image))
    native_path = native_path if native_path.is_absolute() else Path(root) / native_path
    if native_path.is_file():
        with st.expander("Original ultrasound at native dimensions"):
            native = image_array(native_path)
            st.image(native, caption=f"Native image · {native.shape[1]} × {native.shape[0]} pixels", width="stretch")
            st.caption("The aligned comparisons below use the evaluator's padded 256 × 256 reference grid.")
    alpha = st.slider("Comparison overlay opacity", 0.0, 1.0, .55, .05, key="lab_alpha")
    contours = st.toggle("Show contours instead of filled masks", value=False, key="lab_contours")
    gt, pr = (_border(truth), _border(pred)) if contours else (truth, pred)
    color = np.zeros_like(image)
    color[gt & ~pr] = [22, 163, 74]
    color[pr & ~gt] = [220, 38, 38]
    color[gt & pr] = [250, 204, 21]
    active = gt | pr
    overlay = image.astype(float)
    overlay[active] = (1 - alpha) * overlay[active] + alpha * color[active]
    errors = np.full_like(image, 247)
    errors[truth & ~pred] = [22, 163, 74]
    errors[pred & ~truth] = [220, 38, 38]
    errors[truth & pred] = [250, 204, 21]
    tabs = st.tabs(["Aligned comparison", "Overlay & error map"])
    with tabs[0]:
        cols = st.columns(3)
        for i, (title, arr) in enumerate([("Ultrasound · reference grid", image),
                                          ("Ground truth", np.repeat((truth * 255).astype(np.uint8)[..., None], 3, axis=2)),
                                          ("Saved prediction", np.repeat((pred * 255).astype(np.uint8)[..., None], 3, axis=2))]):
            with cols[i]:
                st.markdown(f"**{title}**")
                _zoomable(arr, f"lab_image_{i}", 320)
    with tabs[1]:
        cols = st.columns(2)
        with cols[0]:
            st.markdown("**Ground truth / prediction overlay**")
            _zoomable(np.clip(overlay, 0, 255).astype(np.uint8), "lab_overlay", 420)
        with cols[1]:
            st.markdown("**Pixel agreement and error map**")
            _zoomable(errors, "lab_errors", 420)
        st.caption("Green: annotation only / false negatives. Red: prediction only / false positives. Yellow: intersection / true positives. Pale background: true negatives.")
    tp, fp, fn = int((truth & pred).sum()), int((~truth & pred).sum()), int((truth & ~pred).sum())
    if truth.any():
        metrics = [("Dice", 2 * tp / (truth.sum() + pred.sum())), ("IoU", tp / (tp + fp + fn)),
                   ("Precision", tp / (tp + fp) if tp + fp else 0.), ("Recall", tp / (tp + fn))]
        for column, (label, value) in zip(st.columns(4), metrics):
            column.metric(label, _percent(value))
    else:
        st.info("Normal reference: " + ("false segmentation detection." if pred.any() else "correct empty mask.") + " Normal images are excluded from lesion mean Dice.")
    st.caption(f"Prediction: {row.Prediction}. Reference: {row.Pathology}. Predicted area: {int(pred.sum()):,} pixels on the saved 256 × 256 grid; no physical mm² measurement is available.")
    with st.expander("How to read these metrics"):
        st.write("Dice measures overlap between two masks. IoU divides the intersection by their union. Precision decreases when extra background is segmented. Recall decreases when part of the lesion is missed. The comparison uses the same padded reference grid as the saved evaluation, rather than an unverified native-size alignment.")


def _catalog_annotation(root: Path, row: pd.Series):
    path = Path(str(row.Image))
    path = path if path.is_absolute() else root / path
    if not path.is_file():
        return None
    image = image_array(path)
    union = np.zeros(image.shape[:2], dtype=bool)
    issue = None
    try:
        paths = json.loads(row.Masks)
    except (ValueError, TypeError):
        paths = []
    for name in paths:
        mask_path = Path(name)
        mask_path = mask_path if mask_path.is_absolute() else root / mask_path
        if not mask_path.is_file():
            issue = "An annotation file is missing."
            continue
        mask_rgb = image_array(mask_path)
        mask = np.any(mask_rgb > 0, axis=2) if row.Source == "BUS-UCLM" else mask_rgb[..., 0] >= 128
        if mask.shape != union.shape:
            issue = "Native image and mask dimensions differ. This annotation is not overlaid or resized automatically."
            continue
        union |= mask
    return image, union, issue


def render_datasets(root: str | Path):
    root = Path(root)
    st.title("Dataset Explorer")
    st.write("Explore the retained data, real annotations and original image characteristics.")
    manifest = load_manifest(root)
    external = external_catalog(root)
    catalog = pd.concat([manifest, external], ignore_index=True)
    if catalog.empty:
        st.info("No dataset manifest is available.")
        return
    cols = st.columns(int(catalog.Source.nunique()))
    for col, (source, group) in zip(cols, catalog.groupby("Source")):
        col.metric(_source(source), f"{len(group):,} images")
    st.caption("BUS-UCLM counts describe the original 683-image release. The 679-image filtered evaluation subset is tracked separately and is not added a second time.")
    counts = catalog.groupby(["Source", "Pathology"]).size().rename("Images").reset_index()
    counts["Dataset"] = counts.Source.map(_source)
    a, b = st.columns(2)
    with a:
        st.subheader("Reference classes")
        _chart(px.bar(counts, x="Dataset", y="Images", color="Pathology", barmode="stack",
                      color_discrete_map={"normal": "#16A34A", "benign": "#F59E0B", "malignant": "#D63384"}), "data_classes", 350)
    with b:
        st.subheader("Retained internal split")
        split = manifest.groupby(["Source", "Split"]).size().rename("Images").reset_index()
        split["Dataset"] = split.Source.map(_source)
        _chart(px.bar(split, x="Dataset", y="Images", color="Split", barmode="group"), "data_splits", 350)
    st.dataframe(counts[["Dataset", "Pathology", "Images"]], hide_index=True, width="stretch")
    st.subheader("Ultrasound and annotation gallery")
    controls = st.columns(3)
    source = controls[0].selectbox("Gallery dataset", sorted(catalog.Source.unique()), format_func=_source, key="data_source")
    frame = catalog[catalog.Source.eq(source)]
    split = controls[1].selectbox("Split", ["All", *sorted(frame.Split.unique())], key="data_split")
    if split != "All":
        frame = frame[frame.Split.eq(split)]
    pathology = controls[2].selectbox("Class", ["All", *sorted(frame.Pathology.unique())], key="data_pathology")
    if pathology != "All":
        frame = frame[frame.Pathology.eq(pathology)]
    if not frame.empty:
        frame = frame.reset_index(drop=True)
        selected = st.slider("Browse anonymized examples", 1, len(frame), 1, key="data_gallery_index") if len(frame) > 1 else 1
        row = frame.iloc[selected - 1]
        loaded = _catalog_annotation(root, row)
        if loaded is None:
            st.info("The original image for this manifest entry is not available locally.")
        else:
            image, truth, issue = loaded
            cols = st.columns(2)
            cols[0].image(image, caption=f"Example {selected} / {len(frame)} · {image.shape[1]} × {image.shape[0]} pixels", width="stretch")
            overlay = image.astype(float)
            overlay[truth] = .55 * overlay[truth] + .45 * np.array([22, 163, 74])
            cols[1].image(overlay.astype(np.uint8), caption=f"Reference annotation · {row.Pathology}", width="stretch")
            if issue:
                st.warning(issue)
            area = "Unavailable (annotation missing or misaligned)" if issue else f"{int(truth.sum()):,} native image pixels"
            st.caption(f"Split: {row.Split}. Annotation area: {area}; physical calibration is unavailable.")
    st.subheader("Image characteristics from saved training statistics")
    stats = read_csv(root / "v7_preparation/training_image_statistics.csv")
    if not stats.empty:
        st.caption(f"The following distributions cover {len(stats):,} training images only. They do not include validation, test or external images.")
        stats["Dataset"] = stats.Source.map(_source)
        panels = st.tabs(["Original dimensions", "Lesion size", "Intensity & contrast"])
        with panels[0]:
            _chart(px.scatter(stats, x="Width", y="Height", color="Dataset", opacity=.4,
                              hover_data=["Pathology"]), "data_dimensions", 410)
        with panels[1]:
            lesion = stats[stats.Pathology.ne("normal")].copy()
            lesion["Lesion area (% of reference grid)"] = lesion.LesionFraction * 100
            _chart(px.histogram(lesion, x="Lesion area (% of reference grid)", color="Dataset", nbins=40,
                                barmode="overlay", opacity=.65), "data_lesions", 400)
            st.caption("Lesion fraction was measured on the preprocessing reference grid. It is not a physical lesion size in mm².")
        with panels[2]:
            metric = st.radio("Image statistic", ["MeanIntensity", "ContrastStd"], horizontal=True, key="data_stat")
            _chart(px.histogram(stats, x=metric, color="Dataset", barmode="overlay", nbins=40, opacity=.6), "data_intensity", 400)
            st.caption("Saved descriptive statistics use nonzero intensity pixels. No unrecorded contrast measurements are fabricated.")
    with st.expander("Data quality, split limitations and domain shift", expanded=True):
        st.write("BUS-BRA contains benign and malignant lesions, with no normal images. The combined manifest keeps groups within one train/validation/test split. BUS-BRA case IDs support grouping; BUSI similarity groups are duplicate-control proxies, not verified patient identifiers. This does not establish patient-independent BUSI splitting.")
        st.write("Duplicate and suspicious-pair screening reduce leakage risk. Augmentation is applied during training, not to inflate evaluation counts. Class imbalance and differences in acquisition appearance can affect generalization. BUS-UCLM is a separate external cohort and is never merged into training in this explorer.")
        audit = read_csv(root / "v7_preparation/audit_v7.csv")
        if not audit.empty and "Status" in audit:
            st.dataframe(audit.Status.value_counts().rename_axis("Audit status").reset_index(name="Entries"), hide_index=True, width="stretch")
