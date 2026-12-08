"""Research architecture, experimental history and project context pages.

Only reads source code, metadata and saved CSV artifacts. It never constructs a
training model, loads an untrusted checkpoint, runs training, or edits evidence.
"""
from __future__ import annotations

import ast
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:  # Support both Streamlit's script imports and package-based checks.
    from .project_data import load_evaluation
except ImportError:
    from project_data import load_evaluation

PINK = "#D63384"
DARK_PINK = "#AD1457"
SOFT_PINK = "#FCE7F3"
TEXT = "#252334"
MUTED = "#64748B"
COLORS = [PINK, "#8B5CF6", "#F59E0B", "#0D9488", "#475569"]


def _stamp(path: Path) -> tuple[str, int, int]:
    if not path.is_file():
        return str(path), -1, -1
    stat = path.stat()
    return str(path), stat.st_size, stat.st_mtime_ns


@st.cache_data(show_spinner=False)
def _csv_cached(stamp: tuple[str, int, int]) -> pd.DataFrame:
    if stamp[1] < 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(stamp[0])
    except (OSError, ValueError, pd.errors.ParserError):
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def _json_cached(stamp: tuple[str, int, int]) -> dict:
    import json
    if stamp[1] < 0:
        return {}
    try:
        value = json.loads(Path(stamp[0]).read_text(encoding="utf-8-sig"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def _csv(root: Path, relative: str) -> pd.DataFrame:
    return _csv_cached(_stamp(root / relative)).copy()


def _json(root: Path, relative: str) -> dict:
    return _json_cached(_stamp(root / relative))


def _source(root: Path, relative: str) -> str:
    try:
        return (root / relative).read_text(encoding="utf-8-sig")
    except OSError:
        return ""


def _layout(fig: go.Figure, height: int = 430, title: str | None = None) -> go.Figure:
    fig.update_layout(
        title=dict(text=title or "", font=dict(size=17, color=TEXT)),
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Arial, sans-serif", color=TEXT, size=12),
        colorway=COLORS, margin=dict(l=35, r=25, t=55 if title else 30, b=45),
        legend=dict(orientation="h", y=-.16, x=0), hoverlabel=dict(bgcolor="white", font_color=TEXT),
    )
    fig.update_xaxes(gridcolor="#F1E5EC", zeroline=False)
    fig.update_yaxes(gridcolor="#F1E5EC", zeroline=False)
    return fig


def _plot(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig, width="stretch", key=key,
                    config={"displaylogo": False, "scrollZoom": False})


def _flow(nodes: list[tuple[str, float, float, str, str]],
          edges: list[tuple[str, str, str]], height: int = 510) -> go.Figure:
    """Source-informed architecture schematic, with inspectable node explanations."""
    by_id = {node[0]: node for node in nodes}
    fig = go.Figure()
    for start, end, kind in edges:
        a, b = by_id[start], by_id[end]
        color = "#B581A4" if kind == "skip" else "#C6A8B9"
        fig.add_trace(go.Scatter(x=[a[1], b[1]], y=[a[2], b[2]], mode="lines",
                                 line=dict(color=color, width=2, dash="dot" if kind == "skip" else "solid"),
                                 hoverinfo="skip", showlegend=False))
        fig.add_annotation(x=b[1], y=b[2], ax=a[1], ay=a[2], xref="x", yref="y", axref="x", ayref="y",
                           text="", showarrow=True, arrowhead=2, arrowsize=1,
                           arrowwidth=1.4, arrowcolor=color, standoff=20, startstandoff=20)
    fig.add_trace(go.Scatter(
        x=[n[1] for n in nodes], y=[n[2] for n in nodes], mode="markers+text",
        text=[n[3] for n in nodes], textposition="bottom center",
        textfont=dict(size=12, color=TEXT),
        customdata=[n[4] for n in nodes],
        marker=dict(size=27, color=PINK, line=dict(color="white", width=3)),
        hovertemplate="%{customdata}<extra></extra>", showlegend=False, cliponaxis=False,
    ))
    _layout(fig, height)
    fig.update_xaxes(visible=False, fixedrange=True)
    fig.update_yaxes(visible=False, fixedrange=True)
    fig.update_layout(margin=dict(l=55, r=55, t=30, b=65))
    return fig


def _mix(values: dict[str, Any]) -> str:
    return " + ".join(f"{key.replace('_', ' ')} {float(value):.0%}" for key, value in values.items())


def _frozen(root: Path) -> dict:
    return _json(root, "frozen_evaluation/frozen_config.json")


def _system_graph(config: dict) -> go.Figure:
    sizes = config.get("input_sizes", {})
    nodes = [
        ("image", 0, 5, "Ultrasound image", "An uploaded image, or an anonymized dataset image. No label enters inference."),
        ("prep", 0, 4, "Grayscale · pad · normalize", "Aspect ratio is preserved. Models receive their own recorded input size, then horizontal-flip TTA."),
        ("s9", -3, 3, f"V9 Corrected<br>{sizes.get('V9', '—')} × {sizes.get('V9', '—')}", "EfficientNet-B3 encoder with a nested U-Net++ decoder. Uses the selected, hash-verified corrected checkpoint."),
        ("s8", -1.7, 3, f"V8<br>{sizes.get('V8', '—')} × {sizes.get('V8', '—')}", "ResNet18 multi-task U-Net. The frozen ensemble uses its segmentation output, not its auxiliary detector as the final classifier."),
        ("c1", .2, 3, "Classifier V1", "One ResNet18 checkpoint is reused in both classification ensembles; it is not loaded as two separate models."),
        ("c3", 1.7, 3, "Classifier V3<br>epoch 1", "The selected epoch-1 ResNet18 checkpoint contributes to lesion presence."),
        ("c4", 3.2, 3, "Classifier V4<br>epoch 9", "The selected EfficientNet-B3 classifier contributes to conditional benign/malignant classification."),
        ("seg", -2.3, 1.9, "Segmentation ensemble", _mix(config.get("segmentation_weights", {})) + ". Probability maps are aligned to the 256 × 256 reference grid before mixing."),
        ("presence", .4, 1.9, "Raw presence score", _mix(config.get("presence_weights", {})) + ". A score for lesion presence, not a clinical probability."),
        ("mal", 2.5, 1.9, "Conditional malignancy", _mix(config.get("malignancy_weights", {})) + ". This score is conditional on a lesion being present."),
        ("rules", 0, .7, "Independent fusion rules", "Both rules consume the ORIGINAL ensemble outputs. Classification fusion and segmentation fusion are not applied in a cascade."),
        ("output", 0, -.4, "Final mask + final class", "The final class uses fused presence and conditional malignancy. Disagreements remain visible in the application."),
    ]
    edges = [("image", "prep", "normal"), *[("prep", n, "normal") for n in ("s9", "s8", "c1", "c3", "c4")],
             ("s9", "seg", "normal"), ("s8", "seg", "normal"), ("c1", "presence", "normal"),
             ("c3", "presence", "normal"), ("c1", "mal", "normal"), ("c4", "mal", "normal"),
             ("seg", "rules", "normal"), ("presence", "rules", "normal"), ("mal", "rules", "normal"),
             ("rules", "output", "normal")]
    return _flow(nodes, edges, 650)


def _unet_graph(kind: str) -> go.Figure:
    if kind == "Small U-Net · V1–V4":
        nodes = [("input", 0, 3, "1-channel input", "256 × 256 grayscale input; source: train_unet.py / SmallUNet."),
                 ("e1", 1, 3, "Encoder 1 · 16 ch", "Two 3 × 3 convolutions with ReLU."),
                 ("e2", 2, 2, "Encoder 2 · 32 ch", "Max pooling reduces spatial size, then two convolutions extract features."),
                 ("b", 3, 1, "Bottleneck · 64 ch", "The lowest-resolution feature representation in this project's SmallUNet."),
                 ("d2", 4, 2, "Decoder 2 · 32 ch", "Transposed convolution upsamples; encoder-2 features are concatenated before the convolution block."),
                 ("d1", 5, 3, "Decoder 1 · 16 ch", "The second upsampling stage combines encoder-1 detail with decoded features."),
                 ("out", 6, 3, "1-channel mask logits", "A 1 × 1 convolution maps features to one foreground logit per pixel.")]
        edges = [(a, b, "normal") for a, b in zip(["input", "e1", "e2", "b", "d2", "d1"], ["e1", "e2", "b", "d2", "d1", "out"])]
        edges += [("e1", "d1", "skip"), ("e2", "d2", "skip")]
        return _flow(nodes, edges, 420)
    channels = [16, 64, 64, 128, 256, 512]
    nodes = [("input", -.7, 6, "Grayscale input", "The same input feeds an independent full-resolution convolution branch and the normalized ResNet18 encoder.")]
    nodes += [(f"e{i}", i, 5-i, f"{'Full-resolution' if i == 0 else 'Encoder'}<br>{ch} channels",
              "Full-resolution convolution branch." if i == 0 else "Features from the actual ResNet18 encoder in train_unet_v6.py. V8 shares this segmentation backbone.") for i, ch in enumerate(channels)]
    decoder = [("d4", 6, 1, "Decoder · 128 ch"), ("d3", 7, 2, "Decoder · 64 ch"),
               ("d2", 8, 3, "Decoder · 32 ch"), ("d1", 9, 4, "Decoder · 16 ch"), ("d0", 10, 5, "Decoder · 16 ch")]
    nodes += [(a, x, y, label, "Bilinear upsampling to the skip feature size, concatenation, then two Conv–BatchNorm–ReLU layers.") for a, x, y, label in decoder]
    nodes += [("out", 11, 5, "Mask logits", "A 1 × 1 convolution outputs a 256 × 256 foreground logit map.")]
    edges = [("input", "e0", "normal"), ("input", "e1", "normal")]
    edges += [(f"e{i}", f"e{i+1}", "normal") for i in range(1, 5)]
    sequence = ["e5", "d4", "d3", "d2", "d1", "d0", "out"]
    edges += [(a, b, "normal") for a, b in zip(sequence, sequence[1:])]
    edges += [(f"e{i}", f"d{i}", "skip") for i in range(5)]
    if kind == "ResNet18 U-Net · V8":
        nodes += [("det", 6, -.3, "Auxiliary presence head", "V8 training head: adaptive average pooling → Linear(512,128) → ReLU → dropout → Linear(128,1). It is not the deployed presence ensemble.")]
        edges += [("e5", "det", "normal")]
    return _flow(nodes, edges, 490)


def _unetpp_graph() -> go.Figure:
    encoder = (24, 32, 48, 136, 384)
    projected = (24, 32, 48, 80, 128)
    nodes = [(f"encoder{i}", -1.6, 4-i, f"Encoder tap {i}<br>{channels} ch",
              "A raw EfficientNet-B3 encoder feature tap. The next encoder stage consumes the encoder stream, not the projected decoder feature.")
             for i, channels in enumerate(encoder)]
    for j in range(5):
        for i in range(5-j):
            name = f"x{i}{j}"
            detail = (f"EfficientNet-B3 feature tap {i}: {encoder[i]} encoder channels projected to {projected[i]} channels."
                      if j == 0 else f"Nested node x({i},{j}): concatenate all {j} previous nodes at this scale with upsampled x({i+1},{j-1}); output {projected[i]} channels.")
            nodes.append((name, j*1.5, 4-i, f"x({i},{j})<br>{projected[i]} ch", detail))
    edges = [(f"encoder{i}", f"encoder{i+1}", "normal") for i in range(4)]
    edges += [(f"encoder{i}", f"x{i}0", "normal") for i in range(5)]
    for j in range(1, 5):
        for i in range(5-j):
            edges += [(f"x{i}{k}", f"x{i}{j}", "skip") for k in range(j)]
            edges += [(f"x{i+1}{j-1}", f"x{i}{j}", "normal")]
    nodes += [("head", 7.6, 4, "1-channel head", "Dropout2d(0.10) and a 1 × 1 convolution, then bilinear resize to the input resolution. V9 uses one final output, not multiple deep-supervision heads.")]
    edges += [("x04", "head", "normal")]
    return _flow(nodes, edges, 540)


def _classifier_graph(efficient: bool) -> go.Figure:
    encoder = "EfficientNet-B3" if efficient else "ResNet18"
    size = 384 if efficient else 256
    nodes = [("input", 0, 1.5, f"Grayscale · {size} × {size}", "Replicated into three channels, then normalized with the ImageNet mean and standard deviation."),
             ("encoder", 2, 1.5, encoder, "An ImageNet-initialized feature encoder is trained for the project. Residual or mobile inverted bottleneck stages build image-level representations."),
             ("pool", 4, 1.5, "Global feature vector", "The original ImageNet class head is replaced by an identity operation. The project's two heads receive the same image representation."),
             ("presence", 6, 2.5, "Presence logit", "Dropout followed by a Linear layer predicts lesion presence. A sigmoid converts the logit into an uncalibrated score."),
             ("mal", 6, .5, "Malignancy logit", "A separate dropout/Linear head predicts malignancy conditional on a lesion. The pathology loss excludes normal training images.")]
    return _flow(nodes, [("input", "encoder", "normal"), ("encoder", "pool", "normal"),
                         ("pool", "presence", "normal"), ("pool", "mal", "normal")], 360)


def _encoder_graph(efficient: bool) -> go.Figure:
    if not efficient:
        stages = [("stem", "7 × 7 stem · 64 ch", "The ResNet18 stem uses convolution, BatchNorm and ReLU, followed by max pooling."),
                  ("r1", "Stage 1 · 64 ch", "Two BasicBlocks. Each contains two 3 × 3 convolutions and an additive residual shortcut."),
                  ("r2", "Stage 2 · 128 ch", "Two BasicBlocks. The first changes scale/channels with a projected shortcut."),
                  ("r3", "Stage 3 · 256 ch", "Two BasicBlocks with residual additions."),
                  ("r4", "Stage 4 · 512 ch", "Two BasicBlocks; the final feature stage is used by the U-Net bottleneck or pooled classifier.")]
        nodes = [(key, i, 1.4 if i % 2 == 0 else .8, label, detail) for i, (key, label, detail) in enumerate(stages)]
        nodes += [("head", 5, 1, "Project task head", "The ImageNet fully connected class head is removed. Segmentation uses encoder skips; the classifier pools a feature vector and applies two independent heads.")]
        sequence = [row[0] for row in stages] + ["head"]
    else:
        # Verified against the installed TorchVision EfficientNet-B3 configuration:
        # width multiplier 1.2, depth multiplier 1.4; no checkpoint is loaded here.
        channels = (24, 32, 48, 96, 136, 232, 384)
        repeats = (2, 3, 3, 5, 5, 6, 2)
        kernels = (3, 3, 5, 3, 5, 5, 3)
        nodes = [("stem", 0, 1.5, "Stem · 40 ch", "A convolutional stem starts the EfficientNet-B3 encoder.")]
        for i, (ch, count, kernel) in enumerate(zip(channels, repeats, kernels), 1):
            nodes.append((f"m{i}", i, 1.5 if i % 2 == 0 else .7,
                          f"MBConv stage {i}<br>{count} blocks · {ch} ch",
                          f"{count} mobile inverted bottleneck blocks, {kernel} × {kernel} depthwise kernels, and {ch} output channels. Squeeze-and-excitation rescales channel responses. Residual addition is used when input/output shape permits."))
        nodes += [("head", 8, 1.3, "Task-specific continuation", "V9 taps stages 1, 2, 3, 5 and 7 and projects them into its nested decoder. Classifier V4 continues through the classifier encoder's final convolution and pooling.")]
        sequence = ["stem"] + [f"m{i}" for i in range(1, 8)] + ["head"]
    return _flow(nodes, [(a, b, "normal") for a, b in zip(sequence, sequence[1:])], 370)


CONCEPTS = {
    "CNN": ("A convolutional neural network learns local image patterns and progressively combines them into higher-level features.", "Used by all segmentation and classification encoders in this project."),
    "Convolution": ("A learned filter scans a neighborhood of pixels or features. Its outputs indicate where a learned pattern is present.", "The SmallUNet and U-Net decoders use explicit 3 × 3 convolution blocks."),
    "Feature maps": ("A feature map is an intermediate spatial response. Multiple channels represent different learned patterns, not different diagnoses.", "The architecture diagrams show source-verified channel counts; they are schematics, not extracted activations."),
    "Encoder–decoder": ("The encoder compresses spatial detail into useful features. The decoder restores spatial resolution for a pixelwise mask.", "ResNet18 or EfficientNet-B3 supplies the encoder; a U-Net-style decoder generates the segmentation."),
    "Skip connections": ("A U-Net skip concatenates an earlier encoder feature map with a decoder feature map at the same scale, helping preserve localization.", "Dotted links in the diagrams represent the project's actual concatenations."),
    "Residual connections": ("A residual block adds a transformed representation to a shortcut of its input. This differs from a U-Net concatenation skip.", "ResNet18 is the encoder in V6/V7/V8 and classifiers V1/V3."),
    "Loss function": ("Training minimizes a loss that compares predicted outputs with annotations. A low training loss does not establish generalization.", "The history page plots only losses actually recorded in the CSV files."),
    "Binary cross-entropy (BCE)": ("BCE penalizes disagreement with a binary target. BCEWithLogits uses raw logits for numerical stability.", "Used in segmentation and in the separate presence and malignancy classification heads."),
    "Dice loss": ("A differentiable overlap loss encourages the foreground prediction and reference mask to overlap. It is related to, but not identical to, the thresholded evaluation Dice.", "BCE plus Dice is used in the early and ResNet18 segmentation experiments."),
    "Tversky loss": ("Tversky weights false positives and false negatives separately. V9 uses FP weight 0.3 and FN weight 0.7, combined with BCE.", "The selected V9 Corrected training code applies Tversky to positive masks; normals contribute through BCE."),
    "Transfer learning": ("An encoder starts from weights learned on another task, then is adapted using this project's training data. This does not make the output clinically validated.", "V6 starts from an ImageNet ResNet18 encoder; V9 and classifier V4 use ImageNet EfficientNet-B3 initialization."),
    "Hard example mining": ("Training examples that the current model finds difficult receive more attention. Mining must use training data, not validation or test cases.", "V9 Corrected and classifier V3 emphasize difficult training normals; later experiments also target difficult lesions."),
    "Test-time augmentation (TTA)": ("Predict the original image and its horizontal flip. Flip the second segmentation map back, then average sigmoid outputs.", "All five selected checkpoints use horizontal-flip TTA. Classification averages the two scalar scores without spatial flipping."),
    "Ensemble learning": ("Several trained models contribute fixed weighted outputs. Version numbers do not determine inclusion or weight.", "Segmentation: V9/V8. Presence: V1/V3 epoch 1. Malignancy: V1/V4 epoch 9. V1 is shared, so the deployment contains five unique checkpoints."),
    "Independent fusion": ("A classification rule and a segmentation rule separately consume the original ensemble outputs. One rule's edited result is never fed into the other.", "The frozen rules protect reproducibility; fused presence may become 0 or 1 and still is not a clinically calibrated probability."),
}


def _concept_graph(concept: str) -> go.Figure:
    if concept == "Test-time augmentation (TTA)":
        nodes = [("image", 0, 1, "Input image", "The original ultrasound image."),
                 ("original", 2, 2, "Original → model", "First sigmoid prediction."),
                 ("flip", 2, 0, "Flip → model", "Run the same trained model on the horizontally flipped input."),
                 ("undo", 4, 0, "Unflip mask map", "Undo the horizontal flip on segmentation outputs; scalar classification scores do not need this."),
                 ("mean", 6, 1, "Mean prediction", "Average the two sigmoid outputs. No reference annotation is used.")]
        edges = [("image", "original", "normal"), ("image", "flip", "normal"), ("flip", "undo", "normal"),
                 ("original", "mean", "normal"), ("undo", "mean", "normal")]
    elif concept == "Ensemble learning":
        nodes = [("input", 0, 1, "Ultrasound image", "The same image is independently preprocessed for each model's native input size."),
                 ("v9", 2, 2, "V9 Corrected · 75%", "384 × 384 EfficientNet-B3 U-Net++ prediction, restored to the common reference grid."),
                 ("v8", 2, 0, "V8 · 25%", "256 × 256 ResNet18 multi-task U-Net segmentation prediction."),
                 ("mix", 4, 1, "Weighted map", "S = 0.75 × S_V9 + 0.25 × S_V8. Weights are fixed, not chosen per image or true class."),
                 ("out", 6, 1, "Frozen decision rule", "Threshold the ensemble at 0.50, then apply the recorded independent fusion rule.")]
        edges = [("input", "v9", "normal"), ("input", "v8", "normal"), ("v9", "mix", "normal"),
                 ("v8", "mix", "normal"), ("mix", "out", "normal")]
    elif concept == "Transfer learning":
        nodes = [("a", 0, 1, "ImageNet encoder", "Pretrained feature weights initialize the encoder only."),
                 ("b", 2, 1, "Project training data", "BUS-BRA and BUSI training images adapt the feature representation."),
                 ("c", 4, 1, "New task heads", "Segmentation decoder or separate presence and malignancy heads are trained for ultrasound."),
                 ("d", 6, 1, "Frozen evaluation", "Model and thresholds are fixed before evaluating the chosen cohort.")]
        edges = [("a", "b", "normal"), ("b", "c", "normal"), ("c", "d", "normal")]
    elif concept == "Residual connections":
        nodes = [("x", 0, 1, "Input x", "The block input."), ("f", 2, 2, "Learned transform F(x)", "Convolutions learn a residual transformation."),
                 ("add", 4, 1, "Addition · F(x) + shortcut(x)", "The shortcut uses a projection when channel count or spatial size must change."),
                 ("y", 6, 1, "Output features", "A residual connection is an addition, not a U-Net concatenation.")]
        edges = [("x", "f", "normal"), ("f", "add", "normal"), ("x", "add", "skip"), ("add", "y", "normal")]
    elif concept == "Independent fusion":
        nodes = [("p", 0, 2, "Original presence P", "The original 25% V1 + 75% V3 epoch-1 presence ensemble."),
                 ("s", 0, 0, "Original segmentation S", "The original 75% V9 + 25% V8 map, area and peak."),
                 ("cr", 3, 2, "Classification rule", "Consumes original P and original S; outputs fused presence Q."),
                 ("sr", 3, 0, "Segmentation rule", "Consumes original P and original S; outputs the final binary mask."),
                 ("co", 6, 2, "Q + malignancy → class", "Normal if Q is below the frozen presence threshold; otherwise apply conditional malignancy."),
                 ("so", 6, 0, "Final mask", "Independent rule result; a disagreement can legitimately remain visible.")]
        edges = [("p", "cr", "normal"), ("s", "cr", "normal"), ("p", "sr", "normal"), ("s", "sr", "normal"),
                 ("cr", "co", "normal"), ("sr", "so", "normal")]
    else:
        nodes = [("a", 0, 2, "Image / features", "Spatial input to the encoder."),
                 ("b", 2, 1, "Encoder features", "Convolutional stages learn increasingly abstract representations."),
                 ("c", 4, 1, "Decoder / task head", "The head maps features to a mask or an image-level score."),
                 ("d", 6, 2, "Task output", "Mask logits or separate presence/malignancy logits."),
                 ("skip", 3, 2.5, "Spatial detail skip", "In U-Net architectures, an encoder feature is concatenated into the decoder.")]
        edges = [("a", "b", "normal"), ("b", "c", "normal"), ("c", "d", "normal"), ("a", "skip", "skip"), ("skip", "c", "skip")]
    return _flow(nodes, edges, 340)


def render_architecture(root: str | Path) -> None:
    root = Path(root)
    st.markdown('<div class="eyebrow">EXPLAINABLE ENGINEERING</div>', unsafe_allow_html=True)
    st.title("Inside the models")
    st.write("Explore the real networks, the frozen five-checkpoint system, and the learning concepts behind the project.")
    config = _frozen(root)
    if not config:
        st.warning("The frozen configuration is unavailable. Architecture descriptions remain educational; deployment settings cannot be verified.")
    system, networks, concepts = st.tabs(["Frozen system", "Network architectures", "Learning concepts"])
    with system:
        st.caption("Hover over the nodes to inspect their role. The diagrams are source-informed schematics, not extracted activation maps.")
        _plot(_system_graph(config), "research_system_graph")
        a, b, c = st.columns(3)
        a.metric("Unique selected checkpoints", len(config.get("weights_sha256", {})) or "—")
        b.metric("Reference mask grid", f"{config.get('reference_size', '—')} × {config.get('reference_size', '—')}")
        c.metric("Test-time augmentation", "Horizontal flip")
        rows = []
        for role, key, threshold in (("Segmentation", "segmentation_weights", "segmentation_threshold"),
                                     ("Lesion presence", "presence_weights", "presence_threshold"),
                                     ("Conditional malignancy", "malignancy_weights", "malignant_threshold")):
            rows.append({"Task": role, "Frozen ensemble": _mix(config.get(key, {})), "Decision threshold": config.get(threshold)})
        st.dataframe(rows, hide_index=True, width="stretch")
        st.info("V1 is shared between presence and malignancy. V8's auxiliary detector is not the final presence ensemble.")
        with st.expander("Inspect the actual fusion rules"):
            st.write("Both rules use the original presence score, original segmentation area and original probability peak independently.")
            st.json({"classification_rule": config.get("classification_rule", {}),
                     "segmentation_rule": config.get("segmentation_rule", {}),
                     "decision": "Normal if fused presence < presence threshold; otherwise Malignant if conditional malignancy ≥ malignancy threshold, else Benign."})
            st.caption("A fused score of 1 is a rule outcome, not a statement of medical certainty. Area is measured on the 256 × 256 grid in pixels, not mm².")
        st.caption("Sources: frozen_evaluation/frozen_config.json; integrate_classifier_v4.py; original architecture scripts.")
    with networks:
        options = ["Small U-Net · V1–V4", "ResNet18 U-Net · V6/V7", "ResNet18 U-Net · V8",
                   "EfficientNet-B3 U-Net++ · V9 Corrected", "ResNet18 classifier · V1/V3", "EfficientNet-B3 classifier · V4",
                   "ResNet18 encoder", "EfficientNet-B3 encoder"]
        chosen = st.selectbox("Inspect a network", options, key="research_network")
        if chosen.endswith("encoder"):
            _plot(_encoder_graph(chosen.startswith("EfficientNet")), "research_encoder")
            st.write("Inspect the real encoder stages used by the selected architectures. Hover over a stage to explain its blocks during the presentation.")
            st.caption("Verified from TorchVision model definitions and the project's encoder calls. Channels and block counts are architectural properties; no fabricated activation images are shown.")
        elif chosen.startswith("EfficientNet-B3 U-Net++"):
            _plot(_unetpp_graph(), "research_unetpp")
            st.write("The V9 implementation taps five EfficientNet feature scales, projects their channels, and uses dense nested decoder connections. Only the last top-level node produces the final mask.")
            st.caption("Verified encoder tap channels: 24, 32, 48, 136, 384. Projected channels: 24, 32, 48, 80, 128. Source: train_unet_v9_corrected.py / EfficientUNetPP.")
        elif "classifier" in chosen:
            _plot(_classifier_graph(chosen.startswith("EfficientNet")), "research_classifier")
            st.write("Two heads answer different questions: whether a lesion is present, and whether an existing lesion is malignant. A high conditional malignancy score on a normal image is not a calibrated cancer probability.")
            st.caption("Sources: train_classifier.py / BreastClassifier; final_taining_v4_v11/train_classifier_v4.py / BreastClassifierV4.")
        else:
            _plot(_unet_graph(chosen), "research_unet")
            st.write("Solid arrows follow the encoder–decoder path. Dotted arrows are source-verified concatenation skips that reintroduce spatial information.")
            st.caption("Sources: train_unet.py / SmallUNet; train_unet_v6.py / ResNetUNet; train_unet_v8.py / MultiTaskUNet.")
        st.caption("Tensor sizes and parameter totals are not inferred from illustrative spacing. Only dimensions explicitly verified in the source are displayed.")
    with concepts:
        concept = st.selectbox("Explore a concept", list(CONCEPTS), key="research_concept")
        meaning, use = CONCEPTS[concept]
        with st.container(border=True):
            st.subheader(concept)
            st.write(meaning)
            st.caption("In this project: " + use)
        _plot(_concept_graph(concept), "research_concept_graph")
        if concept == "Dice loss":
            st.latex(r"\mathrm{Dice}=\frac{2|P\cap G|}{|P|+|G|}")
            st.caption("Evaluation Dice compares a thresholded predicted mask P with reference mask G. Training uses a differentiable soft variant.")
        elif concept == "Tversky loss":
            st.latex(r"\mathcal{L}_{T}=1-\frac{TP+\epsilon}{TP+0.3FP+0.7FN+\epsilon}")
        elif concept == "Ensemble learning":
            st.latex(r"S=0.75S_{V9}+0.25S_{V8},\quad P=0.25P_{V1}+0.75P_{V3},\quad M=0.25M_{V1}+0.75M_{V4}")
        elif concept == "Binary cross-entropy (BCE)":
            st.latex(r"\mathcal{L}_{BCE}=-\left[y\log(p)+(1-y)\log(1-p)\right]")


def _record(version: str, title: str, architecture: str, source: str, resolution: str,
            loss: str, lr: str, improvement: str, selection: str,
            history: str | None = None, config: str | None = None, selected: bool = False) -> dict:
    return dict(version=version, title=title, architecture=architecture, source=source,
                resolution=resolution, loss=loss, learning_rate=lr, improvement=improvement,
                selection=selection, history=history, config=config, selected=selected)


def _catalog(task: str) -> list[dict]:
    if task == "Segmentation":
        return [
            _record("V1", "Small U-Net baseline", "SmallUNet", "train_unet.py", "256 × 256", "BCE + soft Dice", "Adam 1e-3", "Establish ultrasound/mask pairing and pixelwise segmentation.", "Historical baseline; superseded by later models.", "training_history.csv"),
            _record("V2", "Extended training", "SmallUNet", "train_unet_v2.py", "256 × 256", "BCE + soft Dice", "Adam 1e-3", "Continue baseline learning with a recorded training history.", "Historical checkpoint; later versions replace it.", "training_history_v2.csv"),
            _record("V3", "Continuation + scheduling", "SmallUNet", "train_unet_v3.py", "256 × 256", "BCE + soft Dice", "Adam 1e-3 + plateau scheduler", "Resume training and monitor validation progress.", "No assumption of improvement from the version number; inspect the recorded curve.", "training_history_v3.csv"),
            _record("V4", "Data augmentation", "SmallUNet", "train_unet_v4.py", "256 × 256", "BCE + soft Dice", "See recorded lr_used", "Apply paired geometric and intensity augmentation.", "Historical experiment with a control run; not in the final system.", "training_history_v4.csv"),
            _record("V5", "Improved U-Net", "Improved U-Net (historical label)", "", "Not recorded in available script", "Not verified: original V5 script unavailable", "Recorded in lr_used", "A larger historical network; training CSV and checkpoint remain available.", "Not retained in the frozen final system. Missing script fields are not reconstructed.", "training_history_v5.csv"),
            _record("V6", "ResNet18 transfer learning", "ResNet18 U-Net", "train_unet_v6.py", "256 × 256", "BCE + soft Dice", "Encoder 1e-4 · decoder 5e-4", "ImageNet encoder initialization and separate encoder/decoder learning rates.", "Strong BUS-BRA historical reference; not a final deployed segmentation member.", "training_history_v6.csv"),
            _record("V7", "Multi-domain training", "ResNet18 U-Net", "train_unet_v7.py", "256 × 256", "BCE + Dice on lesion images", "See source and recorded lr", "Fixed grouped BUS-BRA/BUSI manifest, domain/class sampling and normals.", "Historical ensemble member; final system retains V8 and V9 Corrected.", "training_history_v7.csv", "v7_optimization/selected_config_v7.json"),
            _record("V8", "Multi-task segmentation", "ResNet18 U-Net + presence head", "train_unet_v8.py", "256 × 256", "Segmentation loss + 0.30 × detection loss", "See source optimizer groups", "Shared encoder with an auxiliary presence head; genuine last checkpoint retained.", "Selected: 25% of the frozen segmentation ensemble. Use last_unet_v8.pt.", config="selected_config_v8.json", selected=True),
            _record("V9", "Nested decoder", "EfficientNet-B3 U-Net++", "train_unet_v9.py", "384 × 384 → 256 reference", "BCE + Tversky (FP .3 / FN .7)", "Encoder 3e-5 · decoder 3e-4", "ImageNet EfficientNet encoder, nested skips, gamma and speckle augmentation.", "Original V9 retained as an experiment; final system uses the corrected checkpoint.", "v9_results/training_history_v9.csv", "v9_results/selected_config_v9.json"),
            _record("V9 Corrected", "Normal augmentation + mining", "EfficientNet-B3 U-Net++", "train_unet_v9_corrected.py", "384 × 384 → 256 reference", "BCE + Tversky (FP .3 / FN .7)", "Encoder 3e-5 · decoder 3e-4", "Correct empty-mask affine augmentation and mine difficult training normals.", "Selected: 75% of frozen segmentation, with a separate ensemble threshold of 0.50.", "v9_corrected_results/training_history_v9.csv", "v9_corrected_results/selected_config_v9.json", True),
            _record("V10", "Contrast adaptation", "EfficientNet-B3 U-Net++", "train_unet_v10.py", "384 × 384 → 256 reference", "BCE + Tversky", "Encoder 3e-5 · decoder 3e-4", "BUSI contrast augmentation range 0.7–1.3.", "Not retained in final segmentation. An eligible standalone configuration does not imply a final ensemble contribution.", "v10_results/training_history_v10.csv", "v10_results/selected_config_v10.json"),
            _record("V11", "Boundary-aware loss", "EfficientNet-B3 U-Net++", "final_taining_v4_v11/train_unet_v11.py", "384 × 384 → 256 reference", "BCE + Tversky + 0.20 × boundary Dice", "Encoder 1e-5 · decoder 5e-5", "Fine-tune corrected V9 with differentiable morphological boundaries.", "Not selected for final deployment. Result artifacts, if absent locally, remain unavailable.", "v11_results/training_history_v11.csv", "v11_results/selected_config_v11.json"),
            _record("V12", "High-resolution difficult cases", "EfficientNet-B3 U-Net++", "train_unet_v12_busi.py", "512 × 512 → 256 reference", "BCE + focal Tversky, exponent 4/3", "Encoder 1e-5 · decoder 5e-5", "BUSI training-only hard example mining and larger input resolution.", "Not selected for final deployment; no score is invented when local outputs are unavailable.", "v12_results/history.csv", "v12_results/selected_v12.json"),
            _record("V13", "Detector-guided ROI segmentation", "Faster R-CNN ResNet50-FPN + local U-Net++", "V13_stage2_training/train_roi_segmenter.py", "Detector 512–768 · ROI segmenter 384", "Detector training loss; local segmenter BCE + Dice", "Local encoder 1e-5 · decoder 5e-5", "Train on jittered train-only annotation crops; validate using frozen predicted ROIs.", "Experimental, not selected. Detector statistics are distinct from segmentation Dice.", "roi_detector_results/detector_history.csv", "roi_detector_results/selected_detector.json"),
        ]
    return [
        _record("V1", "Dual-head ResNet18", "ResNet18", "train_classifier.py", "256 × 256", "Balanced BCE for presence and malignancy", "Encoder 5e-5 · heads 3e-4", "Independent presence and conditional pathology heads, initialized from V6 encoder.", "Selected: 25% of presence and 25% of conditional malignancy.", "classifier_results/classification_history.csv", "optimized_classifier_config.json", True),
        _record("V2", "Corrected normal augmentation", "ResNet18", "train_classifier_v2.py", "256 × 256", "Same balanced BCE as V1", "Same optimizer as V1", "Allow affine augmentation for normal images with empty masks.", "Control experiment; local result artifacts may not be present.", "classifier_v2_results/classification_history.csv"),
        _record("V3", "Normal hard-negative mining", "ResNet18", "train_classifier_v3.py", "256 × 256", "Balanced BCE for both heads", "Encoder 5e-5 · heads 3e-4", "Training-only normal reweighting proportional to 1 + 2 × presence²; normal sampling mass preserved.", "Selected presence contribution uses classifier_epoch_01.pt, not V3's best epoch-5 checkpoint.", "classifier_v3_results/classification_history.csv", "classifier_v3_results/classifier_config.json", True),
        _record("V4", "EfficientNet-B3 classifier", "EfficientNet-B3", "final_taining_v4_v11/train_classifier_v4.py", "384 × 384", "Balanced BCE inherited from guarded V3", "Encoder 3e-5 · heads 3e-4", "Higher-resolution encoder and validation-only guarded ensemble selection.", "Selected: epoch 9 supplies 75% of conditional malignancy. Its presence head is not used in the final blend.", "classifier_v4_results/classification_history.csv", "classifier_v4_results/selected_config_v4.json", True),
        _record("V5", "Hard lesion example mining", "EfficientNet-B3 fine-tuning", "classifier_v5_training/train_classifier_v5.py", "384 × 384", "See source training loss", "See source optimizer groups", "Mine difficult benign and malignant training lesions while preserving strata.", "Rejected after validation according to the project brief because malignant recall degraded. No missing results are fabricated.", "classifier_v5_results/classification_history.csv", "classifier_v5_results/selected_config_v5.json"),
    ]


def _timeline(records: list[dict], task: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(range(len(records))), y=[0]*len(records), mode="lines",
                             line=dict(color="#E9B4CF", width=4), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(
        x=list(range(len(records))), y=[0]*len(records), mode="markers+text",
        marker=dict(size=[23 if r["selected"] else 16 for r in records],
                    color=[DARK_PINK if r["selected"] else "#D7A1BD" for r in records],
                    line=dict(color="white", width=2)),
        text=[r["version"] for r in records], textposition="top center",
        customdata=[f"<b>{r['version']} · {r['title']}</b><br>{r['architecture']}<br>{r['selection']}" for r in records],
        hovertemplate="%{customdata}<extra></extra>", showlegend=False,
    ))
    _layout(fig, 190, task + " research timeline")
    fig.update_xaxes(visible=False, range=[-.6, len(records)-.4], fixedrange=True)
    fig.update_yaxes(visible=False, range=[-.5, .5], fixedrange=True)
    return fig


def _metadata_from_source(root: Path, record: dict) -> dict:
    text = _source(root, record["source"]) if record["source"] else ""
    values: dict[str, Any] = {}
    if not text:
        return values
    try:
        tree = ast.parse(text)
        for node in tree.body:
            if isinstance(node, ast.Assign):
                try:
                    value = ast.literal_eval(node.value)
                except (ValueError, TypeError, SyntaxError):
                    continue
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in {"SIZE", "TARGET_SIZE", "SEED", "NUM_EPOCHS", "EPOCHS", "INITIAL_LR"}:
                        values[target.id] = value
    except SyntaxError:
        pass
    return values


def _history_detail(root: Path, record: dict, prefix: str) -> None:
    history = _csv(root, record["history"]) if record.get("history") else pd.DataFrame()
    config = _json(root, record["config"]) if record.get("config") else {}
    left, right = st.columns([1.5, 1])
    with left:
        st.subheader(record["version"] + " · " + record["title"])
        st.write(record["improvement"])
        (st.success if record["selected"] else st.info)(record["selection"])
    with right:
        with st.container(border=True):
            st.markdown(f"**Architecture:** {record['architecture']}  \n**Input:** {record['resolution']}  \n**Training loss:** {record['loss']}  \n**Initial learning rate:** {record['learning_rate']}")
            if "epoch" in history:
                st.caption(f"Recorded epochs: {int(pd.to_numeric(history['epoch'], errors='coerce').nunique())} · last recorded epoch: {pd.to_numeric(history['epoch'], errors='coerce').max():g}")
            if config.get("epoch") is not None:
                st.caption(f"Configuration artifact epoch: {config['epoch']}. This may differ from the checkpoint selected in the final ensemble.")
            count = next((config[k] for k in ("parameters", "parameter_count", "num_parameters") if k in config), None)
            st.caption(f"Parameter count: {int(count):,}" if count is not None else "Parameter count: not recorded in this version's available metadata.")
    if record["version"] == "V8" and record["source"] == "train_unet_v8.py":
        st.warning("selected_config_v8.json records an epoch-0 fallback configuration. The final system deliberately uses the genuine last_unet_v8.pt, whose hash is fixed in frozen_config.json.")
    if not history.empty:
        st.markdown("#### Recorded learning curves")
        st.caption("These are the original CSV values. No smoothing, interpolated epochs or synthetic training values are added.")
        if record["version"] == "V13":
            st.caption("The available CSV is the stage-1 ROI detector history. Its loss/coverage metrics are not the stage-2 local segmenter's loss or Dice.")
        if record["version"] in {"V3", "V4", "V9", "V9 Corrected", "V10", "V11", "V12"}:
            st.caption("Training-history metrics can use the training script's fixed threshold; the selected configuration may use another threshold or an ensemble. They are deliberately kept separate.")
        if "epoch" in history:
            numeric = [c for c in history if c != "epoch" and pd.to_numeric(history[c], errors="coerce").notna().any()]
            losses = [c for c in numeric if "loss" in c.lower()]
            metrics = [c for c in numeric if c not in losses and not c.lower().endswith("count") and c.lower() not in {"eligible"}]
            defaults = losses[:3] if losses else metrics[:2]
            selected = st.multiselect("Recorded columns", numeric, default=defaults, key=prefix + "_curve_columns")
            if selected:
                fig = go.Figure()
                for col in selected:
                    fig.add_trace(go.Scatter(x=pd.to_numeric(history["epoch"], errors="coerce"),
                                             y=pd.to_numeric(history[col], errors="coerce"),
                                             mode="lines+markers", name=col, connectgaps=False,
                                             hovertemplate="Epoch %{x}<br>" + col + ": %{y:.4f}<extra></extra>"))
                _layout(fig, 360)
                fig.update_xaxes(title="Recorded epoch")
                fig.update_yaxes(title="Recorded value · units depend on selected columns")
                _plot(fig, prefix + "_curve")
            if st.checkbox("Inspect the original history table", key=prefix + "_show_history"):
                st.dataframe(history, hide_index=True, width="stretch")
            st.download_button("Download this recorded history", (root / record["history"]).read_bytes(),
                               file_name=Path(record["history"]).name, mime="text/csv", key=prefix + "_history_download")
    else:
        st.info("No training-history CSV for this version was found locally. The experiment remains in the timeline without invented scores or curves.")
    with st.expander("Evidence and recorded configuration"):
        st.write("Source script: " + (record["source"] or "Original script not available locally"))
        st.write("History: " + (record.get("history") or "No history file recorded"))
        st.write("Configuration: " + (record.get("config") or "No standalone configuration recorded"))
        if config:
            st.json(config)
        metadata = _metadata_from_source(root, record)
        if metadata:
            st.caption("Literal constants parsed from the source without executing training code:")
            st.json(metadata)


def _progress_data(root: Path, task: str) -> pd.DataFrame:
    rows = []
    if task == "Segmentation":
        for r in _catalog(task)[:6]:
            frame = _csv(root, r["history"])
            if "val_dice" not in frame:
                continue
            values = pd.to_numeric(frame.val_dice, errors="coerce")
            if values.notna().any():
                idx = values.idxmax()
                rows.append(dict(Version=r["version"], Metric="BUS-BRA Dice", Value=float(values.loc[idx]),
                                 Protocol="Early BUS-BRA validation · native training evaluation", Epoch=frame.loc[idx, "epoch"],
                                 Evidence=r["history"]))
        compared = _csv(root, "validation_ensemble_comparison.csv")
        if not compared.empty:
            name_col = compared.columns[0]
            for version, label in (("V7", "V7 optimized"), ("V8", "V8 ungated")):
                candidates = compared[compared[name_col].eq(label)]
                if not candidates.empty:
                    for metric, column in (("BUS-BRA Dice", "bra_dice"), ("BUSI Dice", "busi_dice"), ("BUSI malignant Dice", "busi_malignant_dice")):
                        rows.append(dict(Version=version, Metric=metric, Value=float(candidates.iloc[0][column]),
                                         Protocol="Multi-domain validation · saved selected operating points", Epoch=None,
                                         Evidence="validation_ensemble_comparison.csv"))
        for version, path in (("V9", "v9_results/selected_config_v9.json"), ("V9 Corrected", "v9_corrected_results/selected_config_v9.json"),
                              ("V10", "v10_results/selected_config_v10.json"), ("V11", "v11_results/selected_config_v11.json")):
            cfg = _json(root, path)
            for metric, column in (("BUS-BRA Dice", "bra_dice"), ("BUSI Dice", "busi_dice"), ("BUSI malignant Dice", "busi_malignant_dice")):
                value = cfg.get("metrics", {}).get(column)
                if isinstance(value, (int, float)):
                    rows.append(dict(Version=version, Metric=metric, Value=value,
                                     Protocol="Multi-domain validation · saved selected operating points", Epoch=cfg.get("epoch"), Evidence=path))
        cfg = _frozen(root)
        for metric, column in (("BUS-BRA Dice", "bra_dice"), ("BUSI Dice", "busi_dice"), ("BUSI malignant Dice", "busi_malignant_dice")):
            value = cfg.get("segmentation_metrics", {}).get(column)
            if isinstance(value, (int, float)):
                rows.append(dict(Version="Frozen V9 + V8", Metric=metric, Value=value,
                                 Protocol="Multi-domain validation · saved selected operating points", Epoch=None, Evidence="frozen_evaluation/frozen_config.json"))
    else:
        for version, path in (("V1 optimized", "optimized_classifier_config.json"), ("V3 standalone", "classifier_v3_results/classifier_config.json"),
                              ("V4 selected blend", "classifier_v4_results/selected_config_v4.json")):
            cfg = _json(root, path)
            met = cfg.get("validation_metrics", cfg.get("metrics", {}))
            for metric, aliases in (("Presence balanced accuracy", ("presence_BA", "presence_busi_balanced_accuracy")),
                                    ("BUS-BRA malignancy balanced accuracy", ("BRA_BA", "pathology_bra_balanced_accuracy")),
                                    ("BUSI malignancy balanced accuracy", ("BUSI_BA", "pathology_busi_balanced_accuracy")),
                                    ("BUSI end-to-end malignant recall", ("BUSI_end_to_end_recall", "BUSI_end_to_end_malignant_recall", "busi_end_to_end_malignant_recall"))):
                value = next((met[k] for k in aliases if isinstance(met.get(k), (int, float))), None)
                if value is not None:
                    rows.append(dict(Version=version, Metric=metric, Value=value,
                                     Protocol="403-image validation · recorded operating points", Epoch=cfg.get("epoch"), Evidence=path))
        met = _frozen(root).get("classification_metrics", {})
        for metric, key in (("Presence balanced accuracy", "presence_BA"), ("BUS-BRA malignancy balanced accuracy", "BRA_BA"),
                            ("BUSI malignancy balanced accuracy", "BUSI_BA"), ("BUSI end-to-end malignant recall", "BUSI_end_to_end_recall")):
            if isinstance(met.get(key), (int, float)):
                rows.append(dict(Version="Frozen fused system", Metric=metric, Value=met[key],
                                 Protocol="403-image validation · recorded operating points", Epoch=None, Evidence="frozen_evaluation/frozen_config.json"))
    return pd.DataFrame(rows)


def _progress(root: Path, task: str, prefix: str) -> None:
    data = _progress_data(root, task)
    if data.empty:
        st.info("No comparable saved metric artifacts are available for this timeline.")
        return
    st.markdown("#### Documented performance milestones")
    st.caption("Choose one evaluation family at a time. These are configuration comparisons, not controlled architecture-only ablations; thresholds, ensembling and selection rules can differ.")
    protocol = st.selectbox("Evaluation family", data.Protocol.unique().tolist(), key=prefix + "_protocol")
    sub = data[data.Protocol.eq(protocol)]
    metrics = st.multiselect("Metric series", sub.Metric.unique().tolist(), default=sub.Metric.unique().tolist()[:2], key=prefix + "_progress_metrics")
    if metrics:
        fig = go.Figure()
        for metric in metrics:
            g = sub[sub.Metric.eq(metric)]
            fig.add_trace(go.Scatter(x=g.Version, y=g.Value * 100, mode="lines+markers", name=metric,
                                     customdata=g[["Evidence"]].to_numpy(),
                                     hovertemplate="%{x}<br>" + metric + ": %{y:.2f}%<br>%{customdata[0]}<extra></extra>"))
        _layout(fig, 370)
        fig.update_yaxes(title="Percent", range=[0, 100])
        fig.update_xaxes(title="Recorded version / configuration", type="category")
        _plot(fig, prefix + "_progress_chart")
    with st.expander("Inspect metric provenance"):
        shown = sub.copy()
        shown["Value (%)"] = (shown.pop("Value") * 100).round(3)
        st.dataframe(shown, hide_index=True, width="stretch")


def render_history(root: str | Path) -> None:
    root = Path(root)
    st.markdown('<div class="eyebrow">THE EXPERIMENTAL JOURNEY</div>', unsafe_allow_html=True)
    st.title("Every iteration has a place")
    st.write("Explore successful, superseded and rejected experiments with their original evidence. The newest version is not automatically the deployed version.")
    st.info("Final selection: V9 Corrected + V8 for segmentation; V1 + V3 epoch 1 for presence; V1 + V4 epoch 9 for malignancy.")
    tabs = st.tabs(["Segmentation · V1–V13", "Classification · V1–V5"])
    for task, tab in zip(("Segmentation", "Classification"), tabs):
        with tab:
            records = _catalog(task)
            prefix = "research_" + task.lower()
            _plot(_timeline(records, task), prefix + "_timeline")
            selected = st.selectbox("Inspect an experiment", [r["version"] + " · " + r["title"] for r in records], key=prefix + "_version")
            record = next(r for r in records if selected == r["version"] + " · " + r["title"])
            _history_detail(root, record, prefix)
            st.divider()
            _progress(root, task, prefix)
    st.caption("Missing histories are intentionally shown as unavailable. Experimental validation results are not mixed with frozen internal or external test results.")


def _metric_row(frame: pd.DataFrame, **conditions: str) -> dict:
    if frame.empty or any(key not in frame for key in conditions):
        return {}
    subset = frame
    for key, value in conditions.items():
        subset = subset[subset[key].astype(str).str.lower().eq(value.lower())]
    return subset.iloc[0].to_dict() if not subset.empty else {}


def _percent(value: Any) -> str:
    try:
        return f"{float(value)*100:.2f}%" if pd.notna(value) else "Unavailable"
    except (ValueError, TypeError):
        return "Unavailable"


def render_about(root: str | Path) -> None:
    root = Path(root)
    st.markdown('<div class="eyebrow">RESEARCH WITH TRANSPARENCY</div>', unsafe_allow_html=True)
    st.title("About RoseVision AI")
    st.write("An engineering research project exploring automated lesion localization and Normal / Benign / Malignant classification in breast ultrasound.")
    with st.container(border=True):
        st.subheader("The scientific question")
        st.write("Can a reproducible deep-learning pipeline identify lesion boundaries and classify an ultrasound image while retaining malignant sensitivity, recognizing normal images, and generalizing across datasets?")
        st.write("The project studies these tasks together while keeping segmentation quality, presence detection and conditional malignancy as separate evaluation questions.")
    a, b = st.columns(2)
    with a:
        st.subheader("Methodology")
        st.markdown("1. Audit images, masks and available metadata.\n2. Build fixed train/validation/test manifests with group isolation.\n3. Compare U-Net, transfer learning, multi-task and nested-decoder experiments.\n4. Select ensemble weights, thresholds and fusion rules on validation.\n5. Freeze model hashes and rules before reporting evaluation results.")
    with b:
        st.subheader("Technical contributions")
        st.markdown("- Reproducible grayscale, padding and normalization pipelines.\n- Five-checkpoint, task-specific ensembles with horizontal-flip TTA.\n- Corrected augmentation for empty normal masks.\n- Training-only hard example mining.\n- Independent segmentation/classification fusion rules.\n- Hash-verified checkpoints and traceable CSV evaluation artifacts.")
    st.subheader("Evidence currently available")
    seg = _csv(root, "frozen_test_results/internal/segmentation_metrics.csv")
    end = _csv(root, "frozen_test_results/internal/end_to_end_accuracy.csv")
    cls = _csv(root, "frozen_test_results/internal/classification_metrics.csv")
    global_seg = _metric_row(seg, Source="GLOBAL", Pathology="all lesions")
    global_end = _metric_row(end, Source="GLOBAL")
    global_cls = _metric_row(cls, Source="GLOBAL", Task="malignancy_known_lesions")
    normal_cls = _metric_row(cls, Source="BUSI", Task="presence_fused")
    cards = st.columns(4)
    cards[0].metric("Internal lesion Dice", _percent(global_seg.get("Dice")))
    cards[1].metric("Internal three-class accuracy", _percent(global_end.get("Accuracy")))
    cards[2].metric("Conditional malignancy AUC", f"{float(global_cls['AUC']):.4f}" if "AUC" in global_cls else "Unavailable")
    cards[3].metric("Normal specificity · BUSI", _percent(normal_cls.get("Specificity")))
    st.caption("Values are read from the frozen internal CSV files. Malignancy AUC is measured on known-lesion images; it is not the three-class accuracy.")
    for filtered in (False, True):
        evaluation = load_evaluation(root, "external", filtered)
        label = "BUS-UCLM · filtered 679-image cohort" if filtered else "BUS-UCLM · original 683-image cohort"
        if not evaluation.get("available"):
            st.info(f"{label}: External evaluation pending. Partial output files are not presented as a completed evaluation.")
        elif not evaluation.get("matching_frozen"):
            st.warning(f"{label}: result artifacts exist, but their pipeline recipe differs from the current frozen configuration.")
        else:
            st.success(f"{label}: completed evaluation artifacts are available. Review Model Performance for the recorded results.")
        if filtered:
            st.caption("The filtered 679-image cohort excludes four cases with unverified nonempty-mask alignment. It is separate from the original 683-image release.")
    st.subheader("Limitations that remain visible")
    limitations = {
        "Normal-image recognition": "Normal examples are scarce and originate from BUSI in the training manifest. Presence errors must be reported alongside malignant sensitivity; a high overall accuracy can hide poor normal specificity.",
        "Difficult malignant BUSI lesions": "Some malignant masks have weak overlap even when a lesion is not completely missed. Report malignant Dice, low-Dice cases and lesion misses separately.",
        "Class imbalance": "The combined training data contain many more lesion images than normal images. Resampling does not create new independent patients or acquisition diversity.",
        "Dataset differences and limited generalization": "Image appearance, acquisition equipment, annotations and sampling differ between BUS-BRA, BUSI and BUS-UCLM. Internal performance is not a guarantee of external performance.",
        "Uncalibrated scores": "Raw sigmoid outputs and fused presence scores are model outputs, not clinically calibrated probabilities. A fusion rule can set a score to 1 without establishing medical certainty.",
        "Previously consulted internal test": "The internal 391-image set was already consulted during development, as recorded in frozen_config.json. Treat it as a previously observed benchmark, not a pristine final holdout.",
        "One informally inspected external image": "The frozen protocol records that one BUS-UCLM image was inspected informally before the external evaluation. This history is disclosed rather than hidden.",
        "Unverified BUSI patient independence": "The BUSI grouping uses similarity clusters because reliable patient identifiers are unavailable here. Similarity groups reduce some duplicate leakage but do not guarantee patient-level separation.",
        "No prospective clinical validation": "This is an academic retrospective research system. Its outputs have not established prospective clinical benefit or suitability for medical decision-making.",
    }
    selected = st.selectbox("Inspect a limitation", list(limitations), key="research_limitation")
    with st.container(border=True):
        st.markdown("**" + selected + "**")
        st.write(limitations[selected])
    with st.expander("View all limitations", expanded=False):
        for name, text in limitations.items():
            st.markdown(f"**{name}.** {text}")
    st.subheader("Next research directions")
    st.markdown("- Audit difficult annotations before emphasizing their training loss.\n- Add genuinely independent normal images and acquisition sources.\n- Evaluate focused, one-change-at-a-time experiments for difficult lesion boundaries.\n- Select checkpoints with explicit per-class and end-to-end objectives.\n- Assess uncertainty and calibration, then evaluate on independent patient groups.\n- Preserve the current frozen configuration as a reproducible reference.")
    with st.expander("Technology and reproducibility"):
        st.write("Python · PyTorch · TorchVision · NumPy · Pillow · pandas · Streamlit · Plotly")
        st.write("Training code, checkpoints, manifests and result tables remain separate from the presentation interface. This page reads artifacts; it does not train models or transmit images to an external service.")
        config = _frozen(root)
        st.json({"manifest_sha256": config.get("manifest_sha256"), "status": config.get("status"),
                 "evaluation_protocol": config.get("evaluation_protocol", {})})
    st.caption("This application is an academic research prototype and is not intended for clinical diagnosis or medical decision-making.")
