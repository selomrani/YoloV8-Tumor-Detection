"""Standalone Streamlit UI for the brain-Tumor YOLOv8 detector.

Run from the repository root:

    streamlit run streamlit_app.py

This app is intentionally independent of the FastAPI service in
``src/yolov8_tumor_detection/app.py`` — it only shares the trained weights.
"""

from __future__ import annotations

import io
import json
import os
import re
import time
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent

SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

TUMOR_CLASSES = {"Glioma", "Meningioma", "Pituitary"}

CANONICAL_NAMES = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No Tumor",
    "no tumor": "No Tumor",
    "pituitary": "Pituitary",
}

CLASS_NOTES = {
    "Glioma": "Tumor arising from glial cells; margins can be irregular.",
    "Meningioma": "Usually a well-defined Tumor of the meninges.",
    "No Tumor": "Model found no lesion in this scan.",
    "Pituitary": "Lesion in the pituitary region at the skull base.",
}

MODEL_CANDIDATES = (
    "evaluation/artifacts/best.pt",
    "runs/detect/train-8/weights/best.pt",
    "runs/detect/train-7/weights/best.pt",
)

METRIC_LINE = re.compile(
    r"^(?P<name>[A-Za-z ]+):\s*"
    r"P=(?P<precision>[\d.]+)\s+"
    r"R=(?P<recall>[\d.]+)\s+"
    r"mAP50=(?P<map50>[\d.]+)\s+"
    r"mAP50-95=(?P<map5095>[\d.]+)"
)


# --------------------------------------------------------------------------- #
# Model discovery & loading
# --------------------------------------------------------------------------- #
def find_model_path(explicit: str | None = None) -> Path | None:
    """Return the first existing checkpoint, preferring an explicit path."""
    if explicit:
        candidate = Path(explicit).expanduser()
        if not candidate.is_absolute():
            candidate = REPO_ROOT / candidate
        if candidate.is_file():
            return candidate.resolve()

    for relative in MODEL_CANDIDATES:
        candidate = REPO_ROOT / relative
        if candidate.is_file():
            return candidate.resolve()

    runs = REPO_ROOT / "runs"
    if runs.is_dir():
        found = sorted(
            (p for p in runs.rglob("best.pt") if p.is_file()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if found:
            return found[0].resolve()

    weights = REPO_ROOT / "weights"
    if weights.is_dir():
        found = sorted(
            (p for p in weights.glob("*.pt") if p.is_file()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if found:
            return found[0].resolve()

    return None


@st.cache_resource(show_spinner=False)
def load_model(path: str, modified_at: float) -> YOLO:
    """Load and cache a YOLO checkpoint. ``modified_at`` busts stale caches."""
    del modified_at
    return YOLO(path)


def model_class_names(model: YOLO) -> list[str]:
    names = model.names
    if isinstance(names, dict):
        raw_names = [str(names[key]) for key in sorted(names)]
    else:
        raw_names = [str(name) for name in names]
    return [display_class_name(name) for name in raw_names]


def display_class_name(name: str) -> str:
    """Map checkpoint labels (e.g. ``notumor``) to readable class names."""
    key = re.sub(r"[\s_-]+", " ", str(name)).strip().lower()
    return CANONICAL_NAMES.get(key, str(name))


# --------------------------------------------------------------------------- #
# Image helpers
# --------------------------------------------------------------------------- #
def read_image(data: bytes) -> Image.Image:
    image = Image.open(io.BytesIO(data))
    image = ImageOps.exif_transpose(image)
    return image.convert("RGB")


def list_sample_images(limit: int = 24) -> list[Path]:
    images: list[Path] = []
    for split in ("test", "val"):
        folder = REPO_ROOT / "Data" / "processed" / "images" / split
        if not folder.is_dir():
            continue
        images.extend(
            sorted(
                path
                for path in folder.iterdir()
                if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
            )
        )
    return images[:limit]


# --------------------------------------------------------------------------- #
# Inference
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False, max_entries=8)
def detect(
    image_bytes: bytes,
    conf: float,
    iou: float,
    imgsz: int,
    max_det: int,
    class_ids: tuple[int, ...],
    device: str,
    model_path: str,
    model_modified_at: float,
) -> tuple[bytes, pd.DataFrame, float]:
    """Run detection and return (annotated PNG, detections, elapsed seconds)."""
    image = read_image(image_bytes)
    model = load_model(model_path, model_modified_at)

    started = time.perf_counter()
    result = model.predict(
        source=image,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        classes=list(class_ids) if class_ids else None,
        max_det=max_det,
        device=device,
        verbose=False,
    )[0]
    elapsed = time.perf_counter() - started

    width, height = image.size
    rows = []
    for box in result.boxes:
        x1, y1, x2, y2 = (float(value) for value in box.xyxy[0].tolist())
        rows.append(
            {
                "Class": display_class_name(model.names[int(box.cls.item())]),
                "Confidence": round(float(box.conf.item()), 4),
                "x1": round(x1, 1),
                "y1": round(y1, 1),
                "x2": round(x2, 1),
                "y2": round(y2, 1),
                "Width": round(x2 - x1, 1),
                "Height": round(y2 - y1, 1),
                "Area %": round(((x2 - x1) * (y2 - y1)) / (width * height) * 100, 2),
            }
        )

    detections = pd.DataFrame(
        rows,
        columns=[
            "Class",
            "Confidence",
            "x1",
            "y1",
            "x2",
            "y2",
            "Width",
            "Height",
            "Area %",
        ],
    ).sort_values("Confidence", ascending=False, ignore_index=True)

    annotated = Image.fromarray(result.plot(line_width=2, font_size=12)[..., ::-1])
    buffer = io.BytesIO()
    annotated.save(buffer, format="PNG")

    return buffer.getvalue(), detections, elapsed


def detection_summary(detections: pd.DataFrame) -> tuple[str, str]:
    """Return (streamlit callable name, message) describing the findings."""
    if detections.empty:
        return "info", "No objects were detected above the confidence threshold."

    tumor_hits = detections[detections["Class"].isin(TUMOR_CLASSES)]
    if tumor_hits.empty:
        return "success", "No Tumor-class findings. The model labeled this scan as **No Tumor**."

    counts = tumor_hits["Class"].value_counts()
    detail = ", ".join(f"{name} ×{count}" for name, count in counts.items())
    return "warning", f"Tumor-class findings detected: **{detail}**."


# --------------------------------------------------------------------------- #
# Sidebar & layout
# --------------------------------------------------------------------------- #
def inject_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container { padding-top: 2rem; padding-bottom: 2rem; max-width: 1180px; }
        .hero { margin-bottom: 1.25rem; }
        .hero .eyebrow {
            font-size: .74rem; letter-spacing: .14em; text-transform: uppercase;
            font-weight: 600; color: #0f766e; margin-bottom: .35rem;
        }
        .hero h1 { font-size: 2rem; line-height: 1.15; margin: 0 0 .4rem 0; }
        .hero p { color: #4b5563; margin: 0; max-width: 60ch; }
        .chips { display: flex; flex-wrap: wrap; gap: .4rem; margin-top: .9rem; }
        .chip {
            display: inline-block; padding: .22rem .6rem; border-radius: 999px;
            background: #f1f5f9; border: 1px solid #e2e8f0;
            font-size: .76rem; color: #334155; font-variant-numeric: tabular-nums;
        }
        .chip.ok { background: #ecfdf5; border-color: #a7f3d0; color: #065f46; }
        .chip.warn { background: #fffbeb; border-color: #fde68a; color: #92400e; }
        .note { font-size: .78rem; color: #6b7280; }
        div[data-testid="stMetricValue"] { font-size: 1.5rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(default_path: Path | None) -> dict:
    with st.sidebar:
        st.subheader("Model")
        raw_path = st.text_input(
            "Checkpoint path",
            value=str(default_path) if default_path else "",
            help="Absolute path, or a path relative to the repository root.",
        )

        chosen_path: Path | None = None
        names: list[str] = []
        if raw_path.strip():
            candidate = Path(raw_path).expanduser()
            if not candidate.is_absolute():
                candidate = REPO_ROOT / candidate
            if candidate.is_file():
                chosen_path = candidate.resolve()
            else:
                st.error("That checkpoint path does not exist.")
        else:
            chosen_path = find_model_path()

        if chosen_path is not None:
            try:
                names = model_class_names(
                    load_model(str(chosen_path), chosen_path.stat().st_mtime)
                )
            except Exception as exc:  # noqa: BLE001 - corrupt or incompatible file
                st.error(f"Could not load checkpoint: {exc}")
                chosen_path = None
            else:
                size_mb = chosen_path.stat().st_size / (1024 * 1024)
                st.markdown(
                    f'<span class="chip ok">Loaded</span> '
                    f'<span class="note">{chosen_path.name} · {size_mb:.1f} MB</span>',
                    unsafe_allow_html=True,
                )
                st.caption(f"`{chosen_path}`")

        st.divider()
        st.subheader("Inference")
        conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
        iou = st.slider("IoU threshold (NMS)", 0.10, 0.90, 0.45, 0.05)
        imgsz = st.select_slider(
            "Image size", options=[320, 480, 640, 960, 1280], value=640
        )
        max_det = st.slider("Max detections", 1, 100, 30, 1)

        selected = st.multiselect(
            "Classes to detect",
            options=names,
            default=names,
            key=f"class-filter::{chosen_path}",
            help="Clear the selection to detect every class.",
        )
        class_ids = tuple(names.index(name) for name in selected) if selected else ()

        has_cuda = torch.cuda.is_available()
        use_gpu = st.toggle(
            "Use GPU",
            value=has_cuda,
            disabled=not has_cuda,
            help="CUDA device available." if has_cuda else "No CUDA device detected.",
        )
        device = "0" if use_gpu and has_cuda else "cpu"

        st.divider()
        with st.expander("Class guide"):
            for name in names:
                st.markdown(f"**{name}** — {CLASS_NOTES.get(name, 'Detected class.')}")

    return {
        "path": chosen_path,
        "conf": conf,
        "iou": iou,
        "imgsz": imgsz,
        "max_det": max_det,
        "class_ids": class_ids,
        "device": device,
        "names": names,
    }


def render_hero(settings: dict, model_path: Path | None) -> None:
    device_label = "GPU" if settings["device"] != "cpu" else "CPU"
    model_chip = (
        f'<span class="chip ok">Model · {model_path.name}</span>'
        if model_path
        else '<span class="chip warn">No model</span>'
    )
    st.markdown(
        f"""
        <div class="hero">
          <div class="eyebrow">YOLOv8 · Brain MRI</div>
          <h1>Brain Tumor detection</h1>
          <p>Upload an MRI slice, use a camera frame, or pick a sample from the
          test split. Bounding boxes and confidences are produced by the trained
          checkpoint, entirely on this machine.</p>
          <div class="chips">
            {model_chip}
            <span class="chip">{len(settings['names'])} classes</span>
            <span class="chip">{device_label}</span>
            <span class="chip">conf {settings['conf']:.2f}</span>
            <span class="chip">IoU {settings['iou']:.2f}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def pick_image() -> tuple[bytes, str, Image.Image] | None:
    source = st.radio(
        "Image source",
        ["Upload", "Camera", "Sample"],
        horizontal=True,
        label_visibility="collapsed",
    )

    data: bytes | None = None
    name = "image"

    if source == "Upload":
        upload = st.file_uploader(
            "Upload an MRI image",
            type=[suffix.lstrip(".") for suffix in sorted(SUPPORTED_SUFFIXES)],
        )
        if upload is not None:
            data = upload.getvalue()
            name = Path(upload.name).stem
    elif source == "Camera":
        shot = st.camera_input("Take a picture of a scan")
        if shot is not None:
            data = shot.getvalue()
            name = "camera"
    else:
        samples = list_sample_images()
        if samples:
            picked = st.selectbox(
                "Sample image",
                options=samples,
                format_func=lambda path: f"{path.parent.name}/{path.name}",
            )
            data = picked.read_bytes()
            name = picked.stem
        else:
            st.info(
                "No sample images found under `Data/processed/images/test` "
                "or `Data/processed/images/val`."
            )

    if data is None:
        return None

    try:
        image = read_image(data)
    except Exception as exc:  # noqa: BLE001 - surface decode errors to the user
        st.error(f"Could not read that image: {exc}")
        return None

    return data, name, image


def render_detections(
    detections: pd.DataFrame, annotated_png: bytes, name: str, elapsed: float
) -> None:
    tumor_hits = detections[detections["Class"].isin(TUMOR_CLASSES)]

    metric_cols = st.columns(4)
    metric_cols[0].metric("Findings", len(detections))
    metric_cols[1].metric("Tumor classes", tumor_hits["Class"].nunique())
    top = detections["Confidence"].max() if not detections.empty else 0.0
    metric_cols[2].metric("Top confidence", f"{top:.2f}")
    metric_cols[3].metric("Inference", f"{elapsed * 1000:.0f} ms")

    kind, message = detection_summary(detections)
    getattr(st, kind)(message)

    if not detections.empty:
        counts = detections["Class"].value_counts()
        chips = " ".join(
            f'<span class="chip">{label} ×{count}</span>'
            for label, count in counts.items()
        )
        st.markdown(f'<div class="chips">{chips}</div>', unsafe_allow_html=True)

    left, right = st.columns(2)
    left.caption("Annotated")
    left.image(annotated_png, width="stretch")
    right.caption("Detections")
    if detections.empty:
        right.info("Nothing above the threshold — try lowering confidence.")
    else:
        right.dataframe(
            detections,
            width="stretch",
            hide_index=True,
            column_config={
                "Confidence": st.column_config.ProgressColumn(
                    "Confidence", min_value=0.0, max_value=1.0, format="%.2f"
                ),
                "Area %": st.column_config.NumberColumn("Area %", format="%.2f%%"),
            },
        )

    download_cols = st.columns(3)
    download_cols[0].download_button(
        "Annotated PNG",
        data=annotated_png,
        file_name=f"{name}_annotated.png",
        mime="image/png",
        width="stretch",
    )
    download_cols[1].download_button(
        "Detections CSV",
        data=detections.to_csv(index=False).encode("utf-8"),
        file_name=f"{name}_detections.csv",
        mime="text/csv",
        width="stretch",
        disabled=detections.empty,
    )
    payload = {
        "image": name,
        "elapsed_seconds": round(elapsed, 3),
        "detections": detections.to_dict(orient="records"),
    }
    download_cols[2].download_button(
        "Detections JSON",
        data=json.dumps(payload, indent=2).encode("utf-8"),
        file_name=f"{name}_detections.json",
        mime="application/json",
        width="stretch",
        disabled=detections.empty,
    )


def render_model_tab(model_path: Path | None, names: list[str]) -> None:
    if model_path is None:
        st.warning("No checkpoint is loaded.")
        return

    info_cols = st.columns(3)
    info_cols[0].metric("Checkpoint", model_path.name)
    info_cols[1].metric("Size", f"{model_path.stat().st_size / (1024 * 1024):.1f} MB")
    info_cols[2].metric("Classes", len(names))

    st.code(str(model_path), language="text")
    st.write("**Classes:** " + ", ".join(names))

    params_file = REPO_ROOT / "evaluation" / "artifacts" / "inference_params.json"
    if params_file.is_file():
        st.write("**Evaluated inference parameters**")
        st.json(json.loads(params_file.read_text(encoding="utf-8")))

    metrics_file = REPO_ROOT / "evaluation" / "test_metrics.txt"
    if metrics_file.is_file():
        st.write("**Held-out test metrics**")
        rows = []
        for line in metrics_file.read_text(encoding="utf-8").splitlines():
            match = METRIC_LINE.match(line.strip())
            if match:
                rows.append(
                    {
                        "Class": display_class_name(match["name"]),
                        "Precision": float(match["precision"]),
                        "Recall": float(match["recall"]),
                        "mAP@50": float(match["map50"]),
                        "mAP@50-95": float(match["map5095"]),
                    }
                )
        if rows:
            st.dataframe(
                pd.DataFrame(rows),
                width="stretch",
                hide_index=True,
                column_config={
                    column: st.column_config.NumberColumn(column, format="%.3f")
                    for column in ("Precision", "Recall", "mAP@50", "mAP@50-95")
                },
            )
        st.caption(metrics_file.read_text(encoding="utf-8").splitlines()[0])


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main() -> None:
    st.set_page_config(
        page_title="Brain Tumor Detection · YOLOv8",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_styles()

    env_path = os.environ.get("YOLO_MODEL_PATH")
    default_path = find_model_path(env_path)

    settings = render_sidebar(default_path)
    model_path = settings["path"]
    names = settings["names"]
    render_hero(settings, model_path)

    if model_path is None:
        st.error(
            "No trained checkpoint was found. Place `best.pt` at "
            "`evaluation/artifacts/best.pt`, `runs/detect/train-8/weights/best.pt`, "
            "or set `YOLO_MODEL_PATH` to its location."
        )
        st.stop()

    detect_tab, model_tab = st.tabs(["Detect", "Model"])

    with detect_tab:
        picked = pick_image()
        if picked is None:
            st.caption(
                "Supported formats: JPG, PNG, BMP, WEBP, TIFF. "
                "Nothing leaves this machine."
            )
        else:
            data, name, image = picked
            with st.spinner("Running inference…"):
                try:
                    annotated_png, detections, elapsed = detect(
                        data,
                        settings["conf"],
                        settings["iou"],
                        settings["imgsz"],
                        settings["max_det"],
                        settings["class_ids"],
                        settings["device"],
                        str(model_path),
                        model_path.stat().st_mtime,
                    )
                except Exception as exc:  # noqa: BLE001 - keep the UI alive
                    st.error(f"Inference failed: {exc}")
                else:
                    st.caption(f"{name} · {image.width}×{image.height}px")
                    render_detections(detections, annotated_png, name, elapsed)

    with model_tab:
        render_model_tab(model_path, names)

    st.divider()
    st.caption(
        "Research prototype — not a medical device. Predictions can be wrong; "
        "always have findings confirmed by a qualified radiologist."
    )


if __name__ == "__main__":
    main()
