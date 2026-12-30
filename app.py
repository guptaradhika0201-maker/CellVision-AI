"""CellVision AI | Launch with python -m streamlit run app.py"""
from io import BytesIO
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps

REL = Path("models/BloodCell_YOLOv8s_seg/weights/best.pt")
ROOT = Path(__file__).resolve().parent
if not (ROOT / REL).is_file():
    ROOT = Path.home() / "Blood_Cell_Project"
MODEL = ROOT / REL
COLORS = {"RBC": "#dd405d", "WBC": "#3865dc", "Platelets": "#008568"}


def png(image):
    out = BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


def analyze(image, result, conf, iou):
    boxes, masks = image.copy(), image.copy()
    pen = ImageDraw.Draw(boxes)
    fill = ImageDraw.Draw(masks, "RGBA")
    width = max(2, round(max(image.size) / 450))
    polygons = result.masks.xy if result.masks is not None else []
    if len(polygons) != len(result.boxes):
        raise ValueError("Masks are missing. Check that best.pt is a segmentation model.")
    rows = []
    for k, (box, polygon) in enumerate(zip(result.boxes, polygons), 1):
        name = result.names[int(box.cls.item())]
        color = COLORS[name]
        score = float(box.conf.item())
        x, y, right, bottom = map(round, box.xyxy[0].tolist())
        pen.rectangle((x, y, right, bottom), outline=color, width=width)
        label = f"{name} {score:.0%}"
        _, _, w, h = pen.textbbox((0, 0), label)
        left = max(0, min(x, image.width-w-5))
        top = max(0, y-h-4)
        pen.rectangle((left, top, left+w+4, top+h+3), fill=color)
        pen.text((left+2, top+1), label, fill="white")
        points = [tuple(map(round, p)) for p in polygon]
        if len(points) >= 3:
            fill.polygon(points, fill=color+"55")
            fill.line(points+[points[0]], fill=color, width=width)
        rows.append([k, name, round(score, 5), x, y, right, bottom])
    details = pd.DataFrame(rows, columns=["ID","Class","Confidence","X1","Y1","X2","Y2"])
    counts = [int((details["Class"] == c).sum()) for c in COLORS]
    report = pd.DataFrame({"Class": [*COLORS, "Total"], "Count": counts+[sum(counts)]})
    report["Confidence threshold"] = conf
    report["NMS IoU"] = iou
    return boxes, masks, report, details


def main():
    import streamlit as st
    import plotly.graph_objects as go
    import torch
    from ultralytics import YOLO

    st.set_page_config(page_title="CellVision AI", page_icon="🔬", layout="wide")
    st.markdown("""
    <div style="background:linear-gradient(110deg,#102942,#075c60);padding:25px 30px;
        border-radius:16px;color:white;margin-bottom:18px">
    <div style="font-size:12px;letter-spacing:2px;color:#9de6da">MICROSCOPY &nbsp; / &nbsp; YOLOv8s-seg</div>
    <div style="font-size:34px;font-weight:700">CellVision AI</div>
    <div>Blood smear detection, instance segmentation and counting</div></div>
    """, unsafe_allow_html=True)
    st.caption("Research demo only. Counts describe the visible image field. No clinical diagnosis or blood concentration estimates.")
    if not MODEL.is_file():
        st.error(f"Missing trained weights at {MODEL}. Check your project folder.")
        st.stop()

    @st.cache_resource
    def load_model(path, modified):
        return YOLO(path)

    device = 0 if torch.cuda.is_available() else "cpu"
    samples = sorted(p for p in (ROOT/"datasets/BloodCells/test/images").glob("*")
                     if p.suffix.lower() in {".jpg",".jpeg",".png"})
    with st.sidebar:
        st.header("Image source")
        upload = st.file_uploader("Upload a de-identified smear", type=["jpg","jpeg","png"])
        sample = None
        if samples and upload is None:
            sample = st.selectbox("Or try a local test image", [None]+samples,
                                  format_func=lambda p: "Choose an image" if p is None else p.name.split(".rf.")[0])
        st.divider()
        st.subheader("Detection settings")
        preset = st.radio("Thresholds", ["Optimized", "Baseline", "Custom"], horizontal=True)
        if preset == "Custom":
            conf = st.slider("Minimum confidence", 0.05, 0.95, 0.50, 0.05)
            iou = st.slider("NMS IoU", 0.10, 0.95, 0.40, 0.05)
        else:
            conf, iou = (0.50, 0.40) if preset == "Optimized" else (0.25, 0.70)
        st.caption(f"Confidence {conf:.2f}  ·  NMS IoU {iou:.2f}")
        st.caption(torch.cuda.get_device_name(0) if device == 0 else "CPU inference")
    if upload is None and sample is None:
        st.info("Open the sidebar to upload an image or select a local test sample. Analysis starts automatically.")
        return
    source = upload if upload is not None else sample
    try:
        with Image.open(source) as im:
            if im.width * im.height > 16_000_000:
                raise ValueError("Choose a crop of up to 16 megapixels.")
            image = ImageOps.exif_transpose(im).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        st.error(f"Cannot open image. {exc}")
        return
    try:
        with st.spinner("Finding cells and tracing boundaries…"):
            model = load_model(str(MODEL), MODEL.stat().st_mtime_ns)
            result = model.predict(source=image, imgsz=640, conf=conf, iou=iou,
                                   retina_masks=True, device=device, verbose=False)[0].cpu()
            boxes, masks, report, details = analyze(image, result, conf, iou)
    except Exception as exc:
        st.error(f"Analysis failed. Check the model and environment. {exc}")
        return
    st.caption(f"{source.name}  ·  {image.width} × {image.height} px")
    for col, row in zip(st.columns(4), report.itertuples()):
        col.metric(row.Class, row.Count, border=True)
    if details.empty:
        st.warning("No detections at this threshold. Check the image and settings.")
    st.markdown("🔴 RBC　 🔵 WBC　 🟢 Platelets")
    for col, title, view in zip(st.columns(3), ["Original", "Detection", "Instance masks"], [image, boxes, masks]):
        col.image(view, caption=title, width="stretch")
    left, right = st.columns([2, 3])
    with left:
        st.subheader("Cell distribution")
        chart = go.Figure(go.Bar(x=list(COLORS), y=report.Count.iloc[:3].tolist(),
                          marker_color=list(COLORS.values()), text=report.Count.iloc[:3].tolist(),
                          textposition="outside", cliponaxis=False))
        chart.update_layout(height=245, margin=dict(t=25, b=25, l=30, r=15),
                            yaxis=dict(rangemode="tozero", tickformat="d"))
        st.plotly_chart(chart, width="stretch")
    with right:
        st.subheader("Individual detections")
        st.dataframe(details, hide_index=True, width="stretch", height=245)
        st.caption("Box coordinates are in pixels relative to the top-left corner.")
    st.subheader("Export results")
    for col, (label, content, suffix, mime) in zip(st.columns(4), [
        ("Counts CSV", report.to_csv(index=False), "counts.csv", "text/csv"),
        ("Detections CSV", details.to_csv(index=False), "detections.csv", "text/csv"),
        ("Boxes PNG", png(boxes), "boxes.png", "image/png"),
        ("Masks PNG", png(masks), "masks.png", "image/png")
    ]):
        col.download_button(label, content, f"cellvision_{suffix}", mime=mime, on_click="ignore")


if __name__ == "__main__":
    main()
