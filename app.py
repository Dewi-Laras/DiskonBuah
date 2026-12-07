"""FruitSense - YOLO11 + CNN kesegaran + Fuzzy Mamdani (Flask)."""
import os
import uuid
from pathlib import Path

import cv2
import numpy as np
from flask import (Flask, jsonify, render_template, request, send_from_directory,
                   url_for)
from werkzeug.utils import secure_filename

import fuzzy_engine as fz

ROOT = Path(__file__).resolve().parent
UPLOADS, MODELS = ROOT / "uploads", ROOT / "models"
UPLOADS.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

YOLO_PATH = Path(os.getenv("YOLO_MODEL_PATH", str(MODELS / "yolo11n.pt")))
CNN_PATH = Path(os.getenv("CNN_MODEL_PATH", str(MODELS / "freshness_resnet50.pth")))
CNN_CLASSES = ["Degrading", "Fresh", "Rotten"]  # harus sama dengan urutan saat training
ALLOWED = {"png", "jpg", "jpeg", "webp"}

# Jika memakai YOLO COCO bawaan, hanya objek buah ini yang dianalisis
# (supaya "person", "chair", dsb. tidak ikut diberi diskon).
COCO_FRUITS = {"apple", "banana", "orange"}

# Nama kelas YOLO custom -> kelas kesegaran (cocok dengan proposal: 3 kelas kondisi)
NAME_ALIASES = [("rotten", "Rotten"), ("busuk", "Rotten"),
                ("degrad", "Degrading"), ("menurun", "Degrading"), ("stale", "Degrading"),
                ("fresh", "Fresh"), ("segar", "Fresh")]

DEVICE = "cpu"
_yolo = _cnn = None
_cnn_status = "CNN kesegaran belum dipasang; skor kesegaran memakai input simulasi."


# --------------------------------------------------------------------------
# Model (torch/ultralytics dimuat malas agar server & modul fuzzy tetap ringan)
# --------------------------------------------------------------------------

def _torch():
    import torch
    return torch


def get_device():
    global DEVICE
    try:
        DEVICE = "cuda" if _torch().cuda.is_available() else "cpu"
    except Exception:
        DEVICE = "cpu"
    return DEVICE


def load_yolo():
    global _yolo
    if _yolo is None:
        from ultralytics import YOLO
        _yolo = YOLO(str(YOLO_PATH) if YOLO_PATH.exists() else "yolo11n.pt")
    return _yolo


def load_cnn():
    global _cnn, _cnn_status
    if _cnn is not None:
        return _cnn
    if not CNN_PATH.exists():
        _cnn_status = f"CNN belum aktif. Letakkan model terlatih di {CNN_PATH.relative_to(ROOT)}."
        return None
    try:
        import torch.nn as nn
        from torchvision import models
        torch = _torch()
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(CNN_CLASSES))
        ckpt = torch.load(CNN_PATH, map_location=get_device())
        state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        model.load_state_dict(state)
        model.to(DEVICE).eval()
        _cnn = model
        _cnn_status = f"CNN aktif: {CNN_PATH.name}"
        return _cnn
    except Exception as e:  # noqa: BLE001
        _cnn_status = f"Gagal memuat CNN: {e}"
        return None


def classify_crop(bgr):
    """Kembalikan probabilitas tiap kelas dari CNN, atau None bila CNN belum aktif."""
    model = load_cnn()
    if model is None:
        return None
    from PIL import Image
    from torchvision import transforms
    torch = _torch()
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                             transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
    x = tf(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        p = torch.softmax(model(x), dim=1)[0].tolist()
    return {c: float(v) for c, v in zip(CNN_CLASSES, p)}


def class_from_name(name):
    n = str(name).lower()
    for key, cls in NAME_ALIASES:
        if key in n:
            return cls
    return None


# --------------------------------------------------------------------------
# Penilaian kesegaran -> skor 0-100
# --------------------------------------------------------------------------

def assess(crop, yolo_name, yolo_conf, yolo_has_freshness, manual_score):
    """Tentukan kelas & skor kesegaran satu apel.

    Prioritas sumber: (1) kelas YOLO custom, (2) CNN terlatih, (3) skor simulasi.
    """
    if yolo_has_freshness:
        cls = class_from_name(yolo_name)
        if cls:
            return {"source": "yolo", "label": cls, "confidence": yolo_conf,
                    "score": fz.CLASS_SCORE[cls], "probs": None}
    probs = classify_crop(crop)
    if probs:
        label = max(probs, key=probs.get)
        return {"source": "cnn", "label": label, "confidence": round(probs[label], 4),
                "score": round(fz.expected_score(probs), 2),
                "probs": {k: round(v, 4) for k, v in probs.items()}}
    return {"source": "manual", "label": None, "confidence": None,
            "score": manual_score, "probs": None}


STATUS_COLOR = {"Fresh": (80, 170, 60), "Degrading": (40, 160, 235),
                "Rotten": (60, 60, 210), None: (150, 150, 150)}


def draw_box(img, box, text, color):
    x1, y1, x2, y2 = box
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .6, 2)
    top = max(0, y1 - th - 12)
    cv2.rectangle(img, (x1, top), (x1 + tw + 12, top + th + 12), color, -1)
    cv2.putText(img, text, (x1 + 6, top + th + 3), cv2.FONT_HERSHEY_SIMPLEX, .6,
                (255, 255, 255), 2, cv2.LINE_AA)


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/uploads/<path:name>")
def uploaded(name):
    return send_from_directory(UPLOADS, name)


@app.route("/api/status")
def api_status():
    return jsonify(
        device=get_device(),
        yolo="Bobot lokal: " + YOLO_PATH.name if YOLO_PATH.exists()
        else "yolo11n.pt pretrained (diunduh saat pertama dipakai)",
        cnn=(f"CNN ditemukan: {CNN_PATH.name} (dimuat saat analisis pertama)"
             if CNN_PATH.exists() and _cnn is None else _cnn_status),
        cnn_path=str(CNN_PATH.relative_to(ROOT)),
        fuzzy="Mamdani · 3 himpunan masukan · 3 aturan · centroid")


@app.route("/api/fuzzy/config")
def api_fuzzy_config():
    return jsonify(fz.config())


@app.route("/api/fuzzy")
def api_fuzzy():
    """Inferensi fuzzy langsung (dipakai slider simulasi di Fuzzy Lab)."""
    try:
        score = float(request.args.get("score", 50))
        price = float(request.args.get("price", 20000))
    except ValueError:
        return jsonify(error="Parameter tidak valid."), 400
    if price <= 0:
        return jsonify(error="Harga harus lebih dari nol."), 400
    out = fz.infer(score)
    out.update(initial_price=round(price, 2),
               final_price=fz.price_after(price, out["discount"]),
               fixed_final_price=fz.price_after(price, out["fixed_discount"]))
    return jsonify(out)


@app.route("/api/predict", methods=["POST"])
def predict():
    f = request.files.get("image")
    if not f or not f.filename:
        return jsonify(error="Pilih gambar terlebih dahulu."), 400
    if "." not in f.filename or f.filename.rsplit(".", 1)[1].lower() not in ALLOWED:
        return jsonify(error="Format harus PNG, JPG, JPEG, atau WEBP."), 400
    try:
        price = float(request.form.get("price", 20000))
        manual = float(np.clip(float(request.form.get("freshness", 70)), 0, 100))
        if price <= 0:
            raise ValueError("Harga harus lebih dari nol.")
    except ValueError as e:
        return jsonify(error=f"Input tidak valid: {e}"), 400

    name = f"{uuid.uuid4().hex}_{secure_filename(f.filename)}"
    path = UPLOADS / name
    f.save(path)
    image = cv2.imread(str(path))
    if image is None:
        return jsonify(error="Gambar tidak dapat dibaca."), 400

    try:
        get_device()
        model = load_yolo()
        names = model.names
        has_fresh = any(class_from_name(n) for n in names.values())
        result = model.predict(source=image, conf=.25, verbose=False)[0]
        annotated, detections = image.copy(), []
        h, w = image.shape[:2]

        for box in (result.boxes if result.boxes is not None else []):
            cid = int(box.cls[0])
            obj = names.get(cid, str(cid))
            if not has_fresh and obj.lower() not in COCO_FRUITS:
                continue  # abaikan objek non-buah pada model COCO
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            conf = round(float(box.conf[0]), 4)
            fr = assess(image[y1:y2, x1:x2], obj, conf, has_fresh, manual)

            idx = len(detections) + 1
            sellable = fr["label"] != "Rotten"   # apel busuk tidak untuk dijual (proposal 1.5)
            det = {"id": idx, "object": obj, "confidence": conf, "freshness": fr,
                   "sellable": sellable, "fuzzy": None, "final_price": None}
            tag = f"#{idx} {obj}"
            if sellable:
                fzr = fz.infer(fr["score"])
                det["fuzzy"] = {"discount": fzr["discount"], "dominant": fzr["dominant"],
                                "dominant_label": fzr["dominant_label"],
                                "fixed_discount": fzr["fixed_discount"],
                                "memberships": fzr["memberships"]}
                det["final_price"] = fz.price_after(price, fzr["discount"])
                tag += f" -{fzr['discount']:.0f}%"
            else:
                tag += " TIDAK DIJUAL"
            draw_box(annotated, (x1, y1, x2, y2), tag, STATUS_COLOR.get(fr["label"]))
            detections.append(det)

        out = f"result_{uuid.uuid4().hex}.jpg"
        cv2.imwrite(str(UPLOADS / out), annotated)
        sellable = [d for d in detections if d["sellable"]]
        avg = round(sum(d["fuzzy"]["discount"] for d in sellable) / len(sellable), 2) if sellable else None
        sources = {d["freshness"]["source"] for d in detections}
        return jsonify(
            original_image=url_for("uploaded", name=name),
            result_image=url_for("uploaded", name=out),
            detections=detections, detected_count=len(detections),
            sellable_count=len(sellable), rotten_count=len(detections) - len(sellable),
            avg_discount=avg, initial_price=round(price, 2),
            score_source=("manual" if sources == {"manual"} else "model") if sources else None,
            cnn_status=_cnn_status, device=DEVICE,
            notice=("Pemetaan kelas-ke-skor, himpunan fuzzy, dan aturan adalah rancangan awal "
                    "yang perlu divalidasi terhadap penilaian acuan; bukan standar biologis "
                    "atau kebijakan supermarket."))
    except Exception as e:  # noqa: BLE001
        return jsonify(error=f"Kesalahan inferensi: {e}"), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=os.getenv("FLASK_DEBUG") == "1")
