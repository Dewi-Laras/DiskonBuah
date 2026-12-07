"""Mesin Fuzzy Mamdani untuk rekomendasi diskon apel.

Mengikuti rancangan proposal (Bab 3.5):
  * Masukan  : skor kesegaran 0-100 (100 = sangat segar)
  * Himpunan masukan  : Rendah, Menurun, Segar
  * Himpunan keluaran : Tidak ada, Sedang, Tinggi  (diskon 0-50 %)
  * Inferensi: Mamdani (MIN untuk implikasi, MAX untuk agregasi)
  * Defuzzifikasi: centroid

Semua batas himpunan di bawah ini adalah RANCANGAN AWAL dan perlu
divalidasi terhadap kriteria penilaian kondisi apel / penilaian acuan.
"""
from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------
# Fungsi keanggotaan
# --------------------------------------------------------------------------

def trapmf(x, a, b, c, d):
    """Trapesium (a,b,c,d). Segitiga = trapesium dengan b == c.
    Bahu kiri (a == b) dan bahu kanan (c == d) bernilai 1 tepat di tepinya."""
    x = np.asarray(x, dtype=float)
    y = np.zeros_like(x)
    if b > a:
        y = np.where((x > a) & (x < b), (x - a) / (b - a), y)
    y = np.where((x >= b) & (x <= c), 1.0, y)
    if d > c:
        y = np.where((x > c) & (x < d), (d - x) / (d - c), y)
    return y


# --------------------------------------------------------------------------
# Definisi himpunan fuzzy
# --------------------------------------------------------------------------

IN_MAX = 100.0   # semesta masukan  : skor kesegaran 0-100
OUT_MAX = 50.0   # semesta keluaran : diskon 0-50 %
MIN_DISCOUNT = 5.0  # diskon < 5 % dianggap tidak ada diskon (asumsi kebijakan)

INPUT_SETS = [
    {"key": "rendah",  "label": "Rendah",  "params": (0, 0, 15, 50)},
    {"key": "menurun", "label": "Menurun", "params": (15, 50, 50, 85)},
    {"key": "segar",   "label": "Segar",   "params": (50, 85, 100, 100)},
]

OUTPUT_SETS = [
    {"key": "tidak_ada", "label": "Tidak ada", "params": (0, 0, 2, 14)},
    {"key": "sedang",    "label": "Sedang",    "params": (6, 22, 22, 38)},
    {"key": "tinggi",    "label": "Tinggi",    "params": (28, 42, 50, 50)},
]

# Basis aturan (Tabel 2 proposal)
RULES = [
    {"id": "R1", "if": "segar",   "then": "tidak_ada"},
    {"id": "R2", "if": "menurun", "then": "sedang"},
    {"id": "R3", "if": "rendah",  "then": "tinggi"},
]

# Pembanding: skema diskon tetap per kelas (asumsi, untuk evaluasi MAE pada RQ2)
FIXED_DISCOUNT = {"segar": 0.0, "menurun": 20.0, "rendah": 40.0}

# Skor kesegaran per kelas klasifikasi (pedoman penilaian - perlu divalidasi)
CLASS_SCORE = {"Fresh": 90.0, "Degrading": 50.0, "Rotten": 10.0}

_IN = {s["key"]: s for s in INPUT_SETS}
_OUT = {s["key"]: s for s in OUTPUT_SETS}
_UNIVERSE = np.linspace(0, OUT_MAX, 1001)
_LABEL = {**{k: v["label"] for k, v in _IN.items()},
          **{k: v["label"] for k, v in _OUT.items()}}


def _mf(spec, x):
    return trapmf(x, *spec["params"])


# --------------------------------------------------------------------------
# Inferensi
# --------------------------------------------------------------------------

def expected_score(probs: dict[str, float]) -> float:
    """Skor kesegaran kontinu = rata-rata skor kelas berbobot probabilitas CNN.
    Dengan ini masukan fuzzy tidak hanya jatuh pada 3 nilai tetap."""
    total = sum(probs.values()) or 1.0
    return sum(CLASS_SCORE[k] * p for k, p in probs.items()) / total


def infer(score: float) -> dict:
    """Jalankan seluruh tahap Mamdani dan kembalikan detail tiap tahap."""
    score = float(np.clip(score, 0, IN_MAX))

    # 1. Fuzzifikasi
    mu = {k: float(_mf(s, score)) for k, s in _IN.items()}

    # 2-3. Evaluasi aturan + implikasi (MIN) + agregasi (MAX)
    rules, clip = [], {k: 0.0 for k in _OUT}
    agg = np.zeros_like(_UNIVERSE)
    for r in RULES:
        strength = mu[r["if"]]
        clip[r["then"]] = max(clip[r["then"]], strength)
        agg = np.maximum(agg, np.minimum(strength, _mf(_OUT[r["then"]], _UNIVERSE)))
        rules.append({
            "id": r["id"], "if": r["if"], "then": r["then"],
            "text": f"JIKA kesegaran {_LABEL[r['if']]} MAKA diskon {_LABEL[r['then']]}",
            "strength": round(strength, 4),
        })

    # 4. Defuzzifikasi centroid
    area = float(agg.sum())
    centroid = float((_UNIVERSE * agg).sum() / area) if area > 0 else 0.0
    discount = 0.0 if centroid < MIN_DISCOUNT else round(centroid, 2)

    dominant = max(mu, key=mu.get)
    step = 10  # kirim 101 titik agar payload ringan
    return {
        "score": round(score, 2),
        "memberships": {k: round(v, 4) for k, v in mu.items()},
        "dominant": dominant,
        "dominant_label": _LABEL[dominant],
        "rules": rules,
        "clip": {k: round(v, 4) for k, v in clip.items()},
        "aggregate": [[round(float(x), 2), round(float(y), 4)]
                      for x, y in zip(_UNIVERSE[::step], agg[::step])],
        "centroid": round(centroid, 2),
        "discount": discount,
        "min_discount_applied": 0 < centroid < MIN_DISCOUNT,
        "fixed_discount": FIXED_DISCOUNT[dominant],
        "delta_vs_fixed": round(discount - FIXED_DISCOUNT[dominant], 2),
    }


def price_after(price: float, discount: float) -> float:
    """Persamaan 3.1: Harga jual = harga awal x (1 - diskon/100)."""
    return round(price * (1 - discount / 100), 2)


# --------------------------------------------------------------------------
# Konfigurasi untuk visualisasi frontend
# --------------------------------------------------------------------------

def _curve(spec, xmax, n=101):
    xs = np.linspace(0, xmax, n)
    ys = _mf(spec, xs)
    return [[round(float(x), 2), round(float(y), 4)] for x, y in zip(xs, ys)]


def config() -> dict:
    transfer = [[s, infer(s)["discount"]] for s in range(0, 101)]
    fixed = [[s, FIXED_DISCOUNT[max(_IN, key=lambda k: float(_mf(_IN[k], s)))]]
             for s in range(0, 101)]
    return {
        "in_max": IN_MAX, "out_max": OUT_MAX, "min_discount": MIN_DISCOUNT,
        "input_sets": [{**s, "params": list(s["params"]), "curve": _curve(s, IN_MAX)}
                       for s in INPUT_SETS],
        "output_sets": [{**s, "params": list(s["params"]), "curve": _curve(s, OUT_MAX)}
                        for s in OUTPUT_SETS],
        "rules": RULES,
        "fixed_discount": FIXED_DISCOUNT,
        "class_score": CLASS_SCORE,
        "transfer": transfer,
        "fixed_curve": fixed,
    }
