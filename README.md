# FruitSense — YOLO11 + CNN + Fuzzy Mamdani (Flask)

Prototipe untuk proposal *Integrasi YOLO11 dan Logika Fuzzy untuk Deteksi Tingkat Kesegaran dan Penentuan Harga Jual Dinamis pada Buah Apel*.

## Menjalankan (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```
Buka http://127.0.0.1:8000 (bukan 5000). Tekan Ctrl+C untuk berhenti. Mode debug: `$env:FLASK_DEBUG=1`.

## Struktur
- `fuzzy_engine.py` — mesin Fuzzy Mamdani (hanya butuh numpy; bisa diuji sendiri)
- `app.py` — Flask, YOLO11, CNN, API (`/api/predict`, `/api/fuzzy`, `/api/fuzzy/config`, `/api/status`)
- `templates/`, `static/` — antarmuka, termasuk **Fuzzy Lab**

## Logika fuzzy (sesuai Bab 3.5 proposal)
- Masukan: skor kesegaran 0–100. Himpunan: Rendah, Menurun, Segar (trapesium/segitiga).
- Keluaran: diskon 0–50 %. Himpunan: Tidak ada, Sedang, Tinggi.
- Aturan: R1 Segar→Tidak ada, R2 Menurun→Sedang, R3 Rendah→Tinggi. Inferensi MIN–MAX, defuzzifikasi centroid.
- Harga jual = harga awal × (1 − diskon/100).
- Apel kelas **Busuk** tidak masuk alur fuzzy ("tidak untuk dijual").
- Dengan CNN, skor = Σ(probabilitas kelas × skor kelas), sehingga masukan fuzzy kontinu, bukan hanya 3 nilai tetap.
- Pembanding RQ2: skema diskon tetap per kelas (Segar 0 %, Menurun 20 %, Rendah 40 %) ditampilkan berdampingan.

## Asumsi yang harus divalidasi
Batas himpunan, skor kelas (90/50/10), ambang diskon minimum 5 %, dan skema tetap adalah **rancangan awal**. Ubah di bagian atas `fuzzy_engine.py` setelah dikalibrasi dengan penilaian acuan.

## Model
- YOLO: `models/yolo11n.pt` (COCO; hanya apple/banana/orange yang dianalisis). Jika bobot custom memiliki kelas bernama fresh/degrading/rotten (atau segar/menurun/busuk), kelas itu dipakai langsung. Atur lewat `YOLO_MODEL_PATH`.
- CNN opsional: `models/freshness_resnet50.pth`, ResNet50 dengan `fc` 3 kelas, urutan `["Degrading","Fresh","Rotten"]`, preprocessing 224×224 + normalisasi ImageNet.
- Tanpa CNN, skor kesegaran diambil dari slider Fuzzy Lab.
