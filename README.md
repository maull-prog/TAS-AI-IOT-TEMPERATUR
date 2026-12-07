# TAS BD002 – Artificial Intelligence
**Topik:** Sistem Cerdas Pemantauan Termal, Prediksi Suhu Ruangan, dan Deteksi Anomali IoT (`Room Admin`)

## Struktur Proyek
- `IOT-temp.csv/IOT-temp.csv` — Dataset mentah *Temperature Readings: IoT Devices* (97.606 observasi).
- `src/pipeline.py` — Pipeline pembersihan data, rekayasa fitur 15-menit, pelatihan & evaluasi model regresi + deteksi anomali, serta `ThermalDecisionAgent`.
- `src/generate_figures.py` — Generator 8 visualisasi EDA, evaluasi model, diagram arsitektur, dan flowchart.
- `src/build_notebook.py` — Pembangkit notebook Jupyter yang dapat dijalankan ulang.
- `notebooks/TAS_AI_IoT_Temperature_Solution.ipynb` — Notebook lengkap berisi eksplorasi, eksperimen, dan uji 4 skenario.
- `app.py` — Prototipe dashboard interaktif berbasis Streamlit untuk menguji skenario input secara langsung.
- `models/thermal_ai_bundle.joblib` — Bundel model terlatih dan scaler.
- `outputs/metrics.json` & `outputs/figures/` — Hasil metrik terukur dan seluruh gambar grafik/diagram.
- `Laporan_TAS_BD002_AI.docx` & `Laporan_TAS_BD002_AI.md` — Laporan ilmiah individual.

## Petunjuk Eksekusi di VS Code / Terminal
1. **Aktifkan virtual environment** (sudah disiapkan di `.venv`):
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
   *(Jika membuat environment baru, jalankan `pip install -r requirements.txt`.)*

2. **Jalankan pipeline pelatihan & evaluasi:**
   ```powershell
   .\.venv\Scripts\python.exe src\pipeline.py
   .\.venv\Scripts\python.exe src\generate_figures.py
   ```

3. **Jalankan Notebook Jupyter:**
   Buka `notebooks/TAS_AI_IoT_Temperature_Solution.ipynb` di VS Code, pilih kernel `.venv (Python 3.14)`, lalu klik **Run All**.

4. **Jalankan Prototipe Streamlit:**
   ```powershell
   .\.venv\Scripts\streamlit.exe run app.py
   ```
