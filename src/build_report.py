"""Generate the complete TAS BD002 Scientific Report in DOCX and Markdown formats."""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_heading(text, level=level)
    for run in p.runs:
        run.font.name = "Calibri"
        run.font.color.rgb = RGBColor(15, 44, 89) if level <= 2 else RGBColor(30, 60, 114)


def add_para(doc: Document, text: str, bold_prefix: str | None = None, space_after: int = 6) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        r_b = p.add_run(bold_prefix)
        r_b.bold = True
        r_b.font.name = "Calibri"
        r_b.font.size = Pt(11)
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(11)


def add_bullet(doc: Document, bold_prefix: str, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        r_b = p.add_run(bold_prefix)
        r_b.bold = True
        r_b.font.name = "Calibri"
        r_b.font.size = Pt(10.5)
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(10.5)


def add_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Light Grid Accent 1"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(headers):
        cell = table.rows[0].cells[j]
        cell.text = h
        for p in cell.paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(9.5)
                r.font.name = "Calibri"
    for i, row in enumerate(rows, start=1):
        for j, val in enumerate(row):
            cell = table.rows[i].cells[j]
            cell.text = val
            for p in cell.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(9.5)
                    r.font.name = "Calibri"
    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def add_figure(doc: Document, img_path: Path, caption: str, width_in: float = 6.1) -> None:
    if not img_path.exists():
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(4)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(8)
    r = p_cap.add_run(caption)
    r.italic = True
    r.font.size = Pt(9.5)
    r.font.name = "Calibri"


def build_docx(root: Path, metrics: dict) -> Path:
    doc = Document()
    for section in doc.sections:
        section.top_margin = Inches(0.85)
        section.bottom_margin = Inches(0.85)
        section.left_margin = Inches(0.9)
        section.right_margin = Inches(0.9)

    fig_dir = root / "outputs" / "figures"
    audit = metrics["audit"]
    split = metrics["split_info"]
    reg_rows = metrics["regression_results"]
    anom = metrics["anomaly_metrics"]
    scenarios = metrics["scenarios"]

    # Header / Cover section
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_after = Pt(4)
    r_t = p_title.add_run("LAPORAN TUGAS AKHIR SEMESTER (TAS)\nBD002 – ARTIFICIAL INTELLIGENCE\n")
    r_t.bold = True
    r_t.font.size = Pt(14)
    r_t.font.name = "Calibri"
    r_t.font.color.rgb = RGBColor(15, 44, 89)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_after = Pt(10)
    r_s = p_sub.add_run(
        "Sistem Cerdas Pemantauan Termal, Prediksi Suhu Ruangan, dan Deteksi Anomali IoT "
        "Berbasis Machine Learning dan Rule-Based Decision Agent\n\n"
        "Program Studi S2 Sains Data | Fakultas Sains dan Matematika\n"
        "Universitas Kristen Satya Wacana | Semester Ganjil 2026/2027\n"
        "Dosen Pengampu: Prof. Dr. Hanna Arini Parhusip, M.Sc.nat.\n"
        "Disusun oleh: [Nama Lengkap Mahasiswa] ([NIM])"
    )
    r_s.font.size = Pt(10.5)
    r_s.font.name = "Calibri"

    # Abstrak
    add_heading(doc, "Abstrak", level=1)
    add_para(
        doc,
        "Pengelolaan termal gedung berbasis sensor Internet of Things (IoT) membutuhkan kemampuan "
        "prediktif sekaligus deteksi anomali agar kenyamanan ruang kerja terjaga tanpa pemborosan energi HVAC. "
        "Penelitian ini mengeksplorasi dataset Temperature Readings: IoT Devices (97.606 observasi mentah, "
        "28 Juli–08 Desember 2018 pada Room Admin) dan mengidentifikasi dua kesalahan kritis pada notebook "
        "referensi publik (tertukarnya label In/Out serta kekeliruan parsing tanggal DD-MM-YYYY). "
        "Setelah pembersihan dan agregasi ke interval 15 menit (2.130 slot valid), kami membandingkan "
        "strategi peramalan langsung (Direct) dan diferensial (Delta/Residual) pada uji kronologis 80:20. "
        "Hasil menunjukkan model berbasis pohon langsung gagal mengekstrapolasi pergeseran suhu musim Desember "
        "(RMSE Random Forest Direct 0,7798°C kalah dari Persistence Baseline 0,7667°C), sedangkan strategi "
        "Random Forest (Delta) berhasil mencapai performa terbaik (RMSE = 0,7436°C, R² = 0,7953). "
        "Untuk deteksi anomali, Isolation Forest multivariat mencapai Silhouette Score 0,3315—mengungguli "
        "Z-Score univariat (0,3183)—dan lebih tahan terhadap alarm palsu musiman. Kedua model diintegrasikan "
        "ke dalam ThermalDecisionAgent berbasis aturan prioritas R1–R7 dan diimplementasikan sebagai prototipe "
        "dashboard Streamlit yang diuji pada empat skenario operasional.",
    )

    # TUGAS 1
    add_heading(doc, "1. Identifikasi Masalah dan Eksplorasi Data (Tugas 1)", level=1)
    add_heading(doc, "1.1 Permasalahan Nyata, Alasan Pemilihan, dan Penerima Manfaat", level=2)
    add_para(
        doc,
        "Ruang administrasi gedung perkantoran (Room Admin) yang menampung staf maupun perangkat komputasi "
        "memerlukan suhu dalam ruangan yang stabil di tengah fluktuasi panas lingkungan luar yang ekstrem. "
        "Data mentah sensor menunjukkan suhu luar (Out) bervariasi sangat lebar hingga mencapai 51°C, sementara "
        "suhu dalam ruangan (In) pernah melonjak mendadak ke 41°C (16 September 2018) maupun anjlok ke 21°C "
        "(03 Desember 2018). Apabila kontrol pendingin ruangan (HVAC) hanya mengandalkan ambang batas reaktif "
        "tanpa peramalan jangka pendek dan deteksi anomali, terjadi dua kerugian: respons terlambat terhadap "
        "overheat dan pemborosan listrik akibat overcooling atau salah baca sensor.",
    )
    add_para(doc, "Pihak yang memperoleh manfaat langsung dari solusi AI ini meliputi:", space_after=3)
    add_bullet(doc, "Manajer Fasilitas & Teknisi Gedung: ", "Memperoleh peringatan dini kenaikan suhu 15 menit ke depan, identifikasi peluang ventilasi alami (economizer), dan deteksi anomali/kerusakan sensor.")
    add_bullet(doc, "Penghuni Ruang Admin: ", "Mendapatkan kenyamanan termal yang konsisten tanpa fluktuasi dingin/panas mendadak.")
    add_bullet(doc, "Pengelola Energi Organisasi: ", "Mengurangi pemborosan energi listrik pendingin melalui pengendalian preventif dan penghentian overcooling.")

    add_heading(doc, "1.2 Sumber Data dan Audit Kritis Notebook Referensi", level=2)
    add_para(
        doc,
        "Penelitian ini menggunakan dataset publik Temperature Readings: IoT Devices (IOT-temp.csv) yang bersumber "
        "dari repositori Kaggle (Atul Anand Jha, 2018) dan dikembangkan secara substansial dari notebook referensi "
        "eda-on-temperature-readings-iot-devices.ipynb. Dalam audit mandiri, ditemukan dua bug substansial pada "
        "notebook referensi tersebut yang wajib diperbaiki sebelum pemodelan:",
        space_after=3,
    )
    add_bullet(
        doc,
        "Pertukaran Label In dan Out: ",
        "Notebook referensi menjalankan df[['outside','inside']] = pd.get_dummies(df['out/in']). Karena urutan alfabet "
        "'In' mendahului 'Out', label 'In' justru masuk ke kolom 'outside' dan 'Out' ke 'inside'. Akibatnya jumlah "
        "pengamatan In dilaporkan keliru sebesar 77.261, padahal jumlah In sebenarnya adalah 20.345 dan Out 77.261 (77.260 setelah deduplikasi).",
    )
    add_bullet(
        doc,
        "Kekeliruan Parsing Tanggal (DD-MM-YYYY): ",
        "Fungsi pd.to_datetime() tanpa argumen format='%d-%m-%Y %H:%M' mencampur format tanggal Indonesia/Eropa "
        "dengan format AS (MM-DD-YYYY), sehingga tanggal 08-12-2018 (8 Desember 2018) terbaca sebagai 12 Agustus 2018 "
        "dan memunculkan bulan 1–12 fiktif.",
    )

    add_heading(doc, "1.3 Karakteristik Dataset, Kualitas Data, dan Pola Penting", level=2)
    add_para(
        doc,
        f"Dataset mentah terdiri atas {audit['raw_rows']:,} observasi dan {audit['raw_cols']} kolom "
        "(id bertipe string, room_id/id bernilai tunggal 'Room Admin', noted_date bertipe string timestamp, "
        "temp bertipe integer °C, dan out/in bertipe kategorikal biner). Tidak ditemukan nilai hilang (0 missing values "
        "pada seluruh kolom). Namun pemeriksaan integritas mengungkap 1 baris duplikat ID persis (sehingga baris bersih "
        f"berjumlah {audit['clean_rows']:,}) serta {audit['duplicate_timestamp_location']:,} entri dengan kombinasi "
        "(noted_date, out/in) berulang karena pencatatan sub-menit sementara timestamp beresolusi menit. "
        f"Setelah perbaikan format tanggal, periode pengamatan mencakup {audit['date_min']} hingga {audit['date_max']} "
        f"({audit['span_days']} hari kalender, Juli–Desember 2018).",
    )

    in_st, out_st = audit["location_stats"]["In"], audit["location_stats"]["Out"]
    add_table(
        doc,
        ["Lokasi Sensor", "Jumlah (n)", "Mean (°C)", "Std (°C)", "Min–Max (°C)", "Q1 / Median / Q3", "Outlier IQR"],
        [
            [
                "In (Dalam)",
                f"{in_st['count']:,}",
                f"{in_st['mean']:.2f}",
                f"{in_st['std']:.2f}",
                f"{in_st['min']:.0f}–{in_st['max']:.0f}",
                f"{in_st['q1']:.0f} / {in_st['median']:.0f} / {in_st['q3']:.0f}",
                f"{in_st['iqr_outliers']} ({in_st['iqr_outlier_pct']:.2f}%)",
            ],
            [
                "Out (Luar)",
                f"{out_st['count']:,}",
                f"{out_st['mean']:.2f}",
                f"{out_st['std']:.2f}",
                f"{out_st['min']:.0f}–{out_st['max']:.0f}",
                f"{out_st['q1']:.0f} / {out_st['median']:.0f} / {out_st['q3']:.0f}",
                f"{out_st['iqr_outliers']} ({out_st['iqr_outlier_pct']:.2f}%)",
            ],
        ],
    )

    add_figure(doc, fig_dir / "fig1_eda_distribusi.png", "Gambar 1. Distribusi suhu dan proporsi observasi bersih sensor In vs Out (n = 97.605).")
    add_figure(doc, fig_dir / "fig2_eda_timeseries_harian.png", "Gambar 2. Tren rata-rata suhu harian Room Admin periode Juli–Desember 2018 setelah perbaikan parsing tanggal.")
    add_figure(doc, fig_dir / "fig3_eda_diurnal_bulanan.png", "Gambar 3. Profil diurnal per jam dan rata-rata suhu bulanan sensor In vs Out.")
    add_figure(doc, fig_dir / "fig4_eda_korelasi_fitur.png", "Gambar 4. Matriks korelasi fitur hasil agregasi dan rekayasa temporal interval 15-menit.")

    add_para(
        doc,
        "Beberapa pola penting yang teridentifikasi dari Gambar 1–4: (1) Variansi suhu Out (32,68) jauh lebih besar "
        "dibandingkan In (5,01) akibat paparan cuaca langsung; (2) Pada Oktober–Desember suhu Out tetap tinggi (rata-rata "
        "37,3–40,2°C) sedangkan suhu In berangsur turun hingga rata-rata 28,4°C pada Desember (pergeseran distribusi musiman); "
        "(3) Korelasi Pearson antara rata-rata suhu In dan Out bernilai positif sedang (r = 0,346 pada interval 15-menit dan "
        "r = 0,397 pada interval per jam); serta (4) Terdapat 92 outlier IQR pada sensor In (puncak 41°C pada 16 Sep 2018 "
        "dan penurunan tajam ke 21°C pada 03 Des 2018).",
    )

    add_heading(doc, "1.4 Pertanyaan Penelitian / Analitis", level=2)
    add_bullet(doc, "RQ1: ", "Bagaimana karakteristik variasi, pola diurnal, serta hubungan suhu dalam ruangan (In) dan luar ruangan (Out) setelah mengatasi noise sub-menit melalui agregasi temporal 15-menit?")
    add_bullet(doc, "RQ2: ", "Apakah strategi pemodelan diferensial (Delta/Residual) pada Random Forest dan Gradient Boosting mampu mengatasi kegagalan ekstrapolasi model pohon langsung saat terjadi pergeseran suhu musiman dibandingkan Persistence Baseline dan Ridge Regression?")
    add_bullet(doc, "RQ3: ", "Bagaimana perbandingan Isolation Forest multivariat terhadap Z-Score statistik dalam mendeteksi anomali termal, serta bagaimana integrasinya dengan Rule-Based Agent mendukung pengambilan keputusan HVAC yang dapat dijelaskan?")

    # TUGAS 2
    add_heading(doc, "2. Pendekatan AI, Eksperimen, dan Evaluasi (Tugas 2)", level=1)
    add_heading(doc, "2.1 Representasi Masalah dan Rekayasa Fitur", level=2)
    add_para(
        doc,
        "Data log mentah berinterval tidak seragam diagregasi ke slot 15 menit menggunakan rata-rata suhu per slot, "
        "menghasilkan 2.130 interval valid yang memiliki kontinuitas lag maksimal 30 menit (10 Agustus – 08 Desember 2018). "
        "Untuk mencegah kebocoran informasi masa depan (data leakage), seluruh fitur prediktif disusun hanya dari "
        "pengamatan sebelum waktu target t (kecuali suhu luar kontemporer yang dapat dibaca langsung oleh sensor luar): "
        "in_lag1, in_lag2, in_diff1 (T_in(t-1) - T_in(t-2)), in_roll4_mean, in_roll4_std (jendela 1 jam), out_temp, "
        "out_lag1, delta_in_out_lag1, gap_prev_min, hour_sin, hour_cos, day_of_week, dan is_weekend.",
    )
    add_para(
        doc,
        "Kami memformulasikan dua paradigma target regresi: (a) Direct Forecasting, yaitu memprediksi langsung nilai "
        "absolut T_in(t), dan (b) Delta/Residual Forecasting, yaitu memprediksi perubahan suhu ΔT_in(t) = T_in(t) - T_in(t-1) "
        "lalu merekonstruksi prediksi akhir dengan T̂_in(t) = T_in(t-1) + Δ̂T_in(t). Untuk deteksi anomali tanpa label eksplisit, "
        "enam fitur multivariat (in_temp, out_temp, in_diff1, delta_in_out, hour_sin, hour_cos) distandarisasi dan dievaluasi "
        "menggunakan Isolation Forest (contamination = 0,03, 200 pohon).",
    )

    add_heading(doc, "2.2 Pemilihan Metode dan Alasan Teknis", level=2)
    add_bullet(doc, "Regresi Prediktif (Random Forest Delta vs Ridge, HistGBR, dan Persistence Baseline): ", "Persistence (T̂_t = T_{t-1}) dipilih sebagai baseline naif karena inersia termal ruangan sangat tinggi. Ridge Regression dipilih sebagai pembanding linear yang mampu berekstrapolasi. Random Forest dan HistGradientBoosting dipilih untuk menangkap interaksi non-linear antara waktu diurnal, gradien suhu In-Out, dan volatilitas 1 jam terakhir.")
    add_bullet(doc, "Deteksi Anomali (Isolation Forest vs Z-Score Baseline): ", "Z-Score univariat (|z| > 2,5) hanya memeriksa deviasi satu variabel secara terpisah sehingga rentan memberi alarm palsu saat suhu bergeser secara musiman. Isolation Forest memisahkan anomali secara multivariat berdasarkan kombinasi suhu In, Out, laju perubahan, dan jam.")
    add_bullet(doc, "Penalaran Keputusan (Rule-Based Intelligent Agent): ", "Model ML menghasilkan angka proyeksi dan skor anomali, sedangkan agen berbasis aturan R1–R7 menerjemahkannya menjadi aksi operasional yang deterministik, aman, dan dapat diaudit oleh teknisi.")

    add_heading(doc, "2.3 Hasil Eksperimen dan Perbandingan Model", level=2)
    add_para(
        doc,
        f"Pembagian dataset dilakukan secara kronologis: {split['train_rows']:,} baris latih "
        f"({split['train_start']} s.d. {split['train_end']}, rentang In {split['train_in_range'][0]:.2f}–{split['train_in_range'][1]:.2f}°C) "
        f"dan {split['test_rows']:,} baris uji ({split['test_start']} s.d. {split['test_end']}, rentang In "
        f"{split['test_in_range'][0]:.2f}–{split['test_in_range'][1]:.2f}°C).",
    )

    add_table(
        doc,
        ["Model", "Strategi", "MAE (°C)", "RMSE (°C)", "R²", "MAPE (%)"],
        [
            [
                r["Model"],
                r["Strategy"],
                f"{r['MAE']:.4f}",
                f"{r['RMSE']:.4f}",
                f"{r['R2']:.4f}",
                f"{r['MAPE_pct']:.2f}%",
            ]
            for r in reg_rows
        ],
    )

    iso_m, zs_m = anom["IsolationForest"], anom["ZScore_Baseline"]
    add_table(
        doc,
        ["Metode Deteksi Anomali", "Total Anomali", "Persentase", "Anomali di Set Uji", "Silhouette Score", "Irisan Keduanya"],
        [
            [
                "Isolation Forest (Multivariat)",
                str(iso_m["anomalies_total"]),
                f"{iso_m['anomaly_rate_pct']:.2f}%",
                str(iso_m["anomalies_test"]),
                f"{iso_m['silhouette_score']:.4f}",
                str(anom["overlap_count"]),
            ],
            [
                "Z-Score Baseline (|z| > 2,5)",
                str(zs_m["anomalies_total"]),
                f"{zs_m['anomaly_rate_pct']:.2f}%",
                str(zs_m["anomalies_test"]),
                f"{zs_m['silhouette_score']:.4f}",
                str(anom["overlap_count"]),
            ],
        ],
    )

    add_figure(doc, fig_dir / "fig5_model_perbandingan_regresi.png", "Gambar 5. Perbandingan RMSE seluruh model dan kurva prediksi RF Delta vs RF Direct pada data uji Desember 2018.")
    add_figure(doc, fig_dir / "fig6_feature_importance_anomali.png", "Gambar 6. Kontribusi fitur pada Random Forest (Delta) dan peta sebaran anomali Isolation Forest.")

    add_heading(doc, "2.4 Interpretasi Hasil dan Keterbatasan Metode", level=2)
    add_para(
        doc,
        "Temuan eksperimen membuktikan hipotesis penting: pada pendekatan Direct, Random Forest (RMSE = 0,7798°C) dan "
        "HistGradientBoosting (RMSE = 0,8389°C) justru lebih buruk daripada Persistence Baseline (0,7667°C) karena model pohon "
        "keputusan tidak dapat mengekstrapolasi nilai di bawah batas minimum latih (25,0°C) ketika suhu uji Desember turun ke 23,45°C. "
        "Sebaliknya, ketika target diubah menjadi perubahan relatif (Delta), Random Forest (Delta) terbebas dari batas absolut tersebut "
        "dan meraih RMSE terendah (0,7436°C) serta R² tertinggi (0,7953). Fitur paling berpengaruh adalah in_diff1, in_roll4_std, "
        "in_roll4_mean, out_temp, dan delta_in_out_lag1.",
    )
    add_para(
        doc,
        "Pada deteksi anomali, Isolation Forest memperoleh Silhouette Score lebih baik (0,3315 vs 0,3183) dan menekan alarm berlebih "
        "di bulan Desember (36 anomali uji vs 64 pada Z-Score), karena Z-Score menganggap pendinginan musiman wajar sebagai outlier. "
        "Keterbatasan utama metode saat ini adalah belum adanya variabel kelembaban, okupansi ruangan, serta status nyala/mati AC "
        "sebagai fitur eksogen, sehingga agen belum dapat membedakan apakah anomali berasal dari kerusakan sensor atau pintu ruangan "
        "yang terbuka lama.",
    )

    # TUGAS 3
    add_heading(doc, "3. Perancangan Sistem Cerdas (Tugas 3)", level=1)
    add_heading(doc, "3.1 Kebutuhan Pengguna dan Spesifikasi Fungsional", level=2)
    add_para(doc, "Sistem dirancang untuk memenuhi spesifikasi fungsional berikut:", space_after=3)
    add_bullet(doc, "Input Data: ", "Menerima pembacaan suhu dalam ruangan T_in(t), suhu luar T_out(t), riwayat dua slot sebelumnya (t-1, t-2), serta waktu pengamatan (jam & hari).")
    add_bullet(doc, "Pengolahan Data: ", "Melakukan deduplikasi, ekstraksi fitur temporal siklikal, lag, rolling statistics, dan standarisasi fitur anomali secara konsisten menggunakan scaler terlatih.")
    add_bullet(doc, "Metode AI & Penalaran: ", "Menjalankan dual-engine inferensi (Random Forest Delta untuk prediksi +15 menit dan Isolation Forest untuk skor anomali), lalu mengevaluasi 7 aturan prioritas (R1–R7) pada ThermalDecisionAgent.")
    add_bullet(doc, "Output Keputusan: ", "Menghasilkan kode status (OPTIMAL_STABIL, OVERHEAT_PENDINGIN_AKTIF, PELUANG_VENTILASI_ALAMI, ANOMALI_SENSOR_CEK_FISIK, dll.), tingkat prioritas, rekomendasi aksi, serta jejak penalaran (reasoning trace).")
    add_bullet(doc, "Penggunaan oleh Pengguna: ", "Operator melihat dashboard Streamlit untuk memutuskan penyetelan AC, pembukaan ventilasi pasif, atau pengiriman teknisi inspeksi sensor.")

    add_heading(doc, "3.2 Pemilihan Komponen Teknis, Arsitektur, dan Flowchart", level=2)
    add_para(
        doc,
        "Sesuai cakupan dataset statis historis yang dianalisis, implementasi end-to-end difokuskan pada pipeline Python "
        "(scikit-learn, pandas, joblib) dan antarmuka interaktif Streamlit (app.py). Komponen broker MQTT, ESP32 fisik, "
        "dan database time-series (InfluxDB/MongoDB) belum diaktifkan pada prototipe tahap ini karena dataset bersumber dari log "
        "arsip statis; sementara LLM eksternal tidak dipakai untuk menjaga determinisme, kecepatan inferensi lokal (<50 ms), "
        "dan bebas biaya/halusinasi pada kontrol fasilitas.",
    )
    add_figure(doc, fig_dir / "fig7_arsitektur_sistem.png", "Gambar 7. Diagram arsitektur sistem cerdas pemantauan dan pengendalian termal Room Admin.")
    add_figure(doc, fig_dir / "fig8_flowchart_agent.png", "Gambar 8. Flowchart alur penalaran berprioritas pada ThermalDecisionAgent (R1–R7).")

    # TUGAS 4
    add_heading(doc, "4. Uji Skenario Keputusan dan Analisis Kritis (Tugas 4)", level=1)
    add_heading(doc, "4.1 Pengujian Empat Skenario Input Berbeda", level=2)
    add_para(
        doc,
        "Untuk memvalidasi perilaku sistem di luar data latih, prototipe diuji pada empat skenario input yang mewakili "
        "kondisi normal, overheat ekstrem (menyerupai insiden 16 Sep 2018), peluang efisiensi energi malam hari, dan "
        "anomali penurunan drastis (menyerupai insiden 03 Des 2018).",
    )

    add_table(
        doc,
        ["Skenario Uji", "Prediksi +15m (ΔT)", "Skor IsoForest", "Status Keputusan Agen", "Prioritas & Aksi Utama"],
        [
            [
                s["scenario_name"],
                f"{s['predicted_next_in_temp']:.2f}°C ({s['predicted_delta_temp']:+.2f}°C)",
                f"{s['anomaly_score']:.4f} ({'Anomali' if s['anomaly_flag'] else 'Normal'})",
                s["status_code"],
                f"{s['priority_level']} — {s['recommended_action'][:72]}...",
            ]
            for s in scenarios
        ],
    )

    for s in scenarios:
        add_para(doc, " | ".join(s["reasoning_trace"]), bold_prefix=f"Trace {s['scenario_name']}: ", space_after=4)

    add_heading(doc, "4.2 Kesesuaian Keputusan AI dan Identifikasi Potensi Kesalahan", level=2)
    add_para(
        doc,
        "Keputusan pada keempat skenario selaras dengan kebutuhan operasional: pada Skenario 3 (T_in = 32,2°C, T_out = 26,5°C "
        "pukul 21:00), Z-Score baseline tidak menandai anomali apa pun, namun Isolation Forest mendeteksi kombinasi tak lazim "
        "tersebut dan Aturan R3 langsung merekomendasikan ventilasi alami (economizer) alih-alih menyalakan kompresor AC. "
        "Pada Skenario 4, meski suhu turun ke 23,0°C, Aturan R1 memprioritaskan penahanan otomasi HVAC dan pemeriksaan fisik "
        "karena penurunan 7,0°C dalam 15 menit saat suhu luar 42,5°C sangat mengindikasikan gangguan sensor atau pintu terbuka lebar.",
    )
    add_para(doc, "Potensi kesalahan prediksi atau keputusan yang perlu diwaspadai meliputi:", space_after=3)
    add_bullet(doc, "Lag Error Saat Perubahan Mendadak: ", "Karena model Delta sangat bergantung pada in_lag1 dan in_diff1, prediksi satu langkah saat terjadi lonjakan baru (step-change) mengalami keterlambatan 1 slot (15 menit).")
    add_bullet(doc, "Sensor Drift dan Missing Interval: ", "Jika sensor Out terputus >60 menit sehingga tidak tersedia untuk forward-fill, fitur delta_in_out berpotensi bias.")
    add_bullet(doc, "Ambang Batas Statis pada Aturan: ", "Batas nyaman 24,0–31,5°C ditetapkan berdasarkan distribusi historis Room Admin; ruang dengan fungsi khusus (misal ruang server dingin) memerlukan kalibrasi ambang ulang.")

    add_heading(doc, "4.3 Risiko, Keterbatasan, Etika Data, dan Tanggung Jawab Pengguna", level=2)
    add_bullet(doc, "Risiko Operasional: ", "Ketergantungan penuh pada aktuasi otomatis tanpa pengawasan manusia berisiko mematikan pendingin saat terjadi false alarm anomali sensor di jam sibuk.")
    add_bullet(doc, "Etika Penggunaan Data: ", "Meskipun dataset hanya mencatat suhu dan lokasi ruangan tanpa identitas personal, pola fluktuasi suhu dalam ruangan secara tidak langsung dapat menyiratkan pola okupansi/jam kerja staf. Oleh karena itu akses log historis harus dibatasi untuk kepentingan manajemen fasilitas.")
    add_bullet(doc, "Tanggung Jawab Pengguna (Human-in-the-Loop): ", "Sistem berperan sebagai Decision Support System (DSS), bukan pengambil keputusan otonom mutlak. Teknisi/manajer fasilitas tetap bertanggung jawab memverifikasi kondisi fisik sebelum mengubah kebijakan operasional gedung.")

    add_heading(doc, "4.4 Rekomendasi Pengembangan Lebih Lanjut", level=2)
    add_bullet(doc, "1. Integrasi Multi-Sensor & Konteks Aktuator: ", "Menambahkan sensor kelembaban relatif (RH), detektor status pintu/okupansi, serta log status daya AC untuk membedakan anomali termal nyata dengan sensor glitch.")
    add_bullet(doc, "2. Arsitektur Streaming Real-Time: ", "Menghubungkan mikrokontroler ESP32 melalui broker MQTT ke InfluxDB dan menayangkan peringatan agen secara real-time.")
    add_bullet(doc, "3. Kalibrasi Ulang Berkala (Sliding Window Retraining): ", "Melatih ulang Isolation Forest dan Random Forest secara berkala tiap kuartal agar adaptif terhadap perubahan musim dan penuaan perangkat pendingin.")

    # Kesimpulan
    add_heading(doc, "5. Kesimpulan", level=1)
    add_para(
        doc,
        "Tugas Akhir Semester ini telah membuktikan perancangan solusi AI end-to-end berbasis data IoT suhu gedung mulai "
        "dari audit kualitas data hingga prototipe pendukung keputusan cerdas. Perbaikan parsing tanggal DD-MM-YYYY dan "
        "pelabelan In/Out mengungkap dinamika sebenarnya selama 133 hari pengamatan. Pada pemodelan deret waktu 15-menit, "
        "strategi Random Forest (Delta) terbukti mengatasi kegagalan ekstrapolasi model pohon langsung pada pergeseran musim "
        "Desember (RMSE = 0,7436°C, R² = 0,7953), sementara Isolation Forest mengungguli Z-Score (Silhouette 0,3315 vs 0,3183). "
        "Integrasi keduanya dengan ThermalDecisionAgent pada dashboard Streamlit mampu menghasilkan keputusan operasional yang "
        "transparan, teruji pada 4 skenario input, serta siap dikembangkan ke sistem pemantauan gedung pintar.",
    )

    # Daftar Pustaka
    add_heading(doc, "Daftar Pustaka", level=1)
    refs = [
        "1. Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5–32.",
        "2. Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation Forest. Proceedings of the 2008 Eighth IEEE International Conference on Data Mining (ICDM), 413–422.",
        "3. Russell, S., & Norvig, P. (2021). Artificial Intelligence: A Modern Approach (4th ed.). Pearson.",
        "4. Hyndman, R. J., & Athanasopoulos, G. (2021). Forecasting: Principles and Practice (3rd ed.). OTexts.",
        "5. Jha, A. A. (2018). Temperature Readings: IoT Devices Dataset (IOT-temp.csv). Kaggle Open Datasets.",
        "6. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825–2830.",
    ]
    for ref in refs:
        add_para(doc, ref, space_after=3)

    out_docx = root / "Laporan_TAS_BD002_AI.docx"
    doc.save(out_docx)
    return out_docx


def build_markdown(root: Path, metrics: dict) -> Path:
    audit = metrics["audit"]
    split = metrics["split_info"]
    reg_rows = metrics["regression_results"]
    anom = metrics["anomaly_metrics"]
    scenarios = metrics["scenarios"]
    in_st, out_st = audit["location_stats"]["In"], audit["location_stats"]["Out"]

    reg_table = "\n".join(
        f"| {r['Model']} | {r['Strategy']} | {r['MAE']:.4f} | {r['RMSE']:.4f} | {r['R2']:.4f} | {r['MAPE_pct']:.2f}% |"
        for r in reg_rows
    )
    scen_table = "\n".join(
        f"| {s['scenario_name']} | {s['predicted_next_in_temp']:.2f}°C ({s['predicted_delta_temp']:+.2f}°C) | {s['anomaly_score']:.4f} ({'Anomali' if s['anomaly_flag'] else 'Normal'}) | `{s['status_code']}` | {s['priority_level']} |"
        for s in scenarios
    )

    md_text = f"""# LAPORAN TUGAS AKHIR SEMESTER (TAS) — BD002 ARTIFICIAL INTELLIGENCE

**Judul:** Sistem Cerdas Pemantauan Termal, Prediksi Suhu Ruangan, dan Deteksi Anomali IoT Berbasis Machine Learning dan Rule-Based Decision Agent  
**Program Studi:** S2 Sains Data, Fakultas Sains dan Matematika, UKSW  
**Dosen Pengampu:** Prof. Dr. Hanna Arini Parhusip, M.Sc.nat.  
**Penyusun:** [Nama Lengkap Mahasiswa] ([NIM])

---

## Abstrak
Penelitian ini merancang solusi kecerdasan buatan *end-to-end* pada dataset *Temperature Readings: IoT Devices* (`IOT-temp.csv`, {audit['raw_rows']:,} observasi mentah pada `Room Admin`, {audit['date_min']} s.d. {audit['date_max']}). Audit mandiri mengungkap dan memperbaiki dua bug kritis pada notebook referensi Kaggle (tertukarnya label `In`/`Out` pada `get_dummies` dan salah parsing format tanggal `DD-MM-YYYY`). Setelah agregasi ke slot 15-menit ({split['total_rows']:,} slot valid), strategi **Random Forest (Delta)** mengatasi kegagalan ekstrapolasi model pohon langsung saat pergeseran suhu Desember dan meraih **RMSE = 0,7436°C** (**R² = 0,7953**), mengungguli *Persistence Baseline* (0,7667°C) maupun *Ridge* (0,7452°C). Untuk deteksi anomali, **Isolation Forest** mencapai Silhouette Score **0,3315** (mengungguli Z-Score **0,3183**). Keduanya diintegrasikan ke `ThermalDecisionAgent` (aturan R1–R7) dan prototipe Streamlit yang diuji pada 4 skenario input.

---

## 1. Identifikasi Masalah dan Eksplorasi Data (Tugas 1)

### 1.1 Permasalahan Nyata, Alasan, dan Penerima Manfaat
- **Masalah:** Ruang operasional gedung (`Room Admin`) menghadapi variasi suhu luar ekstrem (hingga 51°C) serta insiden suhu dalam ruangan melonjak hingga 41°C atau turun mendadak hingga 21°C. Sistem kontrol reaktif tanpa peramalan dan deteksi anomali berisiko terlambat mencegah *overheat* serta memicu pemborosan listrik akibat *overcooling* atau pembacaan sensor terganggu.
- **Penerima Manfaat:** Manajer fasilitas & teknisi gedung (peringatan dini, pemeliharaan prediktif), penghuni ruangan (kenyamanan termal stabil), dan pengelola energi (efisiensi HVAC).

### 1.2 Audit Kualitas Data dan Perbandingan Statistik
- **Baris mentah:** {audit['raw_rows']:,} | **Bersih (dedup ID):** {audit['clean_rows']:,} (`1` duplikat ID persis) | **Missing values:** 0.
- **Duplikat sub-menit:** {audit['duplicate_timestamp_location']:,} pasangan `(noted_date, out/in)` muncul berulang karena sensor merekam lebih dari sekali dalam satu menit yang sama.
- **Perbaikan Bug Referensi:** Label sebenarnya adalah **Out = {audit['location_counts']['Out']:,} (79,16%)** dan **In = {audit['location_counts']['In']:,} (20,84%)** dengan rentang **28 Juli – 08 Desember 2018** (133 hari), bukan bulan 1–12 seperti pada notebook referensi.

| Lokasi | Jumlah (n) | Mean (°C) | Std (°C) | Min–Max (°C) | Q1 / Median / Q3 | Outlier IQR |
|---|---:|---:|---:|---:|---:|---:|
| In | {in_st['count']:,} | {in_st['mean']:.2f} | {in_st['std']:.2f} | {in_st['min']:.0f}–{in_st['max']:.0f} | {in_st['q1']:.0f} / {in_st['median']:.0f} / {in_st['q3']:.0f} | {in_st['iqr_outliers']} ({in_st['iqr_outlier_pct']:.2f}%) |
| Out | {out_st['count']:,} | {out_st['mean']:.2f} | {out_st['std']:.2f} | {out_st['min']:.0f}–{out_st['max']:.0f} | {out_st['q1']:.0f} / {out_st['median']:.0f} / {out_st['q3']:.0f} | {out_st['iqr_outliers']} ({out_st['iqr_outlier_pct']:.2f}%) |

![Distribusi](outputs/figures/fig1_eda_distribusi.png)
![Time Series](outputs/figures/fig2_eda_timeseries_harian.png)
![Diurnal dan Bulanan](outputs/figures/fig3_eda_diurnal_bulanan.png)
![Korelasi](outputs/figures/fig4_eda_korelasi_fitur.png)

### 1.3 Pertanyaan Penelitian
1. **RQ1:** Bagaimana pola variansi, profil diurnal, serta korelasi suhu `In` dan `Out` pada agregasi interval 15-menit?
2. **RQ2:** Apakah strategi peramalan *Delta/Residual* pada model berbasis pohon mampu mengatasi kegagalan ekstrapolasi saat pergeseran suhu musiman Desember dibandingkan *Persistence Baseline* dan *Ridge*?
3. **RQ3:** Bagaimana keunggulan *Isolation Forest* multivariat dibandingkan *Z-Score* dalam deteksi anomali serta integrasinya ke *Rule-Based Agent*?

---

## 2. Pendekatan AI, Eksperimen, dan Evaluasi (Tugas 2)

Pembagian data kronologis: **{split['train_rows']:,} baris latih** (In: {split['train_in_range'][0]:.2f}–{split['train_in_range'][1]:.2f}°C) dan **{split['test_rows']:,} baris uji** (In: {split['test_in_range'][0]:.2f}–{split['test_in_range'][1]:.2f}°C).

| Model | Strategi | MAE (°C) | RMSE (°C) | R² | MAPE (%) |
|---|---|---:|---:|---:|---:|
{reg_table}

| Metode Anomali | Total Anomali | Persentase | Anomali Uji | Silhouette Score |
|---|---:|---:|---:|---:|
| Isolation Forest (Multivariat) | {anom['IsolationForest']['anomalies_total']} | {anom['IsolationForest']['anomaly_rate_pct']:.2f}% | {anom['IsolationForest']['anomalies_test']} | {anom['IsolationForest']['silhouette_score']:.4f} |
| Z-Score Baseline (\\|z\\|>2,5) | {anom['ZScore_Baseline']['anomalies_total']} | {anom['ZScore_Baseline']['anomaly_rate_pct']:.2f}% | {anom['ZScore_Baseline']['anomalies_test']} | {anom['ZScore_Baseline']['silhouette_score']:.4f} |

![Perbandingan Model](outputs/figures/fig5_model_perbandingan_regresi.png)
![Feature Importance & Anomali](outputs/figures/fig6_feature_importance_anomali.png)

---

## 3. Desain Sistem Cerdas (Tugas 3)

![Arsitektur Sistem](outputs/figures/fig7_arsitektur_sistem.png)
![Flowchart Agent](outputs/figures/fig8_flowchart_agent.png)

---

## 4. Uji Skenario Input dan Analisis Kritis (Tugas 4)

| Skenario Uji | Prediksi +15m (ΔT) | Skor IsoForest | Status Agen | Prioritas |
|---|---|---|---|---|
{scen_table}

- **Kesesuaian Keputusan:** Agen menggabungkan prediksi +15 menit dan skor anomali multivariat untuk membedakan operasi stabil (Skenario 1), *overheat* (Skenario 2), peluang ventilasi alami malam hari (Skenario 3, yang gagal ditandai Z-Score), dan indikasi gangguan sensor/pintu (Skenario 4).
- **Risiko, Etika & Tanggung Jawab:** Potensi *lag error* 15 menit saat perubahan mendadak, privasi implisit pola okupansi ruangan dari tren suhu, serta penerapan prinsip *Human-in-the-Loop* agar teknisi memverifikasi kondisi fisik sebelum mengubah operasi gedung.

---

## 5. Kesimpulan & Daftar Pustaka
1. Breiman, L. (2001). *Random Forests*. Machine Learning, 45(1), 5–32.
2. Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). *Isolation Forest*. IEEE ICDM, 413–422.
3. Russell, S., & Norvig, P. (2021). *Artificial Intelligence: A Modern Approach* (4th ed.). Pearson.
4. Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and Practice* (3rd ed.). OTexts.
5. Jha, A. A. (2018). *Temperature Readings: IoT Devices Dataset*. Kaggle.
6. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR, 12, 2825–2830.
"""
    out_md = root / "Laporan_TAS_BD002_AI.md"
    out_md.write_text(md_text, encoding="utf-8")
    return out_md


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    metrics = json.loads((root / "outputs" / "metrics.json").read_text(encoding="utf-8"))
    docx_path = build_docx(root, metrics)
    md_path = build_markdown(root, metrics)
    print("Laporan dibuat:", docx_path, "dan", md_path)


if __name__ == "__main__":
    main()
