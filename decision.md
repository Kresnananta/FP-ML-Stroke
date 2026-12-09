# Keputusan Proyek: Sistem Prediksi Risiko Stroke (Google Colab + Flask)

Dokumen ini mencatat seluruh keputusan arsitektur, pemilihan fitur, pemodelan, evaluasi, deployment, dan integritas akademik untuk pengerjaan Final Project berdasarkan [Tugas Final Project.pdf](file:///home/raina/projects/FP_stroke_detection/Tugas%20Final%20Project.pdf) menggunakan [Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) (`healthcare-dataset-stroke-data.csv`).

---

## 1. Identitas & Konfigurasi Lingkungan

| Parameter | Keputusan | Catatan / Alasan |
|---|---|---|
| **3 Digit Terakhir NRP** | `021` | `RANDOM_STATE = 21` untuk seluruh proses acak (`train_test_split`, `StratifiedKFold`, dan estimator). |
| **Pembagian Data** | Stratified 80/20 | 80% data latih (~4.087 baris), 20% data uji (~1.022 baris), menjaga proporsi kelas `stroke` (~4,87%). |
| **Komputasi Colab** | **Pure `scikit-learn` (CPU)** | Dataset hanya 5.110 baris × 10 fitur (~317 KB); pelatihan + 5-fold CV di CPU Colab hanya memakan hitungan detik. Tidak memakai PyTorch/TensorFlow GPU agar menghindari konflik dependensi CUDA saat deployment Flask lokal, menjaga kompatibilitas `joblib`, dan menjamin reproduksibilitas numerik (*uji konsistensi*). |
| **Python Lokal** | `Python 3.12.3` (`>= 3.11`) | Memenuhi syarat minimum PDF (`Python >= 3.11`). |
| **Setup `.venv` Lokal** | `uv venv .venv --seed` (alternatif `python3 -m venv`) | Sistem `/usr/bin/python3` (3.12.3) lokal tidak menyertakan modul `ensurepip`/`pip`, sementara `uv` sudah terpasang di `/home/raina/.local/bin/uv`. Menggunakan `uv venv .venv --seed` (atau memasang `python3.12-venv`) membuat `.venv` memiliki `pip` standar sehingga `pip install -r requirements.txt` tetap berjalan normal. |

---

## 2. Pemilihan Kolom Dataset & Penanganan Edge Case

Dataset `healthcare-dataset-stroke-data.csv` terdiri atas 12 kolom. Sesuai syarat formulir aplikasi web Flask (*"Formulir berisi 10 fitur pasien dengan nilai asli"*), keputusan untuk setiap kolom adalah:

### 2.1 Kolom yang Dibuang & Target
- **`id` (Dibuang):** Identifier unik pasien tanpa nilai prediktif klinis; wajib dibuang sebelum pelatihan agar model tidak menghafal indeks.
- **`stroke` (Target `y`):** Variabel biner `0` (tidak stroke, ~95,13%) dan `1` (stroke, ~4,87%).

### 2.2 Sepuluh Kolom Fitur yang Digunakan (`FEATURE_COLUMNS`)
1. **`gender`** (Kategorikal: `Female`, `Male`) — Faktor epidemiologis risiko stroke.
   - *Edge Case:* Terdapat **1 baris** bernilai `gender == "Other"` (`stroke = 0`). **Keputusan: Dibuang sebelum pembagian data (5.110 → 5.109 baris)** setelah didokumentasikan di EDA, agar menghindari kategori tunggal yang tidak terwakili seimbang antara train dan test split.
2. **`age`** (Numerik kontinu) — Prediktor klinis terkuat untuk risiko stroke. Diimputasi defensif (median) + `StandardScaler` di dalam Pipeline.
3. **`hypertension`** (Numerik biner: `0`, `1`) — Faktor risiko vaskular mayor (hipertensi).
4. **`heart_disease`** (Numerik biner: `0`, `1`) — Penyakit jantung meningkatkan risiko tromboemboli ke otak.
5. **`ever_married`** (Kategorikal: `Yes`, `No`) — Proksi demografis dan usia pasien.
6. **`work_type`** (Kategorikal: `Private`, `Self-employed`, `Govt_job`, `children`, `Never_worked`) — Menggambarkan profil usia dan aktivitas/stres pekerjaan.
   - *Edge Case:* `Never_worked` adalah kategori langka (**22 baris**). **Keputusan: Dipertahankan** dan ditangani aman menggunakan `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` di dalam Pipeline.
7. **`Residence_type`** (Kategorikal: `Urban`, `Rural`) — Proksi lingkungan dan akses fasilitas kesehatan. Dipertahankan untuk memenuhi syarat tepat 10 fitur asli; huruf kapital `R` dijaga konsisten antara Colab dan Flask.
8. **`avg_glucose_level`** (Numerik kontinu) — Indikator hiperglikemia/diabetes yang mempercepat aterosklerosis. Diimputasi defensif (median) + `StandardScaler`.
9. **`bmi`** (Numerik kontinu, mengandung **201 nilai kosong `N/A`**) — Indikator obesitas/metabolik.
   - *Edge Case:* Proporsi stroke pada baris dengan `bmi` kosong jauh lebih tinggi dibanding rata-rata dataset. **Keputusan: JANGAN dibuang!** Diimputasi di dalam `Pipeline` menggunakan `SimpleImputer(strategy="median", add_indicator=True)` + `StandardScaler`. Median dipilih karena tahan outlier ekstrem `bmi`, sedangkan `add_indicator=True` memberi flag biner missingness kepada model tanpa kebocoran data (*data leakage*).
   - *Di Formulir Flask:* Input `bmi` dibuat **opsional** (boleh dikosongkan); nilai kosong dikirim sebagai `np.nan` agar diimputasi otomatis oleh Pipeline secara identik dengan Colab.
10. **`smoking_status`** (Kategorikal: `never smoked`, `formerly smoked`, `smokes`, `Unknown`) — Faktor risiko merokok.
    - *Edge Case:* Kategori `Unknown` (~30% data). **Keputusan: Dipertahankan sebagai kategori sah** (tidak diimputasi modus), karena merepresentasikan kelompok informasi tersendiri (banyak pada anak-anak atau data klinis tak tercatat).

---

## 3. Pemilihan Dua Algoritma (Opsi 1 — Keluarga Berbeda)

| Peran | Algoritma (`scikit-learn`) | Keluarga Model | Alasan Pemilihan & Catatan Teknis |
|---|---|---|---|
| **Model A** | `LogisticRegression` | Linear / Parametrik | Hubungan fitur utama (`age`, `avg_glucose_level`, `hypertension`, `heart_disease`) cenderung monotonik sehingga sering menghasilkan PR-AUC sangat kompetitif. Mendukung `class_weight='balanced'` native, menghasilkan probabilitas halus untuk penyetelan threshold `τ` dan uji sensitivitas, serta koefisiennya mudah dijelaskan saat presentasi. |
| **Model B** | `HistGradientBoostingClassifier` | Tree Ensemble (Gradient Boosting) | Menangkap interaksi non-linear dan efek ambang batas antar fitur secara efisien di CPU. Mendukung `class_weight='balanced'` secara native dan sangat cepat pada 5-fold CV. **Catatan teknis:** `OneHotEncoder` wajib memakai `sparse_output=False` karena `HistGradientBoostingClassifier` membutuhkan input array dense. |

---

## 4. Penanganan Class Imbalance, CV, Metrik & Threshold `τ`

1. **Zero Data Leakage:** Seluruh pra-pemrosesan (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) dibungkus di dalam `ColumnTransformer` di dalam `Pipeline` sebelum `GridSearchCV`.
2. **Cross-Validation & Hyperparameter Tuning:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=21)` hanya pada data latih (80%). Metrik optimasi adalah **`average_precision` (PR-AUC)**, bukan akurasi. Parameter `class_weight` (`'balanced'` vs `None`) diuji di dalam CV.
3. **Evaluasi Data Uji (Sekali di Akhir):** Membandingkan Model A, Model B, dan Baseline *"selalu tidak stroke"* (`DummyClassifier(strategy='most_frequent')`) menggunakan Confusion Matrix, Precision (stroke), Recall (stroke), F1 (stroke), Balanced Accuracy, dan PR-AUC.
4. **Penentuan Threshold `τ` (Tanpa Bocoran Data Uji):**
   - Dihitung dari probabilitas *out-of-fold* (OOF) pada data latih (`cross_val_predict(..., method='predict_proba')`).
   - Kriteria pemilihan `τ`: memaksimalkan **$F_2$-score** pada OOF data latih, karena $F_2$ memberi bobot Recall 2× lebih tinggi dibanding Precision:
     $$F_2 = \frac{5 \cdot \text{Precision} \cdot \text{Recall}}{4 \cdot \text{Precision} + \text{Recall}}$$
   - **Justifikasi Biaya FN vs. FP:** *False Negative* (pasien berisiko stroke lolos skrining sebagai aman) berisiko keterlambatan penanganan, kecacatan permanen, atau kematian (biaya sangat tinggi). *False Positive* berbiaya jauh lebih rendah (pemeriksaan lanjutan/konsultasi dokter).
5. **Analisis Kesalahan:** Memeriksa satu per satu minimal **10 pasien stroke aktual (`stroke=1`) pada data uji yang terlewat (FN) atau memiliki probabilitas terendah**, lalu merumuskan pola kesalahannya secara mandiri di makalah & notebook.

---

## 5. Desain Aplikasi Web Flask (`proyek_stroke/`)

Struktur akhir folder `proyek_stroke/` (siap di-zip menjadi `proyek_stroke.zip` tanpa `.venv/`):
```text
proyek_stroke/
├── app.py
├── requirements.txt        # Disalin dari hasil ekspor Colab
├── verify_consistency.py   # Skrip bantu verifikasi otomatis 5 baris metadata.json
├── model/
│   ├── model_a_logreg.joblib
│   ├── model_b_hgb.joblib
│   └── metadata.json
└── templates/
    └── index.html
```

Keputusan implementasi UI & Backend:
- **Pemilih Model:** Pengguna dapat memilih Model A (`LogisticRegression`) atau Model B (`HistGradientBoostingClassifier`).
- **10 Fitur Nilai Asli + `bmi` Opsional:** Input memakai nilai kategori asli (`"Male"`, `"Female"`, `"Private"`, dll.). `bmi` boleh dikosongkan untuk dikirim sebagai `np.nan` ke Pipeline.
- **Validasi Server-Side (`<form novalidate>`):** Atribut `novalidate` dipasang di HTML form agar pengujian minimal 3 masukan tidak valid langsung menguji validasi ketat di server Flask (`app.py`), menolak nilai kosong (kecuali `bmi`), non-numerik, di luar rentang biologis (`age` 0–120, `avg_glucose_level` 30–500, `bmi` 5–120), atau kategori ilegal dengan status HTTP 400 dan pesan error jelas tanpa mematikan server.
- **Output Prediksi:** Menampilkan Nama Model, Peluang Stroke (`%` serta 6 angka desimal untuk pencocokan presisi terhadap `metadata.json`), Threshold `τ` aktif, dan Keputusan Risiko berdasarkan perbandingan `probabilitas >= τ`.
- **Disclaimer Akademik:** Pernyataan tegas di bagian atas dan bawah halaman bahwa aplikasi ini adalah **latihan akademik, bukan alat diagnosis medis**.

---

## 6. Catatan Fase 1 (Reproduksi Tutorial) & Kebijakan Integritas

1. **Reproduksi Tutorial GeeksforGeeks (10 poin):** Dikerjakan di folder terpisah (`tutorial_gfg/`) mengikuti tutorial *Deploy Machine Learning Model using Flask* hingga berjalan di `http://127.0.0.1:5000/`, mencatat minimal 2 ketidakkonsistenan pada tutorial tersebut, menjelaskan, dan memperbaiki minimal 1 di antaranya untuk dokumentasi makalah.
2. **Kebijakan AI & Integritas:**
   - Penggunaan asisten AI untuk membantu penulisan kode wajib dideklarasikan secara tertulis di makalah (alat apa dan untuk bagian mana).
   - Pembagian data berdasarkan NRP (`021`), perumusan pola analisis kesalahan (≥10 kasus), dugaan hasil sebelum menekan tombol untuk ≥8 profil buatan sendiri, uji sensitivitas, dan video demo (5–7 menit, wajah dan suara sendiri) wajib dikerjakan serta dipahami penuh oleh mahasiswa untuk menghadapi sesi tanya-jawab 5 menit.
