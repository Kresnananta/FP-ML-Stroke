# Sistem Prediksi Risiko Stroke (Google Colab + Flask)

Laporan ringkas dan dokumentasi proyek **Final Project Machine Learning** untuk memprediksi risiko stroke menggunakan [Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) (Kaggle), dilatih di Google Colab, lalu dijalankan sebagai aplikasi web Flask lokal (`Python >= 3.11`).

> **Pernyataan Akademik:** Aplikasi ini dibuat semata-mata sebagai latihan akademik dan **bukan alat diagnosis medis**.

---

## 1. Struktur Repositori

```text
FP_stroke_detection/
├── README.md                       # Laporan ringkas & hasil pengujian proyek
├── stroke_prediction_colab.ipynb   # Notebook pelatihan, evaluasi, analisis kesalahan & ekspor artefak
├── proyek_stroke/                  # Aplikasi web Flask lokal (siap dijalankan)
│   ├── app.py                      # Backend Flask, validasi server-side & inferensi Model A / B
│   ├── templates/
│   │   └── index.html              # Antarmuka formulir 10 fitur & skala ambang risiko τ
│   ├── requirements.txt            # Versi paket ter-pin dari Google Colab
│   ├── verify_consistency.py       # Skrip verifikasi otomatis 5 baris metadata.json & input invalid
│   └── model/
│       ├── model_a_logreg.joblib
│       ├── model_b_hgb.joblib
│       └── metadata.json
├── proyek_stroke.zip               # Arsip pengumpulan bersih (tanpa .venv & __pycache__)
├── colab_artifacts.zip             # Arsip unduhan artefak dari Google Colab
└── tutorial_gfg/                   # Reproduksi & perbaikan tutorial Flask GeeksforGeeks
```

---

## 2. Ringkasan Data & Metode

- **Dataset:** 5.110 baris × 12 kolom (~4,87% kelas `stroke = 1`, 201 baris `bmi` kosong).
- **Pembersihan Awal:** Membuang kolom `id` (identifier acak) dan 1 baris `gender == "Other"` (`stroke = 0`) → **5.109 baris**, 10 fitur asli (`gender`, `age`, `hypertension`, `heart_disease`, `ever_married`, `work_type`, `Residence_type`, `avg_glucose_level`, `bmi`, `smoking_status`).
- **Pembagian Data:** Stratified 80/20 dengan `random_state = 21` (tiga digit terakhir NRP `021`). Data uji 20% hanya dipakai sekali di akhir.
- **Pipeline Bebas Kebocoran Data:**
  - `bmi`: `SimpleImputer(strategy="median", add_indicator=True)` + `StandardScaler()`
  - `age`, `avg_glucose_level`: `SimpleImputer(strategy="median")` + `StandardScaler()`
  - `hypertension`, `heart_disease`: `SimpleImputer(strategy="most_frequent")`
  - 5 fitur kategorikal: `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`
- **Tuning & Threshold $\tau$:** Stratified 5-Fold CV (`scoring="average_precision"` / PR-AUC) pada data latih; threshold keputusan $\tau$ ditentukan dari probabilitas *out-of-fold* (OOF) data latih dengan memaksimalkan $F_2$-score karena biaya *False Negative* (FN) jauh lebih tinggi daripada *False Positive* (FP).

---

## 3. Hasil Evaluasi Data Uji (20%)

| Model | Keluarga | Threshold ($\tau$) | CV PR-AUC | Test PR-AUC | Recall (Stroke) | Precision (Stroke) | F1 (Stroke) | Balanced Acc | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Model A:** `LogisticRegression` | Linear | `0.08` | `0.2290` | **0.1948** | **0.7000** (`TP=35, FN=15`) | `0.1882` (`FP=151, TN=821`) | **0.2966** | **0.7723** | **Terpilih** |
| **Model B:** `HistGradientBoostingClassifier` | Tree Boosting | `0.47` | `0.2357` | `0.1903` | `0.6800` (`TP=34, FN=16`) | `0.1504` (`FP=192, TN=780`) | `0.2464` | `0.7412` | Pembanding |

- **Analisis Kesalahan (15 Kasus FN pada Model A):** Pasien stroke yang terlewat cenderung berusia lebih muda (rata-rata **58,40** vs **73,40** tahun pada TP), memiliki glukosa normal (rata-rata **98,13** vs **155,13 mg/dL**), minim hipertensi (**20,00%** vs **42,86%**), dan seluruhnya memiliki `bmi` terisi (**0,00%** BMI kosong vs **14,29%** pada TP).

---

## 4. Reproduksi Tutorial GeeksforGeeks (`tutorial_gfg/`)

Reproduksi tutorial *Deploy Machine Learning Model using Flask* menemukan beberapa ketidakkonsistenan utama (rincian di [tutorial_gfg/TEMUAN_TUTORIAL.md](tutorial_gfg/TEMUAN_TUTORIAL.md)), di antaranya:
1. Referensi `style.css` di `index.html` tidak cocok dengan nama file `styles.css` di Step 3 (diperbaiki ke `static/style.css`).
2. Urutan fitur `gender` dan `race` tertukar di `app.py` dibanding urutan kolom pelatihan Adult dan `index.html` (diperbaiki menjadi `race` sebelum `gender`).
3. Pra-pemrosesan (`fillna` & `LabelEncoder`) dilakukan sebelum `train_test_split` tanpa `Pipeline`.

---

## 5. Cara Menjalankan Aplikasi Flask Lokal

```bash
cd proyek_stroke
python3 -m venv .venv        # atau: uv venv .venv --seed
source .venv/bin/activate
pip install -r requirements.txt

# Verifikasi otomatis konsistensi Colab vs Flask (5 baris metadata.json) & validasi input
python verify_consistency.py

# Jalankan server web lokal
python app.py
```

Buka `http://127.0.0.1:5000/` di browser. Pengujian otomatis mengonfirmasi selisih probabilitas `0.00e+00` antara Google Colab dan Flask pada seluruh 5 sampel `metadata.json` untuk kedua model, penolakan `HTTP 400` pada masukan tidak valid, serta dukungan imputasi otomatis saat `bmi` dikosongkan.

---

## 6. Hasil Pengujian Aplikasi Flask (`http://127.0.0.1:5000/`)

### 6.1 Uji Konsistensi 5 Baris (`metadata.json` Colab vs Flask)

| Sampel | Fitur Kunci | Model | Peluang Colab | Peluang Flask | Selisih | Keputusan ($\tau$) |
|---|---|---|---:|---:|---:|---|
| `uji_1` | Female, 71 thn, hyp=0, hd=0, gluk=91.35, bmi=Kosong | Model A (LogReg) | `0.245528` | `0.245528` | `0.00e+00` | Risiko Tinggi Stroke ($\tau=0.08$) |
| `uji_1` | Female, 71 thn, hyp=0, hd=0, gluk=91.35, bmi=Kosong | Model B (HistGB) | `0.919136` | `0.919136` | `0.00e+00` | Risiko Tinggi Stroke ($\tau=0.47$) |
| `uji_2` | Male, 78 thn, hyp=1, hd=0, gluk=56.11, bmi=25.5 | Model A (LogReg) | `0.089394` | `0.089394` | `0.00e+00` | Risiko Tinggi Stroke ($\tau=0.08$) |
| `uji_2` | Male, 78 thn, hyp=1, hd=0, gluk=56.11, bmi=25.5 | Model B (HistGB) | `0.116007` | `0.116007` | `0.00e+00` | Risiko Rendah Stroke ($\tau=0.47$) |
| `uji_3` | Male, 57 thn, hyp=0, hd=0, gluk=86.3, bmi=31.7 | Model A (LogReg) | `0.048396` | `0.048396` | `0.00e+00` | Risiko Rendah Stroke ($\tau=0.08$) |
| `uji_3` | Male, 57 thn, hyp=0, hd=0, gluk=86.3, bmi=31.7 | Model B (HistGB) | `0.651154` | `0.651154` | `0.00e+00` | Risiko Tinggi Stroke ($\tau=0.47$) |
| `uji_4` | Female, 69 thn, hyp=0, hd=0, gluk=63.19, bmi=32.2 | Model A (LogReg) | `0.060509` | `0.060509` | `0.00e+00` | Risiko Rendah Stroke ($\tau=0.08$) |
| `uji_4` | Female, 69 thn, hyp=0, hd=0, gluk=63.19, bmi=32.2 | Model B (HistGB) | `0.272150` | `0.272150` | `0.00e+00` | Risiko Rendah Stroke ($\tau=0.47$) |
| `uji_5` | Male, 33 thn, hyp=0, hd=0, gluk=229.92, bmi=25.9 | Model A (LogReg) | `0.038007` | `0.038007` | `0.00e+00` | Risiko Rendah Stroke ($\tau=0.08$) |
| `uji_5` | Male, 33 thn, hyp=0, hd=0, gluk=229.92, bmi=25.9 | Model B (HistGB) | `0.012064` | `0.012064` | `0.00e+00` | Risiko Rendah Stroke ($\tau=0.47$) |

### 6.2 Uji Masukan Tidak Valid (Validasi Sisi Server)

| Kasus Uji | Input Dikirim | Status HTTP | Pesan Penolakan Server |
|---|---|---:|---|
| Usia negatif | `age=-5` | `400` | Usia (tahun) harus berada pada rentang 0 sampai 120. |
| Glukosa berupa teks | `avg_glucose_level="bukan_angka"` | `400` | Rata-rata Kadar Glukosa (mg/dL) harus berupa angka valid (diterima: 'bukan_angka'). |
| Kategori gender ilegal | `gender="Alien"` | `400` | Nilai 'gender' tidak valid. Pilihan sah: Female, Male. |
| BMI di luar rentang | `bmi=500` | `400` | Indeks Massa Tubuh (BMI) harus berada pada rentang 5 sampai 120. |

### 6.3 Uji Sensitivitas

Profil dasar acuan: `Female`, `age=50`, `hypertension=0`, `heart_disease=0`, `ever_married=Yes`, `work_type=Private`, `Residence_type=Urban`, `avg_glucose_level=100`, `bmi=26.0`, `smoking_status=never smoked`.

| Fitur Diubah | Nilai Uji | Model A: Peluang (%) & Keputusan ($\tau=0.08$) | Model B: Peluang (%) & Keputusan ($\tau=0.47$) |
|---|---|---|---|
| `Baseline (acuan)` | - | 4.17% (`0.041704`) — Risiko Rendah Stroke | 13.42% (`0.134161`) — Risiko Rendah Stroke |
| `age` | 30 | 2.23% (`0.022270`) — Risiko Rendah Stroke | 0.54% (`0.005432`) — Risiko Rendah Stroke |
| `age` | 75 | 8.91% (`0.089052`) — Risiko Tinggi Stroke | 73.63% (`0.736299`) — Risiko Tinggi Stroke |
| `hypertension` | 1 (Ya) | 4.62% (`0.046201`) — Risiko Rendah Stroke | 8.86% (`0.088586`) — Risiko Rendah Stroke |
| `heart_disease` | 1 (Ya) | 4.66% (`0.046564`) — Risiko Rendah Stroke | 8.97% (`0.089677`) — Risiko Rendah Stroke |
| `avg_glucose_level` | 85 | 3.95% (`0.039549`) — Risiko Rendah Stroke | 18.16% (`0.181577`) — Risiko Rendah Stroke |
| `avg_glucose_level` | 150 | 4.97% (`0.049726`) — Risiko Rendah Stroke | 11.33% (`0.113326`) — Risiko Rendah Stroke |
| `avg_glucose_level` | 240 | 6.80% (`0.067964`) — Risiko Rendah Stroke | 9.51% (`0.095057`) — Risiko Rendah Stroke |
| `bmi` | 24.0 | 4.15% (`0.041526`) — Risiko Rendah Stroke | 6.29% (`0.062940`) — Risiko Rendah Stroke |
| `bmi` | 35.0 | 4.25% (`0.042513`) — Risiko Rendah Stroke | 9.17% (`0.091715`) — Risiko Rendah Stroke |
| `bmi` | Kosong (diimputasi) | 13.83% (`0.138285`) — Risiko Tinggi Stroke | 59.69% (`0.596865`) — Risiko Tinggi Stroke |

### 6.4 Data Uji 8 Profil Pasien Buatan Sendiri

> **Petunjuk Integritas:** Untuk setiap baris di bawah ini, **tulis dugaan Anda terlebih dahulu** di kolom *Dugaan Sebelum Klik* sebelum menekan tombol `Periksa estimasi risiko` di browser (`http://127.0.0.1:5000/`), lalu catat hasil aktualnya.

| # | `gender` | `age` | `hypertension` | `heart_disease` | `ever_married` | `work_type` | `Residence_type` | `avg_glucose_level` | `bmi` | `smoking_status` | Model | Dugaan Sebelum Klik | Hasil Aktual Sistem (Peluang & Keputusan) | Sesuai Dugaan? |
|---:|---|---:|---:|---:|---|---|---|---:|---|---|---|---|---|---|
| 1 | `Female` | `24` | `0` | `0` | `No` | `Private` | `Urban` | `86.5` | `21.2` | `never smoked` | Model A | *[tulis dugaan]* | *[catat hasil]* | Ya / Tidak |
| 2 | `Male` | `76` | `1` | `1` | `Yes` | `Self-employed` | `Urban` | `228.0` | `32.4` | `formerly smoked` | Model A | *[tulis dugaan]* | *[catat hasil]* | Ya / Tidak |
| 3 | `Male` | `10` | `0` | `0` | `No` | `children` | `Rural` | `92.0` | `18.1` | `Unknown` | Model A | *[tulis dugaan]* | *[catat hasil]* | Ya / Tidak |
| 4 | `Female` | `54` | `0` | `0` | `Yes` | `Govt_job` | `Urban` | `215.5` | `29.8` | `never smoked` | Model A | *[tulis dugaan]* | *[catat hasil]* | Ya / Tidak |
| 5 | `Male` | `72` | `0` | `0` | `Yes` | `Private` | `Rural` | `98.0` | *(kosong)* | `never smoked` | Model A | *[tulis dugaan]* | *[catat hasil]* | Ya / Tidak |
| 6 | `Male` | `62` | `1` | `0` | `Yes` | `Private` | `Urban` | `135.0` | `34.0` | `smokes` | Model B | *[tulis dugaan]* | *[catat hasil]* | Ya / Tidak |
| 7 | `Female` | `68` | `0` | `1` | `Yes` | `Self-employed` | `Rural` | `89.4` | `25.5` | `formerly smoked` | Model B | *[tulis dugaan]* | *[catat hasil]* | Ya / Tidak |
| 8 | `Female` | `29` | `0` | `0` | `No` | `Never_worked` | `Urban` | `104.2` | `36.5` | `smokes` | Model B | *[tulis dugaan]* | *[catat hasil]* | Ya / Tidak |

---

## 7. Deklarasi Penggunaan AI

Asisten AI (**Antigravity**) digunakan untuk membantu penyusunan kode notebook, aplikasi Flask beserta UI/UX, skrip verifikasi, reproduksi perbaikan `tutorial_gfg/`, serta kerangka dokumentasi. Penentuan `random_state` dari NRP (`021`), eksekusi notebook di Google Colab, pengujian manual di browser beserta dugaan sebelum menekan tombol, finalisasi makalah PDF, dan rekaman video presentasi dikerjakan langsung oleh anggota kelompok.
