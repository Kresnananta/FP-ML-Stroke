# Temuan Reproduksi Tutorial GeeksforGeeks (*Deploy Machine Learning Model using Flask*)

Sumber: `https://www.geeksforgeeks.org/machine-learning/deploy-machine-learning-model-using-flask/` (Last Updated: 7 Apr 2026)

---

## 1. Daftar Ketidakkonsistenan yang Ditemukan pada Tutorial Asli

1. **Ketidakkonsistenan Nama Berkas CSS (`style.css` vs `styles.css`):**
   - Pada Bagian 3 Step 2 (`index.html`), kode memanggil `url_for('static', filename='style.css')`.
   - Namun pada Bagian 3 Step 3, tutorial memberi judul dan petunjuk pembuatan berkas **`styles.css`** (jamak). Jika diikuti apa adanya, browser gagal memuat stylesheet (`HTTP 404`) dan halaman tampil tanpa styling.

2. **Urutan Fitur `gender` dan `race` Tertukar antara `app.py` dan Dataset/`index.html` (Bug Prediksi Senyap):**
   - Pada dataset Adult standar (dan di `index.html`), urutan dua fitur tersebut adalah **`race` lebih dulu, baru `gender`**.
   - Namun di `app.py` pada tutorial, list `features` membaca `int(request.form['gender'])` **sebelum** `int(request.form['race'])`. Karena model Decision Tree dilatih pada array positional NumPy tanpa nama kolom, fitur `gender` dan `race` masuk ke kolom yang salah secara diam-diam tanpa error!

3. **Kebocoran Data (*Data Leakage*) dan Ketergantungan *Hardcoded Label Encoding*:**
   - Tutorial melakukan `df.fillna(df.mode().iloc[0])` dan `LabelEncoder().fit_transform(...)` pada seluruh `df` **sebelum** `train_test_split`, sehingga statistik test set bocor ke data latih.
   - Selain itu, tidak digunakan `Pipeline`; nilai numerik pada `<option value="...">` di `index.html` di-*hardcode* manual berdasarkan urutan abjad `LabelEncoder` (mis. `marital-status`: `0=divorced`, `1=married`, `2=not married`), yang sangat rapuh jika dataset berubah.

4. **Ketidakkonsistenan Minor Lainnya:**
   - Step 1 memakai placeholder `pd.read_csv("Yours Dataset")` tanpa menyertakan contoh skrip yang langsung bisa dijalankan mandiri.
   - Penamaan field HTML mengandung typo `martial_stat` (seharusnya `marital_status`) dan `app.py` mengimpor `numpy as np` yang tidak pernah dipakai.
   - Bagian *File Structure* mencantumkan `requirements.txt`, tetapi tidak pernah ditunjukkan cara membuatnya (`pip freeze > requirements.txt`).

---

## 2. Perbaikan yang Diterapkan di `tutorial_gfg/`

1. **Perbaikan #1 (`tutorial_gfg/app.py`):** Urutan pembacaan form diperbaiki menjadi `int(request.form["race"])` sebelum `int(request.form["gender"])` agar sejajar dengan urutan fitur pelatihan di `train_model.py` dan `index.html`.
2. **Perbaikan #2 (`tutorial_gfg/static/style.css`):** Berkas CSS disimpan sebagai `static/style.css` sehingga cocok 100% dengan `url_for('static', filename='style.css')` di `index.html`.
3. **Perbaikan #3 (`tutorial_gfg/app.py` & `train_model.py`):** Menghapus impor `numpy` yang tidak dipakai di `app.py`, memuat `model.pkl` dengan path absolut terhadap file, serta menyediakan `train_model.py` mandiri agar aplikasi dapat langsung dijalankan untuk uji coba.

---

## 3. Cara Menjalankan Reproduksi Tutorial di Laptop

```bash
cd /home/raina/projects/FP_stroke_detection/tutorial_gfg
../proyek_stroke/.venv/bin/python train_model.py
../proyek_stroke/.venv/bin/python app.py
```
Buka `http://127.0.0.1:5000/` di browser (hentikan dulu server `proyek_stroke/app.py` jika port `5000` sedang dipakai).
