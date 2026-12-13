"""Reproduksi aplikasi Flask dari tutorial GeeksforGeeks dengan perbaikan ketidakkonsistenan.

Perbaikan utama dibanding tutorial asli:
1. Memperbaiki urutan fitur `race` lalu `gender` agar cocok dengan dataset Adult
   dan `templates/index.html` (pada tutorial asli posisi keduanya tertukar).
2. Memuat `model.pkl` dengan path absolut relatif terhadap file ini serta
   menghapus impor `numpy` yang tidak terpakai.
3. Mencocokkan nama berkas CSS `static/style.css` dengan referensi `index.html`.
"""

from __future__ import annotations

import pickle
from pathlib import Path

from flask import Flask, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"

app = Flask(__name__)

with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)

mapping_dict = {"income": {0: "<=50K", 1: ">50K"}}


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/result", methods=["POST"])
def result():
    try:
        # Perbaikan: urutan `race` mendahului `gender` sesuai urutan kolom latih Adult
        features = [
            int(request.form["age"]),
            int(request.form["w_class"]),
            int(request.form["edu"]),
            int(request.form["martial_stat"]),
            int(request.form["occup"]),
            int(request.form["relation"]),
            int(request.form["race"]),
            int(request.form["gender"]),
            int(request.form["c_gain"]),
            int(request.form["c_loss"]),
            int(request.form["hours_per_week"]),
            int(request.form["native-country"]),
        ]

        prediction = model.predict([features])[0]
        predicted_income = mapping_dict["income"][prediction]
        return render_template(
            "index.html", prediction_text=f"Predicted Income: {predicted_income}"
        )
    except Exception as exc:
        return render_template("index.html", prediction_text=f"Error: {exc}"), 400


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
