"""Skrip verifikasi otomatis aplikasi Flask terhadap artefak hasil Colab.

Jalankan di dalam virtual environment setelah menyalin hasil Colab ke `model/`:
    python verify_consistency.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from app import ARTIFACTS, METADATA_PATH, app


def main() -> int:
    if not ARTIFACTS["ready"]:
        print(f"[GAGAL] Artefak belum siap: {ARTIFACTS['error']}")
        return 1

    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    samples = metadata.get("consistency_samples", [])
    if len(samples) < 5:
        print(f"[GAGAL] Jumlah consistency_samples kurang dari 5 (ditemukan {len(samples)}).")
        return 1

    client = app.test_client()

    print("=== 1. Uji Konsistensi 5 Baris (Colab vs Flask /api/predict & /) ===")
    for sample in samples:
        sid = sample["sample_id"]
        features = sample["features"]
        base_payload = {
            k: ("" if v is None else str(v))
            for k, v in features.items()
        }

        for model_key, prob_field in (("model_a", "prob_model_a"), ("model_b", "prob_model_b")):
            expected_prob = float(sample[prob_field])
            payload = {**base_payload, "model_key": model_key}

            resp_api = client.post("/api/predict", json=payload)
            if resp_api.status_code != 200:
                print(f"[GAGAL] {sid} ({model_key}) /api/predict status {resp_api.status_code}: {resp_api.get_json()}")
                return 1

            data = resp_api.get_json()
            actual_prob = float(data["probability"])
            diff = abs(actual_prob - expected_prob)
            if diff >= 1e-6:
                print(
                    f"[GAGAL] {sid} ({model_key}) selisih probabilitas terlalu besar: "
                    f"Colab={expected_prob:.8f}, Flask={actual_prob:.8f}, diff={diff:.2e}"
                )
                return 1

            resp_html = client.post("/", data=payload)
            if resp_html.status_code != 200:
                print(f"[GAGAL] {sid} ({model_key}) HTML form status {resp_html.status_code}")
                return 1

            expected_str = f"{expected_prob:.6f}"
            if expected_str not in resp_html.get_data(as_text=True):
                print(f"[GAGAL] {sid} ({model_key}) string '{expected_str}' tidak muncul di halaman HTML.")
                return 1

            print(f"  [OK] {sid} | {model_key}: Colab={expected_prob:.6f} == Flask={actual_prob:.6f} (diff={diff:.2e})")

    print("\n=== 2. Uji Validasi Masukan Tidak Valid (Harus HTTP 400 tanpa Server Crash) ===")
    valid_base = {
        k: ("" if v is None else str(v))
        for k, v in samples[0]["features"].items()
    }
    valid_base["model_key"] = "model_a"

    invalid_cases = [
        ("Usia negatif", {**valid_base, "age": "-5"}),
        ("Glukosa berupa teks", {**valid_base, "avg_glucose_level": "bukan_angka"}),
        ("Kategori gender ilegal", {**valid_base, "gender": "Alien"}),
        ("BMI di luar rentang", {**valid_base, "bmi": "500"}),
    ]

    for case_name, bad_payload in invalid_cases:
        resp_api = client.post("/api/predict", json=bad_payload)
        resp_html = client.post("/", data=bad_payload)
        if resp_api.status_code != 400 or resp_html.status_code != 400:
            print(
                f"[GAGAL] Kasus '{case_name}' tidak ditolak dengan HTTP 400: "
                f"API={resp_api.status_code}, HTML={resp_html.status_code}"
            )
            return 1
        print(f"  [OK] {case_name}: ditolak dengan HTTP 400 -> {resp_api.get_json()['errors']}")

    print("\n=== 3. Uji Input BMI Opsional (Kosong) ===")
    blank_bmi_payload = {**valid_base, "bmi": ""}
    resp_blank = client.post("/api/predict", json=blank_bmi_payload)
    if resp_blank.status_code != 200 or not resp_blank.get_json().get("bmi_imputed"):
        print(f"[GAGAL] Input BMI kosong gagal diproses: {resp_blank.status_code} {resp_blank.get_json()}")
        return 1
    print(f"  [OK] Input BMI kosong berhasil diimputasi otomatis -> prob={resp_blank.get_json()['probability']:.6f}")

    print("\nSEMUA VERIFIKASI BERHASIL!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
