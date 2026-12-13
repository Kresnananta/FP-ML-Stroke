from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
METADATA_PATH = MODEL_DIR / "metadata.json"

FEATURE_COLUMNS = [
    "gender",
    "age",
    "hypertension",
    "heart_disease",
    "ever_married",
    "work_type",
    "Residence_type",
    "avg_glucose_level",
    "bmi",
    "smoking_status",
]

DEFAULT_ALLOWED_CATEGORIES: dict[str, list[str]] = {
    "gender": ["Female", "Male"],
    "ever_married": ["Yes", "No"],
    "work_type": ["Private", "Self-employed", "Govt_job", "children", "Never_worked"],
    "Residence_type": ["Urban", "Rural"],
    "smoking_status": ["never smoked", "formerly smoked", "smokes", "Unknown"],
}

DEFAULT_NUMERIC_RANGES: dict[str, dict[str, Any]] = {
    "age": {"min": 0.0, "max": 120.0, "optional": False, "label": "Usia (tahun)"},
    "avg_glucose_level": {
        "min": 30.0,
        "max": 500.0,
        "optional": False,
        "label": "Rata-rata Kadar Glukosa (mg/dL)",
    },
    "bmi": {"min": 5.0, "max": 120.0, "optional": True, "label": "Indeks Massa Tubuh (BMI)"},
}

BINARY_LABELS: dict[str, str] = {
    "hypertension": "Riwayat Hipertensi",
    "heart_disease": "Riwayat Penyakit Jantung",
}

app = Flask(__name__)


def load_artifacts() -> dict[str, Any]:
    """Load metadata.json and both trained joblib pipelines if available."""
    state: dict[str, Any] = {
        "ready": False,
        "error": None,
        "metadata": {
            "feature_columns": FEATURE_COLUMNS,
            "allowed_categories": DEFAULT_ALLOWED_CATEGORIES,
            "numeric_ranges": DEFAULT_NUMERIC_RANGES,
            "models": {},
            "recommended_model_key": "model_a",
            "consistency_samples": [],
        },
        "pipelines": {},
    }

    if not METADATA_PATH.exists():
        state["error"] = (
            "File model/metadata.json belum ditemukan. "
            "Jalankan notebook Google Colab lalu salin model_a_logreg.joblib, "
            "model_b_hgb.joblib, dan metadata.json ke folder proyek_stroke/model/."
        )
        return state

    try:
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    except Exception as exc:
        state["error"] = f"Gagal membaca model/metadata.json: {exc}"
        return state

    models_meta = metadata.get("models", {})
    pipelines: dict[str, Any] = {}
    missing_files: list[str] = []

    for model_key, info in models_meta.items():
        filename = info.get("filename", "")
        model_path = MODEL_DIR / filename
        if not filename or not model_path.exists():
            missing_files.append(filename or model_key)
            continue
        try:
            pipelines[model_key] = joblib.load(model_path)
        except Exception as exc:
            state["error"] = f"Gagal memuat pipeline {filename}: {exc}"
            state["metadata"] = metadata
            return state

    state["metadata"] = metadata
    state["pipelines"] = pipelines

    if missing_files:
        state["error"] = (
            "File pipeline berikut belum ada di folder model/: "
            + ", ".join(missing_files)
        )
        return state

    if not pipelines:
        state["error"] = "Tidak ada model terdaftar di metadata.json."
        return state

    state["ready"] = True
    return state


ARTIFACTS = load_artifacts()


def _parse_numeric_field(
    raw_value: Any,
    field_name: str,
    rules: dict[str, Any],
) -> tuple[float, bool, str | None]:
    """Validate and convert a numeric form/JSON field to float (or np.nan if optional & empty)."""
    label = DEFAULT_NUMERIC_RANGES[field_name]["label"]
    is_optional = bool(rules.get("optional", False))
    min_val = float(rules["min"])
    max_val = float(rules["max"])

    if raw_value is None:
        if is_optional:
            return float("nan"), True, None
        return 0.0, False, f"{label} wajib diisi."

    text = str(raw_value).strip()
    if text == "":
        if is_optional:
            return float("nan"), True, None
        return 0.0, False, f"{label} wajib diisi."

    try:
        num = float(text)
    except ValueError:
        return 0.0, False, f"{label} harus berupa angka valid (diterima: '{text}')."

    if not math.isfinite(num):
        return 0.0, False, f"{label} harus berupa angka terbatas (bukan NaN/Infinity)."

    if num < min_val or num > max_val:
        return 0.0, False, f"{label} harus berada pada rentang {min_val:g} sampai {max_val:g}."

    return num, False, None


def validate_input_with_fields(
    raw_data: dict[str, Any],
    metadata: dict[str, Any],
    available_models: dict[str, Any],
) -> tuple[str, dict[str, Any], list[str], dict[str, str], bool]:
    """Validate model choice and all 10 patient features, returning per-field errors."""
    errors: list[str] = []
    field_errors: dict[str, str] = {}
    parsed: dict[str, Any] = {}
    bmi_imputed = False

    def record_error(field: str, msg: str) -> None:
        errors.append(msg)
        field_errors.setdefault(field, msg)

    default_model = metadata.get("recommended_model_key", "model_a")
    model_key = str(raw_data.get("model_key", default_model)).strip()
    if model_key not in available_models:
        valid_keys = ", ".join(sorted(available_models.keys())) or "tidak tersedia"
        record_error(
            "model_key",
            f"Pilihan model '{model_key}' tidak valid (tersedia: {valid_keys}).",
        )

    allowed_categories = metadata.get("allowed_categories", DEFAULT_ALLOWED_CATEGORIES)
    numeric_ranges = metadata.get("numeric_ranges", DEFAULT_NUMERIC_RANGES)

    for cat_col, valid_values in allowed_categories.items():
        raw_val = raw_data.get(cat_col)
        val = "" if raw_val is None else str(raw_val).strip()
        if val not in valid_values:
            record_error(
                cat_col,
                f"Nilai '{cat_col}' tidak valid. Pilihan sah: {', '.join(valid_values)}.",
            )
        else:
            parsed[cat_col] = val

    for bin_col, label in BINARY_LABELS.items():
        raw_val = raw_data.get(bin_col)
        val_str = "" if raw_val is None else str(raw_val).strip()
        if val_str not in {"0", "1"}:
            record_error(bin_col, f"{label} ({bin_col}) harus bernilai 0 (Tidak) atau 1 (Ya).")
        else:
            parsed[bin_col] = int(val_str)

    for num_col in ("age", "avg_glucose_level", "bmi"):
        rules = numeric_ranges.get(num_col, DEFAULT_NUMERIC_RANGES[num_col])
        num_val, was_imputed, err_msg = _parse_numeric_field(
            raw_data.get(num_col), num_col, rules
        )
        if err_msg is not None:
            record_error(num_col, err_msg)
        else:
            parsed[num_col] = np.nan if was_imputed else num_val
            if num_col == "bmi" and was_imputed:
                bmi_imputed = True

    return model_key, parsed, errors, field_errors, bmi_imputed


def validate_and_parse_input(
    raw_data: dict[str, Any],
    metadata: dict[str, Any],
    available_models: dict[str, Any],
) -> tuple[str, dict[str, Any], list[str], bool]:
    """Validate model choice and all 10 patient features on the server."""
    model_key, parsed, errors, _field_errors, bmi_imputed = validate_input_with_fields(
        raw_data, metadata, available_models
    )
    return model_key, parsed, errors, bmi_imputed


def predict_with_model(
    model_key: str,
    parsed_features: dict[str, Any],
    bmi_imputed: bool,
) -> dict[str, Any]:
    """Run inference through the selected sklearn Pipeline and apply threshold tau."""
    pipeline = ARTIFACTS["pipelines"][model_key]
    model_info = ARTIFACTS["metadata"]["models"][model_key]
    threshold = float(model_info["threshold"])

    row_df = pd.DataFrame([parsed_features], columns=FEATURE_COLUMNS)
    probability = float(pipeline.predict_proba(row_df)[0, 1])
    is_high_risk = probability >= threshold

    return {
        "model_key": model_key,
        "model_name": model_info["name"],
        "model_family": model_info["family"],
        "probability": probability,
        "probability_pct": round(probability * 100.0, 2),
        "threshold": threshold,
        "threshold_pct": round(threshold * 100.0, 2),
        "prediction": int(is_high_risk),
        "decision": "Risiko Tinggi Stroke" if is_high_risk else "Risiko Rendah Stroke",
        "bmi_imputed": bmi_imputed,
    }


def _default_form_values() -> dict[str, str]:
    recommended = ARTIFACTS["metadata"].get("recommended_model_key", "model_a")
    return {
        "model_key": recommended,
        "gender": "Male",
        "age": "",
        "hypertension": "0",
        "heart_disease": "0",
        "ever_married": "Yes",
        "work_type": "Private",
        "Residence_type": "Urban",
        "avg_glucose_level": "",
        "bmi": "",
        "smoking_status": "never smoked",
    }


@app.route("/", methods=["GET", "POST"])
def index():
    metadata = ARTIFACTS["metadata"]
    form_values = _default_form_values()
    errors: list[str] = []
    field_errors: dict[str, str] = {}
    result: dict[str, Any] | None = None
    status_code = 200

    if request.method == "POST":
        for key in form_values:
            if key in request.form:
                form_values[key] = request.form.get(key, "")

        if not ARTIFACTS["ready"]:
            errors.append(ARTIFACTS["error"] or "Model belum siap digunakan.")
            status_code = 503
        else:
            (
                model_key,
                parsed,
                validation_errors,
                parsed_field_errors,
                bmi_imputed,
            ) = validate_input_with_fields(
                request.form.to_dict(),
                metadata,
                ARTIFACTS["pipelines"],
            )
            if validation_errors:
                errors.extend(validation_errors)
                field_errors.update(parsed_field_errors)
                status_code = 400
            else:
                result = predict_with_model(model_key, parsed, bmi_imputed)

    return (
        render_template(
            "index.html",
            artifacts_ready=ARTIFACTS["ready"],
            setup_error=ARTIFACTS["error"],
            metadata=metadata,
            form_values=form_values,
            errors=errors,
            field_errors=field_errors,
            result=result,
        ),
        status_code,
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    if not ARTIFACTS["ready"]:
        return (
            jsonify(
                {
                    "ok": False,
                    "errors": [ARTIFACTS["error"] or "Model belum tersedia di server."],
                }
            ),
            503,
        )

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return (
            jsonify({"ok": False, "errors": ["Body permintaan harus berupa objek JSON yang valid."]}),
            400,
        )

    model_key, parsed, validation_errors, bmi_imputed = validate_and_parse_input(
        payload,
        ARTIFACTS["metadata"],
        ARTIFACTS["pipelines"],
    )
    if validation_errors:
        return jsonify({"ok": False, "errors": validation_errors}), 400

    prediction_result = predict_with_model(model_key, parsed, bmi_imputed)
    return jsonify({"ok": True, **prediction_result}), 200


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
