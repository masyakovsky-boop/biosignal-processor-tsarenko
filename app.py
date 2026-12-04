import numpy as np
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
import config
from signal_processor import filter_signal, detect_events, extract_features

app = FastAPI(title="ECG Signal Processor API (Variant 23)")


@app.post("/analyze")
async def analyze_signal(
    file: UploadFile = File(...),
    fs: float = Form(config.DEFAULT_FS)
):
    if fs <= 0:
        raise HTTPException(status_code=400, detail="Sampling rate fs must be positive.")

    content = await file.read()
    try:
        text = content.decode("utf-8").strip()
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        values = [float(line.replace(",", ".")) for line in lines]
        raw_data = np.array(values, dtype=float)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid file format. Expected numeric values per line.")

    if raw_data.size < 10:
        raise HTTPException(status_code=400, detail="Signal is too short for analysis.")

    filtered_data = filter_signal(raw_data, fs)
    event_indices = detect_events(filtered_data, fs)
    features = extract_features(filtered_data, event_indices, fs)

    return {
        "filename": file.filename,
        "sampling_rate_hz": fs,
        "samples_count": int(raw_data.size),
        "detected_r_peaks_indices": event_indices,
        "calculated_features": features,
        "filtered_signal": [round(float(x), 6) for x in filtered_data]
    }
