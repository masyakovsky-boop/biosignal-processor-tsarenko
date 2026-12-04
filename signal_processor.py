import numpy as np
from scipy.signal import butter, filtfilt, find_peaks
import config


def filter_signal(raw_data: np.ndarray, fs: float) -> np.ndarray:
    """Полосовой фильтр Баттерворта (0.5-100 Гц) + скользящее среднее (окно 3)."""
    nyquist = 0.5 * fs
    low = config.LOWCUT / nyquist
    high = min(config.HIGHCUT / nyquist, 0.99)

    b, a = butter(config.FILTER_ORDER, [low, high], btype="bandpass")
    bandpassed = filtfilt(b, a, raw_data)

    kernel = np.ones(config.SMOOTH_WINDOW) / config.SMOOTH_WINDOW
    smoothed = np.convolve(bandpassed, kernel, mode="same")
    return smoothed


def detect_events(filtered_data: np.ndarray, fs: float) -> list[int]:
    """Поиск индексов R-пиков на отфильтрованном сигнале ЭКГ."""
    min_distance = max(1, int(config.MIN_RR_DISTANCE_SEC * fs))
    prominence = 0.5 * np.std(filtered_data)

    peaks, _ = find_peaks(filtered_data, distance=min_distance, prominence=prominence)
    return [int(p) for p in peaks]


def extract_features(filtered_data: np.ndarray, event_indices: list[int], fs: float) -> dict:
    """Расчет средней ЧСС (уд/мин) и дисперсии амплитуд R-пиков."""
    if len(event_indices) < 2:
        return {
            "heart_rate_bpm": 0.0,
            "r_peak_amplitude_variance": 0.0
        }

    rr_intervals_sec = np.diff(event_indices) / fs
    mean_bpm = float(60.0 / np.mean(rr_intervals_sec))

    r_amplitudes = filtered_data[event_indices]
    amp_variance = float(np.var(r_amplitudes))

    return {
        "heart_rate_bpm": round(mean_bpm, 2),
        "r_peak_amplitude_variance": round(amp_variance, 6)
    }
