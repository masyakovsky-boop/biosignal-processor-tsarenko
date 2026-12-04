import requests
import numpy as np
import matplotlib.pyplot as plt

URL = "http://" + "127.0.0.1:8000/analyze"
SIGNAL_PATH = "test_data/raw_signal.txt"
FS = 250.0

raw_signal = np.loadtxt(SIGNAL_PATH)

with open(SIGNAL_PATH, "rb") as f:
    response = requests.post(URL, files={"file": ("raw_signal.txt", f, "text/plain")}, data={"fs": FS})

response.raise_for_status()
result = response.json()

print("Calculated features:", result["calculated_features"])
print("Detected R-peaks indices:", result["detected_r_peaks_indices"])

filtered_signal = np.array(result["filtered_signal"])
peaks = result["detected_r_peaks_indices"]

fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
axes[0].plot(raw_signal, color="gray", label="Raw ECG")
axes[0].set_title("Исходный зашумленный сигнал ЭКГ")
axes[0].legend()
axes[0].grid(True)

axes[1].plot(filtered_signal, color="blue", label="Filtered ECG (0.5-100 Hz + MA-3)")
axes[1].scatter(peaks, filtered_signal[peaks], color="red", zorder=5, label="R-peaks")
axes[1].set_title("Отфильтрованный сигнал и найденные R-пики")
axes[1].set_xlabel("Отсчеты")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig("test_data/ecg_analysis.png", dpi=150)
print("График сохранен в test_data/ecg_analysis.png")
