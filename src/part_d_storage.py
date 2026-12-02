from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import h5py


def save_structured_memmap(data, output_folder):
    output_folder = Path(output_folder)
    dtype = np.dtype([
        ("timestamp", "datetime64[ns]"),
        ("machine_id", "S20"),
        ("vibration", "f4")
    ])
    records = np.empty(len(data), dtype=dtype)
    records["timestamp"] = pd.to_datetime(data["timestamp"]).to_numpy()
    records["machine_id"] = data["machine_id"].astype(str).str.encode("utf-8").to_numpy()
    records["vibration"] = data["vibration"].to_numpy(dtype="f4")

    path = output_folder / "vibration_memmap.dat"
    mapped = np.memmap(path, dtype=dtype, mode="w+", shape=(len(records),))
    mapped[:] = records[:]
    mapped.flush()
    return path


def save_hdf5(data, output_folder):
    path = Path(output_folder) / "vibration_data.h5"
    with h5py.File(path, "w") as h5:
        h5.create_dataset("vibration", data=data["vibration"].to_numpy(), compression="gzip")
        h5.create_dataset("machine_id", data=data["machine_id"].astype("S20").to_numpy())
        h5.attrs["description"] = "Industrial machine vibration telemetry"
    return path


def make_dashboard(data, features, output_folder):
    output_folder = Path(output_folder)
    fig, axes = plt.subplots(3, 1, figsize=(10, 11))
    sample = data[data["machine_id"] == data["machine_id"].iloc[0]].head(600)
    axes[0].plot(sample["timestamp"], sample["vibration"])
    axes[0].set_title("Machine vibration waveform")
    axes[0].set_xlabel("Time")
    axes[0].set_ylabel("Vibration")

    axes[1].specgram(sample["vibration"].to_numpy(), NFFT=64, Fs=100, noverlap=32)
    axes[1].set_title("Vibration spectrogram")
    axes[1].set_xlabel("Time window")
    axes[1].set_ylabel("Frequency")

    sns.violinplot(data=features, y="rms", ax=axes[2])
    axes[2].set_title("RMS vibration distribution")
    plt.tight_layout()
    path = output_folder / "diagnostic_dashboard.png"
    plt.savefig(path, dpi=150)
    plt.close(fig)
    return path
