from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from part_a_oop import TelemetryPlatform, Turbine, Bearing, Accelerometer
from part_b_ml import make_features, train_models
from part_c_numpy import window_features, sensor_transfer_outer, fast_rms
from part_d_storage import save_structured_memmap, save_hdf5, make_dashboard


def create_demo_data(data_folder):
    """Create synthetic telemetry streams for five machines and three sensor types."""
    data_folder.mkdir(exist_ok=True)
    # Remove older generated sensor files before creating a clean demo dataset.
    for old_file in data_folder.glob("*_vibration.csv"):
        old_file.unlink()
    rng = np.random.default_rng(42)
    start = pd.Timestamp("2026-01-01")
    sensor_types = ["turbine", "bearing", "accelerometer"]

    for sensor_index, sensor_name in enumerate(sensor_types):
        all_machines = []
        for machine_number in range(1, 6):
            count = 3000
            # Tiny sensor-specific time offset simulates independent sensor clocks.
            timestamps = start + pd.to_timedelta(
                np.arange(count) / 100 + sensor_index * 0.001, unit="s"
            )
            base_frequency = 8 + machine_number + sensor_index
            degradation = np.linspace(0, 0.7, count)
            vibration = (
                (0.35 + degradation) *
                np.sin(2 * np.pi * base_frequency * np.arange(count) / 100)
                + rng.normal(0, 0.12 + degradation * 0.08, count)
            )
            all_machines.append(pd.DataFrame({
                "timestamp": timestamps,
                "machine_id": f"M{machine_number:02d}",
                "vibration": vibration
            }))
        stream = pd.concat(all_machines, ignore_index=True)
        stream.to_csv(data_folder / f"{sensor_name}_vibration.csv", index=False)


def main():
    data_folder = ROOT / "data"
    output_folder = ROOT / "outputs"
    output_folder.mkdir(exist_ok=True)

    print("\\nINDUSTRIAL PREDICTIVE MAINTENANCE PROJECT")
    print("Creating demo sensor data...")
    create_demo_data(data_folder)

    print("\\nPART A: OOP AND PANDAS")
    platform = TelemetryPlatform()
    platform.add_sensor(Turbine("M01", "Turbine"))
    platform.add_sensor(Bearing("M01", "Bearing"))
    platform.add_sensor(Accelerometer("M01", "Accelerometer"))
    data = platform.load_and_merge(data_folder)
    print(platform.group_summary(data).head())

    print("\\nPART B: STATISTICS AND MACHINE LEARNING")
    features = make_features(data)
    ols_model, ml_model = train_models(features, output_folder)
    print(features[["machine_id", "rms", "crest_factor", "rul_hours"]])
    print("Model report saved to outputs/model_report.txt")

    print("\\nPART C: NUMPY VECTORIZATION")
    first_machine = data[data["machine_id"] == data["machine_id"].iloc[0]]["vibration"].to_numpy()
    windows = window_features(first_machine, window_size=128, step=32)
    cross_sensor = sensor_transfer_outer(first_machine[:5], first_machine[5:10])
    print("Window feature matrix shape:", windows.shape)
    print("Cross-sensor outer result shape:", cross_sensor.shape)
    print("Fast RMS:", round(float(fast_rms(first_machine)), 4))

    print("\\nPART D: STORAGE AND VISUALIZATION")
    print("Memmap saved:", save_structured_memmap(data, output_folder))
    print("HDF5 saved:", save_hdf5(data, output_folder))
    print("Dashboard saved:", make_dashboard(data, features, output_folder))

    print("\\nPART E: PYSPARK AND DEEP LEARNING")
    print("Optional Part E code is in src/part_e_pyspark.py.")
    print("Install/configure Java + PySpark + TensorFlow before running its functions.")
    print("\\nPROJECT COMPLETED. Check the outputs folder.")


if __name__ == "__main__":
    main()
