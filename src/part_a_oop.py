from pathlib import Path
import numpy as np
import pandas as pd


class SamplingRateJitterError(Exception):
    """Raised when sensor timestamps are too irregular."""


class Sensor:
    def __init__(self, machine_id, sensor_type, sampling_rate=100):
        self.machine_id = machine_id
        self.sensor_type = sensor_type
        self.sampling_rate = sampling_rate

    def validate_timestamps(self, timestamps):
        gaps = np.diff(pd.to_datetime(timestamps).astype("int64") / 1e9)
        if len(gaps) and np.std(gaps) > (1 / self.sampling_rate) * 0.75:
            raise SamplingRateJitterError(
                f"Irregular sampling detected for {self.sensor_type}"
            )


class Turbine(Sensor):
    pass


class Bearing(Sensor):
    pass


class Accelerometer(Sensor):
    pass


class TelemetryPlatform:
    def __init__(self):
        self.sensors = []

    def add_sensor(self, sensor):
        self.sensors.append(sensor)

    def load_and_merge(self, data_folder):
        folder = Path(data_folder)
        frames = []
        for path in sorted(folder.glob("*_vibration.csv")):
            frame = pd.read_csv(path, parse_dates=["timestamp"])
            frames.append(frame)

        if not frames:
            raise FileNotFoundError("No vibration CSV files found in data folder.")

        # Merge sensor streams by nearest timestamp.
        merged = frames[0].sort_values("timestamp")
        for frame in frames[1:]:
            merged = pd.merge_asof(
                merged.sort_values("timestamp"),
                frame.sort_values("timestamp"),
                on="timestamp",
                by="machine_id",
                direction="nearest",
                tolerance=pd.Timedelta("20ms"),
                suffixes=("", "_other")
            )
        return merged

    @staticmethod
    def group_summary(data):
        return data.groupby("machine_id").agg(
            mean_vibration=("vibration", "mean"),
            max_vibration=("vibration", "max"),
            vibration_std=("vibration", "std")
        ).reset_index()
