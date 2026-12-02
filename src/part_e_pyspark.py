"""Optional Part E. Run with PySpark installed and Java configured."""
from pathlib import Path


def run_pyspark_etl(csv_path, output_folder):
    from pyspark.sql import SparkSession
    from pyspark.sql.functions import col, avg, stddev, window

    spark = SparkSession.builder.appName("IndustrialPredictiveMaintenance").getOrCreate()
    try:
        frame = spark.read.option("header", True).option("inferSchema", True).csv(str(csv_path))
        result = frame.groupBy("machine_id").agg(
            avg("vibration").alias("mean_vibration"),
            stddev("vibration").alias("vibration_std")
        )
        result.write.mode("overwrite").parquet(str(Path(output_folder) / "pyspark_audit"))
        return result.toPandas()
    finally:
        spark.stop()


def train_cnn_lstm(data, output_folder):
    """Optional deep-learning demo; requires TensorFlow."""
    import numpy as np
    import tensorflow as tf
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import Conv1D, MaxPooling1D, LSTM, Dense

    X = []
    y = []
    for _, group in data.groupby("machine_id"):
        values = group["vibration"].to_numpy(dtype="float32")
        window_size = 128
        for start in range(0, len(values) - window_size, 64):
            X.append(values[start:start + window_size])
            # Educational proxy target; not a real maintenance-life label.
            y.append(max(10.0, 500.0 - float(np.std(values[start:start + window_size])) * 100))
    X = np.asarray(X)[..., None]
    y = np.asarray(y, dtype="float32")
    if len(X) < 4:
        raise ValueError("Not enough windows to train CNN-LSTM.")
    model = Sequential([
        Conv1D(16, 5, activation="relu", input_shape=(128, 1)),
        MaxPooling1D(2),
        LSTM(16),
        Dense(16, activation="relu"),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    model.fit(X, y, epochs=5, batch_size=16, validation_split=0.2, verbose=1)
    model.save(str(Path(output_folder) / "vibration_cnn_lstm.keras"))
    return model
