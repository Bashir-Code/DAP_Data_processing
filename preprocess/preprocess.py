import numpy as np
import pandas as pd
from datetime import datetime
from scipy.signal import butter, filtfilt


# -----------------------------
# 1) Timestamp convert
# -----------------------------
def str2datetime(t):
    """
    Convert string timestamp to datetime object.
    Example format: '2025-05-01 12:30:45.123'
    """
    try:
        return datetime.fromisoformat(t)
    except:
        return datetime.strptime(t, "%Y-%m-%d %H:%M:%S.%f")


# -----------------------------
# 2) High-pass filter (remove gravity)
# -----------------------------
def high_pass_filter(signal, cutoff=0.5, fs=50, order=4):
    """
    High-pass filter to remove gravitational acceleration from accelerometer.
    fs = sampling freq
    cutoff = 0.5Hz default
    """
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='high', analog=False)
    filtered = filtfilt(b, a, signal)
    return filtered


# -----------------------------
# 3) Remove gravity from 3-axis ACC
# -----------------------------
def removal_gravitational_acceleration(df):
    """
    Apply high-pass filter to ACC x,y,z columns
    """
    df = df.copy()
    df["accX_nogravity"] = high_pass_filter(df["accX"].values)
    df["accY_nogravity"] = high_pass_filter(df["accY"].values)
    df["accZ_nogravity"] = high_pass_filter(df["accZ"].values)
    return df


# -----------------------------
# 4) Search nearest timestamp index
# -----------------------------
def search_near_time_idx(df_time, target_time):
    """
    Return the index of the row that has nearest timestamp to 'target_time'
    """
    abs_diff = (df_time - target_time).abs()
    return abs_diff.idxmin()


# -----------------------------
# 5) Pair extraction
# -----------------------------
def pair_extraction(df1, df2, max_diff_ms=30):
    """
    Match two DataFrames based on nearest timestamps.

    df1 → base table
    df2 → table to align

    max_diff_ms: allow max time difference in milliseconds
    """
    matched = []
    df2_time = df2["timestamp"]

    for idx, row in df1.iterrows():
        t = row["timestamp"]
        near_idx = search_near_time_idx(df2_time, t)

        diff = abs((t - df2_time[near_idx]).total_seconds() * 1000)

        if diff <= max_diff_ms:
            matched.append((idx, near_idx))
        else:
            matched.append((idx, None))

    return matched
