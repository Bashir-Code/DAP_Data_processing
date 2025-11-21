import numpy as np
from enum import Enum


class FusionMode(Enum):
    MEAN = "mean"
    NORM = "norm"


def standardization(data):
    """
    Standardize each axis: z-score
    """
    mean = np.mean(data, axis=0)
    std = np.std(data, axis=0) + 1e-8
    return (data - mean) / std


def triaxial_attributes_l2norm(data):
    """
    L2 norm from (x, y, z)
    """
    return np.sqrt(np.sum(data ** 2, axis=1))


def wrap_extract_features(data, mode=FusionMode.MEAN):
    """
    Fusion of multi-sensor data (acc + gyro + mag)
    """
    if mode == FusionMode.MEAN:
        fused = np.mean(data, axis=1)
    else:
        fused = np.linalg.norm(data, axis=2)
    return fused


def calculate_extract_fusion_futures(acc, gyro, mag, hr):
    """
    Combine all features into one array
    """
    acc_norm = triaxial_attributes_l2norm(acc)
    gyro_norm = triaxial_attributes_l2norm(gyro)
    mag_norm = triaxial_attributes_l2norm(mag)

    # Heart rate is scalar → just add directly
    hr = np.array(hr).reshape(-1)

    features = np.column_stack([
        acc_norm,
        gyro_norm,
        mag_norm,
        hr
    ])

    return features
