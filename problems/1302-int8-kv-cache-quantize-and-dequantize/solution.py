import numpy as np

def quantize_kv_int8(x):
    """
    Symmetric INT8 quantize along the last axis.

    Returns (q, scale, x_hat).
    """
    x = np.asarray(x, dtype=np.float64)
    max_abs = np.max(np.abs(x), axis=-1, keepdims=True)
    scale = np.where(max_abs < 1e-12, 1.0, max_abs / 127)
    q = np.clip(np.rint(x/scale), -127, 127).astype(np.int8)
    x_hat = q * scale
    return (q, scale, x_hat)
