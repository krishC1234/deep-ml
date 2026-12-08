def attention_memory_flops(B: int, h: int, N: int, d: int, bytes_per_element: int = 2) -> dict:
    """
    Compute memory traffic and FLOPs for standard self-attention.

    Args:
        B: Batch size
        h: Number of attention heads
        N: Sequence length
        d: Head dimension
        bytes_per_element: Bytes per element (e.g., 2 for FP16, 4 for FP32)

    Returns:
        dict with keys:
            'qk_flops': int - FLOPs for Q @ K^T
            'softmax_flops': int - FLOPs for softmax
            'pv_flops': int - FLOPs for P @ V
            'total_flops': int - Total FLOPs
            'memory_bytes': int - Total memory traffic in bytes
            'arithmetic_intensity': float - FLOPs per byte, rounded to 2 decimal places
    """
    return {
        "qk_flops": 2 * B * N ** 2 * d * h,
        "softmax_flops": 5 * B * N ** 2 * h, 
        "pv_flops": 2 * B * N ** 2 * d * h,
        "total_flops": 4 * B * N ** 2 * d * h + 5 * B * N **2 * h,
        "memory_bytes": 4 * (B * h * N * d + B * h * N ** 2 ) * bytes_per_element,
        "arithmetic_intensity": round((4 * B * N ** 2 * d * h + 5 * B * N **2 * h) / (4 * (B * h * N * d + B * h * N ** 2 ) * bytes_per_element), 2)
    }