def compute_inference_metrics(timestamps: list[float]) -> dict:
    """
    Compute LLM inference performance metrics from token timestamps.
    
    Args:
        timestamps: List of floats where timestamps[0] is the request start time
                    and timestamps[1:] are the times when each output token was generated.
    
    Returns:
        Dictionary with keys 'ttft', 'tps', 'itl' containing the metric values.
    """
    start, first, last = timestamps[0], timestamps[1], timestamps[-1]
    num_tokens = len(timestamps) - 1

    return {
        "ttft": first - start,
        "tps": num_tokens / (last - start),
        "itl": (last - first) / (num_tokens - 1) if num_tokens > 1 else 0
    }