def estimate_decode_latency(num_params, bytes_per_param, bandwidth_bytes_per_s):
    seconds = (num_params * bytes_per_param / bandwidth_bytes_per_s)
    latency_ms = seconds * 1000
    tokens_per_sec = 1 / seconds 
    return [latency_ms, tokens_per_sec]
