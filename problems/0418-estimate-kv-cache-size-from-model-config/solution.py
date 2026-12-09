def estimate_kv_cache_size(model_config: dict, batch_size: int, seq_len: int) -> dict:
    head_dim = model_config["hidden_size"] // model_config["num_attention_heads"]
    num_kv_heads = model_config["num_kv_heads"] if "num_kv_heads" in model_config else model_config["num_attention_heads"]
    elements = 2 * model_config["num_layers"] * batch_size * num_kv_heads * seq_len * head_dim
    elements_bytes = model_config["dtype_bytes"] * elements

    return {
        "kv_cache_elements": elements,
        "kv_cache_size_bytes": elements_bytes,
        "kv_cache_size_mb": round(elements_bytes / (1024**2), 4),
        "per_layer_size_mb": round(elements_bytes / (1024**2 * model_config["num_layers"]), 4),
        "per_token_size_kb": round(elements_bytes / (batch_size * seq_len * 1024), 4)
    }