def kv_cache_bytes(batch: int, seqlen: int, n_layers: int, n_heads: int, head_dim: int, n_kv_groups: int, latent_dim: int, attn_type: str, bytes_per_elem: int = 2) -> int:
    common = batch * seqlen * n_layers * bytes_per_elem
    if attn_type == "mha":
        return 2 * common * n_heads * head_dim
    elif attn_type == "gqa":
        return 2 * common * n_kv_groups * head_dim
    else:
        return common * latent_dim
