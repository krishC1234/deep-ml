import numpy as np

def paged_attention(
    query: np.ndarray,
    key_cache: np.ndarray,
    value_cache: np.ndarray,
    block_table: list,
    context_len: int
) -> np.ndarray:
    """
    Perform scaled dot-product attention with paged KV cache.

    Args:
        query:       (num_heads, head_dim) query for a single token
        key_cache:   (num_physical_blocks, block_size, num_heads, head_dim)
        value_cache: (num_physical_blocks, block_size, num_heads, head_dim)
        block_table: list of physical block indices (logical -> physical)
        context_len: number of valid KV tokens in the sequence

    Returns:
        (num_heads, head_dim) attention output, rounded to 4 decimal places
    """
    
    num_heads, head_dim = query.shape 
    _, block_size, _, _ = key_cache.shape 
    num_blocks_needed = (context_len + block_size - 1) // block_size

    keys = key_cache[block_table[:num_blocks_needed]].reshape(-1, num_heads, head_dim)[:context_len]
    values = value_cache[block_table[:num_blocks_needed]].reshape(-1, num_heads, head_dim)[:context_len]

    scores = (query [:, None, :] @ keys.transpose(1, 2, 0)).squeeze(1)/np.sqrt(head_dim)
    exp_scores = np.exp(scores - np.max(scores, axis=1, keepdims=True))
    normalized_scores = exp_scores/np.sum(exp_scores, axis=1, keepdims=True)
    output = (normalized_scores[:, None, :] @ values.transpose(1, 0, 2)).squeeze(1)
    return np.round(output, 4)


    

