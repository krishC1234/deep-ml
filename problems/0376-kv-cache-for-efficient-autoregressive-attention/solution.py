import numpy as np

def kv_cache_attention_step(x_new: np.ndarray, W_Q: np.ndarray, W_K: np.ndarray, W_V: np.ndarray, cache: tuple) -> tuple:
    """
    Perform a single attention step with KV caching.
    
    Args:
        x_new: New token embedding, shape (d_model,)
        W_Q: Query projection matrix, shape (d_model, d_k)
        W_K: Key projection matrix, shape (d_model, d_k)
        W_V: Value projection matrix, shape (d_model, d_v)
        cache: Tuple (K_cache, V_cache) or None if first step
    
    Returns:
        Tuple (output, updated_cache)
    """
    q = np.dot(x_new, W_Q) 
    k = np.dot(x_new, W_K)
    v = np.dot(x_new, W_V)

    if cache is None:
        K_cache = k[None, :]
        V_cache = v[None, :]
    else: 
        K_cache, V_cache = cache 

        K_cache = np.concatenate((K_cache, k[None, :]), axis=0)
        V_cache = np.concatenate((V_cache, v[None, :]), axis=0)
    
    updated_cache = (K_cache, V_cache)

    d_k = q.shape[0]
    scores = np.dot(q, K_cache.T) / np.sqrt(d_k)

    exp_scores = np.exp(scores - np.max(scores))
    attention_weights = exp_scores / np.sum(exp_scores)

    output = np.dot(attention_weights, V_cache)

    return output, (K_cache, V_cache)


