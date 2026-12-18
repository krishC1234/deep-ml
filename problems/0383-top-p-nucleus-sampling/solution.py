import numpy as np

def top_p_sampling(logits: list[float], p: float) -> list[float]:
    """
    Apply top-p (nucleus) sampling to filter a probability distribution.
    
    Args:
        logits: Raw unnormalized scores for each token
        p: Cumulative probability threshold (0 < p <= 1)
    
    Returns:
        Filtered and renormalized probability distribution as a list of floats
    """
    exp_logits = np.exp(logits - np.max(logits))
    probs = exp_logits / np.sum(exp_logits)

    sorted_indices = np.argsort(-probs, kind="stable")

    cummulative_prob = 0.0 
    filtered_probs = np.zeros_like(probs)

    for idx in sorted_indices:
        filtered_probs[idx] = probs[idx]
        cummulative_prob += probs[idx]

        if cummulative_prob >= p:
            break 
    
    filtered_probs /= np.sum(filtered_probs)

    return np.round(filtered_probs, 4).tolist()
