import numpy as np

def temperature_sampling(logits: np.ndarray, temperature: float) -> list:
    """
    Compute temperature-scaled softmax probabilities from logits.
    
    Args:
        logits: 1D numpy array of raw model output scores
        temperature: float controlling distribution sharpness
    
    Returns:
        List of probabilities after temperature scaling
    """
    if temperature <= 0:
        probs = np.zeros(len(logits))
        probs[np.argmax(logits)] = 1.0 
        return probs 
        
    temp_scaled = np.exp((logits - np.max(logits)) / temperature)
    return temp_scaled / np.sum(temp_scaled)