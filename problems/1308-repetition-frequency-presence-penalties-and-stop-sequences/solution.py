import numpy as np
from collections import Counter

def apply_logits_processors(logits, generated_ids, presence_penalty,
                            frequency_penalty, repetition_penalty,
                            stop_sequences):
    """
    Apply repetition / frequency / presence penalties and detect stop suffixes.

    Returns (adjusted_logits_list, should_stop).
    """
    adjusted_logits = np.array(logits, dtype=np.float64, copy=True) 

    counts = Counter(generated_ids)

    for token_id, count in counts.items():
        if 0 <= token_id < len(adjusted_logits):
            if adjusted_logits[token_id] > 0:
                adjusted_logits[token_id] /= repetition_penalty
            else:
                adjusted_logits[token_id] *= repetition_penalty
        
            adjusted_logits[token_id] -= (presence_penalty + frequency_penalty * count)
    
    should_stop = False 

    for stop_sequence in stop_sequences:
        if len(stop_sequence) == 0:
            continue 
        
        if generated_ids[-len(stop_sequence):] == stop_sequence:
            should_stop = True 
            break
    
    return np.round(adjusted_logits, 4).tolist(), should_stop
