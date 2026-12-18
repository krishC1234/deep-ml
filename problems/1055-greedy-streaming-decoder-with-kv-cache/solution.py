import numpy as np

def greedy_stream(model, prompt_ids, max_new_tokens: int, eos_id: int) -> list:
    """
    Greedy streaming decoder backed by a KV cache.

    Args:
        model: object exposing prefill(prompt_ids) -> np.ndarray of logits
               and decode_step(token_id) -> np.ndarray of logits.
        prompt_ids: iterable of int token ids.
        max_new_tokens: maximum number of tokens to generate.
        eos_id: token id that terminates generation.

    Returns:
        List of generated token ids (excluding the prompt and EOS).
    """
    logits = model.prefill(prompt_ids)
    generated_ids = []
    for i in range(max_new_tokens):
        token = np.argmax(logits)
        if token == eos_id:
            break 
        generated_ids.append(token)
        logits = model.decode_step(token)
    return generated_ids
