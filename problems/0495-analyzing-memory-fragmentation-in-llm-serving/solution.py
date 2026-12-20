import numpy as np 

def analyze_memory_fragmentation(block_status: list) -> dict:
    """
    Analyze memory fragmentation in a block-based memory pool.

    Args:
        block_status: List of ints where 1 = allocated block, 0 = free block

    Returns:
        dict with keys:
            'utilization': float, fraction of allocated blocks
            'num_free_fragments': int, count of contiguous free regions
            'largest_free_fragment': int, size of largest contiguous free region
            'fragmentation_ratio': float, measure of free memory scatter
    """
    allocated = np.sum(block_status)
    free_fragments = 0
    largest_free_fragment = 0
    current_fragment = 0
    for block in block_status:
        if block == 0:
            if current_fragment == 0:
                free_fragments += 1
            current_fragment += 1
            largest_free_fragment = max(largest_free_fragment, current_fragment)
        else:
            current_fragment = 0
    return {
        "utilization": float(allocated/len(block_status)),
        "num_free_fragments": free_fragments,
        "largest_free_fragment": largest_free_fragment,
        "fragmentation_ratio": 0 if free_fragments == 0 else 1 - largest_free_fragment/(len(block_status) - allocated)
    }