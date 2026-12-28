import numpy as np
import heapq

class VirtualKVCacheManager:
    def __init__(self, num_physical_blocks: int, block_size: int, hidden_dim: int):
        """
        Initialize the virtual memory KV cache manager.

        Args:
            num_physical_blocks: Total number of physical memory blocks
            block_size: Number of token slots per block
            hidden_dim: Dimension of each key/value vector
        """
        self.num_physical_blocks = num_physical_blocks
        self.block_size = block_size 
        self.hidden_dim = hidden_dim

        self.key_cache = np.zeros((num_physical_blocks, block_size, hidden_dim))
        self.value_cache = np.zeros((num_physical_blocks, block_size, hidden_dim))
        self.free_blocks = list(range(num_physical_blocks))
        heapq.heapify(self.free_blocks)
        self.page_tables = {}

    def allocate_block(self, seq_id: int) -> int:
        """Allocate a new physical block for seq_id. Return logical index or -1."""
        if not self.free_blocks:
            return -1 
        physical_block = heapq.heappop(self.free_blocks)
        if seq_id not in self.page_tables:
            self.page_tables[seq_id] = []
        logical_index = len(self.page_tables[seq_id])
        self.page_tables[seq_id].append(physical_block)
        return logical_index


    def write(self, seq_id: int, position: int, key: np.ndarray, value: np.ndarray) -> bool:
        """Write KV pair at token position. Auto-allocates blocks. Return success."""
        logical_index = position // self.block_size
        physical_offset = position % self.block_size
        while logical_index >= len(self.get_page_table(seq_id)):
            if self.allocate_block(seq_id) == -1:
                return False
        
        physical_index = self.get_page_table(seq_id)[logical_index]
     
        self.key_cache[physical_index, physical_offset] = key
        self.value_cache[physical_index, physical_offset] = value 
        return True

    def read(self, seq_id: int, position: int):
        """Read KV pair at token position. Return (key, value) or (None, None)."""
        logical_index = position // self.block_size
        physical_offset = position % self.block_size

        if seq_id not in self.page_tables or logical_index >= len(self.get_page_table(seq_id)):
            return (None, None)
        
        physical_index = self.get_page_table(seq_id)[logical_index]
        return (self.key_cache[physical_index, physical_offset], self.value_cache[physical_index, physical_offset])

    def free_sequence(self, seq_id: int) -> int:
        """Free all blocks for seq_id. Return number of blocks freed."""
        blocks_freed = self.page_tables.pop(seq_id, [])
        for physical_block in blocks_freed:
            heapq.heappush(self.free_blocks, physical_block)
            self.key_cache[physical_block].fill(0)
            self.value_cache[physical_block].fill(0)

        return len(blocks_freed)

    def get_num_free_blocks(self) -> int:
        """Return number of unallocated physical blocks."""
        return len(self.free_blocks)

    def get_page_table(self, seq_id: int) -> list:
        """Return list of physical block indices in logical order for seq_id."""
        return self.page_tables.get(seq_id, [])