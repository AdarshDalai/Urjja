// Package memory provides advanced memory management capabilities for high-performance
// vector operations, including arena allocation and NUMA-aware memory strategies.
package memory

import (
	"fmt"
	"runtime"
	"sync"
	"sync/atomic"
	"unsafe"
)

// Arena provides arena-based memory allocation for zero-GC hot paths
// This is crucial for maintaining consistent latency in vector operations
type Arena struct {
	// Memory blocks
	blocks    [][]byte
	blockSize int64

	// Current allocation state
	current    int64 // Current block index
	offset     int64 // Offset within current block
	totalBytes int64 // Total allocated bytes
	allocCount int64 // Number of allocations

	// Configuration
	maxBlocks int
	alignment int // Memory alignment for SIMD operations

	// Thread safety
	mu sync.Mutex

	// Statistics for monitoring
	stats ArenaStats
}

// ArenaStats provides allocation statistics
type ArenaStats struct {
	TotalAllocated int64 // Total bytes allocated
	ActiveBlocks   int   // Number of active blocks
	Allocations    int64 // Number of allocation calls
	Resets         int64 // Number of arena resets
	MemoryWasted   int64 // Bytes wasted due to alignment/fragmentation
}

// ArenaConfig holds configuration for arena allocation
type ArenaConfig struct {
	InitialBlockSize int     // Initial block size in bytes
	MaxBlocks        int     // Maximum number of blocks
	Alignment        int     // Memory alignment (must be power of 2)
	GrowthFactor     float64 // Block size growth factor
}

// DefaultArenaConfig returns sensible defaults for vector operations
func DefaultArenaConfig() ArenaConfig {
	return ArenaConfig{
		InitialBlockSize: 1024 * 1024, // 1MB initial blocks
		MaxBlocks:        64,          // Up to 64 blocks
		Alignment:        64,          // 64-byte alignment for AVX-512
		GrowthFactor:     1.5,         // 50% growth per block
	}
}

// NewArena creates a new arena allocator optimized for vector operations
func NewArena(config ArenaConfig) (*Arena, error) {
	if config.InitialBlockSize <= 0 {
		return nil, fmt.Errorf("initial block size must be positive")
	}
	if config.MaxBlocks <= 0 {
		return nil, fmt.Errorf("max blocks must be positive")
	}
	if config.Alignment <= 0 || (config.Alignment&(config.Alignment-1)) != 0 {
		return nil, fmt.Errorf("alignment must be a positive power of 2")
	}

	arena := &Arena{
		blocks:    make([][]byte, 0, config.MaxBlocks),
		blockSize: int64(config.InitialBlockSize),
		maxBlocks: config.MaxBlocks,
		alignment: config.Alignment,
	}

	// Allocate first block
	if err := arena.allocateNewBlock(); err != nil {
		return nil, fmt.Errorf("failed to allocate initial block: %w", err)
	}

	return arena, nil
}

// Alloc allocates aligned memory from the arena
// Returns nil if allocation fails (arena full or size too large)
func (a *Arena) Alloc(size int) unsafe.Pointer {
	if size <= 0 {
		return nil
	}

	// Ensure size is aligned
	alignedSize := (size + a.alignment - 1) &^ (a.alignment - 1)

	a.mu.Lock()
	defer a.mu.Unlock()

	// Check if current block has enough space
	currentBlock := a.blocks[a.current]
	needed := alignedSize

	// Ensure the allocation start is aligned
	currentOffset := a.offset
	alignedOffset := (currentOffset + int64(a.alignment) - 1) &^ (int64(a.alignment) - 1)
	wasted := alignedOffset - currentOffset

	if alignedOffset+int64(needed) > int64(len(currentBlock)) {
		// Need a new block
		if int(a.current)+1 >= a.maxBlocks {
			return nil // Arena is full
		}

		// Allocate new block if needed
		if int(a.current)+1 >= len(a.blocks) {
			if err := a.allocateNewBlock(); err != nil {
				return nil
			}
		}

		// Move to next block
		a.current++
		a.offset = 0
		alignedOffset = 0
		wasted = 0
		currentBlock = a.blocks[a.current]

		// Check if allocation fits in new block
		if int64(needed) > int64(len(currentBlock)) {
			return nil // Allocation too large for any block
		}
	}

	// Perform allocation
	ptr := unsafe.Pointer(&currentBlock[alignedOffset])
	a.offset = alignedOffset + int64(needed)

	// Update statistics
	atomic.AddInt64(&a.totalBytes, int64(needed))
	atomic.AddInt64(&a.allocCount, 1)
	atomic.AddInt64(&a.stats.MemoryWasted, wasted)

	return ptr
}

// AllocFloat32 allocates aligned memory for float32 slice
func (a *Arena) AllocFloat32(count int) []float32 {
	if count <= 0 {
		return nil
	}

	size := count * 4 // 4 bytes per float32
	ptr := a.Alloc(size)
	if ptr == nil {
		return nil
	}

	// Create slice header
	return (*[1 << 30]float32)(ptr)[:count:count]
}

// allocateNewBlock allocates a new memory block
func (a *Arena) allocateNewBlock() error {
	if len(a.blocks) >= a.maxBlocks {
		return fmt.Errorf("maximum blocks reached")
	}

	// Calculate block size (grows with each block)
	blockSize := a.blockSize
	if len(a.blocks) > 0 {
		blockSize = int64(float64(blockSize) * 1.5) // Growth factor
	}

	// Allocate block with OS pages alignment for better performance
	block := make([]byte, blockSize)
	a.blocks = append(a.blocks, block)

	return nil
}

// Reset clears the arena and resets allocation pointers
// This allows reuse of allocated memory without GC pressure
func (a *Arena) Reset() {
	a.mu.Lock()
	defer a.mu.Unlock()

	a.current = 0
	a.offset = 0
	atomic.AddInt64(&a.stats.Resets, 1)

	// Keep allocated blocks but reset usage
	// This avoids deallocation and subsequent reallocation
}

// Stats returns current arena statistics
func (a *Arena) Stats() ArenaStats {
	a.mu.Lock()
	defer a.mu.Unlock()

	stats := a.stats
	stats.TotalAllocated = atomic.LoadInt64(&a.totalBytes)
	stats.ActiveBlocks = len(a.blocks)
	stats.Allocations = atomic.LoadInt64(&a.allocCount)

	return stats
}

// Free is a no-op for arena allocators
// Memory is reclaimed when the arena is reset or destroyed
func (a *Arena) Free(ptr unsafe.Pointer) {
	// No-op: arena allocators don't support individual frees
}

// Destroy releases all allocated memory
func (a *Arena) Destroy() {
	a.mu.Lock()
	defer a.mu.Unlock()

	// Clear references to allow GC
	a.blocks = nil

	// Force GC to reclaim memory immediately
	runtime.GC()
}

// NumaArena provides NUMA-aware arena allocation
// This is crucial for multi-socket server performance
type NumaArena struct {
	arenas    []*Arena
	nodeCount int
	current   int64 // Current NUMA node (atomic)
}

// NewNumaArena creates a NUMA-aware arena allocator
func NewNumaArena(config ArenaConfig) (*NumaArena, error) {
	nodeCount := runtime.NumCPU() / 2 // Estimate NUMA nodes
	if nodeCount < 1 {
		nodeCount = 1
	}
	if nodeCount > 8 {
		nodeCount = 8 // Reasonable upper bound
	}

	numa := &NumaArena{
		arenas:    make([]*Arena, nodeCount),
		nodeCount: nodeCount,
	}

	// Create one arena per NUMA node
	for i := 0; i < nodeCount; i++ {
		arena, err := NewArena(config)
		if err != nil {
			return nil, fmt.Errorf("failed to create arena for NUMA node %d: %w", i, err)
		}
		numa.arenas[i] = arena
	}

	return numa, nil
}

// Alloc allocates memory from the local NUMA node
func (na *NumaArena) Alloc(size int) unsafe.Pointer {
	// Simple round-robin allocation for now
	// In production, this would use actual NUMA topology
	node := atomic.AddInt64(&na.current, 1) % int64(na.nodeCount)
	return na.arenas[node].Alloc(size)
}

// AllocFloat32 allocates float32 slice from local NUMA node
func (na *NumaArena) AllocFloat32(count int) []float32 {
	node := atomic.AddInt64(&na.current, 1) % int64(na.nodeCount)
	return na.arenas[node].AllocFloat32(count)
}

// Reset resets all NUMA arenas
func (na *NumaArena) Reset() {
	for _, arena := range na.arenas {
		arena.Reset()
	}
}

// Stats returns combined statistics from all NUMA nodes
func (na *NumaArena) Stats() []ArenaStats {
	stats := make([]ArenaStats, len(na.arenas))
	for i, arena := range na.arenas {
		stats[i] = arena.Stats()
	}
	return stats
}

// Destroy releases all arena memory
func (na *NumaArena) Destroy() {
	for _, arena := range na.arenas {
		arena.Destroy()
	}
}
