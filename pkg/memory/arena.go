package memory

import (
	"sync"
	"unsafe"
)

// Arena provides fast, efficient memory allocation for request-scoped data.
// It allocates large chunks of memory and serves small allocations from them,
// reducing GC pressure and improving cache locality.
// NOT THREAD-SAFE: An Arena instance should be used by a single goroutine (or protected by a lock).
type Arena struct {
	chunks    [][]byte
	curChunk  []byte
	chunkSize int
	totalUsed int
}

const (
	// DefaultChunkSize is 64KB, a reasonable default for standard requests
	DefaultChunkSize = 64 * 1024
)

// NewArena creates a new Arena with the specified chunk size.
func NewArena(chunkSize int) *Arena {
	if chunkSize <= 0 {
		chunkSize = DefaultChunkSize
	}
	return &Arena{
		chunks:    make([][]byte, 0, 4),
		chunkSize: chunkSize,
		curChunk:  make([]byte, chunkSize),
	}
}

// Alloc allocates a slice of bytes of the given size.
// The returned slice is valid until Reset() is called.
func (a *Arena) Alloc(size int) []byte {
	if size <= 0 {
		return nil
	}

	// If request is larger than standard chunk size, allocate a dedicated chunk
	if size > a.chunkSize {
		largeChunk := make([]byte, size)
		a.chunks = append(a.chunks, largeChunk)
		a.totalUsed += size
		return largeChunk
	}

	// If current chunk doesn't have enough space, allocate a new one
	if len(a.curChunk)+size > cap(a.curChunk) {
		a.chunks = append(a.chunks, a.curChunk)
		a.curChunk = make([]byte, a.chunkSize)
	}

	// Allocate from current chunk
	return a.allocInternal(size)
}

func (a *Arena) allocInternal(size int) []byte {
	// Re-check capacity of current chunk relative to what we've "used"

	if len(a.curChunk)+size > cap(a.curChunk) {
		// Move full chunk to storage
		a.chunks = append(a.chunks, a.curChunk)
		// Create new chunk
		a.curChunk = make([]byte, 0, a.chunkSize)
	}

	// 'Grow' the slice
	prevLen := len(a.curChunk)
	a.curChunk = a.curChunk[:prevLen+size]
	result := a.curChunk[prevLen:]

	a.totalUsed += size
	return result
}

// AllocFloat32 allocates a slice of float32s.
func (a *Arena) AllocFloat32(count int) []float32 {
	byteSize := count * 4
	bytes := a.Alloc(byteSize)

	if len(bytes) == 0 {
		return nil
	}

	// Correct unsafe conversion: get pointer to first element
	ptr := unsafe.Pointer(&bytes[0])
	return unsafe.Slice((*float32)(ptr), count)
}

// AllocUint64 allocates a slice of uint64s.
func (a *Arena) AllocUint64(count int) []uint64 {
	byteSize := count * 8
	bytes := a.Alloc(byteSize)

	if len(bytes) == 0 {
		return nil
	}

	ptr := unsafe.Pointer(&bytes[0])
	return unsafe.Slice((*uint64)(ptr), count)
}

// Reset clears the arena for reuse.
// It retains the allocated memory chunks to avoid future allocations.
func (a *Arena) Reset() {
	// Reset all stored chunks to length 0
	for i := range a.chunks {
		a.chunks[i] = a.chunks[i][:0]
	}

	// Recycle current chunk
	if cap(a.curChunk) > 0 {
		a.chunks = append(a.chunks, a.curChunk)
	}

	// Find a suitable chunk for reuse
	foundIdx := -1
	for i, c := range a.chunks {
		if cap(c) >= a.chunkSize {
			foundIdx = i
			break
		}
	}

	if foundIdx != -1 {
		// Reuse this chunk
		a.curChunk = a.chunks[foundIdx][:0]
		// Remove from list
		lastIdx := len(a.chunks) - 1
		a.chunks[foundIdx] = a.chunks[lastIdx]
		a.chunks = a.chunks[:lastIdx]
	} else {
		a.curChunk = make([]byte, 0, a.chunkSize)
	}

	a.totalUsed = 0
}

// TotalAllocated returns the total bytes allocated from the system.
func (a *Arena) TotalAllocated() int {
	total := cap(a.curChunk)
	for _, c := range a.chunks {
		total += cap(c)
	}
	return total
}

// TotalUsed returns the number of bytes actually requested by the user.
func (a *Arena) TotalUsed() int {
	return a.totalUsed
}

// ArenaPool manages a pool of Arenas to be reused across requests.
type ArenaPool struct {
	pool sync.Pool
}

// NewArenaPool creates a pool of arenas.
func NewArenaPool(chunkSize int) *ArenaPool {
	return &ArenaPool{
		pool: sync.Pool{
			New: func() interface{} {
				return NewArena(chunkSize)
			},
		},
	}
}

// Get retrieves an arena from the pool.
func (p *ArenaPool) Get() *Arena {
	return p.pool.Get().(*Arena)
}

// Put resets the arena and returns it to the pool.
func (p *ArenaPool) Put(a *Arena) {
	a.Reset()
	p.pool.Put(a)
}
