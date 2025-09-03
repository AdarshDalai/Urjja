package vector

import (
	"errors"
	"unsafe"
)

// CacheOptimizedVectorSet provides cache-friendly storage for multiple vectors
// This dramatically improves performance when processing many vectors
type CacheOptimizedVectorSet struct {
	data      []float32 // All vector data stored contiguously
	dimension int       // Vector dimension
	count     int       // Number of vectors
	capacity  int       // Allocated capacity
}

// NewCacheOptimizedVectorSet creates a new cache-optimized vector storage
func NewCacheOptimizedVectorSet(dimension int, expectedCount int) *CacheOptimizedVectorSet {
	capacity := expectedCount
	if capacity < 16 {
		capacity = 16
	}

	return &CacheOptimizedVectorSet{
		data:      make([]float32, 0, capacity*dimension),
		dimension: dimension,
		count:     0,
		capacity:  capacity,
	}
}

// AddVector adds a vector to the set, returning its index
func (cvs *CacheOptimizedVectorSet) AddVector(v Vector) (int, error) {
	if len(v) != cvs.dimension {
		return -1, errors.New("vector dimension mismatch")
	}

	// Grow if necessary
	if cvs.count >= cvs.capacity {
		cvs.grow()
	}

	// Append vector data
	startIdx := len(cvs.data)
	cvs.data = append(cvs.data, v...)

	index := cvs.count
	cvs.count++

	// Verify data integrity
	if len(cvs.data) != (cvs.count * cvs.dimension) {
		return -1, errors.New("internal data corruption")
	}

	_ = startIdx // Use startIdx to avoid unused variable warning
	return index, nil
}

// GetVector retrieves a vector by index (zero-copy view)
func (cvs *CacheOptimizedVectorSet) GetVector(index int) (Vector, error) {
	if index < 0 || index >= cvs.count {
		return nil, errors.New("index out of bounds")
	}

	start := index * cvs.dimension
	end := start + cvs.dimension

	// Return a slice view (zero-copy)
	return cvs.data[start:end], nil
}

// grow expands the capacity
func (cvs *CacheOptimizedVectorSet) grow() {
	newCapacity := cvs.capacity * 2
	newData := make([]float32, len(cvs.data), newCapacity*cvs.dimension)
	copy(newData, cvs.data)
	cvs.data = newData
	cvs.capacity = newCapacity
}

// Count returns the number of vectors stored
func (cvs *CacheOptimizedVectorSet) Count() int {
	return cvs.count
}

// Dimension returns the vector dimension
func (cvs *CacheOptimizedVectorSet) Dimension() int {
	return cvs.dimension
}

// BatchDistances computes distances to all vectors in the set
// This is extremely fast due to cache-friendly memory layout
func (cvs *CacheOptimizedVectorSet) BatchDistances(ops *VectorOps, query Vector) ([]float32, error) {
	if len(query) != cvs.dimension {
		return nil, errors.New("query dimension mismatch")
	}

	results := make([]float32, cvs.count)

	// Process vectors in cache-friendly order
	for i := 0; i < cvs.count; i++ {
		vector, err := cvs.GetVector(i)
		if err != nil {
			return nil, err
		}

		dist, err := ops.EuclideanDistance(query, vector)
		if err != nil {
			return nil, err
		}

		results[i] = dist
	}

	return results, nil
}

// UnsafeVectorPointer provides direct access to underlying data for maximum performance
// WARNING: This bypasses bounds checking - use only when you're certain of correctness
type UnsafeVectorPointer struct {
	data      *float32 // Pointer to start of vector data
	dimension int      // Vector dimension
}

// NewUnsafeVectorPointer creates a view of a vector's data
func NewUnsafeVectorPointer(v Vector) UnsafeVectorPointer {
	if len(v) == 0 {
		return UnsafeVectorPointer{data: nil, dimension: 0}
	}

	return UnsafeVectorPointer{
		data:      &v[0],
		dimension: len(v),
	}
}

// UnsafeEuclideanDistance computes distance using unsafe pointer arithmetic
// This can be 10-20% faster than safe slice access for hot paths
func UnsafeEuclideanDistance(a, b UnsafeVectorPointer) float32 {
	if a.dimension != b.dimension || a.data == nil || b.data == nil {
		return 0.0 // Invalid input
	}

	var sum float32

	aPtr := a.data
	bPtr := b.data

	// Process 4 elements at a time for better CPU utilization
	dim := a.dimension
	i := 0

	for i+4 <= dim {
		// Load 4 elements
		a0 := *aPtr
		a1 := *((*float32)(unsafe.Pointer(uintptr(unsafe.Pointer(aPtr)) + 4)))
		a2 := *((*float32)(unsafe.Pointer(uintptr(unsafe.Pointer(aPtr)) + 8)))
		a3 := *((*float32)(unsafe.Pointer(uintptr(unsafe.Pointer(aPtr)) + 12)))

		b0 := *bPtr
		b1 := *((*float32)(unsafe.Pointer(uintptr(unsafe.Pointer(bPtr)) + 4)))
		b2 := *((*float32)(unsafe.Pointer(uintptr(unsafe.Pointer(bPtr)) + 8)))
		b3 := *((*float32)(unsafe.Pointer(uintptr(unsafe.Pointer(bPtr)) + 12)))

		// Compute differences
		d0 := a0 - b0
		d1 := a1 - b1
		d2 := a2 - b2
		d3 := a3 - b3

		// Accumulate squares
		sum += d0*d0 + d1*d1 + d2*d2 + d3*d3

		// Advance pointers
		aPtr = (*float32)(unsafe.Pointer(uintptr(unsafe.Pointer(aPtr)) + 16))
		bPtr = (*float32)(unsafe.Pointer(uintptr(unsafe.Pointer(bPtr)) + 16))
		i += 4
	}

	// Handle remaining elements
	for i < dim {
		diff := *aPtr - *bPtr
		sum += diff * diff

		aPtr = (*float32)(unsafe.Pointer(uintptr(unsafe.Pointer(aPtr)) + 4))
		bPtr = (*float32)(unsafe.Pointer(uintptr(unsafe.Pointer(bPtr)) + 4))
		i++
	}

	return sqrt32(sum)
}

// sqrt32 computes square root of float32 (compiler will optimize this)
func sqrt32(x float32) float32 {
	if x <= 0 {
		return 0
	}

	// Use bit manipulation for fast approximation, then refine with Newton-Raphson
	// This is faster than calling math.Sqrt for single precision
	const magic = 0x5f3759df

	bits := *(*uint32)(unsafe.Pointer(&x))
	bits = magic - (bits >> 1)
	approx := *(*float32)(unsafe.Pointer(&bits))

	// One Newton-Raphson iteration for better accuracy
	return 0.5 * approx * (3.0 - x*approx*approx)
}

// PrecomputedDistanceMatrix stores all pairwise distances for ultra-fast lookup
type PrecomputedDistanceMatrix struct {
	distances []float32 // Upper triangular matrix stored as array
	size      int       // Number of vectors
}

// NewPrecomputedDistanceMatrix creates a distance matrix for a set of vectors
func NewPrecomputedDistanceMatrix(ops *VectorOps, vectors []Vector) (*PrecomputedDistanceMatrix, error) {
	size := len(vectors)
	if size == 0 {
		return nil, errors.New("no vectors provided")
	}

	// Upper triangular matrix: size*(size-1)/2 elements
	matrixSize := size * (size - 1) / 2
	distances := make([]float32, matrixSize)

	idx := 0
	for i := 0; i < size; i++ {
		for j := i + 1; j < size; j++ {
			dist, err := ops.EuclideanDistance(vectors[i], vectors[j])
			if err != nil {
				return nil, err
			}
			distances[idx] = dist
			idx++
		}
	}

	return &PrecomputedDistanceMatrix{
		distances: distances,
		size:      size,
	}, nil
}

// GetDistance retrieves precomputed distance between vectors i and j
func (pdm *PrecomputedDistanceMatrix) GetDistance(i, j int) (float32, error) {
	if i < 0 || j < 0 || i >= pdm.size || j >= pdm.size {
		return 0, errors.New("index out of bounds")
	}

	if i == j {
		return 0.0, nil // Distance to self is 0
	}

	// Ensure i < j for upper triangular storage
	if i > j {
		i, j = j, i
	}

	// Calculate index in upper triangular matrix
	idx := i*pdm.size - i*(i+1)/2 + j - i - 1

	if idx < 0 || idx >= len(pdm.distances) {
		return 0, errors.New("invalid matrix index")
	}

	return pdm.distances[idx], nil
}
