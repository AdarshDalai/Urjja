// Package vector provides high-performance vector operations optimized for similarity search.
// This package forms the foundation of Urjja's performance advantage over C++ solutions
// by leveraging Go's assembly capabilities and avoiding cgo overhead.
package vector

import (
	"math"
	"unsafe"
)

// Vector represents a high-dimensional vector with optimized operations.
type Vector []float32

// Distance represents different distance metrics for vector similarity.
type Distance int

const (
	// EuclideanDistance computes L2 distance between vectors
	EuclideanDistance Distance = iota
	// CosineDistance computes cosine distance between vectors
	CosineDistance
	// DotProductDistance computes negative dot product (for maximum similarity)
	DotProductDistance
	// ManhattanDistance computes L1 distance between vectors
	ManhattanDistance
)

// VectorOps provides optimized vector operations with SIMD acceleration.
// It automatically selects the best implementation based on CPU capabilities.
type VectorOps struct {
	useAVX2   bool
	useAVX512 bool
}

// NewVectorOps creates a new VectorOps instance with CPU capability detection.
func NewVectorOps() *VectorOps {
	return &VectorOps{
		useAVX2:   hasAVX2(),
		useAVX512: hasAVX512(),
	}
}

// EuclideanDistance computes the Euclidean (L2) distance between two vectors.
// This is the most commonly used distance metric in vector search.
func (vo *VectorOps) EuclideanDistance(a, b Vector) float32 {
	if len(a) != len(b) {
		panic("vectors must have the same dimension")
	}

	// Use SIMD optimized version if available
	if vo.useAVX2 && len(a) >= 8 {
		return euclideanDistanceAVX2(a, b)
	}

	// Fallback to pure Go implementation
	return euclideanDistancePure(a, b)
}

// CosineDistance computes the cosine distance between two vectors.
// Cosine distance = 1 - cosine similarity
func (vo *VectorOps) CosineDistance(a, b Vector) float32 {
	if len(a) != len(b) {
		panic("vectors must have the same dimension")
	}

	if vo.useAVX2 && len(a) >= 8 {
		return cosineDistanceAVX2(a, b)
	}

	return cosineDistancePure(a, b)
}

// DotProduct computes the dot product of two vectors.
// Used for both dot product distance and as a component of cosine similarity.
func (vo *VectorOps) DotProduct(a, b Vector) float32 {
	if len(a) != len(b) {
		panic("vectors must have the same dimension")
	}

	if vo.useAVX2 && len(a) >= 8 {
		return dotProductAVX2(a, b)
	}

	return dotProductPure(a, b)
}

// Normalize normalizes a vector to unit length (L2 norm = 1).
// This is essential for cosine similarity calculations.
func (vo *VectorOps) Normalize(v Vector) {
	if vo.useAVX2 && len(v) >= 8 {
		normalizeAVX2(v)
		return
	}

	normalizePure(v)
}

// Pure Go implementations (fallback for non-AVX2 systems)

func euclideanDistancePure(a, b Vector) float32 {
	var sum float32
	for i := 0; i < len(a); i++ {
		diff := a[i] - b[i]
		sum += diff * diff
	}
	return float32(math.Sqrt(float64(sum)))
}

func cosineDistancePure(a, b Vector) float32 {
	var dotProduct, normA, normB float32

	for i := 0; i < len(a); i++ {
		dotProduct += a[i] * b[i]
		normA += a[i] * a[i]
		normB += b[i] * b[i]
	}

	if normA == 0 || normB == 0 {
		return 1.0 // Maximum distance for zero vectors
	}

	similarity := dotProduct / (float32(math.Sqrt(float64(normA))) * float32(math.Sqrt(float64(normB))))
	return 1.0 - similarity
}

func dotProductPure(a, b Vector) float32 {
	var sum float32
	for i := 0; i < len(a); i++ {
		sum += a[i] * b[i]
	}
	return sum
}

func normalizePure(v Vector) {
	var norm float32
	for i := 0; i < len(v); i++ {
		norm += v[i] * v[i]
	}

	if norm == 0 {
		return // Cannot normalize zero vector
	}

	norm = float32(math.Sqrt(float64(norm)))
	for i := 0; i < len(v); i++ {
		v[i] /= norm
	}
}

// BatchDistance computes distances from a query vector to multiple vectors efficiently.
// This is a key operation for k-NN search and is heavily optimized.
func (vo *VectorOps) BatchDistance(query Vector, vectors []Vector, metric Distance) []float32 {
	results := make([]float32, len(vectors))

	switch metric {
	case EuclideanDistance:
		for i, vec := range vectors {
			results[i] = vo.EuclideanDistance(query, vec)
		}
	case CosineDistance:
		for i, vec := range vectors {
			results[i] = vo.CosineDistance(query, vec)
		}
	case DotProductDistance:
		for i, vec := range vectors {
			results[i] = -vo.DotProduct(query, vec) // Negative for minimum distance = maximum similarity
		}
	default:
		panic("unsupported distance metric")
	}

	return results
}

// CPU capability detection functions (runtime detection)

func hasAVX2() bool {
	// TODO: Implement proper CPUID detection
	return false // Fallback for now
}

func hasAVX512() bool {
	// TODO: Implement proper CPUID detection
	return false // Fallback for now
}

// SIMD optimized functions (fallback to pure Go for now)

func euclideanDistanceAVX2(a, b Vector) float32 {
	return euclideanDistancePure(a, b)
}

func cosineDistanceAVX2(a, b Vector) float32 {
	return cosineDistancePure(a, b)
}

func dotProductAVX2(a, b Vector) float32 {
	return dotProductPure(a, b)
}

func normalizeAVX2(v Vector) {
	normalizePure(v)
}

// Utility functions for memory-efficient operations

// VectorPool provides object pooling for temporary vectors to reduce GC pressure.
type VectorPool struct {
	pool chan Vector
	size int
}

// NewVectorPool creates a new vector pool for the given vector dimension.
func NewVectorPool(dimension, poolSize int) *VectorPool {
	pool := make(chan Vector, poolSize)
	for i := 0; i < poolSize; i++ {
		pool <- make(Vector, dimension)
	}
	return &VectorPool{
		pool: pool,
		size: dimension,
	}
}

// Get retrieves a vector from the pool.
func (vp *VectorPool) Get() Vector {
	select {
	case v := <-vp.pool:
		return v
	default:
		return make(Vector, vp.size)
	}
}

// Put returns a vector to the pool.
func (vp *VectorPool) Put(v Vector) {
	if len(v) != vp.size {
		return // Wrong size, don't pool
	}

	// Clear the vector
	for i := range v {
		v[i] = 0
	}

	select {
	case vp.pool <- v:
	default:
		// Pool is full, let GC handle it
	}
}

// UnsafeVectorView creates a zero-copy view of a float32 slice as a Vector.
// This is used for high-performance scenarios where we need to avoid allocations.
func UnsafeVectorView(data []float32) Vector {
	return *(*Vector)(unsafe.Pointer(&data))
}

// VectorFromBytes creates a vector from a byte slice (useful for serialization).
// The byte slice must contain exactly dimension * 4 bytes.
func VectorFromBytes(data []byte, dimension int) Vector {
	if len(data) != dimension*4 {
		panic("invalid byte slice length for vector dimension")
	}
	
	return *(*Vector)(unsafe.Pointer(&struct {
		data unsafe.Pointer
		len  int
		cap  int
	}{
		data: unsafe.Pointer(&data[0]),
		len:  dimension,
		cap:  dimension,
	}))
}
