// Package vector provides high-performance vector operations optimized for similarity search.
// This package forms the foundation of Urjja's performance advantage over C++ solutions
// by leveraging Go's assembly capabilities and avoiding cgo overhead.
package vector

import (
	"fmt"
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
	useNEON   bool // ARM64 NEON support
}

// NewVectorOps creates a new VectorOps instance with CPU capability detection.
func NewVectorOps() *VectorOps {
	return &VectorOps{
		useAVX2:   hasAVX2(),
		useAVX512: hasAVX512(),
		useNEON:   hasNEON(),
	}
}

// EuclideanDistance computes the Euclidean (L2) distance between two vectors.
// This is the most commonly used distance metric in vector search.
// Returns an error if vectors have different dimensions.
func (vo *VectorOps) EuclideanDistance(a, b Vector) (float32, error) {
	if len(a) != len(b) {
		return 0, fmt.Errorf("dimension mismatch: %d vs %d", len(a), len(b))
	}

	if len(a) == 0 {
		return 0, fmt.Errorf("cannot compute distance for empty vectors")
	}

	// Use SIMD optimized version if available
	if vo.useAVX2 && len(a) >= 8 {
		return euclideanDistanceAVX2(a, b), nil
	}
	if vo.useNEON && len(a) >= 4 {
		return euclideanDistanceAVX2(a, b), nil // ARM64 uses AVX2 function name for compatibility
	}

	// Fallback to pure Go implementation
	return euclideanDistancePure(a, b), nil
}

// CosineDistance computes the cosine distance between two vectors.
// Cosine distance = 1 - cosine similarity
// Returns an error if vectors have different dimensions.
func (vo *VectorOps) CosineDistance(a, b Vector) (float32, error) {
	if len(a) != len(b) {
		return 0, fmt.Errorf("dimension mismatch: %d vs %d", len(a), len(b))
	}

	if len(a) == 0 {
		return 0, fmt.Errorf("cannot compute distance for empty vectors")
	}

	if vo.useAVX2 && len(a) >= 8 {
		return cosineDistanceAVX2(a, b), nil
	}
	if vo.useNEON && len(a) >= 4 {
		return cosineDistanceAVX2(a, b), nil
	}

	return cosineDistancePure(a, b), nil
}

// DotProduct computes the dot product of two vectors.
// Used for both dot product distance and as a component of cosine similarity.
// Returns an error if vectors have different dimensions.
func (vo *VectorOps) DotProduct(a, b Vector) (float32, error) {
	if len(a) != len(b) {
		return 0, fmt.Errorf("dimension mismatch: %d vs %d", len(a), len(b))
	}

	if len(a) == 0 {
		return 0, fmt.Errorf("cannot compute dot product for empty vectors")
	}

	if vo.useAVX2 && len(a) >= 8 {
		return dotProductAVX2(a, b), nil
	}
	if vo.useNEON && len(a) >= 4 {
		return dotProductAVX2(a, b), nil
	}

	return dotProductPure(a, b), nil
}

// Normalize normalizes a vector to unit length (L2 norm = 1).
// This is essential for cosine similarity calculations.
// Returns an error if the vector is empty or has zero norm.
func (vo *VectorOps) Normalize(v Vector) error {
	if len(v) == 0 {
		return fmt.Errorf("cannot normalize empty vector")
	}

	if vo.useAVX2 && len(v) >= 8 {
		normalizeAVX2(v)
		return nil
	}
	if vo.useNEON && len(v) >= 4 {
		normalizeAVX2(v)
		return nil
	}

	return normalizePure(v)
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

func normalizePure(v Vector) error {
	var norm float32
	for i := 0; i < len(v); i++ {
		norm += v[i] * v[i]
	}

	if norm == 0 {
		return fmt.Errorf("cannot normalize zero vector")
	}

	norm = float32(math.Sqrt(float64(norm)))
	for i := 0; i < len(v); i++ {
		v[i] /= norm
	}
	return nil
}

// BatchDistance computes distances from a query vector to multiple vectors efficiently.
// This is a key operation for k-NN search and is heavily optimized.
// Returns an error if any vector has incompatible dimensions.
func (vo *VectorOps) BatchDistance(query Vector, vectors []Vector, metric Distance) ([]float32, error) {
	results := make([]float32, len(vectors))

	switch metric {
	case EuclideanDistance:
		for i, vec := range vectors {
			dist, err := vo.EuclideanDistance(query, vec)
			if err != nil {
				return nil, fmt.Errorf("euclidean distance calculation failed for vector %d: %w", i, err)
			}
			results[i] = dist
		}
	case CosineDistance:
		for i, vec := range vectors {
			dist, err := vo.CosineDistance(query, vec)
			if err != nil {
				return nil, fmt.Errorf("cosine distance calculation failed for vector %d: %w", i, err)
			}
			results[i] = dist
		}
	case DotProductDistance:
		for i, vec := range vectors {
			dot, err := vo.DotProduct(query, vec)
			if err != nil {
				return nil, fmt.Errorf("dot product calculation failed for vector %d: %w", i, err)
			}
			results[i] = -dot // Negative for minimum distance = maximum similarity
		}
	default:
		return nil, fmt.Errorf("unsupported distance metric: %v", metric)
	}

	return results, nil
}

// CPU capability detection and SIMD functions are implemented
// in architecture-specific files (vector_amd64.go, vector_fallback.go)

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
// WARNING: The returned vector shares memory with the input byte slice.
// Ensure the byte slice remains valid for the lifetime of the vector.
// Returns an error for invalid inputs.
func VectorFromBytes(data []byte, dimension int) (Vector, error) {
	if dimension < 0 {
		return nil, fmt.Errorf("dimension cannot be negative: %d", dimension)
	}

	if dimension == 0 {
		return Vector{}, nil // Empty vector is valid
	}

	expectedLen := dimension * 4
	if len(data) != expectedLen {
		return nil, fmt.Errorf("invalid byte slice length: got %d bytes, expected %d bytes for %d dimensions",
			len(data), expectedLen, dimension)
	}

	// Use unsafe.Slice for safer slice header creation (Go 1.17+)
	// This is still unsafe but follows Go's recommended pattern
	return unsafe.Slice((*float32)(unsafe.Pointer(&data[0])), dimension), nil
}
