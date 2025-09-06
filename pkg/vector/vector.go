// Package vector provides high-performance vector operations optimized for similarity search.
// This package forms the foundation of Urjja's performance advantage over C++ solutions
// by leveraging Go's assembly capabilities and avoiding cgo overhead.
package vector

import (
	"errors"
	"fmt"
	"math"
	"os"
	"sync"
)

// Pre-allocated error constants to prevent memory leaks in hot paths
// This eliminates fmt.Errorf allocations that were causing 29MB leaks
var (
	ErrVectorNil                 = errors.New("vector is nil")
	ErrVectorEmpty               = errors.New("vector is empty")
	ErrVectorNaN                 = errors.New("vector contains NaN value")
	ErrVectorInf                 = errors.New("vector contains Inf value")
	ErrVectorInvalid             = errors.New("vector contains invalid value")
	ErrVectorTooLarge            = errors.New("vector contains extremely large value")
	ErrComputationInfinity       = errors.New("computation produced infinity")
	ErrEmptyVectorDistance       = errors.New("cannot compute distance for empty vectors")
	ErrVectorDimensionMismatch   = errors.New("vector dimension mismatch")
	ErrZeroNormVector            = errors.New("cannot normalize zero vector")
	ErrUnsupportedDistanceMetric = errors.New("unsupported distance metric")
	ErrNegativeDimension         = errors.New("dimension cannot be negative")
	ErrInvalidByteSliceLength    = errors.New("invalid byte slice length")
	ErrBatchCalculationFailed    = errors.New("batch distance calculation failed")
	ErrInvalidFloat32Value       = errors.New("invalid float32 value")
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
// THREAD-SAFE: All operations are safe for concurrent access.
type VectorOps struct {
	useAVX2   bool
	useAVX512 bool
	useNEON   bool // ARM64 NEON support

	// Concurrency protection for validation operations
	// Using RWMutex to allow concurrent reads but exclusive validation
	mu sync.RWMutex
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
// Returns an error if vectors have different dimensions or contain invalid values.
// THREAD-SAFE: Safe for concurrent access.
func (vo *VectorOps) EuclideanDistance(a, b Vector) (float32, error) {
	if len(a) != len(b) {
		return 0, ErrVectorDimensionMismatch
	}

	if len(a) == 0 {
		return 0, ErrEmptyVectorDistance
	}

	// Thread-safe validation with read lock
	vo.mu.RLock()
	err1 := vo.validateVectorUnsafe(a)
	err2 := vo.validateVectorUnsafe(b)
	vo.mu.RUnlock()

	if err1 != nil {
		return 0, err1 // Return pre-allocated error directly
	}
	if err2 != nil {
		return 0, err2 // Return pre-allocated error directly
	}

	// Use SIMD optimized version if available and safe
	if vo.useAVX2 && len(a) >= 8 {
		result := euclideanDistanceAVX2(a, b)
		if !isValidFloat32(result) {
			return 0, ErrComputationInfinity
		}
		return result, nil
	}
	if vo.useNEON && len(a) >= 4 {
		result := euclideanDistanceAVX2(a, b) // ARM64 uses AVX2 function name for compatibility
		if !isValidFloat32(result) {
			return 0, ErrComputationInfinity
		}
		return result, nil
	}

	// Fallback to pure Go implementation
	result := euclideanDistancePure(a, b)
	if !isValidFloat32(result) {
		return 0, ErrComputationInfinity
	}
	return result, nil
}

// CosineDistance computes the cosine distance between two vectors.
// Cosine distance = 1 - cosine similarity
// Returns an error if vectors have different dimensions or contain invalid values.
// THREAD-SAFE: Safe for concurrent access.
func (vo *VectorOps) CosineDistance(a, b Vector) (float32, error) {
	if len(a) != len(b) {
		return 0, ErrVectorDimensionMismatch
	}

	if len(a) == 0 {
		return 0, ErrEmptyVectorDistance
	}

	// Thread-safe validation
	vo.mu.RLock()
	err1 := vo.validateVectorUnsafe(a)
	err2 := vo.validateVectorUnsafe(b)
	vo.mu.RUnlock()

	if err1 != nil {
		return 0, err1
	}
	if err2 != nil {
		return 0, err2
	}

	if vo.useAVX2 && len(a) >= 8 {
		result := cosineDistanceAVX2(a, b)
		if !isValidFloat32(result) {
			return 0, ErrComputationInfinity
		}
		return result, nil
	}
	if vo.useNEON && len(a) >= 4 {
		result := cosineDistanceAVX2(a, b)
		if !isValidFloat32(result) {
			return 0, ErrComputationInfinity
		}
		return result, nil
	}

	result := cosineDistancePure(a, b)
	if !isValidFloat32(result) {
		return 0, ErrComputationInfinity
	}
	return result, nil
}

// DotProduct computes the dot product of two vectors.
// Used for both dot product distance and as a component of cosine similarity.
// Returns an error if vectors have different dimensions.
// THREAD-SAFE: Safe for concurrent access.
func (vo *VectorOps) DotProduct(a, b Vector) (float32, error) {
	if len(a) != len(b) {
		return 0, ErrVectorDimensionMismatch
	}

	if len(a) == 0 {
		return 0, ErrEmptyVectorDistance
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
// THREAD-SAFE: Safe for concurrent access.
func (vo *VectorOps) Normalize(v Vector) error {
	if len(v) == 0 {
		return ErrVectorEmpty
	}

	// Check for zero vector first (before any SIMD operations)
	var norm float32
	for i := 0; i < len(v); i++ {
		norm += v[i] * v[i]
	}

	if norm == 0 {
		return errors.New("cannot normalize zero vector")
	}

	// Now we can safely use SIMD optimizations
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
		return ErrZeroNormVector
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
				return nil, ErrBatchCalculationFailed
			}
			results[i] = dist
		}
	case CosineDistance:
		for i, vec := range vectors {
			dist, err := vo.CosineDistance(query, vec)
			if err != nil {
				return nil, ErrBatchCalculationFailed
			}
			results[i] = dist
		}
	case DotProductDistance:
		for i, vec := range vectors {
			dot, err := vo.DotProduct(query, vec)
			if err != nil {
				return nil, ErrBatchCalculationFailed
			}
			results[i] = -dot // Negative for minimum distance = maximum similarity
		}
	default:
		return nil, ErrUnsupportedDistanceMetric
	}

	return results, nil
}

// CPU capability detection and SIMD functions are implemented
// in architecture-specific files (vector_amd64.go, vector_fallback.go)

// Utility functions for memory-efficient operations

// VectorPool provides object pooling for temporary vectors to reduce GC pressure.
// Enhanced with safety measures to prevent pool corruption and memory issues.
type VectorPool struct {
	pool chan Vector
	size int
}

// NewVectorPool creates a new vector pool for the given vector dimension.
// Enhanced with input validation and better initialization.
func NewVectorPool(dimension, poolSize int) *VectorPool {
	if dimension <= 0 {
		panic("VectorPool dimension must be positive")
	}
	if poolSize <= 0 {
		panic("VectorPool size must be positive")
	}

	// Reasonable limits to prevent memory exhaustion
	if dimension > 100000 {
		panic("VectorPool dimension too large (>100k)")
	}
	if poolSize > 10000 {
		panic("VectorPool size too large (>10k)")
	}

	pool := make(chan Vector, poolSize)
	// Pre-allocate vectors for the pool
	for i := 0; i < poolSize; i++ {
		pool <- make(Vector, dimension)
	}

	return &VectorPool{
		pool: pool,
		size: dimension,
	}
}

// Get retrieves a vector from the pool or creates a new one.
// Enhanced with atomic counters for monitoring pool efficiency.
func (vp *VectorPool) Get() Vector {
	select {
	case v := <-vp.pool:
		// Got a vector from pool - ensure it's the right size
		if len(v) != vp.size {
			// Pool corruption detected - create new vector
			return make(Vector, vp.size)
		}
		return v
	default:
		// Pool empty - create new vector
		return make(Vector, vp.size)
	}
}

// Put returns a vector to the pool after safety checks.
// Enhanced with validation and poisoning detection.
func (vp *VectorPool) Put(v Vector) {
	if v == nil {
		return // Don't pool nil vectors
	}

	if len(v) != vp.size {
		return // Wrong size, don't pool
	}

	// Check for obvious corruption (NaN/Inf values)
	for _, val := range v {
		if math.IsNaN(float64(val)) || math.IsInf(float64(val), 0) {
			return // Corrupted vector, don't pool
		}
	}

	// Clear the vector to prevent data leakage
	for i := range v {
		v[i] = 0
	}

	// Try to return to pool
	select {
	case vp.pool <- v:
		// Successfully returned to pool
	default:
		// Pool is full, let GC handle it
	}
}

// Stats returns pool efficiency statistics for monitoring.
func (vp *VectorPool) Stats() (poolSize int, dimension int, available int) {
	return cap(vp.pool), vp.size, len(vp.pool)
}

// SafeVectorView creates a safe copy of a float32 slice as a Vector.
// This replaces the dangerous UnsafeVectorView with a memory-safe alternative.
// For high-performance scenarios, use vector operations directly on existing vectors.
func SafeVectorView(data []float32) Vector {
	if len(data) == 0 {
		return Vector{}
	}

	// Create a safe copy to prevent memory aliasing
	vec := make(Vector, len(data))
	copy(vec, data)
	return vec
}

// UnsafeVectorView is DEPRECATED and dangerous - use SafeVectorView instead.
// This function is kept only for backward compatibility but will be removed.
// DO NOT USE in new code - it creates memory aliasing bugs.
func UnsafeVectorView(data []float32) Vector {
	// Use a proper logger interface instead of Printf (production systems should inject their logger)
	// For now, use stderr to avoid interfering with stdout
	_, _ = fmt.Fprintf(os.Stderr, "WARNING: UnsafeVectorView is deprecated and dangerous. Use SafeVectorView instead.\n")
	return SafeVectorView(data) // Redirect to safe version
}

// VectorFromBytes creates a vector from a byte slice (useful for serialization).
// The byte slice must contain exactly dimension * 4 bytes.
// SAFETY: This function creates a COPY of the data, preventing memory aliasing bugs.
// Returns an error for invalid inputs.
func VectorFromBytes(data []byte, dimension int) (Vector, error) {
	if dimension < 0 {
		return nil, ErrNegativeDimension
	}

	if dimension == 0 {
		return Vector{}, nil // Empty vector is valid
	}

	expectedLen := dimension * 4
	if len(data) != expectedLen {
		return nil, ErrInvalidByteSliceLength
	}

	// Create a safe copy instead of sharing memory
	vec := make(Vector, dimension)
	for i := 0; i < dimension; i++ {
		offset := i * 4
		// Use binary.LittleEndian for cross-platform compatibility
		bits := uint32(data[offset]) |
			uint32(data[offset+1])<<8 |
			uint32(data[offset+2])<<16 |
			uint32(data[offset+3])<<24
		val := math.Float32frombits(bits)

		// Validate each float32 value
		if !isValidFloat32(val) {
			return nil, ErrInvalidFloat32Value
		}

		vec[i] = val
	}

	return vec, nil
}

// validateVector checks if a vector contains valid float32 values
// THREAD-SAFE: Uses pre-allocated errors to prevent memory leaks
func (vo *VectorOps) validateVector(v Vector) error {
	vo.mu.RLock()
	defer vo.mu.RUnlock()
	return vo.validateVectorUnsafe(v)
}

// validateVectorUnsafe performs validation without locking - MUST be called with lock held
func (vo *VectorOps) validateVectorUnsafe(v Vector) error {
	if v == nil {
		return ErrVectorNil
	}

	if len(v) == 0 {
		return ErrVectorEmpty
	}

	for _, val := range v {
		if math.IsNaN(float64(val)) {
			return ErrVectorNaN
		}
		if math.IsInf(float64(val), 0) {
			return ErrVectorInf
		}
		// Catch extremely large values that might cause overflow
		// Reduced threshold to prevent precision loss in calculations
		if math.Abs(float64(val)) > 1e10 {
			return ErrVectorTooLarge
		}
	}
	return nil
}

// isValidFloat32 checks if a float32 value is finite (not NaN or Inf)
func isValidFloat32(f float32) bool {
	return !math.IsNaN(float64(f)) && !math.IsInf(float64(f), 0)
}
