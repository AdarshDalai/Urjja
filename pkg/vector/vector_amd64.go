//go:build amd64
// +build amd64

package vector

// Assembly function declarations - implemented in vector_amd64.s

// CPU capability detection
func hasAVX2() bool
func hasAVX512() bool

func hasNEON() bool {
	return false // NEON is ARM64 specific
}

// SIMD optimized vector operations
func euclideanDistanceAVX2(a, b Vector) float32
func cosineDistanceAVX2(a, b Vector) float32
func dotProductAVX2(a, b Vector) float32
func normalizeAVX2(v Vector)

// AVX-512 implementations for maximum performance
func euclideanDistanceAVX512(a, b Vector) float32
func cosineDistanceAVX512(a, b Vector) float32
func dotProductAVX512(a, b Vector) float32
func normalizeAVX512(v Vector)

// Batch operations for improved throughput
func batchEuclideanDistanceAVX2(query Vector, vectors []Vector, results []float32)
func batchEuclideanDistanceAVX512(query Vector, vectors []Vector, results []float32)

// Advanced memory-optimized operations
func euclideanDistanceAVX2Prefetch(a, b Vector) float32
func dotProductAVX2Unrolled(a, b Vector) float32
