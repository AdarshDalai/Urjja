//go:build arm64
// +build arm64

package vector

import "math"

// ARM64 NEON implementations

// CPU capability detection for ARM64
func hasAVX2() bool {
	return false // AVX2 is x86_64 specific
}

func hasAVX512() bool {
	return false // AVX512 is x86_64 specific
}

// hasNEON checks if CPU supports NEON instructions (always true on arm64)
func hasNEON() bool {
	return true // All ARM64 processors support NEON
}

// ARM64 NEON assembly function declarations (stubs for now)
func euclideanDistanceNEON(a, b Vector) float32
func dotProductNEON(a, b Vector) float32
func normalizeNEON(v Vector)

// NEON-optimized implementations - fallback to Go for now
func euclideanDistanceAVX2(a, b Vector) float32 {
	// TODO: Use NEON assembly once properly implemented
	// For now, use optimized Go implementation
	return euclideanDistanceOptimized(a, b)
}

func cosineDistanceAVX2(a, b Vector) float32 {
	return cosineDistanceOptimized(a, b)
}

func dotProductAVX2(a, b Vector) float32 {
	// TODO: Use NEON assembly once properly implemented
	return dotProductOptimized(a, b)
}

func normalizeAVX2(v Vector) {
	// TODO: Use NEON assembly once properly implemented
	normalizeOptimized(v)
}

// Optimized implementations that help the Go compiler generate better code
func euclideanDistanceOptimized(a, b Vector) float32 {
	// Note: dimension checking is done at the caller level
	var sum float32 = 0
	n := len(a)

	// Process in chunks of 4 to help vectorization
	i := 0
	for i <= n-4 {
		d0 := a[i] - b[i]
		d1 := a[i+1] - b[i+1]
		d2 := a[i+2] - b[i+2]
		d3 := a[i+3] - b[i+3]

		sum += d0*d0 + d1*d1 + d2*d2 + d3*d3
		i += 4
	}

	// Handle remaining elements
	for i < n {
		diff := a[i] - b[i]
		sum += diff * diff
		i++
	}

	return float32(math.Sqrt(float64(sum)))
}

func dotProductOptimized(a, b Vector) float32 {
	// Note: dimension checking is done at the caller level
	var sum float32 = 0
	n := len(a)

	// Process in chunks of 4
	i := 0
	for i <= n-4 {
		sum += a[i]*b[i] + a[i+1]*b[i+1] + a[i+2]*b[i+2] + a[i+3]*b[i+3]
		i += 4
	}

	// Handle remaining elements
	for i < n {
		sum += a[i] * b[i]
		i++
	}

	return sum
}

func cosineDistanceOptimized(a, b Vector) float32 {
	// Note: dimension checking is done at the caller level
	var dotProd, normA, normB float32 = 0, 0, 0
	n := len(a)

	// Process in chunks of 4
	i := 0
	for i <= n-4 {
		dotProd += a[i]*b[i] + a[i+1]*b[i+1] + a[i+2]*b[i+2] + a[i+3]*b[i+3]
		normA += a[i]*a[i] + a[i+1]*a[i+1] + a[i+2]*a[i+2] + a[i+3]*a[i+3]
		normB += b[i]*b[i] + b[i+1]*b[i+1] + b[i+2]*b[i+2] + b[i+3]*b[i+3]
		i += 4
	}

	// Handle remaining elements
	for i < n {
		dotProd += a[i] * b[i]
		normA += a[i] * a[i]
		normB += b[i] * b[i]
		i++
	}

	if normA == 0 || normB == 0 {
		return 1.0
	}

	similarity := dotProd / (float32(math.Sqrt(float64(normA))) * float32(math.Sqrt(float64(normB))))
	return 1.0 - similarity
}

func normalizeOptimized(v Vector) {
	var norm float32 = 0
	n := len(v)

	// First pass: compute norm squared in chunks of 4
	i := 0
	for i <= n-4 {
		norm += v[i]*v[i] + v[i+1]*v[i+1] + v[i+2]*v[i+2] + v[i+3]*v[i+3]
		i += 4
	}

	// Handle remaining elements
	for i < n {
		norm += v[i] * v[i]
		i++
	}

	if norm == 0 {
		return
	}

	invNorm := 1.0 / float32(math.Sqrt(float64(norm)))

	// Second pass: normalize in chunks of 4
	i = 0
	for i <= n-4 {
		v[i] *= invNorm
		v[i+1] *= invNorm
		v[i+2] *= invNorm
		v[i+3] *= invNorm
		i += 4
	}

	// Handle remaining elements
	for i < n {
		v[i] *= invNorm
		i++
	}
}
