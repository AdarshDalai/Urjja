//go:build amd64
// +build amd64

package vector

// Assembly function declarations - implemented in vector_amd64.s

// CPU capability detection
func hasAVX2() bool
func hasAVX512() bool

func hasNEON() bool {
	return false  // NEON is ARM64 specific
}

// SIMD optimized vector operations  
func euclideanDistanceAVX2(a, b Vector) float32
func cosineDistanceAVX2(a, b Vector) float32
func dotProductAVX2(a, b Vector) float32
func normalizeAVX2(v Vector)
