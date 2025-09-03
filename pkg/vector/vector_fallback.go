//go:build !amd64 && !arm64
// +build !amd64,!arm64

package vector

// Fallback implementations for non-amd64 architectures

func hasAVX2() bool {
	return false
}

func hasAVX512() bool {
	return false
}

func hasNEON() bool {
	return false  // Only true on ARM64
}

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
