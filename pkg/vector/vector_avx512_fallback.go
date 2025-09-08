//go:build amd64
// +build amd64

package vector

// Fallback implementations for AVX-512 functions when AVX-512 is not available
// These redirect to AVX2 implementations for compatibility

func euclideanDistanceAVX512(a, b Vector) float32 {
	return euclideanDistanceAVX2(a, b)
}

func cosineDistanceAVX512(a, b Vector) float32 {
	return cosineDistanceAVX2(a, b)
}

func dotProductAVX512(a, b Vector) float32 {
	return dotProductAVX2(a, b)
}

func normalizeAVX512(v Vector) {
	normalizeAVX2(v)
}
