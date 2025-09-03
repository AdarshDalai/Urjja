//go:build !amd64 || !cgo
// +build !amd64 !cgo

package vector

// Fallback implementations for non-amd64 architectures

func hasAVX2() bool {
	return false
}

func hasAVX512() bool {
	return false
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
