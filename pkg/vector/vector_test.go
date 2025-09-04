package vector

import (
	"math"
	"testing"
)

const epsilon = 1e-6

func TestVectorOpsCreation(t *testing.T) {
	ops := NewVectorOps()
	if ops == nil {
		t.Fatal("NewVectorOps returned nil")
	}

	t.Logf("CPU Features - AVX2: %v, AVX512: %v, NEON: %v", ops.useAVX2, ops.useAVX512, ops.useNEON)
}

func TestEuclideanDistance(t *testing.T) {
	ops := NewVectorOps()

	testCases := []struct {
		name     string
		a, b     Vector
		expected float32
	}{
		{
			name:     "identical vectors",
			a:        Vector{1, 2, 3},
			b:        Vector{1, 2, 3},
			expected: 0,
		},
		{
			name:     "orthogonal vectors",
			a:        Vector{1, 0},
			b:        Vector{0, 1},
			expected: float32(math.Sqrt(2)),
		},
		{
			name:     "simple case",
			a:        Vector{0, 0},
			b:        Vector{3, 4},
			expected: 5,
		},
		{
			name:     "negative values",
			a:        Vector{-1, -2},
			b:        Vector{1, 2},
			expected: float32(math.Sqrt(20)),
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			result, err := ops.EuclideanDistance(tc.a, tc.b)
			if err != nil {
				t.Fatalf("EuclideanDistance failed: %v", err)
			}
			if math.Abs(float64(result-tc.expected)) > epsilon {
				t.Errorf("Expected %f, got %f", tc.expected, result)
			}

			// Test that pure Go implementation gives same result
			purResult := euclideanDistancePure(tc.a, tc.b)
			if math.Abs(float64(result-purResult)) > epsilon {
				t.Errorf("SIMD result %f differs from pure Go result %f", result, purResult)
			}
		})
	}
}

func TestCosineDistance(t *testing.T) {
	ops := NewVectorOps()

	testCases := []struct {
		name     string
		a, b     Vector
		expected float32
	}{
		{
			name:     "identical vectors",
			a:        Vector{1, 2, 3},
			b:        Vector{1, 2, 3},
			expected: 0, // cosine distance = 1 - cosine similarity = 1 - 1 = 0
		},
		{
			name:     "orthogonal vectors",
			a:        Vector{1, 0},
			b:        Vector{0, 1},
			expected: 1, // cosine similarity = 0, distance = 1
		},
		{
			name:     "opposite vectors",
			a:        Vector{1, 1},
			b:        Vector{-1, -1},
			expected: 2, // cosine similarity = -1, distance = 1 - (-1) = 2
		},
		{
			name:     "scaled identical vectors",
			a:        Vector{1, 2},
			b:        Vector{2, 4},
			expected: 0, // Same direction, cosine similarity = 1
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			result, err := ops.CosineDistance(tc.a, tc.b)
			if err != nil {
				t.Fatalf("CosineDistance failed: %v", err)
			}
			if math.Abs(float64(result-tc.expected)) > epsilon {
				t.Errorf("Expected %f, got %f", tc.expected, result)
			}

			// Test that pure Go implementation gives same result
			pureResult := cosineDistancePure(tc.a, tc.b)
			if math.Abs(float64(result-pureResult)) > epsilon {
				t.Errorf("SIMD result %f differs from pure Go result %f", result, pureResult)
			}
		})
	}
}

func TestDotProduct(t *testing.T) {
	ops := NewVectorOps()

	testCases := []struct {
		name     string
		a, b     Vector
		expected float32
	}{
		{
			name:     "simple case",
			a:        Vector{1, 2, 3},
			b:        Vector{4, 5, 6},
			expected: 32, // 1*4 + 2*5 + 3*6 = 4 + 10 + 18 = 32
		},
		{
			name:     "orthogonal vectors",
			a:        Vector{1, 0},
			b:        Vector{0, 1},
			expected: 0,
		},
		{
			name:     "zero vector",
			a:        Vector{0, 0, 0},
			b:        Vector{1, 2, 3},
			expected: 0,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			result, err := ops.DotProduct(tc.a, tc.b)
			if err != nil {
				t.Fatalf("DotProduct failed: %v", err)
			}
			if math.Abs(float64(result-tc.expected)) > epsilon {
				t.Errorf("Expected %f, got %f", tc.expected, result)
			}

			// Test that pure Go implementation gives same result
			pureResult := dotProductPure(tc.a, tc.b)
			if math.Abs(float64(result-pureResult)) > epsilon {
				t.Errorf("SIMD result %f differs from pure Go result %f", result, pureResult)
			}
		})
	}
}

func TestNormalize(t *testing.T) {
	ops := NewVectorOps()

	testCases := []struct {
		name     string
		input    Vector
		expected Vector
	}{
		{
			name:     "unit vector",
			input:    Vector{1, 0, 0},
			expected: Vector{1, 0, 0},
		},
		{
			name:     "simple case",
			input:    Vector{3, 4},
			expected: Vector{0.6, 0.8}, // 3/5, 4/5
		},
		{
			name:     "equal components",
			input:    Vector{1, 1, 1},
			expected: Vector{1.0 / float32(math.Sqrt(3)), 1.0 / float32(math.Sqrt(3)), 1.0 / float32(math.Sqrt(3))},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			// Create copies for both SIMD and pure Go tests
			t.Run(tc.name, func(t *testing.T) {
				simdInput := make(Vector, len(tc.input))
				pureInput := make(Vector, len(tc.input))
				copy(simdInput, tc.input)
				copy(pureInput, tc.input)

				err := ops.Normalize(simdInput)
				if err != nil {
					t.Fatalf("Normalize failed: %v", err)
				}
				normalizePure(pureInput)

				// Check SIMD result
				for i, expected := range tc.expected {
					if math.Abs(float64(simdInput[i]-expected)) > epsilon {
						t.Errorf("SIMD: Element %d: expected %f, got %f", i, expected, simdInput[i])
					}
				}

				// Check that SIMD and pure Go give same results
				for i := range simdInput {
					if math.Abs(float64(simdInput[i]-pureInput[i])) > epsilon {
						t.Errorf("Element %d: SIMD result %f differs from pure Go result %f", i, simdInput[i], pureInput[i])
					}
				}

				// Check that the vector is actually normalized (L2 norm ≈ 1)
				norm, err := ops.DotProduct(simdInput, simdInput)
				if err != nil {
					t.Fatalf("DotProduct failed: %v", err)
				}
				expectedNorm := float32(1.0)
				if math.Abs(float64(norm-expectedNorm)) > epsilon {
					t.Errorf("Vector not properly normalized: L2 norm = %f, expected %f", norm, expectedNorm)
				}
			})
		})
	}
}

func TestZeroVectorNormalization(t *testing.T) {
	ops := NewVectorOps()

	zeroVector := Vector{0, 0, 0}
	originalZero := make(Vector, len(zeroVector))
	copy(originalZero, zeroVector)

	err := ops.Normalize(zeroVector)
	if err != nil {
		// Zero vector normalization may return an error, which is acceptable
		t.Logf("Normalize zero vector returned error (acceptable): %v", err)
		return
	}

	// Zero vector should remain zero after normalization
	for i, val := range zeroVector {
		if val != 0 {
			t.Errorf("Zero vector changed after normalization: element %d = %f", i, val)
		}
	}
}

func TestBatchDistance(t *testing.T) {
	ops := NewVectorOps()

	query := Vector{1, 0}
	vectors := []Vector{
		{1, 0},  // Same as query
		{0, 1},  // Orthogonal
		{-1, 0}, // Opposite
		{2, 0},  // Scaled same direction
	}

	euclideanResults, err := ops.BatchDistance(query, vectors, EuclideanDistance)
	if err != nil {
		t.Fatalf("BatchDistance (Euclidean) failed: %v", err)
	}
	cosineResults, err := ops.BatchDistance(query, vectors, CosineDistance)
	if err != nil {
		t.Fatalf("BatchDistance (Cosine) failed: %v", err)
	}
	dotResults, err := ops.BatchDistance(query, vectors, DotProductDistance)
	if err != nil {
		t.Fatalf("BatchDistance (Dot) failed: %v", err)
	}

	// Check expected results
	expectedEuclidean := []float32{0, float32(math.Sqrt(2)), 2, 1}
	expectedCosine := []float32{0, 1, 2, 0}
	expectedDot := []float32{-1, 0, 1, -2} // Negative dot product for distance

	for i, expected := range expectedEuclidean {
		if math.Abs(float64(euclideanResults[i]-expected)) > epsilon {
			t.Errorf("Euclidean[%d]: expected %f, got %f", i, expected, euclideanResults[i])
		}
	}

	for i, expected := range expectedCosine {
		if math.Abs(float64(cosineResults[i]-expected)) > epsilon {
			t.Errorf("Cosine[%d]: expected %f, got %f", i, expected, cosineResults[i])
		}
	}

	for i, expected := range expectedDot {
		if math.Abs(float64(dotResults[i]-expected)) > epsilon {
			t.Errorf("DotProduct[%d]: expected %f, got %f", i, expected, dotResults[i])
		}
	}
}

func TestVectorPool(t *testing.T) {
	dimension := 100
	poolSize := 5

	pool := NewVectorPool(dimension, poolSize)

	// Get vectors from pool
	vectors := make([]Vector, poolSize+2) // Get more than pool size
	for i := range vectors {
		vectors[i] = pool.Get()
		if len(vectors[i]) != dimension {
			t.Errorf("Got vector with wrong dimension: %d, expected %d", len(vectors[i]), dimension)
		}
	}

	// Modify vectors to ensure they're different instances
	for i, v := range vectors {
		v[0] = float32(i)
	}

	// Put vectors back
	for _, v := range vectors {
		pool.Put(v)
	}

	// Get vectors again - they should be cleared
	for i := 0; i < poolSize; i++ {
		v := pool.Get()
		if v[0] != 0 {
			t.Errorf("Vector from pool not cleared: v[0] = %f", v[0])
		}
		pool.Put(v)
	}
}

func TestDimensionMismatch(t *testing.T) {
	ops := NewVectorOps()

	a := Vector{1, 2, 3}
	b := Vector{1, 2}

	// These should return errors due to dimension mismatch
	testError := func(name string, err error) {
		if err == nil {
			t.Errorf("%s should have returned error due to dimension mismatch", name)
		}
	}

	_, err1 := ops.EuclideanDistance(a, b)
	testError("EuclideanDistance", err1)

	_, err2 := ops.CosineDistance(a, b)
	testError("CosineDistance", err2)

	_, err3 := ops.DotProduct(a, b)
	testError("DotProduct", err3)
}

func TestLargeVectors(t *testing.T) {
	ops := NewVectorOps()

	// Test with vectors larger than SIMD register width
	dimension := 1000
	a := make(Vector, dimension)
	b := make(Vector, dimension)

	// Initialize with known pattern
	for i := range a {
		a[i] = float32(i % 10)
		b[i] = float32((i + 1) % 10)
	}

	// Test that SIMD and pure Go give same results
	simdEuclidean, err := ops.EuclideanDistance(a, b)
	if err != nil {
		t.Fatalf("EuclideanDistance failed: %v", err)
	}
	pureEuclidean := euclideanDistancePure(a, b)

	if math.Abs(float64(simdEuclidean-pureEuclidean)) > epsilon {
		t.Errorf("Large vector Euclidean distance: SIMD %f vs Pure %f", simdEuclidean, pureEuclidean)
	}

	simdCosine, err := ops.CosineDistance(a, b)
	if err != nil {
		t.Fatalf("CosineDistance failed: %v", err)
	}
	pureCosine := cosineDistancePure(a, b)

	if math.Abs(float64(simdCosine-pureCosine)) > epsilon {
		t.Errorf("Large vector cosine distance: SIMD %f vs Pure %f", simdCosine, pureCosine)
	}

	simdDot, err := ops.DotProduct(a, b)
	if err != nil {
		t.Fatalf("DotProduct failed: %v", err)
	}
	pureDot := dotProductPure(a, b)

	if math.Abs(float64(simdDot-pureDot)) > epsilon {
		t.Errorf("Large vector dot product: SIMD %f vs Pure %f", simdDot, pureDot)
	}
}

func TestVectorFromBytes(t *testing.T) {
	// Test vector creation from byte slice
	dimension := 4
	data := []byte{
		0x00, 0x00, 0x80, 0x3f, // 1.0 in IEEE 754
		0x00, 0x00, 0x00, 0x40, // 2.0
		0x00, 0x00, 0x40, 0x40, // 3.0
		0x00, 0x00, 0x80, 0x40, // 4.0
	}

	v, err := VectorFromBytes(data, dimension)
	if err != nil {
		t.Fatalf("VectorFromBytes failed: %v", err)
	}
	expected := Vector{1.0, 2.0, 3.0, 4.0}

	if len(v) != dimension {
		t.Errorf("Wrong vector dimension: got %d, expected %d", len(v), dimension)
	}

	for i, exp := range expected {
		if math.Abs(float64(v[i]-exp)) > epsilon {
			t.Errorf("Element %d: got %f, expected %f", i, v[i], exp)
		}
	}
}

func TestUnsafeVectorView(t *testing.T) {
	data := []float32{1.0, 2.0, 3.0, 4.0}
	v := UnsafeVectorView(data)

	if len(v) != len(data) {
		t.Errorf("Vector view has wrong length: got %d, expected %d", len(v), len(data))
	}

	// Test that UnsafeVectorView is now SAFE (no memory aliasing)
	// Modify original data - vector should NOT see the change
	originalData := data[0]
	data[0] = 99.0
	if v[0] == 99.0 {
		t.Errorf("UnsafeVectorView should NOT reflect changes to original data (it's been made safe)")
	}
	if v[0] != originalData {
		t.Errorf("Vector should contain original data value: got %f, expected %f", v[0], originalData)
	}

	// Modify vector - original data should NOT change
	v[1] = 88.0
	if data[1] != 2.0 { // Should still be original value
		t.Errorf("Changes to vector view should NOT affect original data (safe copy)")
	}
	if v[1] != 88.0 {
		t.Errorf("Vector modification should work on its own copy: got %f, expected 88.0", v[1])
	}

	t.Log("✅ UnsafeVectorView properly creates safe copies (deprecated but functional)")
}
