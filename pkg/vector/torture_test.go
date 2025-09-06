// Package vector torture test - A brutal, comprehensive test suite inspired by Linus Torvalds' testing philosophy
// "If it doesn't break under torture, it might actually be usable" - Linus-style testing
//
// This test file implements systematic torture testing designed to expose:
// 1. Memory safety violations and corruption
// 2. Concurrency race conditions and deadlocks
// 3. Edge cases and boundary conditions
// 4. Performance degradation under stress
// 5. Resource leaks and exhaustion
// 6. Error handling completeness
// 7. API contract violations
//
// The philosophy: Better to find bugs here than in production.

package vector

import (
	"context"
	"fmt"
	"math"
	"math/rand"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"
	"unsafe"
)

// TestLinusBrutalTorture - The main torture test that attempts to break everything
// This is designed to stress test ALL aspects of the vector system simultaneously
func TestLinusBrutalTorture(t *testing.T) {
	t.Log("🔥 STARTING LINUS-STYLE BRUTAL TORTURE TEST 🔥")
	t.Log("   \"If it can't survive torture, it doesn't deserve to be in production\"")
	t.Log("   This test will attempt to break EVERYTHING systematically...")

	// Run all torture tests in parallel for maximum stress
	t.Run("MemoryCorruption", testMemoryCorruption)
	t.Run("ConcurrencyHell", testConcurrencyHell)
	t.Run("EdgeCaseMadness", testEdgeCaseMadness)
	t.Run("ResourceExhaustion", testResourceExhaustion)
	t.Run("ErrorPathTorture", testErrorPathTorture)
	t.Run("RaceConditionHunting", testRaceConditionHunting)
	t.Run("MemoryLeakDetection", testMemoryLeakDetection)
	t.Run("SIMDCorrectnessVerification", testSIMDCorrectnessVerification)
	t.Run("FloatingPointHell", testFloatingPointHell)
	t.Run("VectorPoolTorture", testVectorPoolTorture)
	t.Run("AssemblyTortureValidation", testAssemblyTortureValidation)
	t.Run("ThreadSafetyValidation", testThreadSafetyValidation)

	t.Log("🎉 ALL TORTURE TESTS COMPLETED - System survived the brutality!")
}

// testMemoryCorruption - Attempt to trigger memory corruption bugs
func testMemoryCorruption(t *testing.T) {
	t.Parallel()

	ops := NewVectorOps()

	t.Run("BufferOverflow", func(t *testing.T) {
		// Try to trigger buffer overflows with malformed data
		malformedBytes := make([]byte, 1000)
		for i := range malformedBytes {
			malformedBytes[i] = 0xFF // All ones - likely to cause issues
		}

		// Try various dimension combinations that might trigger overflows
		for dim := 1; dim <= 256; dim *= 2 {
			expectedBytes := dim * 4
			if len(malformedBytes) >= expectedBytes {
				vec, err := VectorFromBytes(malformedBytes[:expectedBytes], dim)
				if err == nil {
					// If successful, ensure the vector is sane
					for _, val := range vec {
						if math.IsNaN(float64(val)) || math.IsInf(float64(val), 0) {
							t.Errorf("VectorFromBytes produced invalid float: %f", val)
						}
					}
				}
			}
		}
	})

	t.Run("UseAfterFree", func(t *testing.T) {
		// Simulate use-after-free by modifying pooled vectors
		pool := NewVectorPool(128, 10)

		// Get vector, return it, then try to use it (should be zeroed)
		vec := pool.Get()
		for i := range vec {
			vec[i] = float32(i)
		}
		pool.Put(vec)

		// Vector should now be zeroed
		for i, val := range vec {
			if val != 0 {
				t.Errorf("Vector not properly zeroed after pool return at index %d: %f", i, val)
			}
		}
	})

	t.Run("DoubleFree", func(t *testing.T) {
		// Try to return same vector to pool multiple times
		pool := NewVectorPool(64, 5)
		vec := pool.Get()

		// Return multiple times - should not panic or corrupt pool
		pool.Put(vec)
		pool.Put(vec) // Double free attempt
		pool.Put(vec) // Triple free attempt
	})

	t.Run("WildPointers", func(t *testing.T) {
		// Test with zero-length and nil vectors
		var nilVec Vector
		emptyVec := Vector{}

		_, err := ops.EuclideanDistance(nilVec, emptyVec)
		if err == nil {
			t.Error("Expected error for nil/empty vector distance calculation")
		}
	})
}

// testConcurrencyHell - Stress test concurrency with maximum chaos
func testConcurrencyHell(t *testing.T) {
	t.Parallel()

	const (
		numGoroutines = 100
		iterations    = 1000
		vectorDim     = 256
	)

	ops := NewVectorOps()
	pool := NewVectorPool(vectorDim, 50)

	t.Run("ConcurrentOperations", func(t *testing.T) {
		var wg sync.WaitGroup
		var errors int64

		// Spawn many goroutines performing various operations
		for i := 0; i < numGoroutines; i++ {
			wg.Add(1)
			go func(id int) {
				defer wg.Done()

				for j := 0; j < iterations; j++ {
					// Mix of different operations to stress different code paths
					switch j % 6 {
					case 0:
						// Distance calculations
						v1 := generateTortureRandomVector(vectorDim)
						v2 := generateTortureRandomVector(vectorDim)
						if _, err := ops.EuclideanDistance(v1, v2); err != nil {
							atomic.AddInt64(&errors, 1)
						}

					case 1:
						// Cosine distance
						v1 := generateTortureRandomVector(vectorDim)
						v2 := generateTortureRandomVector(vectorDim)
						if _, err := ops.CosineDistance(v1, v2); err != nil {
							atomic.AddInt64(&errors, 1)
						}

					case 2:
						// Pool operations
						v := pool.Get()
						for k := range v {
							v[k] = rand.Float32()
						}
						pool.Put(v)

					case 3:
						// Normalization
						v := generateTortureRandomVector(vectorDim)
						if err := ops.Normalize(v); err != nil {
							atomic.AddInt64(&errors, 1)
						}

					case 4:
						// Batch operations
						query := generateTortureRandomVector(vectorDim)
						vectors := make([]Vector, 10)
						for k := range vectors {
							vectors[k] = generateTortureRandomVector(vectorDim)
						}
						if _, err := ops.BatchDistance(query, vectors, EuclideanDistance); err != nil {
							atomic.AddInt64(&errors, 1)
						}

					case 5:
						// VectorFromBytes - expect some failures with random data
						data := make([]byte, vectorDim*4)
						for k := range data {
							data[k] = byte(rand.Intn(256))
						}
						// Don't count expected validation failures as errors
						_, err := VectorFromBytes(data, vectorDim)
						if err != nil && err != ErrVectorNaN && err != ErrVectorInf && err != ErrVectorTooLarge {
							atomic.AddInt64(&errors, 1)
						}
					}
				}
			}(i)
		}

		wg.Wait()

		if errors > 0 {
			t.Errorf("Concurrent operations produced %d errors", errors)
		}
	})

	t.Run("PoolConcurrency", func(t *testing.T) {
		// Stress test vector pool with high concurrency
		var wg sync.WaitGroup

		for i := 0; i < numGoroutines; i++ {
			wg.Add(1)
			go func() {
				defer wg.Done()

				for j := 0; j < iterations; j++ {
					vec := pool.Get()
					// Simulate work
					for k := range vec {
						vec[k] = rand.Float32()
					}
					pool.Put(vec)
				}
			}()
		}

		wg.Wait()

		// Check pool integrity
		poolSize, dimension, available := pool.Stats()
		if poolSize <= 0 || dimension != vectorDim {
			t.Errorf("Pool corrupted: size=%d, dim=%d, available=%d", poolSize, dimension, available)
		}
	})
}

// testEdgeCaseMadness - Test all possible edge cases and boundary conditions
func testEdgeCaseMadness(t *testing.T) {
	t.Parallel()

	ops := NewVectorOps()

	t.Run("DimensionMismatch", func(t *testing.T) {
		// Test various dimension mismatches
		dims := []int{0, 1, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128, 255, 256, 511, 512, 1023, 1024}

		for _, dim1 := range dims {
			for _, dim2 := range dims {
				if dim1 != dim2 && dim1 > 0 && dim2 > 0 {
					v1 := generateTortureRandomVector(dim1)
					v2 := generateTortureRandomVector(dim2)

					if _, err := ops.EuclideanDistance(v1, v2); err == nil {
						t.Errorf("Expected error for dimension mismatch %d vs %d", dim1, dim2)
					}
				}
			}
		}
	})

	t.Run("ExtremeSizes", func(t *testing.T) {
		// Test with extreme vector sizes
		extremeSizes := []int{1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 65536, 131072}

		for _, size := range extremeSizes {
			if size > 100000 {
				continue // Skip extremely large allocations in tests
			}

			v1 := generateTortureRandomVector(size)
			v2 := generateTortureRandomVector(size)

			// Should not crash, error is acceptable for very large sizes
			distance, err := ops.EuclideanDistance(v1, v2)
			if err == nil {
				if math.IsNaN(float64(distance)) || math.IsInf(float64(distance), 0) {
					t.Errorf("Invalid distance result for size %d: %f", size, distance)
				}
			}
		}
	})

	t.Run("SpecialFloatValues", func(t *testing.T) {
		// Test with NaN, Inf, very large/small values
		specialValues := []float32{
			0, -0,
			float32(math.Inf(1)), float32(math.Inf(-1)),
			float32(math.NaN()),
			math.MaxFloat32, -math.MaxFloat32,
			math.SmallestNonzeroFloat32, -math.SmallestNonzeroFloat32,
			1e10, -1e10, 1e-10, -1e-10,
		}

		for _, val := range specialValues {
			vec1 := Vector{val, 1.0, 2.0}
			vec2 := Vector{1.0, val, 3.0}
			vec3 := Vector{1.0, 2.0, val}

			// Operations should detect and handle special values
			for _, v := range []Vector{vec1, vec2, vec3} {
				_, err := ops.EuclideanDistance(v, Vector{1, 2, 3})
				if math.IsNaN(float64(val)) || math.IsInf(float64(val), 0) {
					if err == nil {
						t.Errorf("Expected error for special float value %f", val)
					}
				}
			}
		}
	})

	t.Run("EmptyAndNilVectors", func(t *testing.T) {
		var nilVec Vector
		emptyVec := Vector{}
		normalVec := Vector{1, 2, 3}

		// All these should return errors, not crash
		testCases := []struct {
			name   string
			v1, v2 Vector
		}{
			{"nil-nil", nilVec, nilVec},
			{"nil-empty", nilVec, emptyVec},
			{"empty-empty", emptyVec, emptyVec},
			{"nil-normal", nilVec, normalVec},
			{"empty-normal", emptyVec, normalVec},
		}

		for _, tc := range testCases {
			_, err := ops.EuclideanDistance(tc.v1, tc.v2)
			if err == nil {
				t.Errorf("Test case %s should have returned error", tc.name)
			}
		}
	})
}

// testResourceExhaustion - Try to exhaust system resources
func testResourceExhaustion(t *testing.T) {
	t.Parallel()

	// This test is designed to be run with limited resources
	// Skip if running in CI or with limited memory
	if testing.Short() {
		t.Skip("Skipping resource exhaustion test in short mode")
	}

	t.Run("MemoryExhaustion", func(t *testing.T) {
		// Try to allocate many large vectors
		var vectors []Vector
		defer func() {
			// Clean up
			vectors = nil
			runtime.GC()
		}()

		const maxVectors = 1000 // Reasonable limit for tests
		const vectorSize = 10000

		// Pre-allocate to prevent slice growth and reduce allocations
		vectors = make([]Vector, 0, maxVectors)

		for i := 0; i < maxVectors; i++ {
			vec := generateTortureRandomVector(vectorSize)
			vectors = append(vectors, vec)

			// Break if we're using too much memory
			var m runtime.MemStats
			runtime.ReadMemStats(&m)
			if m.Alloc > 500*1024*1024 { // 500MB limit
				break
			}
		}

		t.Logf("Allocated %d vectors of size %d", len(vectors), vectorSize)
	})

	t.Run("PoolExhaustion", func(t *testing.T) {
		// Try to exhaust vector pool
		pool := NewVectorPool(1024, 100)

		var vectors []Vector
		defer func() {
			// Return all vectors to pool
			for _, v := range vectors {
				pool.Put(v)
			}
		}()

		// Pre-allocate vector slice to prevent growth
		vectors = make([]Vector, 0, 200)

		// Get more vectors than pool capacity
		for i := 0; i < 200; i++ {
			vec := pool.Get()
			if len(vec) != 1024 {
				t.Errorf("Pool returned wrong size vector: %d", len(vec))
			}
			vectors = append(vectors, vec)
		}
	})

	t.Run("GoroutineExhaustion", func(t *testing.T) {
		// Test with many goroutines (but reasonable number for tests)
		const numGoroutines = 1000
		var wg sync.WaitGroup
		ops := NewVectorOps()

		for i := 0; i < numGoroutines; i++ {
			wg.Add(1)
			go func() {
				defer wg.Done()

				v1 := generateTortureRandomVector(128)
				v2 := generateTortureRandomVector(128)
				_, err := ops.EuclideanDistance(v1, v2)
				if err != nil {
					t.Errorf("Distance calculation failed: %v", err)
				}
			}()
		}

		// Set a timeout to prevent hanging
		done := make(chan struct{})
		go func() {
			wg.Wait()
			close(done)
		}()

		select {
		case <-done:
			// All goroutines completed
		case <-time.After(30 * time.Second):
			t.Error("Goroutines did not complete within timeout")
		}
	})
}

// testErrorPathTorture - Test all error handling paths
func testErrorPathTorture(t *testing.T) {
	t.Parallel()

	ops := NewVectorOps()

	t.Run("InvalidInputs", func(t *testing.T) {
		// Test all functions with invalid inputs
		var nilVec Vector

		// EuclideanDistance errors
		_, err := ops.EuclideanDistance(nilVec, nilVec)
		if err == nil {
			t.Error("EuclideanDistance should error on nil vectors")
		}

		// CosineDistance errors
		_, err = ops.CosineDistance(nilVec, nilVec)
		if err == nil {
			t.Error("CosineDistance should error on nil vectors")
		}

		// DotProduct errors
		_, err = ops.DotProduct(nilVec, nilVec)
		if err == nil {
			t.Error("DotProduct should error on nil vectors")
		}

		// Normalize errors
		err = ops.Normalize(nilVec)
		if err == nil {
			t.Error("Normalize should error on nil vector")
		}

		// Zero vector normalization
		zeroVec := Vector{0, 0, 0}
		err = ops.Normalize(zeroVec)
		if err == nil {
			t.Error("Normalize should error on zero vector")
		}
	})

	t.Run("VectorFromBytesErrors", func(t *testing.T) {
		// Invalid dimension
		_, err := VectorFromBytes([]byte{1, 2, 3, 4}, -1)
		if err == nil {
			t.Error("VectorFromBytes should error on negative dimension")
		}

		// Wrong byte count
		_, err = VectorFromBytes([]byte{1, 2, 3}, 1) // Need 4 bytes for 1 dimension
		if err == nil {
			t.Error("VectorFromBytes should error on insufficient bytes")
		}

		_, err = VectorFromBytes([]byte{1, 2, 3, 4, 5}, 1) // Too many bytes
		if err == nil {
			t.Error("VectorFromBytes should error on excess bytes")
		}
	})

	t.Run("PoolErrors", func(t *testing.T) {
		// Test pool creation with invalid parameters
		defer func() {
			if r := recover(); r == nil {
				t.Error("NewVectorPool should panic on invalid dimension")
			}
		}()

		NewVectorPool(-1, 10)
	})
}

// testRaceConditionHunting - Use runtime race detector when available
func testRaceConditionHunting(t *testing.T) {
	t.Parallel()

	// This test is most effective when run with: go test -race
	const numGoroutines = 50
	const operations = 100

	ops := NewVectorOps()
	pool := NewVectorPool(256, 25)

	t.Run("SharedVectorAccess", func(t *testing.T) {
		sharedVec := generateTortureRandomVector(256)
		var wg sync.WaitGroup

		for i := 0; i < numGoroutines; i++ {
			wg.Add(1)
			go func() {
				defer wg.Done()

				for j := 0; j < operations; j++ {
					// Read from shared vector (potential race)
					other := generateTortureRandomVector(256)
					_, err := ops.EuclideanDistance(sharedVec, other)
					if err != nil {
						t.Errorf("Distance calculation failed: %v", err)
					}
				}
			}()
		}

		wg.Wait()
	})

	t.Run("PoolRaces", func(t *testing.T) {
		var wg sync.WaitGroup

		for i := 0; i < numGoroutines; i++ {
			wg.Add(1)
			go func() {
				defer wg.Done()

				for j := 0; j < operations; j++ {
					vec := pool.Get()
					// Modify vector
					for k := range vec {
						vec[k] = rand.Float32()
					}
					pool.Put(vec)
				}
			}()
		}

		wg.Wait()
	})
}

// testMemoryLeakDetection - Detect memory leaks and growth
func testMemoryLeakDetection(t *testing.T) {
	t.Parallel()

	if testing.Short() {
		t.Skip("Skipping memory leak test in short mode")
	}

	// Force GC and get baseline
	runtime.GC()
	runtime.GC() // Call twice to ensure cleanup
	var baseline runtime.MemStats
	runtime.ReadMemStats(&baseline)

	ops := NewVectorOps()
	pool := NewVectorPool(512, 50)

	// Perform many operations that should not leak
	const iterations = 10000
	for i := 0; i < iterations; i++ {
		// Vector operations
		v1 := generateTortureRandomVector(512)
		v2 := generateTortureRandomVector(512)

		_, err := ops.EuclideanDistance(v1, v2)
		if err != nil {
			t.Fatalf("Distance calculation failed: %v", err)
		}

		// Pool operations
		pv := pool.Get()
		pool.Put(pv)

		// Periodic GC to free memory
		if i%1000 == 0 {
			runtime.GC()
		}
	}

	// Force final GC and wait for finalizers
	runtime.GC()
	runtime.GC()
	runtime.GC()                      // Triple GC to ensure everything is cleaned up
	time.Sleep(10 * time.Millisecond) // Give finalizers time to run
	var final runtime.MemStats
	runtime.ReadMemStats(&final)

	// Check for excessive memory growth
	memGrowth := final.Alloc - baseline.Alloc
	if memGrowth > 10*1024*1024 { // 10MB threshold
		t.Errorf("Potential memory leak detected: %d bytes growth", memGrowth)
	}

	t.Logf("Memory growth: %d bytes (baseline: %d, final: %d)",
		memGrowth, baseline.Alloc, final.Alloc)
}

// testSIMDCorrectnessVerification - Verify SIMD matches pure Go results
func testSIMDCorrectnessVerification(t *testing.T) {
	t.Parallel()

	ops := NewVectorOps()

	// Test with various vector sizes to check SIMD boundaries
	sizes := []int{1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128, 255, 256, 511, 512}

	for _, size := range sizes {
		t.Run(fmt.Sprintf("Size%d", size), func(t *testing.T) {
			for i := 0; i < 100; i++ { // Multiple random tests per size
				v1 := generateTortureRandomVector(size)
				v2 := generateTortureRandomVector(size)

				// Compare SIMD vs Pure Go results
				simdEuclid, err := ops.EuclideanDistance(v1, v2)
				if err != nil {
					t.Fatalf("SIMD Euclidean failed: %v", err)
				}

				pureEuclid := euclideanDistancePure(v1, v2)

				diff := math.Abs(float64(simdEuclid - pureEuclid))
				if diff > 1e-5 { // Allow small floating point differences
					t.Errorf("SIMD/Pure Euclidean mismatch for size %d: SIMD=%f, Pure=%f, diff=%f",
						size, simdEuclid, pureEuclid, diff)
				}

				// Test cosine distance too
				simdCosine, err := ops.CosineDistance(v1, v2)
				if err != nil {
					t.Fatalf("SIMD Cosine failed: %v", err)
				}

				pureCosine := cosineDistancePure(v1, v2)

				diff = math.Abs(float64(simdCosine - pureCosine))
				if diff > 1e-5 {
					t.Errorf("SIMD/Pure Cosine mismatch for size %d: SIMD=%f, Pure=%f, diff=%f",
						size, simdCosine, pureCosine, diff)
				}
			}
		})
	}
}

// testFloatingPointHell - Test extreme floating point conditions
func testFloatingPointHell(t *testing.T) {
	t.Parallel()

	ops := NewVectorOps()

	t.Run("PrecisionLoss", func(t *testing.T) {
		// Test with values that might cause precision loss
		v1 := Vector{1e20, 1e-20, 1e20}
		v2 := Vector{1e20, 1e-20, -1e20}

		result, err := ops.EuclideanDistance(v1, v2)
		if err != nil {
			t.Errorf("Distance calculation failed for extreme values: %v", err)
		} else if !isValidFloat32(result) {
			t.Errorf("Invalid result for extreme values: %f", result)
		}
	})

	t.Run("Overflow", func(t *testing.T) {
		// Test values that might cause overflow
		huge := float32(math.MaxFloat32 / 2)
		v1 := Vector{huge, huge, huge}
		v2 := Vector{-huge, -huge, -huge}

		result, err := ops.EuclideanDistance(v1, v2)
		if err != nil {
			// Error is acceptable for overflow cases
			t.Logf("Expected error for overflow case: %v", err)
		} else if math.IsInf(float64(result), 0) {
			t.Errorf("Overflow produced infinity: %f", result)
		}
	})

	t.Run("Underflow", func(t *testing.T) {
		// Test values that might cause underflow
		tiny := float32(math.SmallestNonzeroFloat32)
		v1 := Vector{tiny, tiny, tiny}
		v2 := Vector{tiny * 2, tiny * 2, tiny * 2}

		result, err := ops.EuclideanDistance(v1, v2)
		if err != nil {
			t.Errorf("Distance calculation failed for tiny values: %v", err)
		} else if !isValidFloat32(result) {
			t.Errorf("Invalid result for tiny values: %f", result)
		}
	})
}

// testVectorPoolTorture - Torture test the vector pool specifically
func testVectorPoolTorture(t *testing.T) {
	t.Parallel()

	t.Run("PoolCorruption", func(t *testing.T) {
		pool := NewVectorPool(128, 10)

		// Try to corrupt pool with wrong-sized vectors
		wrongSizeVec := make(Vector, 256) // Wrong size
		pool.Put(wrongSizeVec)            // Should be rejected

		// Try with nil vector
		pool.Put(nil) // Should be rejected

		// Get vector and verify it's still correct size
		vec := pool.Get()
		if len(vec) != 128 {
			t.Errorf("Pool returned wrong size vector: %d", len(vec))
		}
	})

	t.Run("PoolPoisoning", func(t *testing.T) {
		pool := NewVectorPool(64, 5)

		// Try to poison pool with NaN/Inf values
		vec := pool.Get()
		vec[0] = float32(math.NaN())
		vec[1] = float32(math.Inf(1))
		pool.Put(vec) // Should be rejected due to invalid values

		// Get another vector and ensure it's clean
		cleanVec := pool.Get()
		for i, val := range cleanVec {
			if !isValidFloat32(val) || val != 0 {
				t.Errorf("Pool returned unclean vector at index %d: %f", i, val)
			}
		}
	})
}

// testAssemblyTortureValidation - Torture test assembly code specifically
func testAssemblyTortureValidation(t *testing.T) {
	t.Parallel()

	ops := NewVectorOps()

	t.Run("AlignmentTests", func(t *testing.T) {
		// Test with various memory alignments
		for offset := 0; offset < 16; offset++ {
			// Create vectors with different alignments
			buffer1 := make([]float32, 64+offset)
			buffer2 := make([]float32, 64+offset)

			v1 := Vector(buffer1[offset:])
			v2 := Vector(buffer2[offset:])

			for i := range v1 {
				v1[i] = rand.Float32()
				v2[i] = rand.Float32()
			}

			result, err := ops.EuclideanDistance(v1, v2)
			if err != nil {
				t.Errorf("Alignment test failed at offset %d: %v", offset, err)
			} else if !isValidFloat32(result) {
				t.Errorf("Invalid result for alignment offset %d: %f", offset, result)
			}
		}
	})

	t.Run("SizeBoundaryTests", func(t *testing.T) {
		// Test around SIMD size boundaries (4, 8, 16, 32)
		boundaries := []int{3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33}

		for _, size := range boundaries {
			v1 := generateTortureRandomVector(size)
			v2 := generateTortureRandomVector(size)

			result, err := ops.EuclideanDistance(v1, v2)
			if err != nil {
				t.Errorf("Boundary test failed for size %d: %v", size, err)
			} else if !isValidFloat32(result) {
				t.Errorf("Invalid result for boundary size %d: %f", size, result)
			}
		}
	})
}

// testThreadSafetyValidation - Validate thread safety assumptions
func testThreadSafetyValidation(t *testing.T) {
	t.Parallel()

	const numThreads = 100
	const operations = 1000

	ops := NewVectorOps()

	t.Run("SharedOpsInstance", func(t *testing.T) {
		// Test that VectorOps can be safely shared between goroutines
		var wg sync.WaitGroup
		var errors int64

		for i := 0; i < numThreads; i++ {
			wg.Add(1)
			go func() {
				defer wg.Done()

				for j := 0; j < operations; j++ {
					v1 := generateTortureRandomVector(128)
					v2 := generateTortureRandomVector(128)

					_, err := ops.EuclideanDistance(v1, v2)
					if err != nil {
						atomic.AddInt64(&errors, 1)
					}
				}
			}()
		}

		wg.Wait()

		if errors > 0 {
			t.Errorf("Thread safety test produced %d errors", errors)
		}
	})

	t.Run("CPUFeatureDetection", func(t *testing.T) {
		// Verify CPU feature detection is consistent across goroutines
		features := make([]bool, numThreads)
		var wg sync.WaitGroup

		for i := 0; i < numThreads; i++ {
			wg.Add(1)
			go func(idx int) {
				defer wg.Done()
				localOps := NewVectorOps()
				features[idx] = localOps.useAVX2 || localOps.useNEON || localOps.useAVX512
			}(i)
		}

		wg.Wait()

		// All threads should detect the same features
		first := features[0]
		for i, feature := range features {
			if feature != first {
				t.Errorf("Inconsistent CPU feature detection: thread %d=%v, expected %v", i, feature, first)
			}
		}
	})
}

// Helper function to generate random vectors for testing (torture test version)
func generateTortureRandomVector(dimension int) Vector {
	vec := make(Vector, dimension)
	for i := range vec {
		vec[i] = rand.Float32()*2 - 1 // Range [-1, 1]
	}
	return vec
}

// Benchmark the torture test performance itself
func BenchmarkTortureTestPerformance(b *testing.B) {
	ops := NewVectorOps()

	b.Run("ConcurrentDistanceCalculations", func(b *testing.B) {
		const numGoroutines = 10
		const vectorDim = 256

		b.ResetTimer()

		for i := 0; i < b.N; i++ {
			var wg sync.WaitGroup

			for j := 0; j < numGoroutines; j++ {
				wg.Add(1)
				go func() {
					defer wg.Done()

					v1 := generateTortureRandomVector(vectorDim)
					v2 := generateTortureRandomVector(vectorDim)

					_, err := ops.EuclideanDistance(v1, v2)
					if err != nil {
						b.Error(err)
					}
				}()
			}

			wg.Wait()
		}
	})
}

// Test memory usage patterns
func TestMemoryUsagePatterns(t *testing.T) {
	if testing.Short() {
		t.Skip("Skipping memory pattern test in short mode")
	}

	// Monitor memory usage during various operations
	var m1, m2 runtime.MemStats

	runtime.GC()
	runtime.ReadMemStats(&m1)

	// Perform memory-intensive operations
	ops := NewVectorOps()
	pool := NewVectorPool(1024, 100)

	vectors := make([]Vector, 1000)
	for i := range vectors {
		if i%2 == 0 {
			vectors[i] = generateTortureRandomVector(1024)
		} else {
			vectors[i] = pool.Get()
		}
	}

	// Perform operations
	for i := 0; i < len(vectors)-1; i++ {
		_, err := ops.EuclideanDistance(vectors[i], vectors[i+1])
		if err != nil {
			// Skip invalid combinations
			continue
		}
	}

	// Return pooled vectors
	for i, vec := range vectors {
		if i%2 == 1 {
			pool.Put(vec)
		}
	}

	runtime.GC()
	runtime.ReadMemStats(&m2)

	memUsage := m2.Alloc - m1.Alloc
	t.Logf("Memory usage for 1000 vectors: %d bytes", memUsage)

	// The test passes if we don't crash - memory usage is informational
}

// Test for potential data races in pool operations
func TestPoolDataRaces(t *testing.T) {
	// This test is most effective with: go test -race
	pool := NewVectorPool(512, 50)

	const numGoroutines = 100
	const operations = 100

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	var wg sync.WaitGroup

	for i := 0; i < numGoroutines; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()

			for j := 0; j < operations; j++ {
				select {
				case <-ctx.Done():
					return
				default:
				}

				vec := pool.Get()

				// Simulate work on vector
				for k := range vec {
					vec[k] = rand.Float32()
				}

				// Random delay to increase chance of races
				if rand.Intn(100) == 0 {
					runtime.Gosched()
				}

				pool.Put(vec)
			}
		}()
	}

	wg.Wait()

	// Verify pool integrity after concurrent access
	poolSize, dimension, available := pool.Stats()
	if dimension != 512 {
		t.Errorf("Pool dimension corrupted: got %d, expected 512", dimension)
	}
	if poolSize <= 0 {
		t.Errorf("Pool size corrupted: %d", poolSize)
	}
	if available < 0 || available > poolSize {
		t.Errorf("Available count invalid: %d (pool size: %d)", available, poolSize)
	}
}

// Test unsafe operations and memory safety
func TestUnsafeOperations(t *testing.T) {
	t.Run("UnsafePointerAccess", func(t *testing.T) {
		vec := generateTortureRandomVector(128)

		// Test that we can't easily corrupt vector data through unsafe operations
		// This is more of a documentation test showing what NOT to do

		// Get pointer to vector data
		ptr := unsafe.Pointer(&vec[0])

		// Verify data integrity
		originalFirst := vec[0]
		retrievedValue := *(*float32)(ptr)

		if retrievedValue != originalFirst {
			t.Errorf("Unsafe pointer access corrupted data: %f vs %f", retrievedValue, originalFirst)
		}
	})

	t.Run("ByteSliceAliasing", func(t *testing.T) {
		// Test the old dangerous UnsafeVectorView behavior is fixed
		data := []float32{1.0, 2.0, 3.0, 4.0}

		// The deprecated function should now create a copy
		vec := UnsafeVectorView(data)

		// Modify original data
		data[0] = 999.0

		// Vector should be unaffected (since it's now a copy)
		if vec[0] == 999.0 {
			t.Error("UnsafeVectorView still creates dangerous aliases")
		}

		if vec[0] != 1.0 {
			t.Errorf("UnsafeVectorView didn't preserve original value: got %f, expected 1.0", vec[0])
		}
	})
}

// Final summary test that reports on system capabilities
func TestSystemCapabilitiesReport(t *testing.T) {
	ops := NewVectorOps()

	t.Logf("=== URJJA SYSTEM CAPABILITIES REPORT ===")
	t.Logf("CPU Features:")
	t.Logf("  AVX2:    %v", ops.useAVX2)
	t.Logf("  AVX512:  %v", ops.useAVX512)
	t.Logf("  NEON:    %v", ops.useNEON)

	t.Logf("Runtime:")
	t.Logf("  GOOS:    %s", runtime.GOOS)
	t.Logf("  GOARCH:  %s", runtime.GOARCH)
	t.Logf("  CPUs:    %d", runtime.NumCPU())

	var m runtime.MemStats
	runtime.ReadMemStats(&m)
	t.Logf("Memory:")
	t.Logf("  Allocated: %d KB", m.Alloc/1024)
	t.Logf("  System:    %d KB", m.Sys/1024)

	// Test a representative operation
	start := time.Now()
	v1 := generateTortureRandomVector(768) // Common embedding dimension
	v2 := generateTortureRandomVector(768)

	result, err := ops.EuclideanDistance(v1, v2)
	elapsed := time.Since(start)

	if err != nil {
		t.Errorf("System capability test failed: %v", err)
	} else {
		t.Logf("Performance:")
		t.Logf("  768D Euclidean: %v (result: %f)", elapsed, result)

		// Estimate operations per second
		opsPerSec := int64(time.Second / elapsed)
		t.Logf("  Estimated OPS: %d/sec", opsPerSec)
	}

	t.Logf("==========================================")
}
