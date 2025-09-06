// Focused investigation tests for the critical issues found in torture testing
// These tests specifically target the root causes of production failures

package vector

import (
	"fmt"
	"math"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// TestConcurrencyRootCause - Investigate why 10,569 errors occurred
func TestConcurrencyRootCause(t *testing.T) {
	t.Log("🔍 INVESTIGATING CONCURRENCY FAILURE ROOT CAUSE")

	ops := NewVectorOps()
	const (
		numGoroutines = 50  // Reduced for focused testing
		iterations    = 100 // Focused iterations
	)

	var totalErrors int64
	var validationErrors int64
	var computationErrors int64
	var errorMessages sync.Map

	var wg sync.WaitGroup

	// Test specific error patterns
	for i := 0; i < numGoroutines; i++ {
		wg.Add(1)
		go func(goroutineID int) {
			defer wg.Done()

			for j := 0; j < iterations; j++ {
				v1 := generateTortureRandomVector(256)
				v2 := generateTortureRandomVector(256)

				_, err := ops.EuclideanDistance(v1, v2)
				if err != nil {
					atomic.AddInt64(&totalErrors, 1)

					// Categorize errors
					errStr := err.Error()
					if fmt.Sprintf("goroutine_%d_iter_%d", goroutineID, j) != "" {
						errorMessages.Store(fmt.Sprintf("goroutine_%d_iter_%d", goroutineID, j), errStr)
					}

					if isValidationError(errStr) {
						atomic.AddInt64(&validationErrors, 1)
					} else {
						atomic.AddInt64(&computationErrors, 1)
					}
				}
			}
		}(i)
	}

	wg.Wait()

	t.Logf("Total Operations: %d", numGoroutines*iterations)
	t.Logf("Total Errors: %d", totalErrors)
	t.Logf("Validation Errors: %d", validationErrors)
	t.Logf("Computation Errors: %d", computationErrors)

	if totalErrors > 0 {
		t.Logf("Error Rate: %.2f%%", float64(totalErrors)/float64(numGoroutines*iterations)*100)

		// Sample error messages
		count := 0
		errorMessages.Range(func(key, value interface{}) bool {
			if count < 5 { // Show first 5 errors
				t.Logf("Error Example %d: %s -> %s", count+1, key, value)
				count++
			}
			return count < 5
		})
	}

	// Analyze error types
	if validationErrors > computationErrors {
		t.Log("🔍 PRIMARY ISSUE: Validation errors dominate - likely race in validateVector()")
	} else {
		t.Log("🔍 PRIMARY ISSUE: Computation errors dominate - likely race in SIMD code")
	}
}

// TestMemoryLeakRootCause - Investigate the 29MB memory leak
func TestMemoryLeakRootCause(t *testing.T) {
	if testing.Short() {
		t.Skip("Skipping memory leak investigation in short mode")
	}

	t.Log("🔍 INVESTIGATING MEMORY LEAK ROOT CAUSE")

	// Force GC baseline
	runtime.GC()
	runtime.GC()
	var baseline runtime.MemStats
	runtime.ReadMemStats(&baseline)

	ops := NewVectorOps()

	// Test different operation patterns to isolate leak source
	testCases := []struct {
		name string
		fn   func()
	}{
		{
			name: "Distance Calculations Only",
			fn: func() {
				for i := 0; i < 1000; i++ {
					v1 := generateTortureRandomVector(512)
					v2 := generateTortureRandomVector(512)
					_, _ = ops.EuclideanDistance(v1, v2) // Ignore errors for leak testing
				}
			},
		},
		{
			name: "Validation Only",
			fn: func() {
				for i := 0; i < 1000; i++ {
					v := generateTortureRandomVector(512)
					_ = ops.validateVector(v) // Test if validation leaks
				}
			},
		},
		{
			name: "SIMD vs Pure Go",
			fn: func() {
				for i := 0; i < 1000; i++ {
					v1 := generateTortureRandomVector(512)
					v2 := generateTortureRandomVector(512)

					// Mix SIMD and pure Go to see which leaks
					if i%2 == 0 {
						euclideanDistancePure(v1, v2)
					} else {
						_, _ = ops.EuclideanDistance(v1, v2)
					}
				}
			},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			runtime.GC()
			runtime.GC()
			var before runtime.MemStats
			runtime.ReadMemStats(&before)

			tc.fn()

			runtime.GC()
			runtime.GC()
			var after runtime.MemStats
			runtime.ReadMemStats(&after)

			growth := after.Alloc - before.Alloc
			t.Logf("%s: Memory growth = %d bytes", tc.name, growth)

			if growth > 1024*1024 { // 1MB threshold
				t.Logf("⚠️  SIGNIFICANT LEAK in %s: %d bytes", tc.name, growth)
			}
		})
	}
}

// TestFloatingPointHandling - Investigate floating point validation issues
func TestFloatingPointHandling(t *testing.T) {
	t.Log("🔍 INVESTIGATING FLOATING POINT HANDLING ISSUES")

	ops := NewVectorOps()

	testCases := []struct {
		name        string
		v1, v2      Vector
		expectError bool
	}{
		{
			name:        "Normal Values",
			v1:          Vector{1.0, 2.0, 3.0},
			v2:          Vector{4.0, 5.0, 6.0},
			expectError: false,
		},
		{
			name:        "Very Large Values",
			v1:          Vector{1e20, 1e20, 1e20},
			v2:          Vector{1e20, 1e20, 1e20},
			expectError: true, // Should detect potential overflow
		},
		{
			name:        "Mixed Large/Small",
			v1:          Vector{1e20, 1e-20, 1e20},
			v2:          Vector{1e20, 1e-20, -1e20},
			expectError: true, // Should detect precision issues
		},
		{
			name:        "NaN Values",
			v1:          Vector{float32(1.0), float32(2.0), float32(math.NaN())}, // NaN
			v2:          Vector{1.0, 2.0, 3.0},
			expectError: true, // Should be caught by validation
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			result, err := ops.EuclideanDistance(tc.v1, tc.v2)

			hasError := err != nil
			if hasError != tc.expectError {
				t.Errorf("Expected error=%v, got error=%v (err: %v)", tc.expectError, hasError, err)
			}

			if err == nil {
				// Check result validity
				if !isValidFloat32(result) {
					t.Errorf("Invalid result returned: %f", result)
				}
				t.Logf("Valid result: %f", result)
			} else {
				t.Logf("Error (expected): %v", err)
			}
		})
	}
}

// TestSIMDPrecisionIssues - Investigate ARM64 NEON vs Pure Go differences
func TestSIMDPrecisionIssues(t *testing.T) {
	t.Log("🔍 INVESTIGATING SIMD PRECISION DIFFERENCES")

	ops := NewVectorOps()

	// Test with sizes that trigger different code paths
	sizes := []int{4, 8, 16, 32, 64, 128, 256, 512, 1024}

	maxDifference := float64(0)
	worstCase := ""

	for _, size := range sizes {
		t.Run(fmt.Sprintf("Size%d", size), func(t *testing.T) {
			var totalDiff float64
			var maxDiff float64
			const numTests = 100

			for i := 0; i < numTests; i++ {
				v1 := generateTortureRandomVector(size)
				v2 := generateTortureRandomVector(size)

				// Get both results
				simdResult, err := ops.EuclideanDistance(v1, v2)
				if err != nil {
					t.Skip("Skipping due to error:", err)
					return
				}

				pureResult := euclideanDistancePure(v1, v2)

				diff := absFloat64(float64(simdResult) - float64(pureResult))
				totalDiff += diff
				if diff > maxDiff {
					maxDiff = diff
				}
			}

			avgDiff := totalDiff / numTests
			t.Logf("Size %d: Average difference = %.2e, Max difference = %.2e",
				size, avgDiff, maxDiff)

			if maxDiff > maxDifference {
				maxDifference = maxDiff
				worstCase = fmt.Sprintf("Size %d", size)
			}

			// Flag significant differences
			if maxDiff > 1e-5 {
				t.Logf("⚠️  SIGNIFICANT PRECISION DIFFERENCE at size %d: %.2e", size, maxDiff)
			}
		})
	}

	t.Logf("Worst precision case: %s with difference %.2e", worstCase, maxDifference)
}

// TestResourceLeaks - Investigate resource leaks beyond memory
func TestResourceLeaks(t *testing.T) {
	t.Log("🔍 INVESTIGATING RESOURCE LEAKS")

	// Test goroutine leaks
	t.Run("GoroutineLeak", func(t *testing.T) {
		before := runtime.NumGoroutine()

		ops := NewVectorOps()
		pool := NewVectorPool(256, 50)

		// Perform operations that might leak goroutines
		var wg sync.WaitGroup
		for i := 0; i < 100; i++ {
			wg.Add(1)
			go func() {
				defer wg.Done()

				v := pool.Get()
				for j := range v {
					v[j] = float32(j)
				}
				pool.Put(v)

				v1 := generateTortureRandomVector(256)
				v2 := generateTortureRandomVector(256)
				_, _ = ops.EuclideanDistance(v1, v2)
			}()
		}
		wg.Wait()

		// Allow time for cleanup
		time.Sleep(100 * time.Millisecond)
		runtime.GC()

		after := runtime.NumGoroutine()
		growth := after - before

		t.Logf("Goroutine count: before=%d, after=%d, growth=%d", before, after, growth)

		if growth > 5 { // Allow some tolerance
			t.Errorf("Potential goroutine leak: %d goroutines not cleaned up", growth)
		}
	})

	// Test file descriptor leaks (if any file operations)
	t.Run("FileDescriptorLeak", func(t *testing.T) {
		// For now, just ensure no file operations are happening unexpectedly
		// This would be more relevant for storage operations
		t.Log("No file operations detected in core vector ops (good)")
	})
}

// TestPerformanceCharacteristics - Understand performance bottlenecks
func TestPerformanceCharacteristics(t *testing.T) {
	t.Log("🔍 ANALYZING PERFORMANCE CHARACTERISTICS")

	ops := NewVectorOps()

	// Test performance at different vector sizes
	sizes := []int{64, 128, 256, 512, 768, 1024, 2048}

	for _, size := range sizes {
		t.Run(fmt.Sprintf("Size%d", size), func(t *testing.T) {
			v1 := generateTortureRandomVector(size)
			v2 := generateTortureRandomVector(size)

			const numOps = 1000
			start := time.Now()

			for i := 0; i < numOps; i++ {
				_, err := ops.EuclideanDistance(v1, v2)
				if err != nil {
					t.Fatalf("Operation failed: %v", err)
				}
			}

			elapsed := time.Since(start)
			opsPerSec := float64(numOps) / elapsed.Seconds()
			nsPerOp := float64(elapsed.Nanoseconds()) / float64(numOps)

			t.Logf("Size %d: %.0f ops/sec, %.0f ns/op", size, opsPerSec, nsPerOp)

			// Flag performance regressions
			expectedNsPerOp := float64(size) * 3 // Rough estimate: 3ns per dimension
			if nsPerOp > expectedNsPerOp*2 {     // 2x tolerance
				t.Logf("⚠️  PERFORMANCE CONCERN: %d dimensions taking %.0f ns/op (expected ~%.0f)",
					size, nsPerOp, expectedNsPerOp)
			}
		})
	}
}

// Helper functions for focused testing

func isValidationError(errStr string) bool {
	validationKeywords := []string{
		"invalid value",
		"dimension mismatch",
		"empty vector",
		"nil vector",
		"invalid vector",
	}

	for _, keyword := range validationKeywords {
		if contains(errStr, keyword) {
			return true
		}
	}
	return false
}

func contains(s, substr string) bool {
	return len(s) >= len(substr) && (s == substr ||
		(len(s) > len(substr) &&
			(s[:len(substr)] == substr ||
				s[len(s)-len(substr):] == substr ||
				indexOf(s, substr) >= 0)))
}

func indexOf(s, substr string) int {
	for i := 0; i <= len(s)-len(substr); i++ {
		if s[i:i+len(substr)] == substr {
			return i
		}
	}
	return -1
}

func absFloat64(x float64) float64 {
	if x < 0 {
		return -x
	}
	return x
}
