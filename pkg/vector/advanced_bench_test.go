package vector

import (
	"fmt"
	"math"
	"testing"
)

// Benchmarks for new high-performance features

func BenchmarkBatchEuclideanDistances(b *testing.B) {
	ops := NewVectorOps()
	query := generateRandomVector(768)

	// Test different batch sizes
	batchSizes := []int{10, 100, 1000, 10000}

	for _, batchSize := range batchSizes {
		targets := make([]Vector, batchSize)
		for i := 0; i < batchSize; i++ {
			targets[i] = generateRandomVector(768)
		}

		b.Run(fmt.Sprintf("BatchSize_%d", batchSize), func(b *testing.B) {
			b.ResetTimer()
			b.ReportAllocs()

			for i := 0; i < b.N; i++ {
				results, err := ops.BatchEuclideanDistances(query, targets)
				if err != nil {
					b.Fatal(err)
				}
				_ = results
			}
		})
	}
}

func BenchmarkCacheOptimizedVectorSet(b *testing.B) {
	dimension := 768
	vectorCount := 1000

	// Create cache-optimized set
	cvs := NewCacheOptimizedVectorSet(dimension, vectorCount)

	// Add vectors
	vectors := make([]Vector, vectorCount)
	for i := 0; i < vectorCount; i++ {
		v := generateRandomVector(dimension)
		vectors[i] = v
		_, err := cvs.AddVector(v)
		if err != nil {
			b.Fatal(err)
		}
	}

	query := generateRandomVector(dimension)
	ops := NewVectorOps()

	b.Run("CacheOptimized", func(b *testing.B) {
		b.ResetTimer()
		b.ReportAllocs()

		for i := 0; i < b.N; i++ {
			results, err := cvs.BatchDistances(ops, query)
			if err != nil {
				b.Fatal(err)
			}
			_ = results
		}
	})

	b.Run("RegularVectors", func(b *testing.B) {
		b.ResetTimer()
		b.ReportAllocs()

		for i := 0; i < b.N; i++ {
			results := make([]float32, len(vectors))
			for j, target := range vectors {
				dist, err := ops.EuclideanDistance(query, target)
				if err != nil {
					b.Fatal(err)
				}
				results[j] = dist
			}
			_ = results
		}
	})
}

func BenchmarkUnsafeVectorOperations(b *testing.B) {
	a := generateRandomVector(768)
	vecB := generateRandomVector(768)

	aUnsafe := NewUnsafeVectorPointer(a)
	bUnsafe := NewUnsafeVectorPointer(vecB)

	ops := NewVectorOps()

	b.Run("SafeEuclidean", func(b *testing.B) {
		b.ResetTimer()
		b.ReportAllocs()

		for i := 0; i < b.N; i++ {
			result, err := ops.EuclideanDistance(a, vecB)
			if err != nil {
				b.Fatal(err)
			}
			_ = result
		}
	})

	b.Run("UnsafeEuclidean", func(b *testing.B) {
		b.ResetTimer()
		b.ReportAllocs()

		for i := 0; i < b.N; i++ {
			result := UnsafeEuclideanDistance(aUnsafe, bUnsafe)
			_ = result
		}
	})
}

func BenchmarkTopKSelection(b *testing.B) {
	ops := NewVectorOps()
	query := generateRandomVector(768)

	// Test different dataset sizes and K values
	datasetSizes := []int{1000, 10000}
	kValues := []int{10, 100}

	for _, datasetSize := range datasetSizes {
		for _, k := range kValues {
			targets := make([]Vector, datasetSize)
			for i := 0; i < datasetSize; i++ {
				targets[i] = generateRandomVector(768)
			}

			b.Run(fmt.Sprintf("Dataset_%d_K_%d", datasetSize, k), func(b *testing.B) {
				b.ResetTimer()
				b.ReportAllocs()

				for i := 0; i < b.N; i++ {
					results, err := ops.TopKEuclideanDistances(query, targets, k)
					if err != nil {
						b.Fatal(err)
					}
					_ = results
				}
			})
		}
	}
}

func BenchmarkPrecomputedDistanceMatrix(b *testing.B) {
	vectorCount := 500 // 500x500 = 250K distance computations
	dimension := 128   // Smaller dimension for faster setup

	vectors := make([]Vector, vectorCount)
	for i := 0; i < vectorCount; i++ {
		vectors[i] = generateRandomVector(dimension)
	}

	ops := NewVectorOps()

	b.Run("ComputeMatrix", func(b *testing.B) {
		b.ResetTimer()
		b.ReportAllocs()

		for i := 0; i < b.N; i++ {
			matrix, err := NewPrecomputedDistanceMatrix(ops, vectors)
			if err != nil {
				b.Fatal(err)
			}
			_ = matrix
		}
	})

	// Create matrix for lookup benchmark
	matrix, err := NewPrecomputedDistanceMatrix(ops, vectors)
	if err != nil {
		b.Fatal(err)
	}

	b.Run("MatrixLookup", func(b *testing.B) {
		b.ResetTimer()
		b.ReportAllocs()

		for i := 0; i < b.N; i++ {
			// Random lookups
			idx1 := i % vectorCount
			idx2 := (i + 1) % vectorCount

			dist, err := matrix.GetDistance(idx1, idx2)
			if err != nil {
				b.Fatal(err)
			}
			_ = dist
		}
	})

	b.Run("DirectComputation", func(b *testing.B) {
		b.ResetTimer()
		b.ReportAllocs()

		for i := 0; i < b.N; i++ {
			// Same random lookups but computed directly
			idx1 := i % vectorCount
			idx2 := (i + 1) % vectorCount

			dist, err := ops.EuclideanDistance(vectors[idx1], vectors[idx2])
			if err != nil {
				b.Fatal(err)
			}
			_ = dist
		}
	})
}

// Comparison benchmark against naive implementations
func BenchmarkComparisonWithNaive(b *testing.B) {
	ops := NewVectorOps()
	query := generateRandomVector(768)
	targets := make([]Vector, 1000)
	for i := 0; i < len(targets); i++ {
		targets[i] = generateRandomVector(768)
	}

	b.Run("UrjjaOptimized", func(b *testing.B) {
		b.ResetTimer()
		b.ReportAllocs()

		for i := 0; i < b.N; i++ {
			results, err := ops.BatchEuclideanDistances(query, targets)
			if err != nil {
				b.Fatal(err)
			}
			_ = results
		}
	})

	b.Run("NaiveLoop", func(b *testing.B) {
		b.ResetTimer()
		b.ReportAllocs()

		for i := 0; i < b.N; i++ {
			results := make([]float32, len(targets))
			for j, target := range targets {
				// Naive implementation without optimizations
				var sum float32
				for k := range query {
					diff := query[k] - target[k]
					sum += diff * diff
				}
				results[j] = float32(math.Sqrt(float64(sum)))
			}
			_ = results
		}
	})
}

// Memory allocation benchmark
func BenchmarkMemoryAllocation(b *testing.B) {
	dimension := 768

	b.Run("VectorPool", func(b *testing.B) {
		pool := NewVectorPool(dimension, 100) // Add pool size parameter

		b.ResetTimer()
		b.ReportAllocs()

		for i := 0; i < b.N; i++ {
			v := pool.Get()
			// Use the vector
			for j := range v {
				v[j] = float32(j)
			}
			pool.Put(v)
		}
	})

	b.Run("DirectAllocation", func(b *testing.B) {
		b.ResetTimer()
		b.ReportAllocs()

		for i := 0; i < b.N; i++ {
			v := make([]float32, dimension)
			// Use the vector
			for j := range v {
				v[j] = float32(j)
			}
			_ = v // Can't reuse
		}
	})

	b.Run("CacheOptimizedSet", func(b *testing.B) {
		cvs := NewCacheOptimizedVectorSet(dimension, b.N)
		vectors := make([]Vector, b.N)
		for i := 0; i < b.N; i++ {
			vectors[i] = generateRandomVector(dimension)
		}

		b.ResetTimer()
		b.ReportAllocs()

		for i := 0; i < b.N; i++ {
			_, err := cvs.AddVector(vectors[i])
			if err != nil {
				b.Fatal(err)
			}
		}
	})
}
