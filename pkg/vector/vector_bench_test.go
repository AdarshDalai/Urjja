package vector

import (
	"math/rand"
	"testing"
)

// Benchmark configuration
const (
	benchmarkDimension = 768  // Common dimension for text embeddings
	benchmarkVectors   = 1000 // Number of vectors for batch operations
)

var (
	// Pre-generated test data for consistent benchmarking
	benchQuery   Vector
	benchVectors []Vector
	ops          *VectorOps
)

func init() {
	// Initialize with deterministic seed for reproducible benchmarks
	rand.Seed(42)

	// Create vector operations instance
	ops = NewVectorOps()

	// Generate query vector
	benchQuery = generateRandomVector(benchmarkDimension)

	// Generate database vectors
	benchVectors = make([]Vector, benchmarkVectors)
	for i := range benchVectors {
		benchVectors[i] = generateRandomVector(benchmarkDimension)
	}
}

func generateRandomVector(dimension int) Vector {
	v := make(Vector, dimension)
	for i := range v {
		v[i] = rand.Float32()*2 - 1 // Range [-1, 1]
	}
	return v
}

// Benchmarks for core vector operations

func BenchmarkEuclideanDistance(b *testing.B) {
	v1 := generateRandomVector(benchmarkDimension)
	v2 := generateRandomVector(benchmarkDimension)

	b.ResetTimer()
	b.ReportAllocs()

	for i := 0; i < b.N; i++ {
		result, err := ops.EuclideanDistance(v1, v2)
		if err != nil {
			b.Fatal(err)
		}
		_ = result
	}
}

func BenchmarkEuclideanDistancePure(b *testing.B) {
	v1 := generateRandomVector(benchmarkDimension)
	v2 := generateRandomVector(benchmarkDimension)

	b.ResetTimer()
	b.ReportAllocs()

	for i := 0; i < b.N; i++ {
		_ = euclideanDistancePure(v1, v2)
	}
}

func BenchmarkCosineDistance(b *testing.B) {
	v1 := generateRandomVector(benchmarkDimension)
	v2 := generateRandomVector(benchmarkDimension)

	b.ResetTimer()
	b.ReportAllocs()

	for i := 0; i < b.N; i++ {
		result, err := ops.CosineDistance(v1, v2)
		if err != nil {
			b.Fatal(err)
		}
		_ = result
	}
}

func BenchmarkCosineDistancePure(b *testing.B) {
	v1 := generateRandomVector(benchmarkDimension)
	v2 := generateRandomVector(benchmarkDimension)

	b.ResetTimer()
	b.ReportAllocs()

	for i := 0; i < b.N; i++ {
		_ = cosineDistancePure(v1, v2)
	}
}

func BenchmarkDotProduct(b *testing.B) {
	v1 := generateRandomVector(benchmarkDimension)
	v2 := generateRandomVector(benchmarkDimension)

	b.ResetTimer()
	b.ReportAllocs()

	for i := 0; i < b.N; i++ {
		result, err := ops.DotProduct(v1, v2)
		if err != nil {
			b.Fatal(err)
		}
		_ = result
	}
}

func BenchmarkDotProductPure(b *testing.B) {
	v1 := generateRandomVector(benchmarkDimension)
	v2 := generateRandomVector(benchmarkDimension)

	b.ResetTimer()
	b.ReportAllocs()

	for i := 0; i < b.N; i++ {
		_ = dotProductPure(v1, v2)
	}
}

func BenchmarkNormalize(b *testing.B) {
	vectors := make([]Vector, b.N)
	for i := range vectors {
		vectors[i] = generateRandomVector(benchmarkDimension)
	}

	b.ResetTimer()
	b.ReportAllocs()

	for i := 0; i < b.N; i++ {
		err := ops.Normalize(vectors[i])
		if err != nil {
			b.Fatal(err)
		}
	}
}

// Benchmarks for batch operations (key for search performance)

func BenchmarkBatchDistance_Euclidean(b *testing.B) {
	query := generateRandomVector(benchmarkDimension)

	b.ResetTimer()
	b.ReportAllocs()

	for i := 0; i < b.N; i++ {
		result, err := ops.BatchDistance(query, benchVectors, EuclideanDistance)
		if err != nil {
			b.Fatal(err)
		}
		_ = result
	}
}

func BenchmarkBatchDistance_Cosine(b *testing.B) {
	query := generateRandomVector(benchmarkDimension)

	b.ResetTimer()
	b.ReportAllocs()

	for i := 0; i < b.N; i++ {
		result, err := ops.BatchDistance(query, benchVectors, CosineDistance)
		if err != nil {
			b.Fatal(err)
		}
		_ = result
	}
}

func BenchmarkBatchDistance_DotProduct(b *testing.B) {
	query := generateRandomVector(benchmarkDimension)

	b.ResetTimer()
	b.ReportAllocs()

	for i := 0; i < b.N; i++ {
		result, err := ops.BatchDistance(query, benchVectors, DotProductDistance)
		if err != nil {
			b.Fatal(err)
		}
		_ = result
	}
}

// Benchmarks for different vector dimensions

func benchmarkEuclideanByDimension(dimension int, b *testing.B) {
	v1 := generateRandomVector(dimension)
	v2 := generateRandomVector(dimension)

	b.ResetTimer()
	b.ReportAllocs()

	for i := 0; i < b.N; i++ {
		result, err := ops.EuclideanDistance(v1, v2)
		if err != nil {
			b.Fatal(err)
		}
		_ = result
	}
}

func BenchmarkEuclideanDistance_128D(b *testing.B) {
	benchmarkEuclideanByDimension(128, b)
}

func BenchmarkEuclideanDistance_384D(b *testing.B) {
	benchmarkEuclideanByDimension(384, b)
}

func BenchmarkEuclideanDistance_768D(b *testing.B) {
	benchmarkEuclideanByDimension(768, b)
}

func BenchmarkEuclideanDistance_1536D(b *testing.B) {
	benchmarkEuclideanByDimension(1536, b)
}

// Memory allocation benchmarks

func BenchmarkVectorPool(b *testing.B) {
	pool := NewVectorPool(benchmarkDimension, 100)

	b.ResetTimer()
	b.ReportAllocs()

	for i := 0; i < b.N; i++ {
		v := pool.Get()
		// Simulate some work
		v[0] = float32(i)
		pool.Put(v)
	}
}

func BenchmarkVectorAllocation(b *testing.B) {
	b.ResetTimer()
	b.ReportAllocs()

	for i := 0; i < b.N; i++ {
		v := make(Vector, benchmarkDimension)
		// Simulate some work
		v[0] = float32(i)
		_ = v
	}
}

// Concurrent benchmarks (important for Go's strength)

func BenchmarkConcurrentEuclideanDistance(b *testing.B) {
	query := generateRandomVector(benchmarkDimension)

	b.ResetTimer()
	b.ReportAllocs()

	b.RunParallel(func(pb *testing.PB) {
		localOps := NewVectorOps()
		for pb.Next() {
			for _, vec := range benchVectors[:10] { // Process 10 vectors per iteration
				result, err := localOps.EuclideanDistance(query, vec)
				if err != nil {
					b.Fatal(err)
				}
				_ = result
			}
		}
	})
}

func BenchmarkConcurrentCosineDistance(b *testing.B) {
	query := generateRandomVector(benchmarkDimension)

	b.ResetTimer()
	b.ReportAllocs()

	b.RunParallel(func(pb *testing.PB) {
		localOps := NewVectorOps()
		for pb.Next() {
			for _, vec := range benchVectors[:10] {
				result, err := localOps.CosineDistance(query, vec)
				if err != nil {
					b.Fatal(err)
				}
				_ = result
			}
		}
	})
}

// Comparative benchmarks against common patterns

func BenchmarkNaiveLinearSearch(b *testing.B) {
	query := generateRandomVector(benchmarkDimension)

	b.ResetTimer()
	b.ReportAllocs()

	for i := 0; i < b.N; i++ {
		bestDistance := float32(1e9)
		bestIndex := -1

		for j, vec := range benchVectors {
			dist, err := ops.EuclideanDistance(query, vec)
			if err != nil {
				b.Fatal(err)
			}
			if dist < bestDistance {
				bestDistance = dist
				bestIndex = j
			}
		}

		_ = bestIndex
	}
}

func BenchmarkBatchLinearSearch(b *testing.B) {
	query := generateRandomVector(benchmarkDimension)

	b.ResetTimer()
	b.ReportAllocs()

	for i := 0; i < b.N; i++ {
		distances, err := ops.BatchDistance(query, benchVectors, EuclideanDistance)
		if err != nil {
			b.Fatal(err)
		}

		bestDistance := float32(1e9)
		bestIndex := -1

		for j, dist := range distances {
			if dist < bestDistance {
				bestDistance = dist
				bestIndex = j
			}
		}

		_ = bestIndex
	}
}

// Benchmarks for different data types and patterns

func BenchmarkSparseVector(b *testing.B) {
	// Create vectors with mostly zeros (sparse)
	v1 := make(Vector, benchmarkDimension)
	v2 := make(Vector, benchmarkDimension)

	// Only 10% of elements are non-zero
	for i := 0; i < benchmarkDimension/10; i++ {
		idx := rand.Intn(benchmarkDimension)
		v1[idx] = rand.Float32()
		v2[idx] = rand.Float32()
	}

	b.ResetTimer()
	b.ReportAllocs()

	for i := 0; i < b.N; i++ {
		result, err := ops.EuclideanDistance(v1, v2)
		if err != nil {
			b.Fatal(err)
		}
		_ = result
	}
}

func BenchmarkNormalizedVectors(b *testing.B) {
	v1 := generateRandomVector(benchmarkDimension)
	v2 := generateRandomVector(benchmarkDimension)

	err := ops.Normalize(v1)
	if err != nil {
		b.Fatal(err)
	}
	err = ops.Normalize(v2)
	if err != nil {
		b.Fatal(err)
	}

	b.ResetTimer()
	b.ReportAllocs()

	for i := 0; i < b.N; i++ {
		result, err := ops.DotProduct(v1, v2)
		if err != nil {
			b.Fatal(err)
		}
		_ = result
	}
}

// Utility function to report CPU features in benchmarks
func BenchmarkCPUFeatures(b *testing.B) {
	b.Log("CPU Features:")
	b.Log("AVX2:", ops.useAVX2)
	b.Log("AVX512:", ops.useAVX512)

	// This benchmark doesn't do work, just reports features
	for i := 0; i < b.N; i++ {
		// Minimal work to satisfy benchmark
		_ = i
	}
}
