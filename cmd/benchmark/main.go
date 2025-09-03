package main

import (
	"fmt"
	"log"
	"math/rand"
	"time"

	"github.com/adarshkumardalai/urjja/pkg/index"
	"github.com/adarshkumardalai/urjja/pkg/vector"
)

func main() {
	fmt.Println("🚀 Urjja Performance Benchmark Suite")
	fmt.Println("====================================")

	// Run vector operations benchmark
	runVectorBenchmark()

	// Run index comparison benchmark
	runIndexBenchmark()

	// Run scalability test
	runScalabilityTest()
}

func runVectorBenchmark() {
	fmt.Println("\n📊 Vector Operations Performance")
	fmt.Println("--------------------------------")

	ops := vector.NewVectorOps()
	fmt.Printf("CPU Features - AVX2: %v, AVX512: %v\n\n", false, false) // Will be updated with real SIMD

	dimensions := []int{128, 384, 768, 1536}
	iterations := 100000

	for _, dim := range dimensions {
		fmt.Printf("Dimension: %d\n", dim)

		// Generate test vectors
		a := generateRandomVector(dim)
		b := generateRandomVector(dim)

		// Benchmark Euclidean distance
		start := time.Now()
		for i := 0; i < iterations; i++ {
			result, err := ops.EuclideanDistance(a, b)
			if err != nil {
				log.Fatal(err)
			}
			_ = result
		}
		euclideanTime := time.Since(start)
		euclideanOps := float64(iterations) / euclideanTime.Seconds()

		// Benchmark Cosine distance
		start = time.Now()
		for i := 0; i < iterations; i++ {
			result, err := ops.CosineDistance(a, b)
			if err != nil {
				log.Fatal(err)
			}
			_ = result
		}
		cosineTime := time.Since(start)
		cosineOps := float64(iterations) / cosineTime.Seconds()

		// Benchmark Dot product
		start = time.Now()
		for i := 0; i < iterations; i++ {
			result, err := ops.DotProduct(a, b)
			if err != nil {
				log.Fatal(err)
			}
			_ = result
		}
		dotTime := time.Since(start)
		dotOps := float64(iterations) / dotTime.Seconds()

		fmt.Printf("  Euclidean: %8.0f ops/sec (%v total)\n", euclideanOps, euclideanTime)
		fmt.Printf("  Cosine:    %8.0f ops/sec (%v total)\n", cosineOps, cosineTime)
		fmt.Printf("  Dot Prod:  %8.0f ops/sec (%v total)\n", dotOps, dotTime)
		fmt.Printf("  Memory per vector: %d bytes\n\n", dim*4)
	}
}

func runIndexBenchmark() {
	fmt.Println("📈 Index Performance Comparison")
	fmt.Println("-------------------------------")

	configs := []struct {
		name        string
		vectorCount int
		dimension   int
	}{
		{"Small Dataset", 1000, 128},
		{"Medium Dataset", 10000, 384},
		{"Large Dataset", 50000, 768},
	}

	for _, config := range configs {
		fmt.Printf("\n%s (%d vectors, %d dims)\n", config.name, config.vectorCount, config.dimension)

		// Generate test data
		vectors := make([]vector.Vector, config.vectorCount)
		for i := range vectors {
			vectors[i] = generateRandomVector(config.dimension)
		}
		query := vectors[0]
		k := 10

		// Test Flat Index
		fmt.Printf("Flat Index:\n")
		flatConfig := index.IndexConfig{Distance: vector.EuclideanDistance}
		flatIndex := index.NewFlatIndex(flatConfig)

		start := time.Now()
		for i, vec := range vectors {
			flatIndex.Add(uint64(i), vec)
		}
		flatInsertTime := time.Since(start)
		insertThroughput := float64(config.vectorCount) / flatInsertTime.Seconds()

		start = time.Now()
		results, err := flatIndex.Search(query, k)
		flatSearchTime := time.Since(start)

		if err != nil {
			log.Printf("Flat search error: %v", err)
			continue
		}

		stats := flatIndex.Stats()

		fmt.Printf("  Insert: %v (%.0f vectors/sec)\n", flatInsertTime, insertThroughput)
		fmt.Printf("  Search: %v (found %d results)\n", flatSearchTime, len(results))
		fmt.Printf("  Memory: ~%.2f MB\n", float64(stats.MemoryUsage)/(1024*1024))
		fmt.Printf("  Accuracy: Perfect (100%% recall)\n")

		// Test HNSW Index (only for smaller datasets due to current implementation issues)
		if config.vectorCount <= 10000 {
			fmt.Printf("HNSW Index:\n")
			hnswConfig := index.DefaultHNSWConfig()
			hnswConfig.M = 16
			hnswConfig.EfConstruction = 200
			hnswIndex := index.NewHNSWIndex(hnswConfig)

			start = time.Now()
			for i, vec := range vectors {
				hnswIndex.Add(uint64(i), vec)
			}
			hnswInsertTime := time.Since(start)
			hnswInsertThroughput := float64(config.vectorCount) / hnswInsertTime.Seconds()

			start = time.Now()
			hnswResults, err := hnswIndex.Search(query, k)
			hnswSearchTime := time.Since(start)

			if err != nil {
				log.Printf("HNSW search error: %v", err)
			} else {
				hnswStats := hnswIndex.Stats()

				// Calculate recall by comparing with flat results
				recall := calculateRecall(results, hnswResults)

				fmt.Printf("  Insert: %v (%.0f vectors/sec)\n", hnswInsertTime, hnswInsertThroughput)
				fmt.Printf("  Search: %v (found %d results)\n", hnswSearchTime, len(hnswResults))
				fmt.Printf("  Max Level: %d\n", hnswStats.MaxLevel)
				fmt.Printf("  Avg Connections: %.1f\n", hnswStats.AvgConnections)
				fmt.Printf("  Recall: %.1f%%\n", recall*100)

				if hnswSearchTime < flatSearchTime && recall > 0.5 {
					speedup := float64(flatSearchTime) / float64(hnswSearchTime)
					fmt.Printf("  🚀 Search Speedup: %.2fx\n", speedup)
				}
			}
		}
	}
}

func runScalabilityTest() {
	fmt.Println("\n🔬 Scalability Analysis")
	fmt.Println("----------------------")

	dimension := 384
	vectorCounts := []int{1000, 5000, 10000, 25000, 50000}
	k := 10

	fmt.Printf("Testing scalability with %d-dimensional vectors\n\n", dimension)
	fmt.Printf("%-10s %-12s %-12s %-12s\n", "Vectors", "Insert/sec", "Search Time", "Memory MB")
	fmt.Printf("%-10s %-12s %-12s %-12s\n", "-------", "----------", "-----------", "---------")

	for _, count := range vectorCounts {
		// Generate test data
		vectors := make([]vector.Vector, count)
		for i := range vectors {
			vectors[i] = generateRandomVector(dimension)
		}
		query := vectors[0]

		// Test with flat index
		flatConfig := index.IndexConfig{Distance: vector.EuclideanDistance}
		flatIndex := index.NewFlatIndex(flatConfig)

		start := time.Now()
		for i, vec := range vectors {
			flatIndex.Add(uint64(i), vec)
		}
		insertTime := time.Since(start)
		insertRate := float64(count) / insertTime.Seconds()

		start = time.Now()
		_, err := flatIndex.Search(query, k)
		searchTime := time.Since(start)

		if err != nil {
			log.Printf("Search error for %d vectors: %v", count, err)
			continue
		}

		stats := flatIndex.Stats()
		memoryMB := float64(stats.MemoryUsage) / (1024 * 1024)

		fmt.Printf("%-10d %-12.0f %-12v %-12.1f\n",
			count, insertRate, searchTime, memoryMB)
	}
}

func generateRandomVector(dimension int) vector.Vector {
	vec := make(vector.Vector, dimension)
	for i := range vec {
		vec[i] = rand.Float32()*2 - 1 // Range [-1, 1]
	}
	return vec
}

func calculateRecall(ground_truth, results []index.SearchResult) float64 {
	if len(results) == 0 || len(ground_truth) == 0 {
		return 0.0
	}

	// Create set of ground truth IDs
	truthSet := make(map[uint64]bool)
	for _, result := range ground_truth {
		truthSet[result.ID] = true
	}

	// Count matches in results
	matches := 0
	for _, result := range results {
		if truthSet[result.ID] {
			matches++
		}
	}

	return float64(matches) / float64(len(ground_truth))
}

func init() {
	rand.Seed(time.Now().UnixNano())
}
