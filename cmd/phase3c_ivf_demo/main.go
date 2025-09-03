// Phase 3C.1 IVF Index Demonstration
// This program demonstrates the IVF (Inverted File) index implementation
// showcasing coarse quantization and efficient search capabilities

package main

import (
	"fmt"
	"math/rand"
	"strings"
	"time"

	"github.com/adarshkumardalai/urjja/pkg/index"
	"github.com/adarshkumardalai/urjja/pkg/vector"
)

func main() {
	fmt.Println("=== Phase 3C.1: IVF (Inverted File) Index Demonstration ===")
	fmt.Println()

	// Configuration
	dimension := 128
	numTrainingVectors := 2000
	numVectors := 10000
	seed := int64(123456)

	// Create IVF index with reasonable configuration
	config := index.DefaultIVFConfig(dimension, numVectors, vector.EuclideanDistance)
	fmt.Printf("IVF Configuration:\n")
	fmt.Printf("  Clusters: %d\n", config.NumClusters)
	fmt.Printf("  Probes: %d\n", config.NumProbes)
	fmt.Printf("  Distance: Euclidean\n")
	fmt.Println()

	ivfIndex, err := index.NewIVFIndex(config)
	if err != nil {
		panic(fmt.Errorf("failed to create IVF index: %w", err))
	}

	// Phase 1: Generate training vectors
	fmt.Println("Phase 1: Generating training data...")
	rng := rand.New(rand.NewSource(seed))

	trainingVectors := make([]vector.Vector, numTrainingVectors)
	for i := 0; i < numTrainingVectors; i++ {
		vec := make(vector.Vector, dimension)
		for j := 0; j < dimension; j++ {
			vec[j] = rng.Float32()*2 - 1 // [-1, 1]
		}
		trainingVectors[i] = vec
	}
	fmt.Printf("Generated %d training vectors (%dD)\n", numTrainingVectors, dimension)

	// Phase 2: Train the IVF index
	fmt.Println("\nPhase 2: Training IVF index...")
	startTime := time.Now()

	err = ivfIndex.Train(trainingVectors, seed)
	if err != nil {
		panic(fmt.Errorf("training failed: %w", err))
	}

	trainingTime := time.Since(startTime)
	fmt.Printf("Training completed in %v\n", trainingTime)

	// Phase 3: Add vectors to index
	fmt.Println("\nPhase 3: Adding vectors to index...")
	startTime = time.Now()

	vectors := make([]vector.Vector, numVectors)
	for i := 0; i < numVectors; i++ {
		vec := make(vector.Vector, dimension)
		for j := 0; j < dimension; j++ {
			vec[j] = rng.Float32()*2 - 1
		}
		vectors[i] = vec

		err := ivfIndex.Add(uint64(i), vec)
		if err != nil {
			panic(fmt.Errorf("failed to add vector %d: %w", i, err))
		}
	}

	addTime := time.Since(startTime)
	fmt.Printf("Added %d vectors in %v (%.1f vectors/sec)\n",
		numVectors, addTime, float64(numVectors)/addTime.Seconds())

	// Phase 4: Analyze index statistics
	fmt.Println("\nPhase 4: Index analysis...")
	stats := ivfIndex.GetIVFStats()

	fmt.Printf("Index Statistics:\n")
	fmt.Printf("  Total vectors: %d\n", stats.TotalVectors)
	fmt.Printf("  Clusters: %d\n", stats.NumClusters)
	fmt.Printf("  Probes: %d\n", stats.NumProbes)
	fmt.Printf("  Average cluster size: %.1f\n", stats.AvgClusterSize)
	fmt.Printf("  Min cluster size: %d\n", stats.MinClusterSize)
	fmt.Printf("  Max cluster size: %d\n", stats.MaxClusterSize)
	fmt.Printf("  Empty clusters: %d\n", stats.EmptyClusters)
	fmt.Printf("  Load balance (variance): %.2f\n", stats.LoadBalance)
	fmt.Printf("  Memory usage: %.2f MB\n", float64(stats.MemoryUsage)/(1024*1024))

	distribution := ivfIndex.GetClusterDistribution()
	fmt.Printf("\nCluster size distribution (first 10 clusters):\n")
	for i := 0; i < 10 && i < len(distribution); i++ {
		fmt.Printf("  Cluster %d: %d vectors\n", i, distribution[i])
	}

	// Phase 5: Search performance evaluation
	fmt.Println("\nPhase 5: Search performance evaluation...")

	// Test different numbers of probes
	probeSettings := []int{1, 5, 10, 20, 50}
	queryVector := vectors[0] // Use first vector as query
	k := 10

	fmt.Println("Performance vs Accuracy Trade-off:")
	fmt.Printf("%-8s %-15s %-15s %-12s %-12s\n", "Probes", "Search Time", "Throughput", "Top-1 Acc", "Top-10 Acc")
	fmt.Println(strings.Repeat("-", 70))

	// Baseline: brute force search for accuracy comparison
	baselineIndex := index.NewFlatIndex(index.IndexConfig{Distance: vector.EuclideanDistance})
	for i, vec := range vectors {
		baselineIndex.Add(uint64(i), vec)
	}

	baselineResults, err := baselineIndex.Search(queryVector, k)
	if err != nil {
		panic(fmt.Errorf("baseline search failed: %w", err))
	}

	for _, numProbes := range probeSettings {
		ivfIndex.SetNumProbes(numProbes)

		// Warm up
		ivfIndex.Search(queryVector, k)

		// Benchmark
		numSearches := 100
		startTime = time.Now()

		var results index.SearchResults
		for i := 0; i < numSearches; i++ {
			results, err = ivfIndex.Search(queryVector, k)
			if err != nil {
				panic(fmt.Errorf("search failed: %w", err))
			}
		}

		avgSearchTime := time.Since(startTime) / time.Duration(numSearches)
		throughput := 1.0 / avgSearchTime.Seconds()

		// Calculate accuracy
		top1Acc := 0.0
		if len(results) > 0 && len(baselineResults) > 0 && results[0].ID == baselineResults[0].ID {
			top1Acc = 1.0
		}

		top10Acc := calculateRecall(results, baselineResults)

		fmt.Printf("%-8d %-15s %-15.0f %-12.1f%% %-12.1f%%\n",
			numProbes, avgSearchTime.String(), throughput, top1Acc*100, top10Acc*100)
	}

	// Phase 6: Memory and compression analysis
	fmt.Println("\nPhase 6: Memory and compression analysis...")

	// Original vector memory (uncompressed)
	originalMemory := int64(numVectors * dimension * 4) // float32 = 4 bytes
	indexMemory := stats.MemoryUsage
	compressionRatio := float64(originalMemory) / float64(indexMemory)

	fmt.Printf("Memory Analysis:\n")
	fmt.Printf("  Original vectors: %.2f MB\n", float64(originalMemory)/(1024*1024))
	fmt.Printf("  Index memory: %.2f MB\n", float64(indexMemory)/(1024*1024))
	fmt.Printf("  Compression ratio: %.2fx\n", compressionRatio)
	fmt.Printf("  Memory overhead: %.1f%%\n", (compressionRatio-1)*100)

	// Phase 7: Different distance metrics
	fmt.Println("\nPhase 7: Distance metric comparison...")

	metrics := []struct {
		name     string
		distance vector.Distance
	}{
		{"Euclidean", vector.EuclideanDistance},
		{"Cosine", vector.CosineDistance},
		{"Dot Product", vector.DotProductDistance},
	}

	for _, metric := range metrics {
		config := index.IVFConfig{
			IndexConfig:  index.IndexConfig{Distance: metric.distance},
			NumClusters:  100,
			NumProbes:    10,
			StoreVectors: true,
		}

		metricIndex, err := index.NewIVFIndex(config)
		if err != nil {
			fmt.Printf("Failed to create index for %s: %v\n", metric.name, err)
			continue
		}

		// Quick training and indexing
		err = metricIndex.Train(trainingVectors[:500], seed)
		if err != nil {
			fmt.Printf("Failed to train %s index: %v\n", metric.name, err)
			continue
		}

		// Add subset of vectors
		for i := 0; i < 1000; i++ {
			metricIndex.Add(uint64(i), vectors[i])
		}

		// Search
		startTime = time.Now()
		results, err := metricIndex.Search(vectors[0], 10)
		searchTime := time.Since(startTime)

		if err != nil {
			fmt.Printf("%s: Search failed - %v\n", metric.name, err)
			continue
		}

		fmt.Printf("%s: %s search time, found %d results\n",
			metric.name, searchTime, len(results))
	}

	fmt.Println("\n=== IVF Index Demonstration Complete ===")
	fmt.Println("\nKey Features Demonstrated:")
	fmt.Println("✓ Coarse quantization with k-means clustering")
	fmt.Println("✓ Inverted file structure for efficient search")
	fmt.Println("✓ Configurable probe count for speed/accuracy trade-off")
	fmt.Println("✓ Memory-efficient storage with minimal overhead")
	fmt.Println("✓ Support for multiple distance metrics")
	fmt.Println("✓ Sub-linear search complexity O(n/c + k)")
}

// calculateRecall computes recall@k between two result sets
func calculateRecall(results1, results2 index.SearchResults) float64 {
	if len(results2) == 0 {
		return 0.0
	}

	// Create set of IDs from baseline
	baseline := make(map[uint64]bool)
	for _, result := range results2 {
		baseline[result.ID] = true
	}

	// Count matches in results1
	matches := 0
	for _, result := range results1 {
		if baseline[result.ID] {
			matches++
		}
	}

	return float64(matches) / float64(len(results2))
}
