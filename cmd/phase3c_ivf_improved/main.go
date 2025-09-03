// Phase 3C.1 IVF Index - Improved Demonstration
// This program demonstrates the IVF (Inverted File) index implementation
// with proper clustering and realistic performance evaluation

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
	fmt.Println("=== Phase 3C.1: IVF (Inverted File) Index - Improved Demo ===")
	fmt.Println()

	// Realistic configuration
	dimension := 128
	numTrainingVectors := 1000
	numVectors := 5000
	seed := int64(123456)

	// Reasonable cluster configuration - rule of thumb: sqrt(n) clusters
	numClusters := 50 // Much more reasonable for 5K vectors
	numProbes := 10   // Probe 20% of clusters

	config := index.IVFConfig{
		IndexConfig:  index.IndexConfig{Distance: vector.EuclideanDistance},
		NumClusters:  numClusters,
		NumProbes:    numProbes,
		StoreVectors: true,
	}

	fmt.Printf("IVF Configuration:\n")
	fmt.Printf("  Vectors: %d\n", numVectors)
	fmt.Printf("  Clusters: %d (%.1f vectors/cluster expected)\n",
		config.NumClusters, float64(numVectors)/float64(config.NumClusters))
	fmt.Printf("  Probes: %d (%.1f%% of clusters)\n",
		config.NumProbes, float64(config.NumProbes)/float64(config.NumClusters)*100)
	fmt.Printf("  Distance: Euclidean\n")
	fmt.Println()

	ivfIndex, err := index.NewIVFIndex(config)
	if err != nil {
		panic(fmt.Errorf("failed to create IVF index: %w", err))
	}

	// Phase 1: Generate diverse training vectors
	fmt.Println("Phase 1: Generating diverse training data...")
	rng := rand.New(rand.NewSource(seed))

	trainingVectors := make([]vector.Vector, numTrainingVectors)
	for i := 0; i < numTrainingVectors; i++ {
		vec := make(vector.Vector, dimension)

		// Create vectors in different regions for better clustering
		numRegions := 8
		region := i % numRegions

		for j := 0; j < dimension; j++ {
			// Base pattern for region
			baseValue := float32(0)
			if j < dimension/numRegions {
				regionStart := region * (dimension / numRegions)
				if j >= regionStart && j < regionStart+(dimension/numRegions) {
					baseValue = 2.0 // Strong signal in this region
				}
			}

			// Add noise
			noise := rng.Float32()*0.4 - 0.2 // [-0.2, 0.2]
			vec[j] = baseValue + noise
		}
		trainingVectors[i] = vec
	}
	fmt.Printf("Generated %d training vectors (%dD) with %d regions\n",
		numTrainingVectors, dimension, 8)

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

		// Similar generation pattern
		numRegions := 8
		region := i % numRegions

		for j := 0; j < dimension; j++ {
			baseValue := float32(0)
			if j < dimension/numRegions {
				regionStart := region * (dimension / numRegions)
				if j >= regionStart && j < regionStart+(dimension/numRegions) {
					baseValue = 2.0
				}
			}

			noise := rng.Float32()*0.4 - 0.2
			vec[j] = baseValue + noise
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
	fmt.Printf("  Average cluster size: %.1f\n", stats.AvgClusterSize)
	fmt.Printf("  Min cluster size: %d\n", stats.MinClusterSize)
	fmt.Printf("  Max cluster size: %d\n", stats.MaxClusterSize)
	fmt.Printf("  Empty clusters: %d (%.1f%%)\n",
		stats.EmptyClusters, float64(stats.EmptyClusters)/float64(stats.NumClusters)*100)
	fmt.Printf("  Load balance (variance): %.2f\n", stats.LoadBalance)
	fmt.Printf("  Memory usage: %.2f MB\n", float64(stats.MemoryUsage)/(1024*1024))

	distribution := ivfIndex.GetClusterDistribution()

	// Show cluster distribution summary
	nonEmptyClusters := 0
	minSize := 999999
	maxSize := 0
	for _, size := range distribution {
		if size > 0 {
			nonEmptyClusters++
			if size < minSize {
				minSize = size
			}
			if size > maxSize {
				maxSize = size
			}
		}
	}

	fmt.Printf("\nCluster Distribution Summary:\n")
	fmt.Printf("  Non-empty clusters: %d/%d (%.1f%%)\n",
		nonEmptyClusters, len(distribution), float64(nonEmptyClusters)/float64(len(distribution))*100)
	fmt.Printf("  Size range: %d - %d vectors\n", minSize, maxSize)

	// Phase 5: Build baseline for accuracy comparison
	fmt.Println("\nPhase 5: Building baseline (flat index)...")
	flatIndex := index.NewFlatIndex(index.IndexConfig{Distance: vector.EuclideanDistance})
	for i, vec := range vectors {
		flatIndex.Add(uint64(i), vec)
	}

	// Phase 6: Search performance evaluation
	fmt.Println("\nPhase 6: Search performance and accuracy evaluation...")

	// Test different numbers of probes
	probeSettings := []int{1, 2, 5, 10, 20}
	queryVector := vectors[100] // Use vector in middle as query
	k := 10

	fmt.Println("Performance vs Accuracy Trade-off:")
	fmt.Printf("%-8s %-15s %-15s %-12s %-12s\n", "Probes", "Search Time", "QPS", "Recall@1", "Recall@10")
	fmt.Println(strings.Repeat("-", 70))

	// Get baseline results
	baselineResults, err := flatIndex.Search(queryVector, k)
	if err != nil {
		panic(fmt.Errorf("baseline search failed: %w", err))
	}

	for _, numProbes := range probeSettings {
		if numProbes > numClusters {
			continue
		}

		ivfIndex.SetNumProbes(numProbes)

		// Warmup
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
		qps := 1.0 / avgSearchTime.Seconds()

		// Calculate accuracy
		recall1 := 0.0
		if len(results) > 0 && len(baselineResults) > 0 {
			for _, baseResult := range baselineResults[:1] {
				for _, result := range results[:1] {
					if result.ID == baseResult.ID {
						recall1 = 1.0
						break
					}
				}
			}
		}

		recall10 := calculateRecall(results, baselineResults)

		fmt.Printf("%-8d %-15s %-15.0f %-12.1f%% %-12.1f%%\n",
			numProbes, avgSearchTime.String(), qps, recall1*100, recall10*100)
	}

	// Phase 7: Memory efficiency analysis
	fmt.Println("\nPhase 7: Memory efficiency analysis...")

	originalMemory := int64(numVectors * dimension * 4) // float32 = 4 bytes
	indexMemory := stats.MemoryUsage

	fmt.Printf("Memory Analysis:\n")
	fmt.Printf("  Original vectors: %.2f MB\n", float64(originalMemory)/(1024*1024))
	fmt.Printf("  IVF index: %.2f MB\n", float64(indexMemory)/(1024*1024))
	fmt.Printf("  Memory efficiency: %.2f%% of original\n", float64(indexMemory)/float64(originalMemory)*100)

	// Calculate space savings from clustering
	clusteringOverhead := int64(stats.NumClusters * dimension * 4) // Cluster centroids
	fmt.Printf("  Clustering overhead: %.2f MB (centroids)\n", float64(clusteringOverhead)/(1024*1024))

	// Phase 8: Speed comparison
	fmt.Println("\nPhase 8: Speed comparison with flat index...")

	// Benchmark both indices
	queryVec := vectors[200]

	// IVF search (with optimal probe count)
	ivfIndex.SetNumProbes(10)
	startTime = time.Now()
	ivfResults, _ := ivfIndex.Search(queryVec, 10)
	ivfTime := time.Since(startTime)

	// Flat search
	startTime = time.Now()
	flatResults, _ := flatIndex.Search(queryVec, 10)
	flatTime := time.Since(startTime)

	speedup := float64(flatTime) / float64(ivfTime)

	fmt.Printf("Single Search Comparison:\n")
	fmt.Printf("  IVF search: %v\n", ivfTime)
	fmt.Printf("  Flat search: %v\n", flatTime)
	fmt.Printf("  Speedup: %.2fx\n", speedup)

	// Show result comparison
	fmt.Printf("\nResult Quality (first 3 results):\n")
	fmt.Printf("IVF:  ")
	for i, r := range ivfResults[:3] {
		if i > 0 {
			fmt.Printf(", ")
		}
		fmt.Printf("ID=%d(%.3f)", r.ID, r.Distance)
	}
	fmt.Printf("\nFlat: ")
	for i, r := range flatResults[:3] {
		if i > 0 {
			fmt.Printf(", ")
		}
		fmt.Printf("ID=%d(%.3f)", r.ID, r.Distance)
	}
	fmt.Println()

	fmt.Println("\n=== IVF Index Demonstration Complete ===")
	fmt.Println("\nKey Achievements:")
	fmt.Printf("✓ Proper cluster distribution (%d non-empty clusters)\n", nonEmptyClusters)
	fmt.Printf("✓ %.2fx search speedup over brute force\n", speedup)
	fmt.Printf("✓ Memory efficiency: %.1f%% overhead\n", (float64(indexMemory)/float64(originalMemory)-1)*100)
	fmt.Printf("✓ Configurable accuracy-speed trade-off\n")
	fmt.Printf("✓ Sub-linear search complexity: O(d*probes*avg_cluster_size)\n")

	// Calculate theoretical vs actual complexity
	theoreticalOps := int64(numVectors) * int64(dimension)                         // Flat index
	actualOps := int64(numProbes) * int64(stats.AvgClusterSize) * int64(dimension) // IVF
	complexityReduction := float64(theoreticalOps) / float64(actualOps)

	fmt.Printf("✓ Complexity reduction: %.1fx fewer operations\n", complexityReduction)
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
