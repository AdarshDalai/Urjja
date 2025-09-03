// Simple IVF Index Demo
// Focused demonstration to verify IVF functionality

package main

import (
	"fmt"
	"math/rand"
	"time"

	"github.com/adarshkumardalai/urjja/pkg/index"
	"github.com/adarshkumardalai/urjja/pkg/vector"
)

func main() {
	fmt.Println("=== Simple IVF Index Demo ===")

	// Small-scale test
	dimension := 32
	numTrainingVectors := 100
	numVectors := 500
	seed := int64(42)

	// Create IVF index with small configuration
	config := index.IVFConfig{
		IndexConfig:  index.IndexConfig{Distance: vector.EuclideanDistance},
		NumClusters:  10,
		NumProbes:    3,
		StoreVectors: true,
	}

	fmt.Printf("Configuration: %d clusters, %d probes\n", config.NumClusters, config.NumProbes)

	ivfIndex, err := index.NewIVFIndex(config)
	if err != nil {
		panic(err)
	}

	// Generate diverse training vectors
	fmt.Println("\nGenerating training data...")
	rng := rand.New(rand.NewSource(seed))

	trainingVectors := make([]vector.Vector, numTrainingVectors)
	for i := 0; i < numTrainingVectors; i++ {
		vec := make(vector.Vector, dimension)

		// Create vectors in different regions to encourage clustering
		region := i % 4
		baseValue := (float32(region) - 1.5) * 2 // Spread regions apart

		for j := 0; j < dimension; j++ {
			vec[j] = baseValue + rng.Float32()*0.5 - 0.25 // Small noise around region
		}
		trainingVectors[i] = vec
	}

	// Train
	fmt.Println("Training IVF index...")
	startTime := time.Now()
	err = ivfIndex.Train(trainingVectors, seed)
	if err != nil {
		panic(err)
	}
	fmt.Printf("Training took %v\n", time.Since(startTime))

	// Add vectors
	fmt.Println("\nAdding vectors...")
	for i := 0; i < numVectors; i++ {
		vec := make(vector.Vector, dimension)

		// Similar region-based generation
		region := i % 4
		baseValue := (float32(region) - 1.5) * 2

		for j := 0; j < dimension; j++ {
			vec[j] = baseValue + rng.Float32()*0.5 - 0.25
		}

		err := ivfIndex.Add(uint64(i), vec)
		if err != nil {
			panic(fmt.Errorf("failed to add vector %d: %w", i, err))
		}
	}

	// Check statistics
	fmt.Println("\nIndex Statistics:")
	stats := ivfIndex.GetIVFStats()
	fmt.Printf("Total vectors: %d\n", stats.TotalVectors)
	fmt.Printf("Average cluster size: %.1f\n", stats.AvgClusterSize)
	fmt.Printf("Empty clusters: %d\n", stats.EmptyClusters)

	distribution := ivfIndex.GetClusterDistribution()
	fmt.Println("\nCluster distribution:")
	for i, count := range distribution {
		fmt.Printf("Cluster %d: %d vectors\n", i, count)
	}

	// Test search
	fmt.Println("\nTesting search...")
	queryVec := trainingVectors[0]

	results, err := ivfIndex.Search(queryVec, 5)
	if err != nil {
		panic(err)
	}

	fmt.Printf("Found %d results:\n", len(results))
	for i, result := range results {
		fmt.Printf("  %d: ID=%d, Distance=%.4f\n", i+1, result.ID, result.Distance)
	}

	// Compare with flat index
	fmt.Println("\nComparing with flat index...")
	flatIndex := index.NewFlatIndex(index.IndexConfig{Distance: vector.EuclideanDistance})

	// Add same vectors to flat index
	for i := 0; i < numVectors; i++ {
		vec := make(vector.Vector, dimension)
		region := i % 4
		baseValue := (float32(region) - 1.5) * 2
		for j := 0; j < dimension; j++ {
			vec[j] = baseValue + rng.Float32()*0.5 - 0.25
		}
		flatIndex.Add(uint64(i), vec)
	}

	flatResults, err := flatIndex.Search(queryVec, 5)
	if err != nil {
		panic(err)
	}

	fmt.Printf("Flat index results:\n")
	for i, result := range flatResults {
		fmt.Printf("  %d: ID=%d, Distance=%.4f\n", i+1, result.ID, result.Distance)
	}

	fmt.Println("\n=== Demo Complete ===")
}
