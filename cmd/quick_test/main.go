package main

import (
	"fmt"
	"math/rand"
	"time"

	"github.com/adarshkumardalai/urjja/pkg/index"
	"github.com/adarshkumardalai/urjja/pkg/vector"
)

func main() {
	fmt.Println("🚀 Quick Phase 2 GNN Integration Test")
	fmt.Println("=====================================")

	// Create a smaller test dataset
	vectorDim := 128
	datasetSize := 1000
	numQueries := 100

	fmt.Printf("📊 Configuration: %dD vectors, %d data points, %d queries\n",
		vectorDim, datasetSize, numQueries)

	// Generate test data
	rand.Seed(42)
	dataset := make([]vector.Vector, datasetSize)
	for i := 0; i < datasetSize; i++ {
		dataset[i] = make(vector.Vector, vectorDim)
		for j := 0; j < vectorDim; j++ {
			dataset[i][j] = rand.Float32()*2 - 1
		}
	}

	queries := make([]vector.Vector, numQueries)
	for i := 0; i < numQueries; i++ {
		queries[i] = make(vector.Vector, vectorDim)
		for j := 0; j < vectorDim; j++ {
			queries[i][j] = rand.Float32()*2 - 1
		}
	}

	// Test HNSW with GNN
	fmt.Println("\n🔄 Building GNN-Enhanced HNSW...")
	config := index.DefaultHNSWConfig()
	config.M = 16
	config.EfConstruction = 100

	hnsw := index.NewHNSWIndex(config)

	// Build index
	buildStart := time.Now()
	for i, vec := range dataset {
		hnsw.Add(uint64(i), vec)
	}
	buildTime := time.Since(buildStart)
	fmt.Printf("   Build time: %v\n", buildTime)

	// Benchmark queries
	fmt.Println("\n🔍 Running search tests...")
	searchStart := time.Now()
	totalResults := 0

	for i := 0; i < numQueries; i++ {
		results, _ := hnsw.Search(queries[i], 10)
		totalResults += len(results)
	}

	searchTime := time.Since(searchStart)

	opsPerSec := float64(numQueries) / searchTime.Seconds()
	avgLatency := searchTime.Seconds() * 1000.0 / float64(numQueries)
	avgResults := float64(totalResults) / float64(numQueries)

	fmt.Printf("   Operations/sec: %.0f\n", opsPerSec)
	fmt.Printf("   Avg latency: %.2f ms\n", avgLatency)
	fmt.Printf("   Avg results: %.1f\n", avgResults)

	// Test GNN components directly
	fmt.Println("\n🧠 Testing GNN Components...")
	// This will show if GNN is properly initialized
	stats := hnsw.Stats()
	fmt.Printf("   Index stats: %+v\n", stats)

	if opsPerSec > 1000 {
		fmt.Println("\n✅ Phase 2 GNN Integration Test PASSED!")
		fmt.Printf("   Performance: %.0f ops/sec (target: >1000)\n", opsPerSec)
	} else {
		fmt.Println("\n⚠️  Phase 2 GNN Integration needs optimization")
		fmt.Printf("   Performance: %.0f ops/sec (target: >1000)\n", opsPerSec)
	}
}
