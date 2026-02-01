package main

import (
	"flag"
	"fmt"
	"log"
	"runtime"

	"github.com/adarshkumardalai/urjja/pkg/index"
	"github.com/adarshkumardalai/urjja/pkg/vector"
)

// BenchmarkConfig holds configuration for the benchmark run
type BenchmarkConfig struct {
	Mode       string
	Dimension  int
	NumVectors int
	NumWorkers int
	BatchSize  int
	IndexType  string
	OutputPath string
}

func main() {
	config := BenchmarkConfig{}

	flag.StringVar(&config.Mode, "mode", "all", "Benchmark mode: index, query, or all")
	flag.IntVar(&config.Dimension, "dim", 128, "Vector dimension")
	flag.IntVar(&config.NumVectors, "vectors", 10000, "Number of vectors")
	flag.IntVar(&config.NumWorkers, "workers", runtime.NumCPU(), "Number of parallel workers")
	flag.IntVar(&config.BatchSize, "batch", 1000, "Batch size for indexing")
	flag.StringVar(&config.IndexType, "index", "hnsw", "Index type: hnsw or flat")
	flag.StringVar(&config.OutputPath, "out", "benchmark_report.txt", "Output file for report")

	flag.Parse()

	fmt.Printf("Urjja Benchmark Suite\n")
	fmt.Printf("=====================\n")
	fmt.Printf("Configuration:\n")
	fmt.Printf("  Mode:        %s\n", config.Mode)
	fmt.Printf("  Dimension:   %d\n", config.Dimension)
	fmt.Printf("  Vectors:     %d\n", config.NumVectors)
	fmt.Printf("  Workers:     %d\n", config.NumWorkers)
	fmt.Printf("  Batch Size:  %d\n", config.BatchSize)
	fmt.Printf("  Index Type:  %s\n", config.IndexType)
	fmt.Printf("=====================\n\n")

	// Print initial memory stats
	printMemStats("Initial")

	var idx index.VectorIndex
	var err error

	// Create Index
	if config.Mode == "index" || config.Mode == "all" || config.Mode == "query" {
		fmt.Println("Creating index...")
		if config.IndexType == "flat" {
			idx = index.NewFlatIndex(index.IndexConfig{
				Distance: vector.EuclideanDistance,
			})
		} else {
			cfg := index.DefaultHNSWConfig()
			cfg.EfConstruction = 200 // High quality for benchmark
			cfg.M = 16
			idx = index.NewHNSWIndex(cfg)
		}
	}

	// Run Index Benchmark
	if config.Mode == "index" || config.Mode == "all" {
		err = runIndexingBenchmark(idx, config)
		if err != nil {
			log.Fatalf("Indexing benchmark failed: %v", err)
		}
		printMemStats("After Indexing")
	}

	// Run Query Benchmark
	if (config.Mode == "query" || config.Mode == "all") && idx != nil {
		// If we are in query-only mode but start fresh, we need to populate data first
		if config.Mode == "query" && idx.Size() == 0 {
			fmt.Println("Pre-populating index for query benchmark...")
			err = populateIndex(idx, config)
			if err != nil {
				log.Fatalf("Failed to populate index: %v", err)
			}
			printMemStats("After Population")
		}

		err = runQueryBenchmark(idx, config)
		if err != nil {
			log.Fatalf("Query benchmark failed: %v", err)
		}
		printMemStats("After Querying")
	}

	fmt.Println("\nBenchmark completed successfully.")
}

func printMemStats(stage string) {
	var m runtime.MemStats
	runtime.ReadMemStats(&m)
	fmt.Printf("[%s] Memory: Alloc=%d MB, TotalAlloc=%d MB, Sys=%d MB, NumGC=%d\n",
		stage,
		m.Alloc/1024/1024,
		m.TotalAlloc/1024/1024,
		m.Sys/1024/1024,
		m.NumGC,
	)
}

// Stubs for split files
func runIndexingBenchmark(idx index.VectorIndex, config BenchmarkConfig) error {
	return RunIndexingBenchmark(idx, config.NumVectors, config.Dimension, config.BatchSize, config.NumWorkers)
}

func runQueryBenchmark(idx index.VectorIndex, config BenchmarkConfig) error {
	return RunQueryBenchmark(idx, config.NumVectors/10, config.Dimension, config.NumWorkers)
}

func populateIndex(idx index.VectorIndex, config BenchmarkConfig) error {
	// Re-use indexing benchmark logic but ignore metrics
	return RunIndexingBenchmark(idx, config.NumVectors, config.Dimension, config.BatchSize, config.NumWorkers)
}
