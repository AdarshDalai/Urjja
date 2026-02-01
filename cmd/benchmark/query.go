package main

import (
	"fmt"
	"math/rand"
	"sort"
	"sync"
	"time"

	"github.com/adarshkumardalai/urjja/pkg/concurrency"
	"github.com/adarshkumardalai/urjja/pkg/index"
	"github.com/adarshkumardalai/urjja/pkg/vector"
)

// RunQueryBenchmark measures the performance of vector search
func RunQueryBenchmark(idx index.VectorIndex, numQueries, dim, workers int) error {
	fmt.Printf("Running Query Benchmark...\n")

	// Generate query vectors
	queries := make([]vector.Vector, numQueries)
	rng := rand.New(rand.NewSource(time.Now().UnixNano()))
	for i := 0; i < numQueries; i++ {
		queries[i] = make(vector.Vector, dim)
		for j := 0; j < dim; j++ {
			queries[i][j] = rng.Float32()
		}
	}

	// Use WorkerPool for concurrent querying
	pool := concurrency.NewWorkerPool(workers)
	defer pool.Stop()

	latencies := make([]time.Duration, numQueries)
	var wg sync.WaitGroup
	wg.Add(numQueries)

	start := time.Now()

	for i := 0; i < numQueries; i++ {
		queryIdx := i // capture loop var
		pool.Submit(func() {
			defer wg.Done()

			queryStart := time.Now()
			_, _ = idx.Search(queries[queryIdx], 10) // Top-10 search
			latencies[queryIdx] = time.Since(queryStart)
		})
	}

	wg.Wait()
	totalDuration := time.Since(start)

	// Calculate metrics
	sort.Slice(latencies, func(i, j int) bool {
		return latencies[i] < latencies[j]
	})

	p50 := latencies[numQueries*50/100]
	p95 := latencies[numQueries*95/100]
	p99 := latencies[numQueries*99/100]
	avg := totalDuration / time.Duration(numQueries)
	qps := float64(numQueries) / totalDuration.Seconds()

	fmt.Printf("\nQuery Benchmark Complete.\n")
	fmt.Printf("Total Queries: %d\n", numQueries)
	fmt.Printf("Total Time:    %.2f s\n", totalDuration.Seconds())
	fmt.Printf("QPS:           %.2f\n", qps)
	fmt.Printf("Latency p50:   %v\n", p50)
	fmt.Printf("Latency p95:   %v\n", p95)
	fmt.Printf("Latency p99:   %v\n", p99)
	fmt.Printf("Latency Avg:   %v\n", avg)

	return nil
}
