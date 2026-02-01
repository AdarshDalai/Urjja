package main

import (
	"fmt"
	"math/rand"
	"time"

	"github.com/adarshkumardalai/urjja/pkg/index"
	"github.com/adarshkumardalai/urjja/pkg/vector"
)

// RunIndexingBenchmark measures the performance of vector indexing
func RunIndexingBenchmark(idx index.VectorIndex, numVectors, dim, batchSize, workers int) error {
	fmt.Printf("Running Indexing Benchmark...\n")

	// Pre-generate vectors to avoid measuring RNG time
	fmt.Println("Generating vectors...")
	vectors := make([]vector.Vector, numVectors)
	ids := make([]uint64, numVectors)

	rng := rand.New(rand.NewSource(time.Now().UnixNano()))
	for i := 0; i < numVectors; i++ {
		ids[i] = uint64(i)
		vectors[i] = make(vector.Vector, dim)
		for j := 0; j < dim; j++ {
			vectors[i][j] = rng.Float32()
		}
	}

	start := time.Now()

	// Check if the index supports batch addition
	if hnsw, ok := idx.(*index.HNSWIndex); ok {
		// Use batch addition
		fmt.Printf("Using HNSW AddBatch with batch size %d...\n", batchSize)

		for i := 0; i < numVectors; i += batchSize {
			end := i + batchSize
			if end > numVectors {
				end = numVectors
			}

			batchIds := ids[i:end]
			batchVecs := vectors[i:end]

			err := hnsw.AddBatch(batchIds, batchVecs)
			if err != nil {
				return err
			}

			if (i+batchSize)%10000 == 0 || end == numVectors {
				fmt.Printf("Indexed %d/%d vectors...\r", end, numVectors)
			}
		}
	} else {
		// Serial addition for FlatIndex or others without AddBatch
		fmt.Println("Using serial Add (index does not support AddBatch)...")
		for i := 0; i < numVectors; i++ {
			err := idx.Add(ids[i], vectors[i])
			if err != nil {
				return err
			}

			if (i+1)%10000 == 0 {
				fmt.Printf("Indexed %d/%d vectors...\r", i+1, numVectors)
			}
		}
	}

	duration := time.Since(start)
	seconds := duration.Seconds()
	ips := float64(numVectors) / seconds

	fmt.Printf("\nIndexing Complete.\n")
	fmt.Printf("Time:       %.2f s\n", seconds)
	fmt.Printf("Throughput: %.2f vectors/sec\n", ips)

	return nil
}
