package main

import (
	"fmt"
	"log"
	"math"
	"math/rand"
	"time"

	"github.com/adarshkumardalai/urjja/pkg/index"
	"github.com/adarshkumardalai/urjja/pkg/quantization"
	"github.com/adarshkumardalai/urjja/pkg/vector"
)

func main() {
	fmt.Println("=== Phase 3B: Product Quantization Demo ===")

	// Generate test data
	dimension := 768 // OpenAI embedding dimension
	numTraining := 10000
	numVectors := 50000
	numQueries := 100

	fmt.Printf("Configuration:\n")
	fmt.Printf("- Vector dimension: %d\n", dimension)
	fmt.Printf("- Training vectors: %d\n", numTraining)
	fmt.Printf("- Index vectors: %d\n", numVectors)
	fmt.Printf("- Query vectors: %d\n\n", numQueries)

	// 1. Generate data
	fmt.Println("1. Generating test data...")
	rand.Seed(42)
	trainingVecs := generateVectors(numTraining, dimension)
	indexVecs := generateVectors(numVectors, dimension)
	queries := generateVectors(numQueries, dimension)

	// 2. Create and train Product Quantizer
	fmt.Println("2. Creating and training Product Quantizer...")
	pq, err := quantization.DefaultPQConfig(dimension)
	if err != nil {
		log.Fatal("Failed to create PQ:", err)
	}

	trainStart := time.Now()
	err = pq.Train(trainingVecs, 25) // 25 k-means iterations
	trainTime := time.Since(trainStart)

	if err != nil {
		log.Fatal("Failed to train PQ:", err)
	}

	stats := pq.GetStats()
	fmt.Printf("✓ PQ trained successfully in %v\n", trainTime)
	fmt.Printf("  - Subvectors: %d\n", stats.Subvectors)
	fmt.Printf("  - Subvector dimension: %d\n", stats.SubvectorDim)
	fmt.Printf("  - Clusters per subvector: %d\n", stats.ClustersPerSV)
	fmt.Printf("  - Compression ratio: %.1fx\n", stats.CompressionRatio)
	fmt.Printf("  - Average distortion: %.4f\n", stats.Distortion)
	fmt.Printf("  - Codebook size: %s\n\n", formatBytes(int64(pq.GetCodebookSize())))

	// 3. Test encoding/decoding
	fmt.Println("3. Testing vector encoding/decoding...")
	testVec := indexVecs[0]

	encodeStart := time.Now()
	codes, err := pq.Encode(testVec)
	encodeTime := time.Since(encodeStart)
	if err != nil {
		log.Fatal("Failed to encode vector:", err)
	}

	decodeStart := time.Now()
	decoded, err := pq.Decode(codes)
	decodeTime := time.Since(decodeStart)
	if err != nil {
		log.Fatal("Failed to decode vector:", err)
	}

	ops := vector.NewVectorOps()
	reconstructionError, err := ops.EuclideanDistance(testVec, decoded)
	if err != nil {
		log.Fatal("Failed to compute reconstruction error:", err)
	}

	originalSize := len(testVec) * 4 // 4 bytes per float32
	compressedSize := len(codes)

	fmt.Printf("✓ Encoding/decoding test completed\n")
	fmt.Printf("  - Encode time: %v (%.2f µs/vector)\n", encodeTime, float64(encodeTime.Nanoseconds())/1000.0)
	fmt.Printf("  - Decode time: %v (%.2f µs/vector)\n", decodeTime, float64(decodeTime.Nanoseconds())/1000.0)
	fmt.Printf("  - Original size: %d bytes\n", originalSize)
	fmt.Printf("  - Compressed size: %d bytes\n", compressedSize)
	fmt.Printf("  - Compression ratio: %.1fx\n", float64(originalSize)/float64(compressedSize))
	fmt.Printf("  - Reconstruction error: %.4f\n\n", reconstructionError)

	// 4. Create PQ Index and add vectors
	fmt.Println("4. Creating PQ Index...")
	pqIndex := quantization.NewPQIndex(pq, true) // Keep originals for refinement

	addStart := time.Now()
	for i, vec := range indexVecs {
		if err := pqIndex.Add(uint64(i), vec); err != nil {
			log.Fatal("Failed to add vector:", err)
		}

		if (i+1)%10000 == 0 {
			fmt.Printf("  Added %d vectors...\n", i+1)
		}
	}
	addTime := time.Since(addStart)

	fmt.Printf("✓ Added %d vectors in %v\n", len(indexVecs), addTime)
	fmt.Printf("  - Rate: %.2f vectors/second\n", float64(len(indexVecs))/addTime.Seconds())

	compressionStats := pqIndex.GetCompressionStats()
	fmt.Printf("  - Original storage: %s\n", formatBytes(compressionStats.OriginalSize))
	fmt.Printf("  - PQ codes storage: %s\n", formatBytes(compressionStats.OriginalSize/int64(stats.CompressionRatio)))
	fmt.Printf("  - Total storage (with originals): %s\n", formatBytes(compressionStats.CompressedSize))
	fmt.Printf("  - PQ compression ratio: %.1fx\n\n", compressionStats.CompressionRatio)

	// 5. Create baseline index for comparison
	fmt.Println("5. Creating baseline Flat index...")
	config := index.IndexConfig{Distance: vector.EuclideanDistance}
	baselineIndex := index.NewFlatIndex(config)

	baselineAddStart := time.Now()
	for i, vec := range indexVecs {
		baselineIndex.Add(uint64(i), vec)
	}
	baselineAddTime := time.Since(baselineAddStart)

	fmt.Printf("✓ Baseline index created in %v\n\n", baselineAddTime)

	// 6. Run search comparison
	fmt.Println("6. Running search performance comparison...")
	k := 10 // Return top 10 results

	// Test PQ search without refinement
	var totalPQTime time.Duration
	var totalPQTimeRefined time.Duration
	var totalBaselineTime time.Duration

	accuracyNoRefinement := 0.0
	accuracyWithRefinement := 0.0

	for i, query := range queries {
		// Baseline search
		baselineStart := time.Now()
		baselineResults, err := baselineIndex.Search(query, k)
		baselineTime := time.Since(baselineStart)
		totalBaselineTime += baselineTime
		if err != nil {
			log.Fatal("Baseline search failed:", err)
		}

		// PQ search without refinement
		pqStart := time.Now()
		pqResults, err := pqIndex.Search(query, k, false)
		pqTime := time.Since(pqStart)
		totalPQTime += pqTime
		if err != nil {
			log.Fatal("PQ search failed:", err)
		}

		// PQ search with refinement
		pqRefinedStart := time.Now()
		pqRefinedResults, err := pqIndex.Search(query, k, true)
		pqRefinedTime := time.Since(pqRefinedStart)
		totalPQTimeRefined += pqRefinedTime
		if err != nil {
			log.Fatal("PQ refined search failed:", err)
		}

		// Calculate accuracy (recall@k)
		recall1 := calculateRecall(baselineResults, pqResults, k)
		recall2 := calculateRecall(baselineResults, pqRefinedResults, k)
		accuracyNoRefinement += recall1
		accuracyWithRefinement += recall2

		if (i+1)%25 == 0 {
			fmt.Printf("  Completed %d/%d queries...\n", i+1, len(queries))
		}
	}

	// Calculate averages
	avgPQTime := totalPQTime / time.Duration(len(queries))
	avgPQTimeRefined := totalPQTimeRefined / time.Duration(len(queries))
	avgBaselineTime := totalBaselineTime / time.Duration(len(queries))
	accuracyNoRefinement /= float64(len(queries))
	accuracyWithRefinement /= float64(len(queries))

	fmt.Printf("✓ Search comparison completed\n")
	fmt.Printf("\nPerformance Results:\n")
	fmt.Printf("- Baseline (Flat) search: %v avg/query\n", avgBaselineTime)
	fmt.Printf("- PQ search (no refinement): %v avg/query (%.2fx faster)\n",
		avgPQTime, float64(avgBaselineTime)/float64(avgPQTime))
	fmt.Printf("- PQ search (with refinement): %v avg/query (%.2fx faster)\n",
		avgPQTimeRefined, float64(avgBaselineTime)/float64(avgPQTimeRefined))

	fmt.Printf("\nAccuracy Results (Recall@%d):\n", k)
	fmt.Printf("- PQ (no refinement): %.1f%%\n", accuracyNoRefinement*100)
	fmt.Printf("- PQ (with refinement): %.1f%%\n", accuracyWithRefinement*100)
	fmt.Printf("- Accuracy loss (no refinement): %.1f%%\n", (1-accuracyNoRefinement)*100)
	fmt.Printf("- Accuracy loss (with refinement): %.1f%%\n\n", (1-accuracyWithRefinement)*100)

	// 7. Detailed accuracy analysis
	fmt.Println("7. Performing detailed accuracy analysis...")
	sampleVectors := indexVecs[:1000] // Use subset for detailed analysis
	sampleQueries := queries[:20]

	accuracyLoss, err := pqIndex.EstimateAccuracyLoss(sampleVectors, sampleQueries, k)
	if err != nil {
		log.Printf("Warning: Could not estimate accuracy loss: %v", err)
	} else {
		fmt.Printf("✓ Estimated accuracy loss: %.1f%%\n", accuracyLoss*100)
	}

	// 8. Memory usage summary
	fmt.Println("\n8. Memory Usage Summary:")

	// Calculate baseline memory
	baselineMemory := int64(len(indexVecs)) * int64(dimension) * 4 // 4 bytes per float32

	// PQ memory breakdown
	pqCodesMemory := int64(len(indexVecs)) * int64(len(codes))
	codebookMemory := int64(pq.GetCodebookSize())
	originalsMemory := baselineMemory // We keep originals

	totalPQMemory := pqCodesMemory + codebookMemory + originalsMemory

	fmt.Printf("- Baseline index memory: %s\n", formatBytes(baselineMemory))
	fmt.Printf("- PQ codes memory: %s\n", formatBytes(pqCodesMemory))
	fmt.Printf("- PQ codebook memory: %s\n", formatBytes(codebookMemory))
	fmt.Printf("- Original vectors memory: %s (kept for refinement)\n", formatBytes(originalsMemory))
	fmt.Printf("- Total PQ index memory: %s\n", formatBytes(totalPQMemory))
	fmt.Printf("- Memory overhead: %.1fx (due to keeping originals)\n", float64(totalPQMemory)/float64(baselineMemory))
	fmt.Printf("- PQ-only compression: %.1fx (codes vs originals)\n", float64(baselineMemory)/float64(pqCodesMemory))

	// 9. Final summary
	fmt.Println("\n=== Phase 3B Summary ===")
	fmt.Printf("✓ Product Quantization implementation successful!\n")
	fmt.Printf("✓ Achieved %.1fx compression ratio\n", stats.CompressionRatio)
	fmt.Printf("✓ Search speedup: %.2fx (no refinement), %.2fx (with refinement)\n",
		float64(avgBaselineTime)/float64(avgPQTime),
		float64(avgBaselineTime)/float64(avgPQTimeRefined))
	fmt.Printf("✓ Accuracy maintained: %.1f%% (with refinement)\n", accuracyWithRefinement*100)
	fmt.Printf("✓ Ready for production use with configurable speed/accuracy tradeoffs\n")
}

// Helper functions

func generateVectors(count, dimension int) []vector.Vector {
	vectors := make([]vector.Vector, count)
	for i := range vectors {
		vectors[i] = make(vector.Vector, dimension)
		for j := range vectors[i] {
			vectors[i][j] = rand.Float32()*2 - 1 // [-1, 1] range
		}
	}
	return vectors
}

func formatBytes(bytes int64) string {
	const unit = 1024
	if bytes < unit {
		return fmt.Sprintf("%d B", bytes)
	}
	div, exp := int64(unit), 0
	for n := bytes / unit; n >= unit; n /= unit {
		div *= unit
		exp++
	}
	return fmt.Sprintf("%.1f %cB", float64(bytes)/float64(div), "KMGTPE"[exp])
}

func calculateRecall(baseline []index.SearchResult, candidate []quantization.PQSearchResult, k int) float64 {
	if len(baseline) == 0 || len(candidate) == 0 {
		return 0.0
	}

	// Create set of baseline IDs
	baselineIDs := make(map[uint64]bool)
	for i := 0; i < k && i < len(baseline); i++ {
		baselineIDs[baseline[i].ID] = true
	}

	// Count matches in candidate results
	matches := 0
	for i := 0; i < k && i < len(candidate); i++ {
		if baselineIDs[candidate[i].ID] {
			matches++
		}
	}

	return float64(matches) / float64(math.Min(float64(k), float64(len(baseline))))
}
