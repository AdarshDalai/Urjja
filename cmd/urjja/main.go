// Urjja - A Go-Native AI-First Vector Search Engine
// Command-line interface for testing and demonstration
package main

import (
	"bufio"
	"fmt"
	"log"
	"math/rand"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/adarshkumardalai/urjja/pkg/index"
	"github.com/adarshkumardalai/urjja/pkg/vector"
)

func main() {
	fmt.Println("🚀 Urjja - Go-Native AI-First Vector Search Engine")
	fmt.Println("==================================================")

	// Initialize vector operations
	ops := vector.NewVectorOps()
	fmt.Printf("🔧 CPU Features - AVX2: %v, AVX512: %v\n", hasAVX2(), hasAVX512())

	// Interactive CLI
	scanner := bufio.NewScanner(os.Stdin)

	var currentIndex index.VectorIndex
	var indexType string

	printHelp()

	for {
		fmt.Print("\nurjja> ")
		if !scanner.Scan() {
			break
		}

		command := strings.TrimSpace(scanner.Text())
		if command == "" {
			continue
		}

		parts := strings.Fields(command)
		cmd := strings.ToLower(parts[0])

		switch cmd {
		case "help", "h":
			printHelp()

		case "create":
			if len(parts) < 2 {
				fmt.Println("❌ Usage: create [flat|hnsw]")
				continue
			}
			currentIndex, indexType = createIndex(parts[1])

		case "add":
			if currentIndex == nil {
				fmt.Println("❌ No index created. Use 'create [flat|hnsw]' first")
				continue
			}
			addRandomVectors(currentIndex, parts[1:])

		case "search":
			if currentIndex == nil {
				fmt.Println("❌ No index created. Use 'create [flat|hnsw]' first")
				continue
			}
			search(currentIndex, parts[1:])

		case "stats":
			if currentIndex == nil {
				fmt.Println("❌ No index created. Use 'create [flat|hnsw]' first")
				continue
			}
			showStats(currentIndex, indexType)

		case "benchmark":
			runBenchmark(parts[1:])

		case "test":
			runTests(ops)

		case "quit", "exit", "q":
			fmt.Println("👋 Goodbye!")
			return

		default:
			fmt.Printf("❌ Unknown command: %s (type 'help' for available commands)\n", cmd)
		}
	}
}

func printHelp() {
	fmt.Println("\n📚 Available Commands:")
	fmt.Println("  create [flat|hnsw]     - Create a new vector index")
	fmt.Println("  add <count> [dim]      - Add random vectors (default: count=1000, dim=128)")
	fmt.Println("  search <k> [dim]       - Search with random query (default: k=10, dim=128)")
	fmt.Println("  stats                  - Show index statistics")
	fmt.Println("  benchmark [type]       - Run performance benchmarks")
	fmt.Println("  test                   - Run vector operation tests")
	fmt.Println("  help                   - Show this help")
	fmt.Println("  quit                   - Exit the program")
}

func createIndex(indexTypeStr string) (index.VectorIndex, string) {
	switch strings.ToLower(indexTypeStr) {
	case "flat":
		config := index.IndexConfig{Distance: vector.EuclideanDistance}
		idx := index.NewFlatIndex(config)
		fmt.Println("✅ Created Flat Index with Euclidean distance")
		return idx, "flat"

	case "hnsw":
		config := index.DefaultHNSWConfig()
		config.Distance = vector.EuclideanDistance
		config.M = 16
		config.EfConstruction = 200
		idx := index.NewHNSWIndex(config)
		fmt.Println("✅ Created HNSW Index (M=16, EfConstruction=200)")
		return idx, "hnsw"

	default:
		fmt.Printf("❌ Unknown index type: %s (supported: flat, hnsw)\n", indexTypeStr)
		return nil, ""
	}
}

func addRandomVectors(idx index.VectorIndex, args []string) {
	count := 1000
	dimension := 128

	if len(args) > 0 {
		if c, err := strconv.Atoi(args[0]); err == nil {
			count = c
		}
	}

	if len(args) > 1 {
		if d, err := strconv.Atoi(args[1]); err == nil {
			dimension = d
		}
	}

	fmt.Printf("🔄 Adding %d vectors of dimension %d...", count, dimension)

	start := time.Now()
	rand.Seed(time.Now().UnixNano())

	for i := 0; i < count; i++ {
		vec := make(vector.Vector, dimension)
		for j := range vec {
			vec[j] = rand.Float32()*2 - 1 // Range [-1, 1]
		}

		if err := idx.Add(uint64(i), vec); err != nil {
			fmt.Printf("\n❌ Error adding vector %d: %v", i, err)
			return
		}

		if (i+1)%100 == 0 {
			fmt.Print(".")
		}
	}

	duration := time.Since(start)
	fmt.Printf("\n✅ Added %d vectors in %v (%.0f vectors/sec)\n",
		count, duration, float64(count)/duration.Seconds())
}

func search(idx index.VectorIndex, args []string) {
	k := 10
	dimension := 128

	if len(args) > 0 {
		if parsed, err := strconv.Atoi(args[0]); err == nil {
			k = parsed
		}
	}

	if len(args) > 1 {
		if parsed, err := strconv.Atoi(args[1]); err == nil {
			dimension = parsed
		}
	}

	// Generate random query vector
	query := make(vector.Vector, dimension)
	for i := range query {
		query[i] = rand.Float32()*2 - 1
	}

	fmt.Printf("🔍 Searching for %d nearest neighbors...\n", k)

	start := time.Now()
	results, err := idx.Search(query, k)
	duration := time.Since(start)

	if err != nil {
		fmt.Printf("❌ Search failed: %v\n", err)
		return
	}

	fmt.Printf("✅ Found %d results in %v\n", len(results), duration)

	// Display results
	fmt.Println("\n📊 Search Results:")
	for i, result := range results {
		fmt.Printf("  %2d. ID=%d, Distance=%.6f\n",
			i+1, result.ID, result.Distance)
	}
}

func showStats(idx index.VectorIndex, indexType string) {
	fmt.Printf("📈 Index Statistics (%s):\n", strings.ToUpper(indexType))
	fmt.Printf("  Size: %d vectors\n", idx.Size())

	switch indexType {
	case "flat":
		if flatIdx, ok := idx.(*index.FlatIndex); ok {
			stats := flatIdx.Stats()
			fmt.Printf("  Dimension: %d\n", stats.Dimension)
			fmt.Printf("  Memory Usage: ~%d bytes\n", stats.MemoryUsage)
		}

	case "hnsw":
		if hnswIdx, ok := idx.(*index.HNSWIndex); ok {
			stats := hnswIdx.Stats()
			fmt.Printf("  Entry Point: %d\n", stats.EntryPoint)
			fmt.Printf("  Max Level: %d\n", stats.MaxLevel)
			fmt.Printf("  Avg Connections: %.2f\n", stats.AvgConnections)

			fmt.Println("  Level Distribution:")
			for level, count := range stats.LevelStats {
				percentage := float64(count) * 100.0 / float64(stats.VectorCount)
				fmt.Printf("    Level %d: %d nodes (%.1f%%)\n", level, count, percentage)
			}
		}
	}
}

func runBenchmark(args []string) {
	benchType := "comparison"
	if len(args) > 0 {
		benchType = args[0]
	}

	switch benchType {
	case "vector", "v":
		benchmarkVectorOps()
	case "index", "i":
		benchmarkIndexOps()
	case "comparison", "c":
		benchmarkComparison()
	default:
		fmt.Printf("❌ Unknown benchmark type: %s (supported: vector, index, comparison)\n", benchType)
	}
}

func benchmarkVectorOps() {
	fmt.Println("🏁 Running Vector Operations Benchmark...")

	ops := vector.NewVectorOps()
	dimensions := []int{128, 384, 768, 1536}
	iterations := 100000

	for _, dim := range dimensions {
		fmt.Printf("\n📏 Dimension: %d\n", dim)

		// Generate test vectors
		a := make(vector.Vector, dim)
		b := make(vector.Vector, dim)

		for i := range a {
			a[i] = rand.Float32()
			b[i] = rand.Float32()
		}

		// Benchmark Euclidean distance
		start := time.Now()
		for i := 0; i < iterations; i++ {
			result, err := ops.EuclideanDistance(a, b)
			if err != nil {
				log.Printf("Error in Euclidean distance: %v", err)
				continue
			}
			_ = result
		}
		euclideanTime := time.Since(start)

		// Benchmark Cosine distance
		start = time.Now()
		for i := 0; i < iterations; i++ {
			result, err := ops.CosineDistance(a, b)
			if err != nil {
				log.Printf("Error in Cosine distance: %v", err)
				continue
			}
			_ = result
		}
		cosineTime := time.Since(start)

		// Benchmark Dot product
		start = time.Now()
		for i := 0; i < iterations; i++ {
			result, err := ops.DotProduct(a, b)
			if err != nil {
				log.Printf("Error in Dot product: %v", err)
				continue
			}
			_ = result
		}
		dotTime := time.Since(start)

		fmt.Printf("  Euclidean: %v (%.0f ops/sec)\n",
			euclideanTime, float64(iterations)/euclideanTime.Seconds())
		fmt.Printf("  Cosine:    %v (%.0f ops/sec)\n",
			cosineTime, float64(iterations)/cosineTime.Seconds())
		fmt.Printf("  Dot:       %v (%.0f ops/sec)\n",
			dotTime, float64(iterations)/dotTime.Seconds())
	}
}

func benchmarkIndexOps() {
	fmt.Println("🏁 Running Index Operations Benchmark...")

	dimension := 768
	vectorCount := 10000
	k := 10

	// Generate test data
	vectors := make([]vector.Vector, vectorCount)
	for i := range vectors {
		vectors[i] = make(vector.Vector, dimension)
		for j := range vectors[i] {
			vectors[i][j] = rand.Float32()*2 - 1
		}
	}

	query := vectors[0]

	// Test Flat Index
	fmt.Printf("📊 Flat Index (%d vectors, %d dimensions):\n", vectorCount, dimension)
	flatConfig := index.IndexConfig{Distance: vector.EuclideanDistance}
	flatIndex := index.NewFlatIndex(flatConfig)

	start := time.Now()
	for i, vec := range vectors {
		flatIndex.Add(uint64(i), vec)
	}
	flatInsertTime := time.Since(start)

	start = time.Now()
	_, err := flatIndex.Search(query, k)
	flatSearchTime := time.Since(start)

	if err != nil {
		fmt.Printf("❌ Flat search error: %v\n", err)
	}

	fmt.Printf("  Insert: %v (%.0f vectors/sec)\n",
		flatInsertTime, float64(vectorCount)/flatInsertTime.Seconds())
	fmt.Printf("  Search: %v\n", flatSearchTime)

	// Test HNSW Index
	fmt.Printf("\n📊 HNSW Index:\n")
	hnswConfig := index.DefaultHNSWConfig()
	hnswIndex := index.NewHNSWIndex(hnswConfig)

	start = time.Now()
	for i, vec := range vectors {
		hnswIndex.Add(uint64(i), vec)
	}
	hnswInsertTime := time.Since(start)

	start = time.Now()
	_, err = hnswIndex.Search(query, k)
	hnswSearchTime := time.Since(start)

	if err != nil {
		fmt.Printf("❌ HNSW search error: %v\n", err)
	}

	fmt.Printf("  Insert: %v (%.0f vectors/sec)\n",
		hnswInsertTime, float64(vectorCount)/hnswInsertTime.Seconds())
	fmt.Printf("  Search: %v\n", hnswSearchTime)

	if hnswSearchTime < flatSearchTime {
		speedup := float64(flatSearchTime) / float64(hnswSearchTime)
		fmt.Printf("🚀 HNSW search speedup: %.2fx\n", speedup)
	}
}

func benchmarkComparison() {
	fmt.Println("🏁 Running Comprehensive Benchmark...")
	benchmarkVectorOps()
	benchmarkIndexOps()
}

func runTests(ops *vector.VectorOps) {
	fmt.Println("🧪 Running Basic Tests...")

	// Test vector operations
	a := vector.Vector{1, 2, 3}
	b := vector.Vector{4, 5, 6}

	euclidean, err := ops.EuclideanDistance(a, b)
	if err != nil {
		log.Printf("Error computing Euclidean distance: %v", err)
		euclidean = 0
	}
	cosine, err := ops.CosineDistance(a, b)
	if err != nil {
		log.Printf("Error computing Cosine distance: %v", err)
		cosine = 0
	}
	dot, err := ops.DotProduct(a, b)
	if err != nil {
		log.Printf("Error computing Dot product: %v", err)
		dot = 0
	}

	fmt.Printf("✅ Vector Operations Test:\n")
	fmt.Printf("  Vectors: %v, %v\n", a, b)
	fmt.Printf("  Euclidean Distance: %.6f\n", euclidean)
	fmt.Printf("  Cosine Distance: %.6f\n", cosine)
	fmt.Printf("  Dot Product: %.6f\n", dot)

	// Test normalization
	testVec := vector.Vector{3, 4, 0}
	originalNorm, err := ops.DotProduct(testVec, testVec)
	if err != nil {
		log.Printf("Error computing original norm: %v", err)
		originalNorm = 0
	}
	err = ops.Normalize(testVec)
	if err != nil {
		log.Printf("Error normalizing vector: %v", err)
	}
	newNorm, err := ops.DotProduct(testVec, testVec)
	if err != nil {
		log.Printf("Error computing new norm: %v", err)
		newNorm = 0
	}

	fmt.Printf("\n✅ Normalization Test:\n")
	fmt.Printf("  Original norm²: %.6f\n", originalNorm)
	fmt.Printf("  Normalized norm²: %.6f (should be ~1.0)\n", newNorm)

	if abs(newNorm-1.0) < 0.001 {
		fmt.Println("  ✅ Normalization successful")
	} else {
		fmt.Println("  ❌ Normalization failed")
	}
}

func abs(x float32) float32 {
	if x < 0 {
		return -x
	}
	return x
}

// These functions will be provided by the assembly file
func hasAVX2() bool {
	// Fallback implementation - will be overridden by assembly
	return false
}

func hasAVX512() bool {
	// Fallback implementation - will be overridden by assembly
	return false
}

func init() {
	log.SetFlags(log.LstdFlags | log.Lshortfile)
}
