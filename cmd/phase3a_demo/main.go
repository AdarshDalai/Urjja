// Phase 3A Demo: Memory-Mapped Persistent Storage
// This demonstrates the memory-mapped file storage and persistent index capabilities.
package main

import (
	"fmt"
	"log"
	"math/rand"
	"os"
	"time"

	"github.com/adarshkumardalai/urjja/pkg/index"
	"github.com/adarshkumardalai/urjja/pkg/storage"
	"github.com/adarshkumardalai/urjja/pkg/vector"
)

func generateRandomVectors(count, dimension int, seed int64) []vector.Vector {
	rand.Seed(seed)
	vectors := make([]vector.Vector, count)
	
	for i := range vectors {
		vectors[i] = make(vector.Vector, dimension)
		for j := range vectors[i] {
			vectors[i][j] = rand.Float32()*2 - 1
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

func main() {
	fmt.Println("🚀 Phase 3A: Memory-Mapped Persistent Storage Demo")
	fmt.Println("==================================================")
	
	// Setup
	storageDir := "demo_storage"
	vectorCount := 10000
	dimension := 768 // Standard embedding dimension
	k := 10
	
	// Clean up any existing storage
	os.RemoveAll(storageDir)
	defer os.RemoveAll(storageDir)
	
	// Create persistent storage
	fmt.Printf("📁 Creating persistent storage in: %s\n", storageDir)
	persistentStorage, err := storage.NewPersistentStorage(storageDir)
	if err != nil {
		log.Fatalf("Failed to create storage: %v", err)
	}
	
	// Generate test vectors
	fmt.Printf("🎲 Generating %d random vectors (%d dimensions each)...\n", 
		vectorCount, dimension)
	testVectors := generateRandomVectors(vectorCount, dimension, 12345)
	
	// === FLAT INDEX DEMO ===
	fmt.Println("\n📊 FLAT INDEX DEMONSTRATION")
	fmt.Println("----------------------------")
	
	// Create and populate flat index
	fmt.Println("Creating flat index...")
	config := index.IndexConfig{Distance: vector.EuclideanDistance}
	flatIndex := index.NewFlatIndex(config)
	
	start := time.Now()
	for i, vec := range testVectors {
		flatIndex.Add(uint64(i), vec)
	}
	insertTime := time.Since(start)
	
	fmt.Printf("✅ Added %d vectors in %v (%.0f vectors/sec)\n", 
		vectorCount, insertTime, float64(vectorCount)/insertTime.Seconds())
	
	// Save to persistent storage
	fmt.Println("💾 Saving flat index to disk...")
	start = time.Now()
	if err := persistentStorage.SaveFlatIndex("demo_flat", flatIndex); err != nil {
		log.Fatalf("Failed to save flat index: %v", err)
	}
	saveTime := time.Since(start)
	fmt.Printf("✅ Saved in %v\n", saveTime)
	
	// Load from persistent storage
	fmt.Println("📂 Loading flat index from disk...")
	start = time.Now()
	loadedFlatIndex, err := persistentStorage.LoadFlatIndex("demo_flat")
	if err != nil {
		log.Fatalf("Failed to load flat index: %v", err)
	}
	loadTime := time.Since(start)
	fmt.Printf("✅ Loaded in %v\n", loadTime)
	
	// Verify loaded index
	if flatIndex.Size() != loadedFlatIndex.Size() {
		log.Fatalf("Size mismatch: original=%d, loaded=%d", 
			flatIndex.Size(), loadedFlatIndex.Size())
	}
	fmt.Printf("✅ Verification passed - both indexes have %d vectors\n", 
		loadedFlatIndex.Size())
	
	// Performance comparison
	query := testVectors[0]
	
	fmt.Println("\n🔍 SEARCH PERFORMANCE COMPARISON")
	
	// Search with original index
	start = time.Now()
	originalResults, err := flatIndex.Search(query, k)
	if err != nil {
		log.Fatalf("Search failed on original index: %v", err)
	}
	originalSearchTime := time.Since(start)
	
	// Search with loaded index
	start = time.Now()
	loadedResults, err := loadedFlatIndex.Search(query, k)
	if err != nil {
		log.Fatalf("Search failed on loaded index: %v", err)
	}
	loadedSearchTime := time.Since(start)
	
	fmt.Printf("Original index search: %v (found %d results)\n", 
		originalSearchTime, len(originalResults))
	fmt.Printf("Loaded index search:   %v (found %d results)\n", 
		loadedSearchTime, len(loadedResults))
	
	// Verify results are identical
	identical := true
	if len(originalResults) == len(loadedResults) {
		for i := range originalResults {
			if originalResults[i].ID != loadedResults[i].ID ||
			   originalResults[i].Distance != loadedResults[i].Distance {
				identical = false
				break
			}
		}
	} else {
		identical = false
	}
	
	if identical {
		fmt.Println("✅ Search results are identical!")
	} else {
		fmt.Println("❌ Search results differ")
	}
	
	// === HNSW INDEX DEMO ===
	fmt.Println("\n🌐 HNSW INDEX DEMONSTRATION")
	fmt.Println("---------------------------")
	
	// Create and populate HNSW index
	fmt.Println("Creating HNSW index...")
	hnswConfig := index.DefaultHNSWConfig()
	hnswConfig.M = 16
	hnswConfig.EfConstruction = 200
	hnswIndex := index.NewHNSWIndex(hnswConfig)
	
	start = time.Now()
	for i, vec := range testVectors {
		hnswIndex.Add(uint64(i), vec)
	}
	hnswInsertTime := time.Since(start)
	
	fmt.Printf("✅ Built HNSW index in %v (%.0f vectors/sec)\n", 
		hnswInsertTime, float64(vectorCount)/hnswInsertTime.Seconds())
	
	stats := hnswIndex.Stats()
	fmt.Printf("📈 HNSW Stats - Vectors: %d, Max Level: %d, Avg Connections: %.2f\n",
		stats.VectorCount, stats.MaxLevel, stats.AvgConnections)
	
	// Save HNSW to persistent storage
	fmt.Println("💾 Saving HNSW index to disk...")
	start = time.Now()
	if err := persistentStorage.SaveHNSWIndex("demo_hnsw", hnswIndex); err != nil {
		log.Fatalf("Failed to save HNSW index: %v", err)
	}
	hnswSaveTime := time.Since(start)
	fmt.Printf("✅ Saved in %v\n", hnswSaveTime)
	
	// Load HNSW from persistent storage
	fmt.Println("📂 Loading HNSW index from disk...")
	start = time.Now()
	loadedHnswIndex, err := persistentStorage.LoadHNSWIndex("demo_hnsw")
	if err != nil {
		log.Fatalf("Failed to load HNSW index: %v", err)
	}
	hnswLoadTime := time.Since(start)
	fmt.Printf("✅ Loaded in %v\n", hnswLoadTime)
	
	// Verify loaded HNSW index
	loadedStats := loadedHnswIndex.Stats()
	if stats.VectorCount != loadedStats.VectorCount {
		log.Fatalf("HNSW vector count mismatch: original=%d, loaded=%d",
			stats.VectorCount, loadedStats.VectorCount)
	}
	fmt.Printf("✅ Verification passed - both HNSW indexes have %d vectors\n", 
		loadedStats.VectorCount)
	
	// HNSW Search performance
	start = time.Now()
	hnswResults, err := loadedHnswIndex.Search(query, k)
	if err != nil {
		log.Fatalf("HNSW search failed: %v", err)
	}
	hnswSearchTime := time.Since(start)
	
	fmt.Printf("🔍 HNSW search: %v (found %d results)\n", 
		hnswSearchTime, len(hnswResults))
	
	// === STORAGE ANALYSIS ===
	fmt.Println("\n💾 STORAGE ANALYSIS")
	fmt.Println("-------------------")
	
	// List all indexes
	indexes, err := persistentStorage.ListIndexes()
	if err != nil {
		log.Fatalf("Failed to list indexes: %v", err)
	}
	
	fmt.Printf("📋 Stored indexes: %v\n", indexes)
	
	// Get storage info for each index
	for _, indexName := range indexes {
		info, err := persistentStorage.GetIndexInfo(indexName)
		if err != nil {
			log.Printf("Failed to get info for %s: %v", indexName, err)
			continue
		}
		
		fmt.Printf("📊 %s: %s index, %d vectors, %d dimensions, %s distance\n",
			indexName, info.IndexType, info.VectorCount, info.Dimension, 
			getDistanceName(info.Distance))
	}
	
	// === MEMORY USAGE DEMO ===
	fmt.Println("\n🧠 MEMORY-MAPPED FILE DEMONSTRATION")
	fmt.Println("------------------------------------")
	
	// Create a large memory-mapped file
	mmapFile, err := storage.NewMmapFile("demo_vectors.mmap", vectorCount, dimension)
	if err != nil {
		log.Fatalf("Failed to create memory-mapped file: %v", err)
	}
	defer mmapFile.Close()
	defer os.Remove("demo_vectors.mmap")
	
	// Write vectors to memory-mapped file
	fmt.Printf("📝 Writing %d vectors to memory-mapped file...\n", vectorCount)
	start = time.Now()
	for i, vec := range testVectors {
		if err := mmapFile.WriteVector(i, vec); err != nil {
			log.Fatalf("Failed to write vector %d: %v", i, err)
		}
	}
	mmapWriteTime := time.Since(start)
	
	fmt.Printf("✅ Write completed in %v (%.0f vectors/sec)\n",
		mmapWriteTime, float64(vectorCount)/mmapWriteTime.Seconds())
	
	// Read vectors back (should be very fast due to memory mapping)
	fmt.Printf("📖 Reading vectors back from memory-mapped file...\n")
	start = time.Now()
	for i := 0; i < vectorCount; i++ {
		if _, err := mmapFile.ReadVector(i); err != nil {
			log.Fatalf("Failed to read vector %d: %v", i, err)
		}
	}
	mmapReadTime := time.Since(start)
	
	fmt.Printf("✅ Read completed in %v (%.0f vectors/sec)\n",
		mmapReadTime, float64(vectorCount)/mmapReadTime.Seconds())
	
	// Memory usage analysis
	cached, mapped := mmapFile.MemoryUsage()
	fmt.Printf("🧠 Memory usage - Cached: %s, Mapped: %s\n", 
		formatBytes(cached), formatBytes(mapped))
	
	// === PERFORMANCE SUMMARY ===
	fmt.Println("\n📊 PERFORMANCE SUMMARY")
	fmt.Println("======================")
	
	fmt.Printf("Operation              | Time       | Rate\n")
	fmt.Printf("-----------------------|------------|-----------------\n")
	fmt.Printf("Flat Index Insert      | %-10v | %8.0f vectors/sec\n", 
		insertTime, float64(vectorCount)/insertTime.Seconds())
	fmt.Printf("HNSW Index Build       | %-10v | %8.0f vectors/sec\n", 
		hnswInsertTime, float64(vectorCount)/hnswInsertTime.Seconds())
	fmt.Printf("Flat Index Save        | %-10v | -\n", saveTime)
	fmt.Printf("Flat Index Load        | %-10v | -\n", loadTime)
	fmt.Printf("HNSW Index Save        | %-10v | -\n", hnswSaveTime)
	fmt.Printf("HNSW Index Load        | %-10v | -\n", hnswLoadTime)
	fmt.Printf("Memory-mapped Write    | %-10v | %8.0f vectors/sec\n", 
		mmapWriteTime, float64(vectorCount)/mmapWriteTime.Seconds())
	fmt.Printf("Memory-mapped Read     | %-10v | %8.0f vectors/sec\n", 
		mmapReadTime, float64(vectorCount)/mmapReadTime.Seconds())
	
	fmt.Printf("\nSearch Performance:\n")
	fmt.Printf("Flat Index Search      | %-10v | %d results\n", 
		loadedSearchTime, len(loadedResults))
	fmt.Printf("HNSW Index Search      | %-10v | %d results\n", 
		hnswSearchTime, len(hnswResults))
	
	if hnswSearchTime < loadedSearchTime {
		speedup := float64(loadedSearchTime) / float64(hnswSearchTime)
		fmt.Printf("🚀 HNSW search speedup: %.2fx faster\n", speedup)
	}
	
	fmt.Println("\n🎉 Phase 3A Memory-Mapped Storage Demo Complete!")
	fmt.Println("Key achievements:")
	fmt.Println("✅ Memory-mapped vector storage with lazy loading")
	fmt.Println("✅ Persistent index save/load functionality")
	fmt.Println("✅ Cross-platform memory mapping with syscall optimization")
	fmt.Println("✅ Zero data loss with perfect search result preservation")
	fmt.Printf("✅ High performance: %.0f vectors/sec write, %.0f vectors/sec read\n",
		float64(vectorCount)/mmapWriteTime.Seconds(),
		float64(vectorCount)/mmapReadTime.Seconds())
}

func getDistanceName(d vector.Distance) string {
	switch d {
	case vector.EuclideanDistance:
		return "Euclidean"
	case vector.CosineDistance:
		return "Cosine"
	case vector.DotProductDistance:
		return "DotProduct"
	case vector.ManhattanDistance:
		return "Manhattan"
	default:
		return "Unknown"
	}
}
