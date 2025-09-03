package index

import (
	"math"
	"math/rand"
	"testing"
	"time"

	"github.com/adarshkumardalai/urjja/pkg/vector"
)

const testEpsilon = 1e-5

// Test data generation
func generateTestVectors(count, dimension int, seed int64) []vector.Vector {
	rand.Seed(seed)
	vectors := make([]vector.Vector, count)
	
	for i := range vectors {
		vectors[i] = make(vector.Vector, dimension)
		for j := range vectors[i] {
			vectors[i][j] = rand.Float32()*2 - 1 // Range [-1, 1]
		}
	}
	
	return vectors
}

func generateTestVectorsWithIDs(count, dimension int, seed int64) ([]uint64, []vector.Vector) {
	vectors := generateTestVectors(count, dimension, seed)
	ids := make([]uint64, count)
	
	for i := range ids {
		ids[i] = uint64(i + 1) // Start from 1 to avoid zero ID issues
	}
	
	return ids, vectors
}

// Tests for FlatIndex

func TestFlatIndex_Basic(t *testing.T) {
	config := IndexConfig{Distance: vector.EuclideanDistance}
	index := NewFlatIndex(config)
	
	// Test empty index
	if index.Size() != 0 {
		t.Errorf("New index should be empty, got size %d", index.Size())
	}
	
	// Test search on empty index
	query := vector.Vector{1, 2, 3}
	_, err := index.Search(query, 5)
	if err != ErrEmptyIndex {
		t.Errorf("Expected ErrEmptyIndex, got %v", err)
	}
	
	// Add some vectors
	testVectors := []vector.Vector{
		{1, 0, 0},
		{0, 1, 0},
		{0, 0, 1},
		{1, 1, 1},
	}
	
	for i, vec := range testVectors {
		err := index.Add(uint64(i), vec)
		if err != nil {
			t.Errorf("Failed to add vector %d: %v", i, err)
		}
	}
	
	if index.Size() != len(testVectors) {
		t.Errorf("Index size mismatch: expected %d, got %d", len(testVectors), index.Size())
	}
}

func TestFlatIndex_Search(t *testing.T) {
	config := IndexConfig{Distance: vector.EuclideanDistance}
	index := NewFlatIndex(config)
	
	// Add test vectors
	testVectors := []vector.Vector{
		{1, 0, 0}, // ID 0
		{0, 1, 0}, // ID 1
		{0, 0, 1}, // ID 2
		{2, 0, 0}, // ID 3 - closest to query
		{-1, 0, 0}, // ID 4
	}
	
	for i, vec := range testVectors {
		index.Add(uint64(i), vec)
	}
	
	// Search with query closest to vector 3
	query := vector.Vector{1.9, 0, 0}
	results, err := index.Search(query, 3)
	
	if err != nil {
		t.Errorf("Search failed: %v", err)
	}
	
	if len(results) != 3 {
		t.Errorf("Expected 3 results, got %d", len(results))
	}
	
	// First result should be ID 3 (closest)
	if results[0].ID != 3 {
		t.Errorf("Expected first result ID 3, got %d", results[0].ID)
	}
	
	// Results should be sorted by distance (ascending)
	for i := 1; i < len(results); i++ {
		if results[i].Distance < results[i-1].Distance {
			t.Errorf("Results not sorted by distance: %f < %f at position %d", 
				results[i].Distance, results[i-1].Distance, i)
		}
	}
}

func TestFlatIndex_DifferentMetrics(t *testing.T) {
	testCases := []struct {
		name   string
		metric vector.Distance
	}{
		{"Euclidean", vector.EuclideanDistance},
		{"Cosine", vector.CosineDistance},
		{"DotProduct", vector.DotProductDistance},
		{"Manhattan", vector.ManhattanDistance},
	}
	
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			config := IndexConfig{Distance: tc.metric}
			index := NewFlatIndex(config)
			
			// Add normalized vectors for cosine similarity
			testVectors := []vector.Vector{
				{1, 0, 0},
				{0, 1, 0},
				{0.707, 0.707, 0}, // 45 degree angle
			}
			
			ops := vector.NewVectorOps()
			for _, vec := range testVectors {
				if tc.metric == vector.CosineDistance {
					ops.Normalize(vec)
				}
			}
			
			for i, vec := range testVectors {
				index.Add(uint64(i), vec)
			}
			
			query := vector.Vector{0.9, 0.1, 0}
			if tc.metric == vector.CosineDistance {
				ops.Normalize(query)
			}
			
			results, err := index.Search(query, 2)
			if err != nil {
				t.Errorf("Search failed for metric %s: %v", tc.name, err)
			}
			
			if len(results) == 0 {
				t.Errorf("No results for metric %s", tc.name)
			}
		})
	}
}

func TestFlatIndex_Remove(t *testing.T) {
	config := IndexConfig{Distance: vector.EuclideanDistance}
	index := NewFlatIndex(config)
	
	// Add vectors
	for i := 0; i < 5; i++ {
		vec := vector.Vector{float32(i), 0, 0}
		index.Add(uint64(i), vec)
	}
	
	initialSize := index.Size()
	
	// Remove a vector
	err := index.Remove(2)
	if err != nil {
		t.Errorf("Remove failed: %v", err)
	}
	
	if index.Size() != initialSize-1 {
		t.Errorf("Size not updated after remove: expected %d, got %d", 
			initialSize-1, index.Size())
	}
	
	// Verify removed vector is not in search results
	query := vector.Vector{2, 0, 0}
	results, err := index.Search(query, 10)
	if err != nil {
		t.Errorf("Search after remove failed: %v", err)
	}
	
	for _, result := range results {
		if result.ID == 2 {
			t.Errorf("Removed vector still appears in search results")
		}
	}
}

func TestFlatIndex_BatchSearch(t *testing.T) {
	config := IndexConfig{Distance: vector.EuclideanDistance}
	index := NewFlatIndex(config)
	
	// Add test data
	ids, vectors := generateTestVectorsWithIDs(100, 10, 42)
	for i, vec := range vectors {
		index.Add(ids[i], vec)
	}
	
	// Generate queries
	queries := generateTestVectors(5, 10, 123)
	
	results, err := index.BatchSearch(queries, 10)
	if err != nil {
		t.Errorf("Batch search failed: %v", err)
	}
	
	if len(results) != len(queries) {
		t.Errorf("Batch search result count mismatch: expected %d, got %d", 
			len(queries), len(results))
	}
	
	// Verify each query has results
	for i, queryResults := range results {
		if len(queryResults) == 0 {
			t.Errorf("No results for query %d", i)
		}
		
		if len(queryResults) > 10 {
			t.Errorf("Too many results for query %d: %d", i, len(queryResults))
		}
		
		// Verify results are sorted
		for j := 1; j < len(queryResults); j++ {
			if queryResults[j].Distance < queryResults[j-1].Distance {
				t.Errorf("Query %d results not sorted at position %d", i, j)
			}
		}
	}
}

func TestFlatIndex_Iterator(t *testing.T) {
	config := IndexConfig{Distance: vector.EuclideanDistance}
	index := NewFlatIndex(config)
	
	// Add test vectors
	testCount := 10
	for i := 0; i < testCount; i++ {
		vec := vector.Vector{float32(i), float32(i * 2), float32(i * 3)}
		index.Add(uint64(i), vec)
	}
	
	// Test iteration
	iter := index.NewIterator()
	visited := make(map[uint64]bool)
	count := 0
	
	for {
		id, vec, hasNext := iter.Next()
		if !hasNext {
			break
		}
		
		if visited[id] {
			t.Errorf("ID %d visited twice", id)
		}
		visited[id] = true
		
		if vec == nil {
			t.Errorf("Nil vector for ID %d", id)
		}
		
		count++
	}
	
	if count != testCount {
		t.Errorf("Iterator count mismatch: expected %d, got %d", testCount, count)
	}
	
	// Test reset
	iter.Reset()
	id, vec, hasNext := iter.Next()
	if !hasNext {
		t.Errorf("Iterator reset failed")
	}
	
	if vec == nil {
		t.Errorf("Nil vector after reset")
	}
	
	_ = id // Avoid unused variable error
}

func TestFlatIndex_Stats(t *testing.T) {
	config := IndexConfig{Distance: vector.EuclideanDistance}
	index := NewFlatIndex(config)
	
	// Test empty index stats
	stats := index.Stats()
	if stats.VectorCount != 0 {
		t.Errorf("Empty index should have 0 vectors, got %d", stats.VectorCount)
	}
	
	// Add vectors
	dimension := 128
	count := 50
	
	for i := 0; i < count; i++ {
		vec := make(vector.Vector, dimension)
		for j := range vec {
			vec[j] = rand.Float32()
		}
		index.Add(uint64(i), vec)
	}
	
	stats = index.Stats()
	if stats.VectorCount != count {
		t.Errorf("Vector count mismatch: expected %d, got %d", count, stats.VectorCount)
	}
	
	if stats.Dimension != dimension {
		t.Errorf("Dimension mismatch: expected %d, got %d", dimension, stats.Dimension)
	}
	
	if stats.MemoryUsage <= 0 {
		t.Errorf("Memory usage should be positive, got %d", stats.MemoryUsage)
	}
}

// Tests for HNSWIndex

func TestHNSWIndex_Basic(t *testing.T) {
	config := DefaultHNSWConfig()
	index := NewHNSWIndex(config)
	
	// Test empty index
	if index.Size() != 0 {
		t.Errorf("New HNSW index should be empty, got size %d", index.Size())
	}
	
	// Add vectors
	testVectors := []vector.Vector{
		{1, 0, 0},
		{0, 1, 0},
		{0, 0, 1},
		{1, 1, 1},
	}
	
	for i, vec := range testVectors {
		err := index.Add(uint64(i), vec)
		if err != nil {
			t.Errorf("Failed to add vector %d to HNSW: %v", i, err)
		}
	}
	
	if index.Size() != len(testVectors) {
		t.Errorf("HNSW index size mismatch: expected %d, got %d", 
			len(testVectors), index.Size())
	}
}

func TestHNSWIndex_Search(t *testing.T) {
	config := DefaultHNSWConfig()
	config.M = 8
	config.EfConstruction = 100
	index := NewHNSWIndex(config)
	
	// Add more vectors for meaningful HNSW structure
	dimension := 10
	count := 100
	ids, vectors := generateTestVectorsWithIDs(count, dimension, 42)
	
	for i, vec := range vectors {
		err := index.Add(ids[i], vec)
		if err != nil {
			t.Errorf("Failed to add vector %d to HNSW: %v", i, err)
		}
	}
	
	// Search test
	query := vectors[0] // Use first vector as query
	results, err := index.Search(query, 10)
	
	if err != nil {
		t.Errorf("HNSW search failed: %v", err)
	}
	
	if len(results) == 0 {
		t.Errorf("HNSW search returned no results")
	}
	
	// First result should be the exact match (distance ~0)
	if results[0].Distance > testEpsilon {
		t.Errorf("First result should be exact match, got distance %f", results[0].Distance)
	}
	
	// Results should be sorted
	for i := 1; i < len(results); i++ {
		if results[i].Distance < results[i-1].Distance {
			t.Errorf("HNSW results not sorted by distance")
		}
	}
}

func TestHNSWIndex_Remove(t *testing.T) {
	config := DefaultHNSWConfig()
	index := NewHNSWIndex(config)
	
	// Add vectors
	testVectors := []vector.Vector{
		{1, 0, 0},
		{0, 1, 0},
		{0, 0, 1},
		{1, 1, 1},
		{2, 2, 2},
	}
	
	for i, vec := range testVectors {
		index.Add(uint64(i), vec)
	}
	
	initialSize := index.Size()
	
	// Remove a vector
	err := index.Remove(2)
	if err != nil {
		t.Errorf("HNSW remove failed: %v", err)
	}
	
	if index.Size() != initialSize-1 {
		t.Errorf("HNSW size not updated after remove: expected %d, got %d",
			initialSize-1, index.Size())
	}
	
	// Verify removed vector doesn't appear in search
	query := vector.Vector{0, 0, 1}
	results, err := index.Search(query, 10)
	if err != nil {
		t.Errorf("Search after HNSW remove failed: %v", err)
	}
	
	for _, result := range results {
		if result.ID == 2 {
			t.Errorf("Removed vector still appears in HNSW search results")
		}
	}
}

func TestHNSWIndex_Stats(t *testing.T) {
	config := DefaultHNSWConfig()
	config.Seed = 12345 // For reproducible results
	index := NewHNSWIndex(config)
	
	// Add vectors to create multi-level structure
	count := 100
	dimension := 50
	
	for i := 0; i < count; i++ {
		vec := make(vector.Vector, dimension)
		for j := range vec {
			vec[j] = rand.Float32()
		}
		index.Add(uint64(i), vec)
	}
	
	stats := index.Stats()
	
	if stats.VectorCount != count {
		t.Errorf("HNSW stats vector count mismatch: expected %d, got %d",
			count, stats.VectorCount)
	}
	
	if stats.MaxLevel < 0 {
		t.Errorf("HNSW max level should be non-negative, got %d", stats.MaxLevel)
	}
	
	if len(stats.LevelStats) == 0 {
		t.Errorf("HNSW should have level statistics")
	}
	
	if stats.AvgConnections <= 0 {
		t.Errorf("HNSW average connections should be positive, got %f", stats.AvgConnections)
	}
	
	// Verify level statistics add up to total count
	totalFromLevels := 0
	for _, levelCount := range stats.LevelStats {
		totalFromLevels += levelCount
	}
	
	if totalFromLevels != count {
		t.Errorf("Level statistics don't add up: expected %d, got %d",
			count, totalFromLevels)
	}
}

// Comparative tests between FlatIndex and HNSWIndex

func TestIndex_Comparison(t *testing.T) {
	dimension := 100
	count := 500
	k := 10
	
	// Generate test data
	ids, vectors := generateTestVectorsWithIDs(count, dimension, 42)
	
	// Create both indexes
	flatConfig := IndexConfig{Distance: vector.EuclideanDistance}
	flatIndex := NewFlatIndex(flatConfig)
	
	hnswConfig := DefaultHNSWConfig()
	hnswIndex := NewHNSWIndex(hnswConfig)
	
	// Add vectors to both indexes
	for i, vec := range vectors {
		flatIndex.Add(ids[i], vec)
		hnswIndex.Add(ids[i], vec)
	}
	
	// Compare search results
	query := vectors[0] // Use first vector as query
	
	flatResults, err := flatIndex.Search(query, k)
	if err != nil {
		t.Errorf("Flat search failed: %v", err)
	}
	
	hnswResults, err := hnswIndex.Search(query, k)
	if err != nil {
		t.Errorf("HNSW search failed: %v", err)
	}
	
	if len(flatResults) != len(hnswResults) {
		t.Errorf("Result count mismatch: flat=%d, hnsw=%d", 
			len(flatResults), len(hnswResults))
	}
	
	// Both should find the exact match as first result
	if math.Abs(float64(flatResults[0].Distance)) > testEpsilon {
		t.Errorf("Flat index should find exact match, got distance %f", flatResults[0].Distance)
	}
	
	if math.Abs(float64(hnswResults[0].Distance)) > testEpsilon {
		t.Errorf("HNSW index should find exact match, got distance %f", hnswResults[0].Distance)
	}
	
	// Calculate recall: what fraction of flat results are in HNSW results
	hnswIDs := make(map[uint64]bool)
	for _, result := range hnswResults {
		hnswIDs[result.ID] = true
	}
	
	matches := 0
	for _, result := range flatResults {
		if hnswIDs[result.ID] {
			matches++
		}
	}
	
	recall := float64(matches) / float64(len(flatResults))
	if recall < 0.8 { // HNSW should achieve at least 80% recall
		t.Errorf("HNSW recall too low: %f", recall)
	}
	
	t.Logf("HNSW recall: %.3f", recall)
}

// Performance comparison test (not a strict benchmark, just sanity check)
func TestIndex_PerformanceBaseline(t *testing.T) {
	if testing.Short() {
		t.Skip("Skipping performance test in short mode")
	}
	
	dimension := 768 // Common embedding dimension
	count := 1000
	k := 10
	
	// Generate test data
	ids, vectors := generateTestVectorsWithIDs(count, dimension, 42)
	query := vectors[0]
	
	// Test flat index
	flatConfig := IndexConfig{Distance: vector.EuclideanDistance}
	flatIndex := NewFlatIndex(flatConfig)
	
	start := time.Now()
	for i, vec := range vectors {
		flatIndex.Add(ids[i], vec)
	}
	flatInsertTime := time.Since(start)
	
	start = time.Now()
	_, err := flatIndex.Search(query, k)
	flatSearchTime := time.Since(start)
	
	if err != nil {
		t.Errorf("Flat search failed: %v", err)
	}
	
	// Test HNSW index
	hnswConfig := DefaultHNSWConfig()
	hnswIndex := NewHNSWIndex(hnswConfig)
	
	start = time.Now()
	for i, vec := range vectors {
		hnswIndex.Add(ids[i], vec)
	}
	hnswInsertTime := time.Since(start)
	
	start = time.Now()
	_, err = hnswIndex.Search(query, k)
	hnswSearchTime := time.Since(start)
	
	if err != nil {
		t.Errorf("HNSW search failed: %v", err)
	}
	
	t.Logf("Performance comparison:")
	t.Logf("Flat  - Insert: %v, Search: %v", flatInsertTime, flatSearchTime)
	t.Logf("HNSW  - Insert: %v, Search: %v", hnswInsertTime, hnswSearchTime)
	t.Logf("HNSW search speedup: %.2fx", float64(flatSearchTime)/float64(hnswSearchTime))
	
	// HNSW should be faster for search (even with this small dataset)
	// But insert might be slower due to graph construction
	if hnswSearchTime > flatSearchTime {
		t.Logf("Warning: HNSW search slower than flat (expected for small datasets)")
	}
}
