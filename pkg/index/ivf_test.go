package index

import (
	"math/rand"
	"testing"

	"github.com/adarshkumardalai/urjja/pkg/vector"
)

// TestIVFIndexCreation tests basic IVF index creation and configuration
func TestIVFIndexCreation(t *testing.T) {
	// Test valid configuration
	config := IVFConfig{
		IndexConfig:  IndexConfig{Distance: vector.EuclideanDistance},
		NumClusters:  100,
		NumProbes:    10,
		StoreVectors: true,
	}

	index, err := NewIVFIndex(config)
	if err != nil {
		t.Fatalf("Failed to create IVF index: %v", err)
	}

	if index.numClusters != 100 {
		t.Errorf("Expected 100 clusters, got %d", index.numClusters)
	}

	if index.numProbes != 10 {
		t.Errorf("Expected 10 probes, got %d", index.numProbes)
	}

	// Test invalid configuration
	invalidConfig := IVFConfig{
		NumClusters: 0,
	}

	_, err = NewIVFIndex(invalidConfig)
	if err == nil {
		t.Error("Expected error for invalid configuration")
	}
}

// TestDefaultIVFConfig tests the default configuration generator
func TestDefaultIVFConfig(t *testing.T) {
	config := DefaultIVFConfig(128, 10000, vector.EuclideanDistance)

	if config.NumClusters <= 0 {
		t.Error("Expected positive number of clusters")
	}

	if config.NumProbes <= 0 {
		t.Error("Expected positive number of probes")
	}

	if config.NumProbes > config.NumClusters {
		t.Error("Number of probes should not exceed number of clusters")
	}

	// Test different expected vector counts
	configs := []struct {
		expectedVectors int
		minClusters     int
		maxClusters     int
	}{
		{100, 100, 100},
		{10000, 100, 10000},
		{1000000, 100, 65536},
	}

	for _, tc := range configs {
		config := DefaultIVFConfig(128, tc.expectedVectors, vector.EuclideanDistance)
		if config.NumClusters < tc.minClusters || config.NumClusters > tc.maxClusters {
			t.Errorf("For %d vectors, expected clusters between %d and %d, got %d",
				tc.expectedVectors, tc.minClusters, tc.maxClusters, config.NumClusters)
		}
	}
}

// TestIVFIndexTraining tests the training functionality
func TestIVFIndexTraining(t *testing.T) {
	config := IVFConfig{
		IndexConfig:  IndexConfig{Distance: vector.EuclideanDistance},
		NumClusters:  10,
		NumProbes:    3,
		StoreVectors: true,
	}

	index, err := NewIVFIndex(config)
	if err != nil {
		t.Fatalf("Failed to create IVF index: %v", err)
	}

	// Generate training vectors
	dimension := 128
	numTrainingVectors := 1000
	trainingVectors := generateRandomVectors(numTrainingVectors, dimension, 42)

	// Train the index
	err = index.Train(trainingVectors, 42)
	if err != nil {
		t.Fatalf("Failed to train IVF index: %v", err)
	}

	// Verify quantizer is trained
	if index.quantizer == nil {
		t.Error("Expected quantizer to be initialized after training")
	}

	if !index.quantizer.IsTrained() {
		t.Error("Expected quantizer to be trained")
	}

	// Test training with no vectors
	emptyIndex, _ := NewIVFIndex(config)
	err = emptyIndex.Train([]vector.Vector{}, 42)
	if err == nil {
		t.Error("Expected error when training with no vectors")
	}
}

// TestIVFIndexAddAndSearch tests adding vectors and searching
func TestIVFIndexAddAndSearch(t *testing.T) {
	config := IVFConfig{
		IndexConfig:  IndexConfig{Distance: vector.EuclideanDistance},
		NumClusters:  20,
		NumProbes:    5,
		StoreVectors: true,
	}

	index, err := NewIVFIndex(config)
	if err != nil {
		t.Fatalf("Failed to create IVF index: %v", err)
	}

	// Generate vectors
	dimension := 64
	numVectors := 1000
	vectors := generateRandomVectors(numVectors+500, dimension, 123) // Extra for training

	// Train with first 500 vectors
	trainingVectors := vectors[:500]
	err = index.Train(trainingVectors, 123)
	if err != nil {
		t.Fatalf("Failed to train index: %v", err)
	}

	// Add vectors to index
	testVectors := vectors[500:1500] // Use remaining 1000 vectors
	for i, vec := range testVectors {
		err := index.Add(uint64(i), vec)
		if err != nil {
			t.Fatalf("Failed to add vector %d: %v", i, err)
		}
	}

	// Verify size
	if index.Size() != numVectors {
		t.Errorf("Expected size %d, got %d", numVectors, index.Size())
	}

	// Test search
	queryVector := testVectors[0] // Use first vector as query
	results, err := index.Search(queryVector, 10)
	if err != nil {
		t.Fatalf("Search failed: %v", err)
	}

	if len(results) == 0 {
		t.Error("Expected at least one search result")
	}

	// First result should be the query vector itself (distance 0)
	if results[0].ID != 0 || results[0].Distance > 0.001 {
		t.Errorf("Expected first result to be query vector (ID=0, distance≈0), got ID=%d, distance=%f",
			results[0].ID, results[0].Distance)
	}

	// Test search before training
	untrainedIndex, _ := NewIVFIndex(config)
	_, err = untrainedIndex.Search(queryVector, 10)
	if err == nil {
		t.Error("Expected error when searching untrained index")
	}

	// Test adding before training
	err = untrainedIndex.Add(1, queryVector)
	if err == nil {
		t.Error("Expected error when adding to untrained index")
	}
}

// TestIVFIndexRemove tests vector removal
func TestIVFIndexRemove(t *testing.T) {
	config := IVFConfig{
		IndexConfig:  IndexConfig{Distance: vector.EuclideanDistance},
		NumClusters:  10,
		NumProbes:    3,
		StoreVectors: true,
	}

	index, err := NewIVFIndex(config)
	if err != nil {
		t.Fatalf("Failed to create IVF index: %v", err)
	}

	// Generate and add vectors
	dimension := 32
	vectors := generateRandomVectors(100, dimension, 456)

	// Train first
	err = index.Train(vectors[:50], 456)
	if err != nil {
		t.Fatalf("Failed to train index: %v", err)
	}

	// Add vectors
	for i, vec := range vectors[50:] {
		err := index.Add(uint64(i), vec)
		if err != nil {
			t.Fatalf("Failed to add vector %d: %v", i, err)
		}
	}

	initialSize := index.Size()

	// Remove a vector
	err = index.Remove(5)
	if err != nil {
		t.Fatalf("Failed to remove vector: %v", err)
	}

	if index.Size() != initialSize-1 {
		t.Errorf("Expected size %d after removal, got %d", initialSize-1, index.Size())
	}

	// Try to remove non-existent vector
	err = index.Remove(9999)
	if err == nil {
		t.Error("Expected error when removing non-existent vector")
	}
}

// TestIVFIndexStats tests statistics collection
func TestIVFIndexStats(t *testing.T) {
	config := IVFConfig{
		IndexConfig:  IndexConfig{Distance: vector.EuclideanDistance},
		NumClusters:  10,
		NumProbes:    3,
		StoreVectors: true,
	}

	index, err := NewIVFIndex(config)
	if err != nil {
		t.Fatalf("Failed to create IVF index: %v", err)
	}

	// Generate and add vectors
	dimension := 32
	vectors := generateRandomVectors(200, dimension, 789)

	err = index.Train(vectors[:100], 789)
	if err != nil {
		t.Fatalf("Failed to train index: %v", err)
	}

	// Add remaining vectors
	for i, vec := range vectors[100:] {
		err := index.Add(uint64(i), vec)
		if err != nil {
			t.Fatalf("Failed to add vector %d: %v", i, err)
		}
	}

	// Get statistics
	stats := index.GetIVFStats()

	if stats.NumClusters != 10 {
		t.Errorf("Expected 10 clusters, got %d", stats.NumClusters)
	}

	if stats.NumProbes != 3 {
		t.Errorf("Expected 3 probes, got %d", stats.NumProbes)
	}

	if stats.TotalVectors != 100 {
		t.Errorf("Expected 100 vectors, got %d", stats.TotalVectors)
	}

	if stats.AvgClusterSize != 10.0 {
		t.Errorf("Expected average cluster size 10.0, got %f", stats.AvgClusterSize)
	}

	if stats.MemoryUsage <= 0 {
		t.Error("Expected positive memory usage estimate")
	}

	// Test cluster distribution
	distribution := index.GetClusterDistribution()
	if len(distribution) != 10 {
		t.Errorf("Expected distribution for 10 clusters, got %d", len(distribution))
	}

	totalInDistribution := 0
	for _, count := range distribution {
		totalInDistribution += count
	}

	if totalInDistribution != 100 {
		t.Errorf("Expected total 100 vectors in distribution, got %d", totalInDistribution)
	}
}

// TestIVFIndexSetNumProbes tests changing the number of probes
func TestIVFIndexSetNumProbes(t *testing.T) {
	config := IVFConfig{
		IndexConfig:  IndexConfig{Distance: vector.EuclideanDistance},
		NumClusters:  20,
		NumProbes:    5,
		StoreVectors: true,
	}

	index, err := NewIVFIndex(config)
	if err != nil {
		t.Fatalf("Failed to create IVF index: %v", err)
	}

	// Test valid probe counts
	index.SetNumProbes(10)
	if index.numProbes != 10 {
		t.Errorf("Expected 10 probes, got %d", index.numProbes)
	}

	// Test invalid probe counts (should not change)
	index.SetNumProbes(0)
	if index.numProbes != 10 {
		t.Error("Probe count should not change for invalid values")
	}

	index.SetNumProbes(25) // More than clusters
	if index.numProbes != 10 {
		t.Error("Probe count should not exceed number of clusters")
	}
}

// TestIVFIndexDistanceMetrics tests different distance metrics
func TestIVFIndexDistanceMetrics(t *testing.T) {
	dimension := 64
	numVectors := 100

	metrics := []vector.Distance{
		vector.EuclideanDistance,
		vector.CosineDistance,
		vector.DotProductDistance,
	}

	for _, metric := range metrics {
		config := IVFConfig{
			IndexConfig:  IndexConfig{Distance: metric},
			NumClusters:  10,
			NumProbes:    3,
			StoreVectors: true,
		}

		index, err := NewIVFIndex(config)
		if err != nil {
			t.Fatalf("Failed to create IVF index for metric %v: %v", metric, err)
		}

		// Generate vectors
		vectors := generateRandomVectors(numVectors+50, dimension, int64(metric))

		// Train
		err = index.Train(vectors[:50], int64(metric))
		if err != nil {
			t.Fatalf("Failed to train index for metric %v: %v", metric, err)
		}

		// Add vectors
		for i, vec := range vectors[50:] {
			err := index.Add(uint64(i), vec)
			if err != nil {
				t.Fatalf("Failed to add vector for metric %v: %v", metric, err)
			}
		}

		// Search
		results, err := index.Search(vectors[50], 5)
		if err != nil {
			t.Fatalf("Search failed for metric %v: %v", metric, err)
		}

		if len(results) == 0 {
			t.Errorf("No results found for metric %v", metric)
		}

		// Verify distances are reasonable
		for i, result := range results {
			if i > 0 && result.Distance < results[i-1].Distance {
				t.Errorf("Results not sorted by distance for metric %v", metric)
			}
		}
	}
}

// BenchmarkIVFIndexSearch benchmarks search performance
func BenchmarkIVFIndexSearch(b *testing.B) {
	config := IVFConfig{
		IndexConfig:  IndexConfig{Distance: vector.EuclideanDistance},
		NumClusters:  100,
		NumProbes:    10,
		StoreVectors: true,
	}

	index, err := NewIVFIndex(config)
	if err != nil {
		b.Fatalf("Failed to create IVF index: %v", err)
	}

	// Setup test data
	dimension := 128
	numVectors := 10000
	vectors := generateRandomVectors(numVectors+1000, dimension, 999)

	// Train
	err = index.Train(vectors[:1000], 999)
	if err != nil {
		b.Fatalf("Failed to train index: %v", err)
	}

	// Add vectors
	for i, vec := range vectors[1000:] {
		err := index.Add(uint64(i), vec)
		if err != nil {
			b.Fatalf("Failed to add vector: %v", err)
		}
	}

	query := vectors[0]

	b.ResetTimer()
	b.ReportAllocs()

	for i := 0; i < b.N; i++ {
		_, err := index.Search(query, 10)
		if err != nil {
			b.Fatalf("Search failed: %v", err)
		}
	}
}

// BenchmarkIVFIndexAdd benchmarks vector addition performance
func BenchmarkIVFIndexAdd(b *testing.B) {
	config := IVFConfig{
		IndexConfig:  IndexConfig{Distance: vector.EuclideanDistance},
		NumClusters:  100,
		NumProbes:    10,
		StoreVectors: true,
	}

	index, err := NewIVFIndex(config)
	if err != nil {
		b.Fatalf("Failed to create IVF index: %v", err)
	}

	dimension := 128
	vectors := generateRandomVectors(1000+b.N, dimension, 888)

	// Train first
	err = index.Train(vectors[:1000], 888)
	if err != nil {
		b.Fatalf("Failed to train index: %v", err)
	}

	b.ResetTimer()
	b.ReportAllocs()

	for i := 0; i < b.N; i++ {
		err := index.Add(uint64(i), vectors[1000+i])
		if err != nil {
			b.Fatalf("Failed to add vector: %v", err)
		}
	}
}

// Helper function to generate random vectors for testing
func generateRandomVectors(count, dimension int, seed int64) []vector.Vector {
	rng := rand.New(rand.NewSource(seed))
	vectors := make([]vector.Vector, count)

	for i := 0; i < count; i++ {
		vec := make(vector.Vector, dimension)
		for j := 0; j < dimension; j++ {
			vec[j] = rng.Float32()*2 - 1 // Random values between -1 and 1
		}
		vectors[i] = vec
	}

	return vectors
}
