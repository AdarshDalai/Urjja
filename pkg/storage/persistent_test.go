package storage

import (
	"testing"

	"github.com/adarshkumardalai/urjja/pkg/index"
	"github.com/adarshkumardalai/urjja/pkg/vector"
)

func TestPersistentStorage_SaveLoadFlatIndex(t *testing.T) {
	tempDir := t.TempDir()
	
	// Create persistent storage
	storage, err := NewPersistentStorage(tempDir)
	if err != nil {
		t.Fatalf("Failed to create persistent storage: %v", err)
	}
	
	// Create a flat index with test data
	config := index.IndexConfig{Distance: vector.EuclideanDistance}
	originalIndex := index.NewFlatIndex(config)
	
	// Add test vectors
	testVectors := generateTestVectors(50, 128, 42)
	for i, vec := range testVectors {
		originalIndex.Add(uint64(i), vec)
	}
	
	// Save the index
	indexName := "test_flat_index"
	if err := storage.SaveFlatIndex(indexName, originalIndex); err != nil {
		t.Fatalf("Failed to save flat index: %v", err)
	}
	
	// Load the index
	loadedIndex, err := storage.LoadFlatIndex(indexName)
	if err != nil {
		t.Fatalf("Failed to load flat index: %v", err)
	}
	
	// Verify the loaded index matches the original
	if originalIndex.Size() != loadedIndex.Size() {
		t.Errorf("Size mismatch: original=%d, loaded=%d", 
			originalIndex.Size(), loadedIndex.Size())
	}
	
	// Test search results to verify vectors are the same
	query := testVectors[0]
	originalResults, err := originalIndex.Search(query, 5)
	if err != nil {
		t.Fatalf("Failed to search original index: %v", err)
	}
	
	loadedResults, err := loadedIndex.Search(query, 5)
	if err != nil {
		t.Fatalf("Failed to search loaded index: %v", err)
	}
	
	if len(originalResults) != len(loadedResults) {
		t.Errorf("Search result count mismatch: original=%d, loaded=%d",
			len(originalResults), len(loadedResults))
	}
	
	// Verify search results are identical
	for i, orig := range originalResults {
		loaded := loadedResults[i]
		if orig.ID != loaded.ID {
			t.Errorf("Result %d ID mismatch: original=%d, loaded=%d", 
				i, orig.ID, loaded.ID)
		}
		if orig.Distance != loaded.Distance {
			t.Errorf("Result %d distance mismatch: original=%f, loaded=%f", 
				i, orig.Distance, loaded.Distance)
		}
	}
}

func TestPersistentStorage_SaveLoadHNSWIndex(t *testing.T) {
	tempDir := t.TempDir()
	
	// Create persistent storage
	storage, err := NewPersistentStorage(tempDir)
	if err != nil {
		t.Fatalf("Failed to create persistent storage: %v", err)
	}
	
	// Create an HNSW index with test data
	config := index.DefaultHNSWConfig()
	config.M = 8
	config.EfConstruction = 100
	originalIndex := index.NewHNSWIndex(config)
	
	// Add test vectors
	testVectors := generateTestVectors(100, 64, 123)
	for i, vec := range testVectors {
		originalIndex.Add(uint64(i), vec)
	}
	
	// Save the index
	indexName := "test_hnsw_index"
	if err := storage.SaveHNSWIndex(indexName, originalIndex); err != nil {
		t.Fatalf("Failed to save HNSW index: %v", err)
	}
	
	// Load the index
	loadedIndex, err := storage.LoadHNSWIndex(indexName)
	if err != nil {
		t.Fatalf("Failed to load HNSW index: %v", err)
	}
	
	// Verify the loaded index matches the original
	originalStats := originalIndex.Stats()
	loadedStats := loadedIndex.Stats()
	
	if originalStats.VectorCount != loadedStats.VectorCount {
		t.Errorf("Vector count mismatch: original=%d, loaded=%d", 
			originalStats.VectorCount, loadedStats.VectorCount)
	}
	
	// Test search functionality
	query := testVectors[0]
	originalResults, err := originalIndex.Search(query, 10)
	if err != nil {
		t.Fatalf("Failed to search original HNSW index: %v", err)
	}
	
	loadedResults, err := loadedIndex.Search(query, 10)
	if err != nil {
		t.Fatalf("Failed to search loaded HNSW index: %v", err)
	}
	
	// HNSW results might not be identical due to graph reconstruction,
	// but the first result (exact match) should be the same
	if len(originalResults) > 0 && len(loadedResults) > 0 {
		if originalResults[0].ID != loadedResults[0].ID {
			t.Errorf("First result ID mismatch: original=%d, loaded=%d", 
				originalResults[0].ID, loadedResults[0].ID)
		}
	}
	
	// Verify that the loaded index can perform searches
	if len(loadedResults) == 0 {
		t.Error("Loaded HNSW index returned no search results")
	}
}

func TestPersistentStorage_EmptyIndexes(t *testing.T) {
	tempDir := t.TempDir()
	
	storage, err := NewPersistentStorage(tempDir)
	if err != nil {
		t.Fatalf("Failed to create persistent storage: %v", err)
	}
	
	// Test empty flat index
	emptyFlat := index.NewFlatIndex(index.IndexConfig{Distance: vector.EuclideanDistance})
	if err := storage.SaveFlatIndex("empty_flat", emptyFlat); err != nil {
		t.Fatalf("Failed to save empty flat index: %v", err)
	}
	
	loadedFlat, err := storage.LoadFlatIndex("empty_flat")
	if err != nil {
		t.Fatalf("Failed to load empty flat index: %v", err)
	}
	
	if loadedFlat.Size() != 0 {
		t.Errorf("Empty flat index should have size 0, got %d", loadedFlat.Size())
	}
	
	// Test empty HNSW index
	emptyHNSW := index.NewHNSWIndex(index.DefaultHNSWConfig())
	if err := storage.SaveHNSWIndex("empty_hnsw", emptyHNSW); err != nil {
		t.Fatalf("Failed to save empty HNSW index: %v", err)
	}
	
	loadedHNSW, err := storage.LoadHNSWIndex("empty_hnsw")
	if err != nil {
		t.Fatalf("Failed to load empty HNSW index: %v", err)
	}
	
	if loadedHNSW.Size() != 0 {
		t.Errorf("Empty HNSW index should have size 0, got %d", loadedHNSW.Size())
	}
}

func TestPersistentStorage_ListIndexes(t *testing.T) {
	tempDir := t.TempDir()
	
	storage, err := NewPersistentStorage(tempDir)
	if err != nil {
		t.Fatalf("Failed to create persistent storage: %v", err)
	}
	
	// Initially should be empty
	indexes, err := storage.ListIndexes()
	if err != nil {
		t.Fatalf("Failed to list indexes: %v", err)
	}
	if len(indexes) != 0 {
		t.Errorf("Expected 0 indexes, got %d", len(indexes))
	}
	
	// Create some indexes
	flatIndex := index.NewFlatIndex(index.IndexConfig{Distance: vector.EuclideanDistance})
	hnswIndex := index.NewHNSWIndex(index.DefaultHNSWConfig())
	
	storage.SaveFlatIndex("flat1", flatIndex)
	storage.SaveFlatIndex("flat2", flatIndex)
	storage.SaveHNSWIndex("hnsw1", hnswIndex)
	
	// List indexes
	indexes, err = storage.ListIndexes()
	if err != nil {
		t.Fatalf("Failed to list indexes: %v", err)
	}
	
	expectedCount := 3
	if len(indexes) != expectedCount {
		t.Errorf("Expected %d indexes, got %d: %v", expectedCount, len(indexes), indexes)
	}
	
	// Check that expected indexes are present
	indexSet := make(map[string]bool)
	for _, name := range indexes {
		indexSet[name] = true
	}
	
	expectedIndexes := []string{"flat1", "flat2", "hnsw1"}
	for _, expected := range expectedIndexes {
		if !indexSet[expected] {
			t.Errorf("Expected index '%s' not found in list", expected)
		}
	}
}

func TestPersistentStorage_GetIndexInfo(t *testing.T) {
	tempDir := t.TempDir()
	
	storage, err := NewPersistentStorage(tempDir)
	if err != nil {
		t.Fatalf("Failed to create persistent storage: %v", err)
	}
	
	// Create and save a flat index with known properties
	config := index.IndexConfig{Distance: vector.CosineDistance}
	flatIndex := index.NewFlatIndex(config)
	
	testVectors := generateTestVectors(25, 256, 999)
	for i, vec := range testVectors {
		flatIndex.Add(uint64(i), vec)
	}
	
	storage.SaveFlatIndex("test_info", flatIndex)
	
	// Get index info
	info, err := storage.GetIndexInfo("test_info")
	if err != nil {
		t.Fatalf("Failed to get index info: %v", err)
	}
	
	// Verify info
	if info.IndexType != "flat" {
		t.Errorf("Expected index type 'flat', got '%s'", info.IndexType)
	}
	
	if info.VectorCount != 25 {
		t.Errorf("Expected vector count 25, got %d", info.VectorCount)
	}
	
	if info.Dimension != 256 {
		t.Errorf("Expected dimension 256, got %d", info.Dimension)
	}
	
	if info.Distance != vector.CosineDistance {
		t.Errorf("Expected cosine distance, got %d", info.Distance)
	}
}

func TestPersistentStorage_DeleteIndex(t *testing.T) {
	tempDir := t.TempDir()
	
	storage, err := NewPersistentStorage(tempDir)
	if err != nil {
		t.Fatalf("Failed to create persistent storage: %v", err)
	}
	
	// Create and save an index
	flatIndex := index.NewFlatIndex(index.IndexConfig{Distance: vector.EuclideanDistance})
	storage.SaveFlatIndex("to_delete", flatIndex)
	
	// Verify it exists
	indexes, _ := storage.ListIndexes()
	found := false
	for _, name := range indexes {
		if name == "to_delete" {
			found = true
			break
		}
	}
	if !found {
		t.Error("Index should exist before deletion")
	}
	
	// Delete the index
	if err := storage.DeleteIndex("to_delete"); err != nil {
		t.Fatalf("Failed to delete index: %v", err)
	}
	
	// Verify it's gone
	indexes, _ = storage.ListIndexes()
	for _, name := range indexes {
		if name == "to_delete" {
			t.Error("Index should not exist after deletion")
			break
		}
	}
	
	// Verify we can't load it
	if _, err := storage.LoadFlatIndex("to_delete"); err == nil {
		t.Error("Should fail to load deleted index")
	}
}

func TestPersistentStorage_ErrorHandling(t *testing.T) {
	tempDir := t.TempDir()
	
	storage, err := NewPersistentStorage(tempDir)
	if err != nil {
		t.Fatalf("Failed to create persistent storage: %v", err)
	}
	
	// Try to load non-existent index
	if _, err := storage.LoadFlatIndex("nonexistent"); err == nil {
		t.Error("Should fail to load non-existent index")
	}
	
	if _, err := storage.LoadHNSWIndex("nonexistent"); err == nil {
		t.Error("Should fail to load non-existent HNSW index")
	}
	
	// Try to get info for non-existent index
	if _, err := storage.GetIndexInfo("nonexistent"); err == nil {
		t.Error("Should fail to get info for non-existent index")
	}
}
