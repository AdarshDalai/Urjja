package index

import (
	"math/rand"
	"testing"
	"time"

	"github.com/adarshkumardalai/urjja/pkg/vector"
)

func TestHNSWIndex_AddBatch_Concurrency(t *testing.T) {
	config := DefaultHNSWConfig()
	// Use small M to stress connection logic
	config.M = 8
	config.MaxM = 8
	config.EfConstruction = 20

	idx := NewHNSWIndex(config)

	numVectors := 1000
	dim := 64

	ids := make([]uint64, numVectors)
	vectors := make([]vector.Vector, numVectors)

	// Generate random vectors
	r := rand.New(rand.NewSource(time.Now().UnixNano()))
	for i := 0; i < numVectors; i++ {
		ids[i] = uint64(i)
		vectors[i] = make(vector.Vector, dim)
		for j := 0; j < dim; j++ {
			vectors[i][j] = r.Float32()
		}
	}

	// Add batch
	start := time.Now()
	err := idx.AddBatch(ids, vectors)
	if err != nil {
		t.Fatalf("AddBatch failed: %v", err)
	}
	duration := time.Since(start)
	t.Logf("Added %d vectors in %v", numVectors, duration)

	// Verify size
	if idx.Size() != numVectors {
		t.Errorf("Expected size %d, got %d", numVectors, idx.Size())
	}

	// Verify connectivity (basic sanity check)
	// We can't easily check full graph validity without a deep traversal tool,
	// but we can check if we can search for the added items

	successCount := 0
	for i := 0; i < 100; i++ { // Check random 100
		targetIdx := r.Intn(numVectors)
		results, err := idx.Search(vectors[targetIdx], 1)
		if err != nil {
			t.Errorf("Search failed: %v", err)
			continue
		}
		if len(results) > 0 && results[0].ID == ids[targetIdx] {
			successCount++
		}
	}

	// HNSW is approximate, but for exact matches of inserted vectors with reasonable params, recall should be very high
	if successCount < 95 {
		t.Errorf("Recall too low for exact match: %d/100", successCount)
	}
}

func BenchmarkHNSWIndex_AddBatch(b *testing.B) {
	config := DefaultHNSWConfig()

	dim := 128
	batchSize := 1000

	// Pre-generate vectors
	ids := make([]uint64, batchSize)
	vectors := make([]vector.Vector, batchSize)
	r := rand.New(rand.NewSource(1))
	for i := 0; i < batchSize; i++ {
		ids[i] = uint64(i)
		vectors[i] = make(vector.Vector, dim)
		for j := 0; j < dim; j++ {
			vectors[i][j] = r.Float32()
		}
	}

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		// We are adding the SAME vectors over and over to new indices
		// Otherwise the index grows indefinitely
		b.StopTimer()
		bIdx := NewHNSWIndex(config)
		b.StartTimer()
		bIdx.AddBatch(ids, vectors)
	}
}
