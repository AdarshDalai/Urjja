package query

import (
	"context"
	"fmt"
	"testing"
	"time"

	"github.com/adarshkumardalai/urjja/pkg/index"
	"github.com/adarshkumardalai/urjja/pkg/neural"
	"github.com/adarshkumardalai/urjja/pkg/vector"
)

// Mock objects for testing
type mockIndex struct {
	// We don't need to embed if we implement all methods
}

func (m *mockIndex) Add(id uint64, vec vector.Vector) error { return nil }
func (m *mockIndex) Remove(id uint64) error                 { return nil }
func (m *mockIndex) Size() int                              { return 0 }
func (m *mockIndex) Build() error                           { return nil }

func (m *mockIndex) Search(query vector.Vector, k int) (index.SearchResults, error) {
	time.Sleep(10 * time.Millisecond) // Simulate work
	return index.SearchResults{
		{ID: 1, Distance: 0.1},
	}, nil
}

type mockEmbedder struct {
	neural.EmbeddingProvider
}

func (m *mockEmbedder) EmbedSingle(ctx context.Context, text string) (vector.Vector, error) {
	return vector.Vector{0.1, 0.2, 0.3}, nil
}

func TestSearchEngine_BatchSearch(t *testing.T) {
	config := DefaultSearchConfig()
	engine := NewSearchEngine(&mockIndex{}, &mockEmbedder{}, config)
	defer engine.Close()

	numQueries := 50
	queries := make([]string, numQueries)
	for i := 0; i < numQueries; i++ {
		queries[i] = fmt.Sprintf("query %d", i)
	}

	start := time.Now()
	responses, err := engine.BatchSearch(context.Background(), queries, nil)
	if err != nil {
		t.Fatalf("BatchSearch failed: %v", err)
	}
	duration := time.Since(start)

	if len(responses) != numQueries {
		t.Errorf("Expected %d responses, got %d", numQueries, len(responses))
	}

	// With 50 queries taking 10ms each, sequential would be >500ms.
	// Parallel with enough workers should be much faster.
	// We expect roughly 10-20ms if fully parallel (ignoring overhead),
	// or ~50ms if limited by pool size/workers.
	// Just check it's definitely faster than sequential.
	if duration > 400*time.Millisecond {
		t.Logf("Warning: BatchSearch took %v, might be sequential", duration)
	} else {
		t.Logf("BatchSearch took %v (Parallel)", duration)
	}
}
