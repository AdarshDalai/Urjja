package query

import (
	"testing"
)

func TestReciprocalRankFusion(t *testing.T) {
	list1 := []SearchResult{
		{ID: 1, Score: 0.9}, // Rank 0
		{ID: 2, Score: 0.8}, // Rank 1
		{ID: 3, Score: 0.7}, // Rank 2
	}

	list2 := []SearchResult{
		{ID: 2, Score: 0.85}, // Rank 0
		{ID: 3, Score: 0.75}, // Rank 1
		{ID: 4, Score: 0.65}, // Rank 2
	}

	config := FusionConfig{
		K:     1, // Small K to make math easy: 1/(1+1)=0.5, 1/(1+2)=0.33, 1/(1+3)=0.25
		Limit: 5,
	}

	result := ReciprocalRankFusion([][]SearchResult{list1, list2}, config)

	// Expected scores:
	// ID 1: 0.5 (from list1)
	// ID 2: 0.33 (list1) + 0.5 (list2) = 0.83
	// ID 3: 0.25 (list1) + 0.33 (list2) = 0.58
	// ID 4: 0.25 (list2)

	// Expected Order: 2, 3, 1, 4

	if len(result) != 4 {
		t.Errorf("Expected 4 results, got %d", len(result))
	}

	if result[0].ID != 2 {
		t.Errorf("Expected ID 2 at rank 0, got %d (Score: %f)", result[0].ID, result[0].Score)
	}
	if result[1].ID != 3 {
		t.Errorf("Expected ID 3 at rank 1, got %d", result[1].ID)
	}
	if result[2].ID != 1 {
		t.Errorf("Expected ID 1 at rank 2, got %d", result[2].ID)
	}
}
