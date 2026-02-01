package query

import (
	"sort"
)

// FusionConfig holds configuration for rank fusion
type FusionConfig struct {
	K       int       // Constant k for RRF (typically 60)
	Limit   int       // Number of results to return
	Weights []float32 // Optional weights for each list (Weighted RRF)
}

// DefaultFusionConfig returns sensible defaults for RRF
func DefaultFusionConfig() FusionConfig {
	return FusionConfig{
		K:     60,
		Limit: 10,
	}
}

// ReciprocalRankFusion combines multiple result lists into a single ranked list
// RRF score = sum(1 / (k + rank_i)) for each list where the item appears
func ReciprocalRankFusion(resultLists [][]SearchResult, config FusionConfig) []SearchResult {
	if len(resultLists) == 0 {
		return []SearchResult{}
	}

	scores := make(map[uint64]float32)
	metadata := make(map[uint64]map[string]interface{})

	// Accumulate scores
	for listIdx, results := range resultLists {
		for rank, result := range results {
			// RRF formula: 1 / (k + rank)
			// rank is 0-indexed here, but typically RRF uses 1-based rank.
			// Let's use rank + 1.
			score := 1.0 / float32(config.K+rank+1)

			// Apply weight if provided
			if listIdx < len(config.Weights) {
				score *= config.Weights[listIdx]
			}

			scores[result.ID] += score

			// Preserve metadata from the first occurrence (or merge if needed)
			if _, exists := metadata[result.ID]; !exists {
				metadata[result.ID] = result.Metadata
			}
		}
	}

	// Convert map to slice
	finalResults := make([]SearchResult, 0, len(scores))
	for id, score := range scores {
		finalResults = append(finalResults, SearchResult{
			ID:       id,
			Score:    score,
			Metadata: metadata[id],
			// Distance is less meaningful after fusion, but we can inverse score?
			// Or just leave it as 0/undefined since we use Score ranking.
			Distance: 1.0 / score, // Approximation for compatibility
		})
	}

	// Sort by score descending
	sort.Slice(finalResults, func(i, j int) bool {
		return finalResults[i].Score > finalResults[j].Score
	})

	// Apply limit
	if config.Limit > 0 && len(finalResults) > config.Limit {
		finalResults = finalResults[:config.Limit]
	}

	return finalResults
}
