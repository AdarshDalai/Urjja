// Package hybrid provides unified dense and sparse vector search capabilities
// enabling state-of-the-art hybrid retrieval that combines semantic and lexical search.
package hybrid

import (
	"fmt"
	"math"
	"sort"

	"github.com/adarshkumardalai/urjja/pkg/index"
	"github.com/adarshkumardalai/urjja/pkg/sparse"
	"github.com/adarshkumardalai/urjja/pkg/vector"
)

// HybridIndex combines dense and sparse vector search for optimal retrieval performance
type HybridIndex struct {
	// Dense vector index for semantic search
	denseIndex index.VectorIndex

	// Sparse vector index for lexical/keyword search
	sparseIndex *sparse.SparseIndex

	// Configuration
	config HybridConfig
}

// HybridConfig holds configuration for hybrid search
type HybridConfig struct {
	// Fusion parameters
	DenseWeight  float32 // Weight for dense vector scores (0.0-1.0)
	SparseWeight float32 // Weight for sparse vector scores (0.0-1.0)

	// Search parameters
	DenseK  int // Number of candidates from dense search
	SparseK int // Number of candidates from sparse search

	// Fusion strategy
	FusionMethod FusionMethod
}

// FusionMethod defines how to combine dense and sparse results
type FusionMethod int

const (
	// WeightedSum combines scores using weighted average
	WeightedSum FusionMethod = iota

	// RankFusion combines results using rank-based fusion (RRF)
	RankFusion

	// LearntFusion uses a learned model to combine results
	LearntFusion
)

// DefaultHybridConfig returns sensible defaults for hybrid search
func DefaultHybridConfig() HybridConfig {
	return HybridConfig{
		DenseWeight:  0.7,        // Favor semantic similarity
		SparseWeight: 0.3,        // Some lexical matching
		DenseK:       100,        // Get top 100 from dense search
		SparseK:      50,         // Get top 50 from sparse search
		FusionMethod: RankFusion, // RRF works well in practice
	}
}

// NewHybridIndex creates a new hybrid search index
func NewHybridIndex(denseIndex index.VectorIndex, config HybridConfig) *HybridIndex {
	return &HybridIndex{
		denseIndex:  denseIndex,
		sparseIndex: sparse.NewSparseIndex(),
		config:      config,
	}
}

// Add adds both dense and sparse representations of a document
func (h *HybridIndex) Add(id uint64, denseVec vector.Vector, text string) error {
	// Add to dense index
	if err := h.denseIndex.Add(id, denseVec); err != nil {
		return fmt.Errorf("failed to add to dense index: %w", err)
	}

	// Add to sparse index
	if err := h.sparseIndex.Add(id, text); err != nil {
		return fmt.Errorf("failed to add to sparse index: %w", err)
	}

	return nil
}

// Search performs hybrid search combining dense and sparse results
func (h *HybridIndex) Search(denseQuery vector.Vector, textQuery string, k int) (index.SearchResults, error) {
	// Perform dense search
	denseResults, err := h.denseIndex.Search(denseQuery, h.config.DenseK)
	if err != nil {
		return nil, fmt.Errorf("dense search failed: %w", err)
	}

	// Perform sparse search
	sparseResults, err := h.sparseIndex.Search(textQuery, h.config.SparseK)
	if err != nil {
		return nil, fmt.Errorf("sparse search failed: %w", err)
	}

	// Fuse results
	fusedResults := h.fuseResults(denseResults, sparseResults, k)

	return fusedResults, nil
}

// fuseResults combines dense and sparse search results
func (h *HybridIndex) fuseResults(dense, sparse index.SearchResults, k int) index.SearchResults {
	switch h.config.FusionMethod {
	case WeightedSum:
		return h.fuseByWeightedSum(dense, sparse, k)
	case RankFusion:
		return h.fuseByRankFusion(dense, sparse, k)
	case LearntFusion:
		return h.fuseByLearntModel(dense, sparse, k)
	default:
		return h.fuseByRankFusion(dense, sparse, k)
	}
}

// fuseByWeightedSum combines results using weighted score averaging
func (h *HybridIndex) fuseByWeightedSum(dense, sparse index.SearchResults, k int) index.SearchResults {
	scoreMap := make(map[uint64]float32)

	// Normalize and weight dense scores
	maxDenseScore := float32(0)
	for _, result := range dense {
		score := 1.0 / (1.0 + result.Distance) // Convert distance to similarity
		if score > maxDenseScore {
			maxDenseScore = score
		}
	}

	for _, result := range dense {
		score := (1.0 / (1.0 + result.Distance)) / maxDenseScore // Normalize
		scoreMap[result.ID] = h.config.DenseWeight * score
	}

	// Normalize and weight sparse scores
	maxSparseScore := float32(0)
	for _, result := range sparse {
		if result.Distance > maxSparseScore {
			maxSparseScore = result.Distance
		}
	}

	for _, result := range sparse {
		score := result.Distance / maxSparseScore // Sparse scores are already similarity-like
		if existing, exists := scoreMap[result.ID]; exists {
			scoreMap[result.ID] = existing + h.config.SparseWeight*score
		} else {
			scoreMap[result.ID] = h.config.SparseWeight * score
		}
	}

	// Create combined results
	combined := make(index.SearchResults, 0, len(scoreMap))
	for id, score := range scoreMap {
		combined = append(combined, index.SearchResult{
			ID:       id,
			Distance: 1.0 - score, // Convert back to distance
		})
	}

	// Sort by combined score
	sort.Slice(combined, func(i, j int) bool {
		return combined[i].Distance < combined[j].Distance
	})

	// Return top k
	if len(combined) > k {
		combined = combined[:k]
	}

	return combined
}

// fuseByRankFusion combines results using Reciprocal Rank Fusion (RRF)
// This is often more robust than score-based fusion
func (h *HybridIndex) fuseByRankFusion(dense, sparse index.SearchResults, k int) index.SearchResults {
	const rrf_k = 60.0 // RRF parameter (commonly used value)

	scoreMap := make(map[uint64]float32)

	// Add dense rank scores
	for rank, result := range dense {
		rrf_score := 1.0 / (rrf_k + float32(rank+1))
		scoreMap[result.ID] = h.config.DenseWeight * rrf_score
	}

	// Add sparse rank scores
	for rank, result := range sparse {
		rrf_score := 1.0 / (rrf_k + float32(rank+1))
		if existing, exists := scoreMap[result.ID]; exists {
			scoreMap[result.ID] = existing + h.config.SparseWeight*rrf_score
		} else {
			scoreMap[result.ID] = h.config.SparseWeight * rrf_score
		}
	}

	// Create combined results
	combined := make(index.SearchResults, 0, len(scoreMap))
	for id, score := range scoreMap {
		combined = append(combined, index.SearchResult{
			ID:       id,
			Distance: 1.0 - score, // Convert RRF score to distance
		})
	}

	// Sort by RRF score (lower distance = higher score)
	sort.Slice(combined, func(i, j int) bool {
		return combined[i].Distance < combined[j].Distance
	})

	// Return top k
	if len(combined) > k {
		combined = combined[:k]
	}

	return combined
}

// fuseByLearntModel uses a simple learned model for fusion
// In production, this would be a trained neural network
func (h *HybridIndex) fuseByLearntModel(dense, sparse index.SearchResults, k int) index.SearchResults {
	// Simplified learned fusion: use position-aware weighted combination
	scoreMap := make(map[uint64]float32)

	// Position-aware dense scoring (earlier positions get higher weights)
	for rank, result := range dense {
		positionWeight := 1.0 / float32(math.Log(2.0+float64(rank)))
		similarity := 1.0 / (1.0 + result.Distance)
		scoreMap[result.ID] = h.config.DenseWeight * similarity * positionWeight
	}

	// Position-aware sparse scoring
	for rank, result := range sparse {
		positionWeight := 1.0 / float32(math.Log(2.0+float64(rank)))
		similarity := result.Distance // Sparse scores are already similarity-like
		if existing, exists := scoreMap[result.ID]; exists {
			scoreMap[result.ID] = existing + h.config.SparseWeight*similarity*positionWeight
		} else {
			scoreMap[result.ID] = h.config.SparseWeight * similarity * positionWeight
		}
	}

	// Create and sort results
	combined := make(index.SearchResults, 0, len(scoreMap))
	for id, score := range scoreMap {
		combined = append(combined, index.SearchResult{
			ID:       id,
			Distance: 1.0 - score,
		})
	}

	sort.Slice(combined, func(i, j int) bool {
		return combined[i].Distance < combined[j].Distance
	})

	if len(combined) > k {
		combined = combined[:k]
	}

	return combined
}

// Remove removes document from both dense and sparse indexes
func (h *HybridIndex) Remove(id uint64) error {
	if err := h.denseIndex.Remove(id); err != nil {
		return fmt.Errorf("failed to remove from dense index: %w", err)
	}

	if err := h.sparseIndex.Remove(id); err != nil {
		return fmt.Errorf("failed to remove from sparse index: %w", err)
	}

	return nil
}

// Size returns the number of documents in the index
func (h *HybridIndex) Size() int {
	return h.denseIndex.Size()
}

// Build optimizes both indexes
func (h *HybridIndex) Build() error {
	if err := h.denseIndex.Build(); err != nil {
		return fmt.Errorf("failed to build dense index: %w", err)
	}

	if err := h.sparseIndex.Build(); err != nil {
		return fmt.Errorf("failed to build sparse index: %w", err)
	}

	return nil
}

// HybridStats contains statistics about the hybrid index
type HybridStats struct {
	DenseSize   int                     // Documents in dense index
	SparseSize  int                     // Documents in sparse index
	DenseStats  interface{}             // Dense index specific stats
	SparseStats sparse.SparseIndexStats // Sparse index stats
}

// Stats returns statistics about the hybrid index
func (h *HybridIndex) Stats() HybridStats {
	return HybridStats{
		DenseSize:   h.denseIndex.Size(),
		SparseSize:  h.sparseIndex.Size(),
		SparseStats: h.sparseIndex.Stats(),
	}
}
