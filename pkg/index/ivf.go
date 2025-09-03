package index

import (
	"fmt"
	"sort"
	"sync"

	"github.com/adarshkumardalai/urjja/pkg/clustering"
	"github.com/adarshkumardalai/urjja/pkg/vector"
)

// IVFIndex implements an Inverted File index for fast similarity search
// It uses coarse quantization to divide the vector space into regions,
// then stores vectors in inverted lists for fast candidate selection
type IVFIndex struct {
	// Configuration
	config      IndexConfig
	numClusters int
	numProbes   int // Number of clusters to probe during search

	// Coarse quantization
	quantizer *clustering.CoarseQuantizer

	// Inverted lists
	invertedLists [][]IVFEntry // [cluster][entries] - vectors per cluster

	// Statistics
	totalVectors int

	// Thread safety
	mu sync.RWMutex

	// Internal
	ops *vector.VectorOps
}

// IVFEntry represents an entry in an inverted list
type IVFEntry struct {
	ID     uint64        // Vector ID
	Vector vector.Vector // Original vector (can be nil if using external storage)
}

// IVFConfig holds configuration for IVF index creation
type IVFConfig struct {
	IndexConfig       // Base configuration (distance metric)
	NumClusters  int  // Number of coarse clusters
	NumProbes    int  // Number of clusters to probe during search
	StoreVectors bool // Whether to store original vectors in index
}

// NewIVFIndex creates a new IVF index
func NewIVFIndex(config IVFConfig) (*IVFIndex, error) {
	if config.NumClusters <= 0 {
		return nil, fmt.Errorf("numClusters must be positive, got %d", config.NumClusters)
	}

	if config.NumProbes <= 0 || config.NumProbes > config.NumClusters {
		config.NumProbes = config.NumClusters / 10 // Default: probe 10% of clusters
		if config.NumProbes < 1 {
			config.NumProbes = 1
		}
	}

	return &IVFIndex{
		config:        config.IndexConfig,
		numClusters:   config.NumClusters,
		numProbes:     config.NumProbes,
		invertedLists: make([][]IVFEntry, config.NumClusters),
		ops:           vector.NewVectorOps(),
	}, nil
}

// DefaultIVFConfig creates a reasonable IVF configuration
func DefaultIVFConfig(dimension int, expectedVectors int, distance vector.Distance) IVFConfig {
	numClusters := int(float64(expectedVectors) * 0.1) // 10% of expected vectors
	if numClusters < 100 {
		numClusters = 100
	} else if numClusters > 65536 {
		numClusters = 65536
	}

	numProbes := numClusters / 20 // Probe 5% by default
	if numProbes < 1 {
		numProbes = 1
	} else if numProbes > 100 {
		numProbes = 100
	}

	return IVFConfig{
		IndexConfig:  IndexConfig{Distance: distance},
		NumClusters:  numClusters,
		NumProbes:    numProbes,
		StoreVectors: true,
	}
}

// Train trains the IVF index using sample vectors
func (ivf *IVFIndex) Train(trainingVectors []vector.Vector, seed int64) error {
	ivf.mu.Lock()
	defer ivf.mu.Unlock()

	if len(trainingVectors) == 0 {
		return fmt.Errorf("no training vectors provided")
	}

	dimension := len(trainingVectors[0])

	// Create and train coarse quantizer
	var err error
	ivf.quantizer, err = clustering.NewCoarseQuantizer(ivf.numClusters, dimension)
	if err != nil {
		return fmt.Errorf("failed to create coarse quantizer: %w", err)
	}

	return ivf.quantizer.Train(trainingVectors, seed)
}

// Add adds a vector to the IVF index
func (ivf *IVFIndex) Add(id uint64, vec vector.Vector) error {
	ivf.mu.Lock()
	defer ivf.mu.Unlock()

	if ivf.quantizer == nil || !ivf.quantizer.IsTrained() {
		return fmt.Errorf("index not trained - call Train() first")
	}

	// Find nearest cluster
	clusterIdx, err := ivf.quantizer.Assign(vec)
	if err != nil {
		return fmt.Errorf("failed to assign vector to cluster: %w", err)
	}

	// Create entry
	entry := IVFEntry{
		ID: id,
	}

	// Store vector if configured to do so
	// Always store vectors for now since we need them for distance computation
	entry.Vector = make(vector.Vector, len(vec))
	copy(entry.Vector, vec)

	// Add to inverted list
	ivf.invertedLists[clusterIdx] = append(ivf.invertedLists[clusterIdx], entry)
	ivf.totalVectors++

	return nil
}

// Search performs similarity search using the IVF index
func (ivf *IVFIndex) Search(query vector.Vector, k int) (SearchResults, error) {
	ivf.mu.RLock()
	defer ivf.mu.RUnlock()

	if ivf.quantizer == nil || !ivf.quantizer.IsTrained() {
		return nil, fmt.Errorf("index not trained")
	}

	if k <= 0 {
		k = 10 // Default
	}

	// Find nearest clusters to probe
	clusterIndices, _, err := ivf.quantizer.Search(query, ivf.numProbes)
	if err != nil {
		return nil, fmt.Errorf("failed to find clusters to probe: %w", err)
	}

	// Collect candidates from selected clusters
	candidates := SearchResults{}

	for _, clusterIdx := range clusterIndices {
		for _, entry := range ivf.invertedLists[clusterIdx] {
			if entry.Vector != nil {
				var distance float32
				var err error
				switch ivf.config.Distance {
				case vector.EuclideanDistance:
					distance, err = ivf.ops.EuclideanDistance(query, entry.Vector)
				case vector.CosineDistance:
					distance, err = ivf.ops.CosineDistance(query, entry.Vector)
				case vector.DotProductDistance:
					var dotProduct float32
					dotProduct, err = ivf.ops.DotProduct(query, entry.Vector)
					if err == nil {
						distance = -dotProduct
					}
				default:
					distance, err = ivf.ops.EuclideanDistance(query, entry.Vector)
				}
				if err != nil {
					return nil, fmt.Errorf("distance computation failed: %w", err)
				}
				candidates = append(candidates, SearchResult{
					ID:       entry.ID,
					Distance: distance,
				})
			}
		}
	}

	// Sort candidates by distance efficiently
	sort.Slice(candidates, func(i, j int) bool {
		return candidates[i].Distance < candidates[j].Distance
	})

	// Return top k
	if k > len(candidates) {
		k = len(candidates)
	}

	return candidates[:k], nil
}

// Remove removes a vector from the IVF index
func (ivf *IVFIndex) Remove(id uint64) error {
	ivf.mu.Lock()
	defer ivf.mu.Unlock()

	// Find and remove the vector from appropriate inverted list
	// This is O(n) in worst case but expected to be much faster in practice
	for clusterIdx := range ivf.invertedLists {
		for entryIdx, entry := range ivf.invertedLists[clusterIdx] {
			if entry.ID == id {
				// Remove entry by swapping with last element
				lastIdx := len(ivf.invertedLists[clusterIdx]) - 1
				ivf.invertedLists[clusterIdx][entryIdx] = ivf.invertedLists[clusterIdx][lastIdx]
				ivf.invertedLists[clusterIdx] = ivf.invertedLists[clusterIdx][:lastIdx]
				ivf.totalVectors--
				return nil
			}
		}
	}

	return fmt.Errorf("vector with ID %d not found", id)
}

// Build optimizes the index structure (no-op for IVF as it's already optimized)
func (ivf *IVFIndex) Build() error {
	// IVF index doesn't require a separate build step
	return nil
}

// Size returns the number of vectors in the index
func (ivf *IVFIndex) Size() int {
	ivf.mu.RLock()
	defer ivf.mu.RUnlock()
	return ivf.totalVectors
}

// GetConfig returns the index configuration
func (ivf *IVFIndex) GetConfig() IndexConfig {
	return ivf.config
}

// GetIVFStats returns detailed IVF statistics
func (ivf *IVFIndex) GetIVFStats() IVFStats {
	ivf.mu.RLock()
	defer ivf.mu.RUnlock()

	// Count vectors per cluster
	clusterSizes := make([]int, ivf.numClusters)
	totalVectors := 0
	minSize := int(^uint(0) >> 1) // Max int
	maxSize := 0
	emptyCount := 0

	for i, list := range ivf.invertedLists {
		size := len(list)
		clusterSizes[i] = size
		totalVectors += size

		if size == 0 {
			emptyCount++
		} else if size < minSize {
			minSize = size
		}

		if size > maxSize {
			maxSize = size
		}
	}

	if emptyCount == ivf.numClusters {
		minSize = 0
	}

	avgSize := 0.0
	if totalVectors > 0 {
		avgSize = float64(totalVectors) / float64(ivf.numClusters)
	}

	// Calculate load balance (standard deviation)
	variance := 0.0
	for _, size := range clusterSizes {
		diff := float64(size) - avgSize
		variance += diff * diff
	}
	loadBalance := 0.0
	if ivf.numClusters > 1 {
		loadBalance = variance / float64(ivf.numClusters-1)
	}

	var quantizerStats clustering.CoarseQuantizerStats
	if ivf.quantizer != nil {
		quantizerStats = ivf.quantizer.GetStats()
	}

	return IVFStats{
		NumClusters:    ivf.numClusters,
		NumProbes:      ivf.numProbes,
		TotalVectors:   totalVectors,
		AvgClusterSize: avgSize,
		MinClusterSize: minSize,
		MaxClusterSize: maxSize,
		EmptyClusters:  emptyCount,
		LoadBalance:    loadBalance,
		QuantizerStats: quantizerStats,
		MemoryUsage:    ivf.estimateMemoryUsage(),
	}
}

// estimateMemoryUsage estimates the memory usage of the index
func (ivf *IVFIndex) estimateMemoryUsage() int64 {
	if len(ivf.invertedLists) == 0 || ivf.totalVectors == 0 {
		return 0
	}

	// Estimate per-entry size
	var entrySize int64
	if len(ivf.invertedLists[0]) > 0 && ivf.invertedLists[0][0].Vector != nil {
		entrySize = 8 + int64(len(ivf.invertedLists[0][0].Vector)*4) // ID + vector
	} else {
		entrySize = 8 // Just ID
	}

	vectorMemory := int64(ivf.totalVectors) * entrySize

	// Add quantizer memory
	quantizerMemory := int64(0)
	if ivf.quantizer != nil {
		quantizerMemory = ivf.quantizer.GetStats().MemoryUsage
	}

	// Add list overhead (approximate)
	listOverhead := int64(ivf.numClusters) * 24 // Slice overhead

	return vectorMemory + quantizerMemory + listOverhead
}

// SetNumProbes changes the number of clusters to probe during search
func (ivf *IVFIndex) SetNumProbes(numProbes int) {
	ivf.mu.Lock()
	defer ivf.mu.Unlock()

	if numProbes > 0 && numProbes <= ivf.numClusters {
		ivf.numProbes = numProbes
	}
}

// GetClusterDistribution returns the size of each cluster for analysis
func (ivf *IVFIndex) GetClusterDistribution() []int {
	ivf.mu.RLock()
	defer ivf.mu.RUnlock()

	distribution := make([]int, ivf.numClusters)
	for i, list := range ivf.invertedLists {
		distribution[i] = len(list)
	}
	return distribution
}

// IVFStats contains statistics about the IVF index
type IVFStats struct {
	NumClusters    int                             // Number of clusters
	NumProbes      int                             // Number of clusters probed
	TotalVectors   int                             // Total vectors in index
	AvgClusterSize float64                         // Average cluster size
	MinClusterSize int                             // Minimum cluster size
	MaxClusterSize int                             // Maximum cluster size
	EmptyClusters  int                             // Number of empty clusters
	LoadBalance    float64                         // Load balance (variance)
	QuantizerStats clustering.CoarseQuantizerStats // Coarse quantizer statistics
	MemoryUsage    int64                           // Estimated memory usage
}
