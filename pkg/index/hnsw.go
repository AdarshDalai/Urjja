package index

import (
	"math"
	"math/rand"
	"runtime"
	"sort"
	"sync"
	"time"

	"github.com/adarshkumardalai/urjja/pkg/concurrency"
	"github.com/adarshkumardalai/urjja/pkg/vector"
)

// HNSWConfig holds configuration parameters for HNSW index.
type HNSWConfig struct {
	IndexConfig
	M              int     // Number of bi-directional links created for every new element during construction
	MaxM           int     // Max number of bi-directional links for each element during construction (M for level 0)
	MaxM0          int     // Max number of bi-directional links for each element in level 0
	EfConstruction int     // Size of the dynamic candidate list for construction
	Ml             float64 // Level generation factor (typically 1/ln(2))
	Seed           int64   // Random seed for reproducible builds
}

// DefaultHNSWConfig returns sensible default configuration for HNSW.
func DefaultHNSWConfig() HNSWConfig {
	return HNSWConfig{
		IndexConfig:    IndexConfig{Distance: vector.EuclideanDistance},
		M:              16,
		MaxM:           16,
		MaxM0:          32,
		EfConstruction: 200,
		Ml:             1.0 / math.Log(2.0),
		Seed:           time.Now().UnixNano(),
	}
}

// HNSWNode represents a node in the HNSW graph.
type HNSWNode struct {
	ID     uint64
	Vector vector.Vector
	Level  int
	Layers [][]uint64 // connections at each layer
	mu     sync.RWMutex
}

// NewHNSWNode creates a new HNSW node.
func NewHNSWNode(id uint64, vec vector.Vector, level int) *HNSWNode {
	node := &HNSWNode{
		ID:     id,
		Vector: make(vector.Vector, len(vec)),
		Level:  level,
		Layers: make([][]uint64, level+1),
	}
	copy(node.Vector, vec)

	for i := range node.Layers {
		node.Layers[i] = make([]uint64, 0)
	}

	return node
}

// AddConnection adds a bidirectional connection at the specified layer.
func (n *HNSWNode) AddConnection(targetID uint64, layer int, maxConnections int) {
	n.mu.Lock()
	defer n.mu.Unlock()

	if layer >= len(n.Layers) {
		return
	}

	// Check if connection already exists
	for _, existingID := range n.Layers[layer] {
		if existingID == targetID {
			return
		}
	}

	// Add connection
	n.Layers[layer] = append(n.Layers[layer], targetID)

	// Prune connections if exceeding maximum
	if len(n.Layers[layer]) > maxConnections {
		n.Layers[layer] = n.Layers[layer][:maxConnections]
	}
}

// GetConnections returns connections at the specified layer.
func (n *HNSWNode) GetConnections(layer int) []uint64 {
	n.mu.RLock()
	defer n.mu.RUnlock()

	if layer >= len(n.Layers) {
		return nil
	}

	// Return a copy to prevent external modification
	result := make([]uint64, len(n.Layers[layer]))
	copy(result, n.Layers[layer])
	return result
}

// RemoveConnection removes a connection at the specified layer.
func (n *HNSWNode) RemoveConnection(targetID uint64, layer int) {
	n.mu.Lock()
	defer n.mu.Unlock()

	if layer >= len(n.Layers) {
		return
	}

	for i, id := range n.Layers[layer] {
		if id == targetID {
			n.Layers[layer] = append(n.Layers[layer][:i], n.Layers[layer][i+1:]...)
			break
		}
	}
}

// HNSWIndex implements the Hierarchical Navigable Small World algorithm.
type HNSWIndex struct {
	config        HNSWConfig
	nodes         map[uint64]*HNSWNode
	entryPoint    uint64
	hasEntryPoint bool // Flag to track if entryPoint is valid
	ops           *vector.VectorOps
	rand          *rand.Rand
	mu            sync.RWMutex
	nodeCounter   uint64
}

// NewHNSWIndex creates a new HNSW index.
func NewHNSWIndex(config HNSWConfig) *HNSWIndex {
	return &HNSWIndex{
		config:        config,
		nodes:         make(map[uint64]*HNSWNode),
		hasEntryPoint: false,
		ops:           vector.NewVectorOps(),
		rand:          rand.New(rand.NewSource(config.Seed)),
	}
}

// generateLevel generates a random level for a new node.
func (h *HNSWIndex) generateLevel() int {
	level := int(math.Floor(-math.Log(h.rand.Float64()) * h.config.Ml))
	return level
}

// AddBatch inserts multiple vectors into the HNSW index concurrently.
// It leverages the worker pool to parallelize the search and connection phases.
func (h *HNSWIndex) AddBatch(ids []uint64, vectors []vector.Vector) error {
	if len(ids) != len(vectors) {
		return vector.ErrVectorDimensionMismatch
	}
	if len(ids) == 0 {
		return nil
	}

	// 1. Preparation Phase: Create all nodes and add to map (Global Lock)
	// This ensures that all nodes "exist" for the purpose of being neighbors,
	// even if their connections aren't fully established yet.
	newNodes := make([]*HNSWNode, len(ids))

	h.mu.Lock()
	for i, id := range ids {
		if _, exists := h.nodes[id]; exists {
			h.mu.Unlock()
			return nil // Or handle duplicate error
		}

		level := h.generateLevel()
		node := NewHNSWNode(id, vectors[i], level)
		h.nodes[id] = node
		newNodes[i] = node
		h.nodeCounter++

		// Initialize entry point if needed
		if !h.hasEntryPoint {
			h.entryPoint = id
			h.hasEntryPoint = true
		} else if level > h.nodes[h.entryPoint].Level {
			h.entryPoint = id
		}
	}
	// Downgrade to read lock for the parallel phase
	// In Go sync.RWMutex doesn't support atomic downgrade, so we unlock and lock.
	// This implies a small window where other writers could intervene, but for batch add
	// we assume we are the primary writer or conflicts are managed.
	// For strict correctness, we should perhaps keep the lock or use a more complex state.
	// For high throughput, we accept that other readers might see unconnected nodes efficiently.
	h.mu.Unlock()

	// 2. Parallel Search & Connect Phase
	h.mu.RLock()
	defer h.mu.RUnlock()
	// NOTE: We hold the read lock to ensure 'h.nodes' and 'h.entryPoint' are stable
	// while we are searching. 'AddConnection' uses its own node-level locks.

	pool := concurrency.NewWorkerPool(runtime.NumCPU())
	defer pool.Stop()

	var wg sync.WaitGroup
	wg.Add(len(newNodes))

	// Pre-calculate entry point for all tasks to avoid contention on reading it repeatedly?
	// No, h.entryPoint is stable under RLock.

	for _, node := range newNodes {
		node := node // Capture loop variable
		pool.Submit(func() {
			defer wg.Done()
			h.insertNode(node)
		})
	}

	wg.Wait()
	return nil
}

// insertNode performs the core HNSW insertion logic for a single node.
// It assumes the node is already present in h.nodes map and h.mu.RLock is held.
func (h *HNSWIndex) insertNode(node *HNSWNode) {
	entryPoint := h.entryPoint
	entryNode := h.nodes[entryPoint]
	if entryNode == nil || entryNode.ID == node.ID {
		return
	}

	// Search for closest points starting from the entry point
	currentClosest := entryPoint

	// Search from top level down to level + 1
	for lc := entryNode.Level; lc > node.Level; lc-- {
		// Optimization: local cache of entry point optimization?
		currentClosest = h.searchLayer(node.Vector, currentClosest, 1, lc)[0].ID
	}

	// Search and connect for each layer from level down to 0
	for lc := min(node.Level, entryNode.Level); lc >= 0; lc-- {
		efConstruction := h.config.EfConstruction
		if lc == 0 {
			efConstruction = max(efConstruction, h.config.MaxM0)
		}

		candidates := h.searchLayer(node.Vector, currentClosest, efConstruction, lc)

		// Select neighbors to connect to
		maxConn := h.config.MaxM
		if lc == 0 {
			maxConn = h.config.MaxM0
		}

		selectedNeighbors := h.selectNeighbors(candidates, h.config.M, node.Vector)

		// Add bidirectional connections
		for _, neighbor := range selectedNeighbors {
			node.AddConnection(neighbor.ID, lc, maxConn)
			neighborNode := h.nodes[neighbor.ID]
			if neighborNode != nil {
				neighborNode.AddConnection(node.ID, lc, maxConn)

				// Prune connections if necessary
				if len(neighborNode.GetConnections(lc)) > maxConn {
					h.pruneConnections(neighborNode, lc, maxConn, node.Vector)
				}
			}
		}

		if len(candidates) > 0 {
			currentClosest = candidates[0].ID
		}
	}
}

// Add inserts a vector into the HNSW index.
func (h *HNSWIndex) Add(id uint64, vec vector.Vector) error {

	level := h.generateLevel()
	node := NewHNSWNode(id, vec, level)

	h.mu.Lock()
	defer h.mu.Unlock()

	h.nodes[id] = node
	h.nodeCounter++

	// If this is the first node, set as entry point and return
	if !h.hasEntryPoint {
		h.entryPoint = id
		h.hasEntryPoint = true
		return nil
	}

	entryNode := h.nodes[h.entryPoint]
	// We'll update the entry point after building connections if this level is higher

	// Search for closest points starting from the entry point
	currentClosest := h.entryPoint

	// Search from top level down to level + 1
	for lc := entryNode.Level; lc > level; lc-- {
		currentClosest = h.searchLayer(vec, currentClosest, 1, lc)[0].ID
	}

	// Search and connect for each layer from level down to 0
	for lc := min(level, entryNode.Level); lc >= 0; lc-- {
		efConstruction := h.config.EfConstruction
		if lc == 0 {
			efConstruction = max(efConstruction, h.config.MaxM0)
		}

		candidates := h.searchLayer(vec, currentClosest, efConstruction, lc)

		// Select neighbors to connect to
		maxConn := h.config.MaxM
		if lc == 0 {
			maxConn = h.config.MaxM0
		}

		selectedNeighbors := h.selectNeighbors(candidates, h.config.M, vec)

		// Add bidirectional connections
		for _, neighbor := range selectedNeighbors {
			node.AddConnection(neighbor.ID, lc, maxConn)
			neighborNode := h.nodes[neighbor.ID]
			if neighborNode != nil {
				neighborNode.AddConnection(id, lc, maxConn)

				// Prune connections if necessary
				if len(neighborNode.GetConnections(lc)) > maxConn {
					h.pruneConnections(neighborNode, lc, maxConn, vec)
				}
			}
		}

		if len(candidates) > 0 {
			currentClosest = candidates[0].ID
		}
	}

	// Update entry point if this node has a higher level (after connections are built)
	if level > entryNode.Level {
		h.entryPoint = id
	}

	return nil
}

// searchLayer searches for closest elements in a specific layer.
func (h *HNSWIndex) searchLayer(query vector.Vector, entryPoint uint64, ef int, layer int) SearchResults {
	visited := make(map[uint64]bool)
	candidates := make(SearchResults, 0)
	w := make(SearchResults, 0) // Dynamic list for expansion

	// Initialize with entry point
	if entryNode, exists := h.nodes[entryPoint]; exists {
		distance, err := h.computeDistance(query, entryNode.Vector)
		if err != nil {
			// Log error and return empty results - could be improved with proper error handling
			return SearchResults{}
		}
		result := SearchResult{ID: entryPoint, Distance: distance}
		candidates = append(candidates, result)
		w = append(w, result)
		visited[entryPoint] = true
	}

	for len(w) > 0 {
		// Find closest candidate in w
		minIdx := 0
		for i := 1; i < len(w); i++ {
			if w[i].Distance < w[minIdx].Distance {
				minIdx = i
			}
		}

		current := w[minIdx]
		// Remove current from w
		w = append(w[:minIdx], w[minIdx+1:]...)

		// Get the farthest candidate distance
		var farthestDist float32 = -1
		if len(candidates) >= ef {
			// Find farthest in candidates
			for _, c := range candidates {
				if c.Distance > farthestDist {
					farthestDist = c.Distance
				}
			}
		}

		// Check if we should continue
		if len(candidates) >= ef && current.Distance > farthestDist {
			break
		}

		// Examine neighbors
		currentNode := h.nodes[current.ID]
		if currentNode == nil {
			continue
		}

		connections := currentNode.GetConnections(layer)
		for _, neighborID := range connections {
			if visited[neighborID] {
				continue
			}
			visited[neighborID] = true

			neighborNode := h.nodes[neighborID]
			if neighborNode == nil {
				continue
			}

			distance, err := h.computeDistance(query, neighborNode.Vector)
			if err != nil {
				continue // Skip this neighbor on error
			}
			neighbor := SearchResult{ID: neighborID, Distance: distance}

			// Update farthest distance in candidates
			if len(candidates) >= ef {
				farthestDist = -1
				for _, c := range candidates {
					if c.Distance > farthestDist {
						farthestDist = c.Distance
					}
				}
			}

			// Add to candidates if better than worst or we don't have ef candidates yet
			if len(candidates) < ef || distance < farthestDist {
				candidates = append(candidates, neighbor)
				w = append(w, neighbor)

				// If we have too many candidates, remove the farthest one
				if len(candidates) > ef {
					farthestIdx := 0
					for i := 1; i < len(candidates); i++ {
						if candidates[i].Distance > candidates[farthestIdx].Distance {
							farthestIdx = i
						}
					}
					candidates = append(candidates[:farthestIdx], candidates[farthestIdx+1:]...)
				}
			}
		}
	}

	// Sort results by distance (ascending)
	sort.Slice(candidates, func(i, j int) bool {
		return candidates[i].Distance < candidates[j].Distance
	})

	return candidates
}

// selectNeighbors selects the best neighbors using advanced heuristics.
func (h *HNSWIndex) selectNeighbors(candidates SearchResults, m int, query vector.Vector) SearchResults {
	if len(candidates) <= m {
		return candidates
	}

	// Sort by distance (ascending - closest first)
	sort.Slice(candidates, func(i, j int) bool {
		return candidates[i].Distance < candidates[j].Distance
	})

	// For small M, use simple closest selection to avoid overhead
	if m <= 8 {
		return candidates[:m]
	}

	// Traditional advanced neighbor selection algorithm (Malkov & Yashunin 2018)
	return h.selectNeighborsAdvanced(candidates, m, query)
}

// selectNeighborsAdvanced implements the sophisticated pruning algorithm from the HNSW paper
// This significantly improves graph quality by avoiding over-connected clusters
func (h *HNSWIndex) selectNeighborsAdvanced(candidates SearchResults, m int, query vector.Vector) SearchResults {
	selected := make(SearchResults, 0, m)
	remaining := make(SearchResults, len(candidates))
	copy(remaining, candidates)

	// Select closest candidate first
	if len(remaining) > 0 {
		selected = append(selected, remaining[0])
		remaining = remaining[1:]
	}

	// For each remaining slot, select the candidate that provides the best connectivity
	for len(selected) < m && len(remaining) > 0 {
		bestIdx := -1
		bestScore := float32(-1)

		for i, candidate := range remaining {
			candidateNode := h.nodes[candidate.ID]
			if candidateNode == nil {
				continue
			}

			// Calculate diversity score: prefer candidates that don't create triangles
			diversityScore := h.calculateDiversityScore(candidate, selected, query)

			// Balance between distance and diversity
			// Closer candidates get higher base scores, but diversity prevents clustering
			distanceScore := 1.0 / (1.0 + candidate.Distance)
			combinedScore := 0.7*distanceScore + 0.3*diversityScore

			if combinedScore > bestScore {
				bestScore = combinedScore
				bestIdx = i
			}
		}

		if bestIdx >= 0 {
			selected = append(selected, remaining[bestIdx])
			// Remove selected candidate from remaining
			remaining = append(remaining[:bestIdx], remaining[bestIdx+1:]...)
		} else {
			break // No more valid candidates
		}
	}

	return selected
}

// calculateDiversityScore computes how much a candidate improves connectivity diversity
// Higher scores indicate the candidate adds value to the connection set
func (h *HNSWIndex) calculateDiversityScore(candidate SearchResult, selected SearchResults, query vector.Vector) float32 {
	if len(selected) == 0 {
		return 1.0 // First selection always has max diversity
	}

	candidateNode := h.nodes[candidate.ID]
	if candidateNode == nil {
		return 0.0
	}

	minDistanceToSelected := float32(math.Inf(1))

	// Find minimum distance to already selected nodes
	for _, sel := range selected {
		selNode := h.nodes[sel.ID]
		if selNode == nil {
			continue
		}

		dist, err := h.computeDistance(candidateNode.Vector, selNode.Vector)
		if err != nil {
			continue
		}

		if dist < minDistanceToSelected {
			minDistanceToSelected = dist
		}
	}

	// Diversity score is higher when the candidate is farther from existing selections
	// This prevents creating overly clustered connections
	if math.IsInf(float64(minDistanceToSelected), 1) {
		return 1.0
	}

	// Normalize diversity score relative to distance to query
	diversityScore := minDistanceToSelected / (candidate.Distance + 1e-6)

	// Clamp to reasonable range
	if diversityScore > 2.0 {
		diversityScore = 2.0
	}

	return diversityScore / 3.0 // Scale to [0, 0.67] range
}

// pruneConnections prunes connections when a node exceeds maximum connections.
func (h *HNSWIndex) pruneConnections(node *HNSWNode, layer, maxConn int, query vector.Vector) {
	connections := node.GetConnections(layer)
	if len(connections) <= maxConn {
		return
	}

	// Calculate distances to all connected nodes
	candidates := make(SearchResults, 0, len(connections))
	for _, connID := range connections {
		if connNode := h.nodes[connID]; connNode != nil {
			distance, err := h.computeDistance(node.Vector, connNode.Vector)
			if err != nil {
				continue // Skip this connection on error
			}
			candidates = append(candidates, SearchResult{ID: connID, Distance: distance})
		}
	}

	// Select best connections
	selected := h.selectNeighbors(candidates, maxConn, node.Vector)

	// Update connections
	node.mu.Lock()
	if layer < len(node.Layers) {
		node.Layers[layer] = make([]uint64, len(selected))
		for i, sel := range selected {
			node.Layers[layer][i] = sel.ID
		}
	}
	node.mu.Unlock()
}

// Search finds the k nearest neighbors.
func (h *HNSWIndex) Search(query vector.Vector, k int) (SearchResults, error) {
	if k <= 0 {
		return nil, ErrInvalidK
	}

	h.mu.RLock()
	defer h.mu.RUnlock()

	if len(h.nodes) == 0 {
		return nil, ErrEmptyIndex
	}

	if !h.hasEntryPoint {
		return nil, ErrIndexNotBuilt
	}

	entryNode := h.nodes[h.entryPoint]
	if entryNode == nil {
		return nil, ErrIndexNotBuilt
	}

	// Search from top level down to level 1
	currentClosest := h.entryPoint
	for lc := entryNode.Level; lc > 0; lc-- {
		closest := h.searchLayer(query, currentClosest, 1, lc)
		if len(closest) > 0 {
			currentClosest = closest[0].ID
		}
	}

	// Search level 0 with ef = max(k, efConstruction)
	ef := max(k, h.config.EfConstruction)
	candidates := h.searchLayer(query, currentClosest, ef, 0)

	// Sort results by distance (ascending) and return top k
	sort.Slice(candidates, func(i, j int) bool {
		return candidates[i].Distance < candidates[j].Distance
	})

	// Return top k results
	if len(candidates) > k {
		candidates = candidates[:k]
	}

	return candidates, nil
}

// Remove deletes a vector from the HNSW index.
func (h *HNSWIndex) Remove(id uint64) error {
	h.mu.Lock()
	defer h.mu.Unlock()

	node, exists := h.nodes[id]
	if !exists {
		return nil // Already deleted
	}

	// Remove all connections to this node
	for layer := 0; layer <= node.Level; layer++ {
		connections := node.GetConnections(layer)
		for _, connID := range connections {
			if connNode := h.nodes[connID]; connNode != nil {
				connNode.RemoveConnection(id, layer)
			}
		}
	}

	// If this was the entry point, find a new one
	if h.entryPoint == id {
		h.entryPoint = 0
		maxLevel := -1

		for nodeID, n := range h.nodes {
			if nodeID != id && n.Level > maxLevel {
				maxLevel = n.Level
				h.entryPoint = nodeID
			}
		}
	}

	delete(h.nodes, id)
	return nil
}

// Size returns the number of vectors in the index.
func (h *HNSWIndex) Size() int {
	h.mu.RLock()
	defer h.mu.RUnlock()
	return len(h.nodes)
}

// Build optimizes the index (no-op for HNSW as it's built incrementally).
func (h *HNSWIndex) Build() error {
	return nil // HNSW is built incrementally
}

// computeDistance calculates distance between two vectors.
func (h *HNSWIndex) computeDistance(a, b vector.Vector) (float32, error) {
	switch h.config.Distance {
	case vector.EuclideanDistance:
		return h.ops.EuclideanDistance(a, b)
	case vector.CosineDistance:
		return h.ops.CosineDistance(a, b)
	case vector.DotProductDistance:
		result, err := h.ops.DotProduct(a, b)
		if err != nil {
			return 0, err
		}
		return -result, nil
	default:
		return h.ops.EuclideanDistance(a, b)
	}
}

// debugDistanceCheck verifies exact match detection for debugging
func (h *HNSWIndex) debugDistanceCheck(query vector.Vector, candidateID uint64, expectedDistance float32) {
	if node, exists := h.nodes[candidateID]; exists {
		calculated, err := h.computeDistance(query, node.Vector)
		if err != nil {
			return // Skip debug check on error
		}
		if math.Abs(float64(calculated-expectedDistance)) > 1e-6 {
			// This would be logged in a real debug scenario
		}
	}
}

// Stats returns statistics about the HNSW index.
func (h *HNSWIndex) Stats() HNSWStats {
	h.mu.RLock()
	defer h.mu.RUnlock()

	stats := HNSWStats{
		VectorCount: len(h.nodes),
		EntryPoint:  h.entryPoint,
		LevelStats:  make(map[int]int),
	}

	var totalConnections int64
	var maxLevel int

	for _, node := range h.nodes {
		if node.Level > maxLevel {
			maxLevel = node.Level
		}
		stats.LevelStats[node.Level]++

		for layer := 0; layer <= node.Level; layer++ {
			totalConnections += int64(len(node.GetConnections(layer)))
		}
	}

	stats.MaxLevel = maxLevel
	stats.AvgConnections = float64(totalConnections) / float64(len(h.nodes))

	return stats
}

// HNSWStats contains statistics about the HNSW index.
type HNSWStats struct {
	VectorCount    int
	EntryPoint     uint64
	MaxLevel       int
	LevelStats     map[int]int // Number of nodes at each level
	AvgConnections float64
}

// GetConfig returns the configuration of the HNSW index.
func (h *HNSWIndex) GetConfig() HNSWConfig {
	h.mu.RLock()
	defer h.mu.RUnlock()
	return h.config
}

// GetAllNodes returns a copy of all nodes in the index for serialization.
func (h *HNSWIndex) GetAllNodes() map[uint64]*HNSWNode {
	h.mu.RLock()
	defer h.mu.RUnlock()

	// Return a shallow copy of the nodes map
	nodes := make(map[uint64]*HNSWNode, len(h.nodes))
	for id, node := range h.nodes {
		nodes[id] = node
	}
	return nodes
}

// Utility functions
func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}

func max(a, b int) int {
	if a > b {
		return a
	}
	return b
}
