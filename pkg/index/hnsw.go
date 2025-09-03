package index

import (
	"math"
	"math/rand"
	"sort"
	"sync"
	"time"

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
	ID       uint64
	Vector   vector.Vector
	Level    int
	Layers   [][]uint64 // connections at each layer
	mu       sync.RWMutex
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
	config      HNSWConfig
	nodes       map[uint64]*HNSWNode
	entryPoint  uint64
	ops         *vector.VectorOps
	rand        *rand.Rand
	mu          sync.RWMutex
	nodeCounter uint64
}

// NewHNSWIndex creates a new HNSW index.
func NewHNSWIndex(config HNSWConfig) *HNSWIndex {
	return &HNSWIndex{
		config: config,
		nodes:  make(map[uint64]*HNSWNode),
		ops:    vector.NewVectorOps(),
		rand:   rand.New(rand.NewSource(config.Seed)),
	}
}

// generateLevel generates a random level for a new node.
func (h *HNSWIndex) generateLevel() int {
	level := int(math.Floor(-math.Log(h.rand.Float64()) * h.config.Ml))
	return level
}

// Add inserts a vector into the HNSW index.
func (h *HNSWIndex) Add(id uint64, vec vector.Vector) error {
	level := h.generateLevel()
	node := NewHNSWNode(id, vec, level)
	
	h.mu.Lock()
	defer h.mu.Unlock()
	
	h.nodes[id] = node
	h.nodeCounter++
	
	// If this is the first node or it has a higher level than entry point
	if h.entryPoint == 0 {
		h.entryPoint = id
		return nil
	}
	
	entryNode := h.nodes[h.entryPoint]
	if level > entryNode.Level {
		h.entryPoint = id
	}
	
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
	
	return nil
}

// searchLayer searches for closest elements in a specific layer.
func (h *HNSWIndex) searchLayer(query vector.Vector, entryPoint uint64, ef int, layer int) SearchResults {
	visited := make(map[uint64]bool)
	candidates := make(SearchResults, 0)
	dynamic := make(SearchResults, 0)
	
	// Initialize with entry point
	if entryNode, exists := h.nodes[entryPoint]; exists {
		distance := h.computeDistance(query, entryNode.Vector)
		result := SearchResult{ID: entryPoint, Distance: distance}
		candidates = append(candidates, result)
		dynamic = append(dynamic, result)
		visited[entryPoint] = true
	}
	
	for len(dynamic) > 0 {
		// Get closest unvisited candidate
		sort.Sort(candidates)
		current := dynamic[0]
		dynamic = dynamic[1:]
		
		// Check if we should continue (current is farther than ef-th candidate)
		if len(candidates) >= ef && current.Distance > candidates[ef-1].Distance {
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
			
			distance := h.computeDistance(query, neighborNode.Vector)
			neighbor := SearchResult{ID: neighborID, Distance: distance}
			
			// Add to candidates if better than worst or we don't have ef candidates yet
			if len(candidates) < ef {
				candidates = append(candidates, neighbor)
				dynamic = append(dynamic, neighbor)
			} else if distance < candidates[len(candidates)-1].Distance {
				candidates[len(candidates)-1] = neighbor
				dynamic = append(dynamic, neighbor)
			}
		}
		
		// Keep candidates sorted and limited to ef
		sort.Sort(candidates)
		if len(candidates) > ef {
			candidates = candidates[:ef]
		}
	}
	
	return candidates
}

// selectNeighbors selects the best neighbors using a simple heuristic.
func (h *HNSWIndex) selectNeighbors(candidates SearchResults, m int, query vector.Vector) SearchResults {
	sort.Sort(candidates)
	
	if len(candidates) <= m {
		return candidates
	}
	
	// Simple selection: take the m closest candidates
	return candidates[:m]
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
			distance := h.computeDistance(node.Vector, connNode.Vector)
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
	
	if h.entryPoint == 0 {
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
func (h *HNSWIndex) computeDistance(a, b vector.Vector) float32 {
	switch h.config.Distance {
	case vector.EuclideanDistance:
		return h.ops.EuclideanDistance(a, b)
	case vector.CosineDistance:
		return h.ops.CosineDistance(a, b)
	case vector.DotProductDistance:
		return -h.ops.DotProduct(a, b)
	default:
		return h.ops.EuclideanDistance(a, b)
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
