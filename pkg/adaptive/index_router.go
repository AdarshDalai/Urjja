// Package adaptive provides intelligent index routing based on query patterns.
// This implements workload-aware index selection using multi-armed bandit
// algorithms to route queries to the optimal index type.
package adaptive

import (
	"fmt"
	"math"
	"sync"
	"time"

	"github.com/adarshkumardalai/urjja/pkg/index"
	"github.com/adarshkumardalai/urjja/pkg/vector"
)

// IndexType represents different types of vector indices.
type IndexType string

const (
	IndexTypeFlat IndexType = "flat"
	IndexTypeHNSW IndexType = "hnsw"
	IndexTypeIVF  IndexType = "ivf" // Future: Inverted File index
	IndexTypeLSH  IndexType = "lsh" // Future: Locality Sensitive Hashing
)

// QueryPattern represents different query characteristics.
type QueryPattern struct {
	K             int     `json:"k"`              // Number of nearest neighbors
	BatchSize     int     `json:"batch_size"`     // Queries in batch
	Precision     float64 `json:"precision"`      // Required precision (0-1)
	LatencyBudget float64 `json:"latency_budget"` // Max acceptable latency (ms)
	ThroughputReq float64 `json:"throughput_req"` // Min required throughput (qps)

	// Context information
	UserType  string `json:"user_type"`  // "interactive", "batch", "analytics"
	Priority  int    `json:"priority"`   // Query priority (1-10)
	CacheHint bool   `json:"cache_hint"` // Whether result should be cached
}

// IndexPerformanceModel predicts performance for an index type given a query pattern.
type IndexPerformanceModel struct {
	indexType IndexType

	// Performance characteristics learned from data
	baseLatency   float64 // Base latency in microseconds
	latencyPerK   float64 // Additional latency per k
	latencyPerDim float64 // Additional latency per dimension
	throughputMax float64 // Maximum throughput (queries/sec)

	// Quality characteristics
	recallCurve    []RecallPoint // Recall vs ef/search_params curve
	precisionModel *PrecisionModel

	// Resource usage
	memoryPerVector float64 // Memory usage per vector (bytes)
	buildCost       float64 // Index construction cost

	// Adaptation parameters
	lastUpdate      time.Time
	sampleCount     int
	confidenceLevel float64

	mu sync.RWMutex
}

// RecallPoint represents a point on the recall-effort curve.
type RecallPoint struct {
	Effort float64 `json:"effort"` // Search effort (ef for HNSW, nprobe for IVF)
	Recall float64 `json:"recall"` // Achieved recall
}

// PrecisionModel predicts precision based on query characteristics.
type PrecisionModel struct {
	baselinePrecision float64
	dimensionFactor   float64
	kFactor           float64
}

// IndexRouter intelligently routes queries to optimal index implementations.
type IndexRouter struct {
	// Available indices
	indices map[IndexType]index.VectorIndex

	// Performance models for each index type
	models map[IndexType]*IndexPerformanceModel

	// Multi-armed bandit for exploration vs exploitation
	bandit *EpsilonGreedyBandit

	// Query pattern classifier
	classifier *QueryPatternClassifier

	// Performance tracking
	tracker *PerformanceTracker

	// Configuration
	config RouterConfig

	mu sync.RWMutex
}

// RouterConfig holds configuration for the index router.
type RouterConfig struct {
	// Exploration parameters
	EpsilonDecay float64 `json:"epsilon_decay"` // Exploration decay rate
	MinEpsilon   float64 `json:"min_epsilon"`   // Minimum exploration rate

	// Performance requirements
	DefaultLatencyMs float64 `json:"default_latency_ms"` // Default latency budget
	DefaultRecall    float64 `json:"default_recall"`     // Default recall requirement

	// Adaptation parameters
	ModelUpdateInterval time.Duration `json:"model_update_interval"`
	MinSamplesForUpdate int           `json:"min_samples_for_update"`

	// Fallback behavior
	FallbackIndex  IndexType `json:"fallback_index"` // Default index when uncertain
	EnableFallback bool      `json:"enable_fallback"`
}

// EpsilonGreedyBandit implements epsilon-greedy multi-armed bandit algorithm.
type EpsilonGreedyBandit struct {
	// Arms (index types) and their statistics
	arms    map[IndexType]*ArmStatistics
	epsilon float64 // Current exploration rate
	decay   float64 // Epsilon decay rate

	mu sync.RWMutex
}

// ArmStatistics tracks performance statistics for each index type.
type ArmStatistics struct {
	totalReward   float64
	totalCount    int
	recentRewards []float64 // Recent rewards for adaptive statistics
	confidence    float64   // Confidence in estimates
	lastUsed      time.Time
}

// QueryPatternClassifier classifies queries into patterns for routing decisions.
type QueryPatternClassifier struct {
	// Feature extractors
	dimensionExtractor *DimensionFeatureExtractor
	kExtractor         *KFeatureExtractor
	batchExtractor     *BatchFeatureExtractor

	// Classification rules (can be learned)
	rules []ClassificationRule

	mu sync.RWMutex
}

// ClassificationRule represents a rule for query pattern classification.
type ClassificationRule struct {
	Condition   func(QueryPattern) bool
	IndexType   IndexType
	Confidence  float64
	Description string
}

// PerformanceTracker tracks actual performance of routing decisions.
type PerformanceTracker struct {
	// Performance history
	history []RoutingDecision

	// Aggregate statistics
	stats map[IndexType]*AggregateStats

	// Real-time metrics
	currentMetrics *RealTimeMetrics

	mu sync.RWMutex
}

// RoutingDecision records a routing decision and its outcome.
type RoutingDecision struct {
	Timestamp     time.Time    `json:"timestamp"`
	QueryPattern  QueryPattern `json:"query_pattern"`
	SelectedIndex IndexType    `json:"selected_index"`
	ActualLatency float64      `json:"actual_latency"`
	ActualRecall  float64      `json:"actual_recall"`
	Reward        float64      `json:"reward"`
	Confidence    float64      `json:"confidence"`
}

// AggregateStats holds aggregate performance statistics.
type AggregateStats struct {
	Count       int       `json:"count"`
	AvgLatency  float64   `json:"avg_latency"`
	AvgRecall   float64   `json:"avg_recall"`
	AvgReward   float64   `json:"avg_reward"`
	SuccessRate float64   `json:"success_rate"`
	LastUpdate  time.Time `json:"last_update"`
}

// RealTimeMetrics tracks real-time performance metrics.
type RealTimeMetrics struct {
	QueriesPerSecond float64
	AvgLatencyMs     float64
	AvgRecall        float64
	ErrorRate        float64
	LastUpdate       time.Time
}

// Feature extractors

type DimensionFeatureExtractor struct{}
type KFeatureExtractor struct{}
type BatchFeatureExtractor struct{}

// NewIndexRouter creates a new intelligent index router.
func NewIndexRouter(config RouterConfig) *IndexRouter {
	router := &IndexRouter{
		indices:    make(map[IndexType]index.VectorIndex),
		models:     make(map[IndexType]*IndexPerformanceModel),
		bandit:     NewEpsilonGreedyBandit(config.EpsilonDecay, config.MinEpsilon),
		classifier: NewQueryPatternClassifier(),
		tracker:    NewPerformanceTracker(),
		config:     config,
	}

	// Initialize default models
	router.initializeDefaultModels()

	return router
}

// RegisterIndex registers an index with the router.
func (ir *IndexRouter) RegisterIndex(indexType IndexType, idx index.VectorIndex) error {
	ir.mu.Lock()
	defer ir.mu.Unlock()

	ir.indices[indexType] = idx

	// Initialize performance model if not exists
	if _, exists := ir.models[indexType]; !exists {
		ir.models[indexType] = ir.createDefaultModel(indexType)
	}

	// Register with bandit
	ir.bandit.RegisterArm(indexType)

	return nil
}

// RouteQuery intelligently routes a query to the optimal index.
func (ir *IndexRouter) RouteQuery(query vector.Vector, pattern QueryPattern) (index.VectorIndex, IndexType, error) {
	ir.mu.RLock()
	defer ir.mu.RUnlock()

	// Classify query pattern
	classification := ir.classifier.Classify(pattern)

	// Get index recommendation from bandit
	recommendedType := ir.bandit.SelectArm(classification)

	// Validate that the recommended index exists
	selectedIndex, exists := ir.indices[recommendedType]
	if !exists {
		// Fallback to default index
		if ir.config.EnableFallback {
			if fallbackIndex, ok := ir.indices[ir.config.FallbackIndex]; ok {
				return fallbackIndex, ir.config.FallbackIndex, nil
			}
		}
		return nil, "", fmt.Errorf("no suitable index available")
	}

	// Record the routing decision
	decision := RoutingDecision{
		Timestamp:     time.Now(),
		QueryPattern:  pattern,
		SelectedIndex: recommendedType,
		Confidence:    ir.bandit.GetConfidence(recommendedType),
	}

	ir.tracker.RecordDecision(decision)

	return selectedIndex, recommendedType, nil
}

// UpdatePerformance updates performance models based on actual query results.
func (ir *IndexRouter) UpdatePerformance(indexType IndexType, pattern QueryPattern,
	actualLatency, actualRecall float64) {

	// Calculate reward based on meeting requirements
	reward := ir.calculateReward(pattern, actualLatency, actualRecall)

	// Update bandit
	ir.bandit.UpdateReward(indexType, reward)

	// Update performance model
	ir.updateModel(indexType, pattern, actualLatency, actualRecall)

	// Update tracker
	decision := RoutingDecision{
		Timestamp:     time.Now(),
		QueryPattern:  pattern,
		SelectedIndex: indexType,
		ActualLatency: actualLatency,
		ActualRecall:  actualRecall,
		Reward:        reward,
		Confidence:    ir.bandit.GetConfidence(indexType),
	}

	ir.tracker.UpdateDecision(decision)
}

// PredictPerformance predicts performance for a given index type and query pattern.
func (ir *IndexRouter) PredictPerformance(indexType IndexType, pattern QueryPattern) (float64, float64, error) {
	ir.mu.RLock()
	defer ir.mu.RUnlock()

	model, exists := ir.models[indexType]
	if !exists {
		return 0, 0, fmt.Errorf("no model available for index type %s", indexType)
	}

	return model.PredictLatency(pattern), model.PredictRecall(pattern), nil
}

// GetStatistics returns performance statistics for all index types.
func (ir *IndexRouter) GetStatistics() map[IndexType]*AggregateStats {
	return ir.tracker.GetAggregateStats()
}

// Implementation of supporting structures

func NewEpsilonGreedyBandit(decay, minEpsilon float64) *EpsilonGreedyBandit {
	return &EpsilonGreedyBandit{
		arms:    make(map[IndexType]*ArmStatistics),
		epsilon: 0.3, // Start with higher exploration
		decay:   decay,
	}
}

func (egb *EpsilonGreedyBandit) RegisterArm(indexType IndexType) {
	egb.mu.Lock()
	defer egb.mu.Unlock()

	egb.arms[indexType] = &ArmStatistics{
		recentRewards: make([]float64, 0, 100),
		confidence:    0.1, // Low initial confidence
		lastUsed:      time.Now(),
	}
}

func (egb *EpsilonGreedyBandit) SelectArm(context interface{}) IndexType {
	egb.mu.RLock()
	defer egb.mu.RUnlock()

	// Epsilon-greedy selection
	if len(egb.arms) == 0 {
		return IndexTypeFlat // Default fallback
	}

	// Generate random number for exploration vs exploitation
	rng := time.Now().UnixNano() % 1000
	if float64(rng)/1000.0 < egb.epsilon {
		// Explore: random selection
		for indexType := range egb.arms {
			return indexType // Return first available (simplified random)
		}
	}

	// Exploit: select best performing arm
	var bestArm IndexType
	bestValue := math.Inf(-1)

	for indexType, stats := range egb.arms {
		if stats.totalCount == 0 {
			continue
		}

		avgReward := stats.totalReward / float64(stats.totalCount)

		// Add confidence bonus for exploration
		confidenceBonus := math.Sqrt(math.Log(float64(egb.getTotalCount())) / float64(stats.totalCount))
		value := avgReward + 0.1*confidenceBonus

		if value > bestValue {
			bestValue = value
			bestArm = indexType
		}
	}

	if bestArm == "" {
		// Fallback to first available
		for indexType := range egb.arms {
			return indexType
		}
	}

	return bestArm
}

func (egb *EpsilonGreedyBandit) UpdateReward(indexType IndexType, reward float64) {
	egb.mu.Lock()
	defer egb.mu.Unlock()

	if stats, exists := egb.arms[indexType]; exists {
		stats.totalReward += reward
		stats.totalCount++
		stats.recentRewards = append(stats.recentRewards, reward)
		stats.lastUsed = time.Now()

		// Keep only recent rewards for adaptation
		if len(stats.recentRewards) > 100 {
			stats.recentRewards = stats.recentRewards[len(stats.recentRewards)-100:]
		}

		// Update confidence based on sample count
		stats.confidence = math.Min(1.0, float64(stats.totalCount)/100.0)

		// Decay epsilon over time
		egb.epsilon = math.Max(0.01, egb.epsilon*egb.decay)
	}
}

func (egb *EpsilonGreedyBandit) GetConfidence(indexType IndexType) float64 {
	egb.mu.RLock()
	defer egb.mu.RUnlock()

	if stats, exists := egb.arms[indexType]; exists {
		return stats.confidence
	}
	return 0.0
}

func (egb *EpsilonGreedyBandit) getTotalCount() int {
	total := 0
	for _, stats := range egb.arms {
		total += stats.totalCount
	}
	return total
}

func NewQueryPatternClassifier() *QueryPatternClassifier {
	classifier := &QueryPatternClassifier{
		dimensionExtractor: &DimensionFeatureExtractor{},
		kExtractor:         &KFeatureExtractor{},
		batchExtractor:     &BatchFeatureExtractor{},
		rules:              make([]ClassificationRule, 0),
	}

	// Initialize default classification rules
	classifier.initializeDefaultRules()

	return classifier
}

func (qpc *QueryPatternClassifier) Classify(pattern QueryPattern) interface{} {
	qpc.mu.RLock()
	defer qpc.mu.RUnlock()

	// Apply classification rules
	for _, rule := range qpc.rules {
		if rule.Condition(pattern) {
			return rule.IndexType
		}
	}

	// Default classification
	return IndexTypeHNSW
}

func (qpc *QueryPatternClassifier) initializeDefaultRules() {
	// Rule 1: Small k and interactive queries -> HNSW
	qpc.rules = append(qpc.rules, ClassificationRule{
		Condition: func(p QueryPattern) bool {
			return p.K <= 20 && p.UserType == "interactive"
		},
		IndexType:   IndexTypeHNSW,
		Confidence:  0.8,
		Description: "Small k interactive queries",
	})

	// Rule 2: Large k or batch queries -> Flat for accuracy
	qpc.rules = append(qpc.rules, ClassificationRule{
		Condition: func(p QueryPattern) bool {
			return p.K > 50 || p.BatchSize > 100
		},
		IndexType:   IndexTypeFlat,
		Confidence:  0.7,
		Description: "Large k or batch queries",
	})

	// Rule 3: High precision requirements -> Flat
	qpc.rules = append(qpc.rules, ClassificationRule{
		Condition: func(p QueryPattern) bool {
			return p.Precision > 0.95
		},
		IndexType:   IndexTypeFlat,
		Confidence:  0.9,
		Description: "High precision requirements",
	})
}

func NewPerformanceTracker() *PerformanceTracker {
	return &PerformanceTracker{
		history: make([]RoutingDecision, 0, 10000),
		stats:   make(map[IndexType]*AggregateStats),
		currentMetrics: &RealTimeMetrics{
			LastUpdate: time.Now(),
		},
	}
}

func (pt *PerformanceTracker) RecordDecision(decision RoutingDecision) {
	pt.mu.Lock()
	defer pt.mu.Unlock()

	pt.history = append(pt.history, decision)

	// Keep history size manageable
	if len(pt.history) > 10000 {
		pt.history = pt.history[len(pt.history)-10000:]
	}
}

func (pt *PerformanceTracker) UpdateDecision(decision RoutingDecision) {
	pt.mu.Lock()
	defer pt.mu.Unlock()

	// Update aggregate statistics
	if stats, exists := pt.stats[decision.SelectedIndex]; exists {
		stats.Count++
		stats.AvgLatency = (stats.AvgLatency*float64(stats.Count-1) + decision.ActualLatency) / float64(stats.Count)
		stats.AvgRecall = (stats.AvgRecall*float64(stats.Count-1) + decision.ActualRecall) / float64(stats.Count)
		stats.AvgReward = (stats.AvgReward*float64(stats.Count-1) + decision.Reward) / float64(stats.Count)
		stats.LastUpdate = time.Now()
	} else {
		pt.stats[decision.SelectedIndex] = &AggregateStats{
			Count:      1,
			AvgLatency: decision.ActualLatency,
			AvgRecall:  decision.ActualRecall,
			AvgReward:  decision.Reward,
			LastUpdate: time.Now(),
		}
	}
}

func (pt *PerformanceTracker) GetAggregateStats() map[IndexType]*AggregateStats {
	pt.mu.RLock()
	defer pt.mu.RUnlock()

	// Return a copy to avoid race conditions
	result := make(map[IndexType]*AggregateStats)
	for k, v := range pt.stats {
		statsCopy := *v
		result[k] = &statsCopy
	}
	return result
}

// Helper methods for IndexRouter

func (ir *IndexRouter) initializeDefaultModels() {
	// Initialize models for known index types
	indexTypes := []IndexType{IndexTypeFlat, IndexTypeHNSW}

	for _, indexType := range indexTypes {
		ir.models[indexType] = ir.createDefaultModel(indexType)
	}
}

func (ir *IndexRouter) createDefaultModel(indexType IndexType) *IndexPerformanceModel {
	model := &IndexPerformanceModel{
		indexType:       indexType,
		lastUpdate:      time.Now(),
		confidenceLevel: 0.1, // Low initial confidence
	}

	// Set default characteristics based on index type
	switch indexType {
	case IndexTypeFlat:
		model.baseLatency = 100.0     // 100 microseconds base
		model.latencyPerK = 0.1       // Linear with k
		model.latencyPerDim = 0.01    // Linear with dimension
		model.throughputMax = 10000.0 // High throughput
		model.memoryPerVector = 4.0   // Just vector storage
		model.buildCost = 0.0         // No build cost

	case IndexTypeHNSW:
		model.baseLatency = 50.0      // 50 microseconds base
		model.latencyPerK = 2.0       // More expensive per k
		model.latencyPerDim = 0.001   // Less dependent on dimension
		model.throughputMax = 50000.0 // Very high throughput
		model.memoryPerVector = 8.0   // Graph structure overhead
		model.buildCost = 100.0       // High build cost
	}

	// Initialize default recall curve
	model.recallCurve = []RecallPoint{
		{Effort: 10, Recall: 0.7},
		{Effort: 50, Recall: 0.85},
		{Effort: 100, Recall: 0.92},
		{Effort: 200, Recall: 0.96},
		{Effort: 500, Recall: 0.99},
	}

	return model
}

func (ir *IndexRouter) calculateReward(pattern QueryPattern, actualLatency, actualRecall float64) float64 {
	// Multi-objective reward function

	// Latency component (negative reward for exceeding budget)
	latencyBudget := pattern.LatencyBudget
	if latencyBudget <= 0 {
		latencyBudget = ir.config.DefaultLatencyMs
	}

	latencyReward := 1.0
	if actualLatency > latencyBudget {
		latencyReward = latencyBudget / actualLatency // Penalty for exceeding budget
	}

	// Recall component (negative reward for missing target)
	recallTarget := pattern.Precision
	if recallTarget <= 0 {
		recallTarget = ir.config.DefaultRecall
	}

	recallReward := 1.0
	if actualRecall < recallTarget {
		recallReward = actualRecall / recallTarget // Penalty for missing target
	}

	// Combined reward (geometric mean to penalize either component being poor)
	reward := math.Sqrt(latencyReward * recallReward)

	return reward
}

func (ir *IndexRouter) updateModel(indexType IndexType, pattern QueryPattern,
	actualLatency, actualRecall float64) {

	ir.mu.Lock()
	defer ir.mu.Unlock()

	model, exists := ir.models[indexType]
	if !exists {
		return
	}

	model.mu.Lock()
	defer model.mu.Unlock()

	// Update latency model using exponential moving average
	alpha := 0.1 // Learning rate

	predictedLatency := model.PredictLatency(pattern)
	error := actualLatency - predictedLatency

	// Adapt base latency
	model.baseLatency += alpha * error * 0.5

	// Update sample count and confidence
	model.sampleCount++
	model.confidenceLevel = math.Min(1.0, float64(model.sampleCount)/1000.0)
	model.lastUpdate = time.Now()
}

// PredictLatency predicts latency for a query pattern.
func (model *IndexPerformanceModel) PredictLatency(pattern QueryPattern) float64 {
	model.mu.RLock()
	defer model.mu.RUnlock()

	// Simple linear model (can be replaced with more sophisticated models)
	latency := model.baseLatency
	latency += model.latencyPerK * float64(pattern.K)

	// Batch size typically reduces per-query latency due to amortization
	if pattern.BatchSize > 1 {
		latency *= math.Log(float64(pattern.BatchSize)) / float64(pattern.BatchSize)
	}

	return latency
}

// PredictRecall predicts recall for a query pattern.
func (model *IndexPerformanceModel) PredictRecall(pattern QueryPattern) float64 {
	model.mu.RLock()
	defer model.mu.RUnlock()

	// For flat index, recall is always 1.0
	if model.indexType == IndexTypeFlat {
		return 1.0
	}

	// For other indices, interpolate from recall curve
	// This is a simplified version - in practice, would use the actual search parameters
	defaultEffort := 100.0 // Default search effort

	return model.interpolateRecall(defaultEffort)
}

func (model *IndexPerformanceModel) interpolateRecall(effort float64) float64 {
	if len(model.recallCurve) == 0 {
		return 0.9 // Default assumption
	}

	// Linear interpolation in recall curve
	for i := 0; i < len(model.recallCurve)-1; i++ {
		p1, p2 := model.recallCurve[i], model.recallCurve[i+1]

		if effort >= p1.Effort && effort <= p2.Effort {
			// Linear interpolation
			weight := (effort - p1.Effort) / (p2.Effort - p1.Effort)
			return p1.Recall + weight*(p2.Recall-p1.Recall)
		}
	}

	// Extrapolation
	if effort <= model.recallCurve[0].Effort {
		return model.recallCurve[0].Recall
	}

	return model.recallCurve[len(model.recallCurve)-1].Recall
}
