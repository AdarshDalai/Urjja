// Package adaptive provides intelligent query pattern learning and prediction.
// This implements online learning algorithms to understand and predict query patterns
// for proactive optimization and resource allocation.
package adaptive

import (
	"fmt"
	"math"
	"sync"
	"time"

	"github.com/adarshkumardalai/urjja/pkg/vector"
)

// QueryPattern represents a learned query pattern with statistical properties.
type QueryPatternLearned struct {
	// Pattern identification
	PatternID   string  `json:"pattern_id"`
	PatternType string  `json:"pattern_type"` // "sequential", "random", "clustered", "temporal"
	Confidence  float64 `json:"confidence"`   // Confidence in pattern recognition

	// Temporal characteristics
	Frequency   float64 `json:"frequency"`   // Queries per second
	Periodicity float64 `json:"periodicity"` // Seconds between similar patterns
	Duration    float64 `json:"duration"`    // Average pattern duration

	// Query characteristics
	AvgK         float64 `json:"avg_k"`          // Average k value
	KVariance    float64 `json:"k_variance"`     // Variance in k values
	AvgBatchSize float64 `json:"avg_batch_size"` // Average batch size

	// Vector space characteristics
	QueryCentroid vector.Vector `json:"query_centroid"` // Center of query distribution
	QueryRadius   float64       `json:"query_radius"`   // Radius of query distribution
	Dimensions    []int         `json:"dimensions"`     // Most important dimensions

	// Performance characteristics
	AvgLatency    float64 `json:"avg_latency"`    // Average response latency
	AvgRecall     float64 `json:"avg_recall"`     // Average recall achieved
	ResourceUsage float64 `json:"resource_usage"` // Average resource usage

	// Learning metadata
	SampleCount int64     `json:"sample_count"` // Number of samples used
	FirstSeen   time.Time `json:"first_seen"`   // When pattern was first observed
	LastSeen    time.Time `json:"last_seen"`    // When pattern was last observed
	LastUpdate  time.Time `json:"last_update"`  // When pattern was last updated
}

// QueryPatternLearner learns and predicts query patterns using online learning.
type QueryPatternLearner struct {
	// Learned patterns
	patterns map[string]*QueryPatternLearned

	// Pattern clustering and classification
	clusterer  *OnlineClusterer
	classifier *PatternClassifier
	predictor  *PatternPredictor

	// Feature extraction
	featureExtractor *QueryFeatureExtractor

	// Learning configuration
	config LearnerConfig

	// Statistics
	stats LearningStatistics

	mu sync.RWMutex
}

// LearnerConfig holds configuration for pattern learning.
type LearnerConfig struct {
	// Clustering parameters
	MaxClusters      int     `json:"max_clusters"`      // Maximum number of patterns
	ClusterThreshold float64 `json:"cluster_threshold"` // Similarity threshold for clustering
	MinClusterSize   int     `json:"min_cluster_size"`  // Minimum samples per pattern

	// Learning parameters
	LearningRate   float64 `json:"learning_rate"`   // Online learning rate
	ForgetRate     float64 `json:"forget_rate"`     // Rate of forgetting old patterns
	AdaptationRate float64 `json:"adaptation_rate"` // Rate of pattern adaptation

	// Pattern detection
	MinPatternLength    int           `json:"min_pattern_length"`   // Minimum queries for pattern
	PatternWindow       time.Duration `json:"pattern_window"`       // Time window for pattern detection
	ConfidenceThreshold float64       `json:"confidence_threshold"` // Min confidence for pattern

	// Feature selection
	MaxFeatures  int     `json:"max_features"`  // Maximum features to use
	FeatureDecay float64 `json:"feature_decay"` // Feature importance decay

	// Prediction parameters
	PredictionHorizon  time.Duration `json:"prediction_horizon"`  // How far ahead to predict
	PredictionAccuracy float64       `json:"prediction_accuracy"` // Required prediction accuracy
}

// LearningStatistics tracks learning performance and statistics.
type LearningStatistics struct {
	// Pattern statistics
	TotalPatterns   int     `json:"total_patterns"`
	ActivePatterns  int     `json:"active_patterns"`
	PatternAccuracy float64 `json:"pattern_accuracy"`

	// Learning statistics
	SamplesProcessed   int64   `json:"samples_processed"`
	PredictionsMade    int64   `json:"predictions_made"`
	PredictionAccuracy float64 `json:"prediction_accuracy"`

	// Performance statistics
	LearningLatency   float64 `json:"learning_latency"`   // Time to learn patterns
	PredictionLatency float64 `json:"prediction_latency"` // Time to make predictions
	MemoryUsage       int64   `json:"memory_usage"`       // Memory used by learner

	// Update metadata
	LastUpdate time.Time `json:"last_update"`
}

// OnlineClusterer performs online clustering of query patterns.
type OnlineClusterer struct {
	// Cluster centers and statistics
	centers    []vector.Vector
	weights    []float64   // Cluster weights (importance)
	counts     []int64     // Sample counts per cluster
	lastUpdate []time.Time // Last update time per cluster

	// Clustering parameters
	threshold   float64 // Distance threshold for clustering
	decay       float64 // Weight decay over time
	maxClusters int     // Maximum number of clusters

	mu sync.RWMutex
}

// PatternClassifier classifies queries into learned patterns.
type PatternClassifier struct {
	// Classification models for different pattern types
	sequentialModel *SequentialPatternModel
	randomModel     *RandomPatternModel
	clusteredModel  *ClusteredPatternModel
	temporalModel   *TemporalPatternModel

	// Feature weights and importance
	featureWeights    map[string]float64
	featureImportance map[string]float64

	// Classification statistics
	classificationAccuracy float64
	lastUpdate             time.Time

	mu sync.RWMutex
}

// PatternPredictor predicts future query patterns based on learned patterns.
type PatternPredictor struct {
	// Prediction models
	timeSeriesModel *TimeSeriesModel
	markovModel     *MarkovModel
	neuralModel     *SimpleNeuralModel

	// Ensemble weighting
	modelWeights map[string]float64

	// Prediction history for accuracy tracking
	predictions []Prediction

	// Configuration
	horizonSeconds float64 // Prediction horizon

	mu sync.RWMutex
}

// QueryFeatureExtractor extracts features from queries for pattern learning.
type QueryFeatureExtractor struct {
	// Feature extraction functions
	extractors map[string]FeatureExtractorFunc

	// Feature importance tracking
	importance map[string]float64

	// Feature statistics
	stats map[string]*FeatureStats

	mu sync.RWMutex
}

// FeatureExtractorFunc is a function that extracts a feature from a query.
type FeatureExtractorFunc func(QueryInfo) float64

// QueryInfo contains information about a query for feature extraction.
type QueryInfo struct {
	Query     vector.Vector `json:"query"`
	K         int           `json:"k"`
	Timestamp time.Time     `json:"timestamp"`
	UserID    string        `json:"user_id"`
	SessionID string        `json:"session_id"`
	QueryType string        `json:"query_type"`
	BatchSize int           `json:"batch_size"`

	// Context information
	PreviousQuery *QueryInfo    `json:"previous_query"`
	TimeFromPrev  time.Duration `json:"time_from_prev"`
}

// FeatureStats tracks statistics for a feature.
type FeatureStats struct {
	Mean       float64   `json:"mean"`
	Variance   float64   `json:"variance"`
	Min        float64   `json:"min"`
	Max        float64   `json:"max"`
	Count      int64     `json:"count"`
	LastUpdate time.Time `json:"last_update"`
}

// Pattern models for different pattern types
type SequentialPatternModel struct {
	sequenceLength   int
	transitionMatrix [][]float64
	stateProbs       []float64
}

type RandomPatternModel struct {
	avgInterval      float64
	intervalVariance float64
	distributionType string
}

type ClusteredPatternModel struct {
	clusterCenters   []vector.Vector
	clusterWeights   []float64
	transitionMatrix [][]float64
}

type TemporalPatternModel struct {
	periodicComponents []PeriodicComponent
	trendComponent     TrendComponent
	seasonalComponent  SeasonalComponent
}

// Time series and prediction models
type TimeSeriesModel struct {
	components    []float64 // AR coefficients
	seasonality   []float64 // Seasonal components
	trend         float64   // Trend component
	noiseVariance float64   // Model noise
}

type MarkovModel struct {
	states           []string
	transitionMatrix [][]float64
	stateProbs       []float64
	order            int // Markov model order
}

type SimpleNeuralModel struct {
	weights1     [][]float64 // Input to hidden weights
	weights2     []float64   // Hidden to output weights
	hiddenSize   int
	learningRate float64
}

// Supporting structures
type PeriodicComponent struct {
	Period    float64 `json:"period"`    // Period in seconds
	Amplitude float64 `json:"amplitude"` // Component amplitude
	Phase     float64 `json:"phase"`     // Phase offset
}

type TrendComponent struct {
	Slope     float64 `json:"slope"`     // Trend slope
	Intercept float64 `json:"intercept"` // Trend intercept
}

type SeasonalComponent struct {
	Components []float64 `json:"components"` // Seasonal components
	Period     float64   `json:"period"`     // Seasonal period
}

type Prediction struct {
	Timestamp        time.Time            `json:"timestamp"`
	PredictedPattern *QueryPatternLearned `json:"predicted_pattern"`
	Confidence       float64              `json:"confidence"`
	ActualPattern    *QueryPatternLearned `json:"actual_pattern"`
	Accuracy         float64              `json:"accuracy"`
}

// NewQueryPatternLearner creates a new query pattern learner.
func NewQueryPatternLearner(config LearnerConfig) *QueryPatternLearner {
	learner := &QueryPatternLearner{
		patterns:         make(map[string]*QueryPatternLearned),
		clusterer:        NewOnlineClusterer(config),
		classifier:       NewPatternClassifier(),
		predictor:        NewPatternPredictor(config),
		featureExtractor: NewQueryFeatureExtractor(),
		config:           config,
		stats: LearningStatistics{
			LastUpdate: time.Now(),
		},
	}

	return learner
}

// LearnQuery processes a new query and updates learned patterns.
func (qpl *QueryPatternLearner) LearnQuery(queryInfo QueryInfo) error {
	start := time.Now()

	// Extract features from the query
	features := qpl.featureExtractor.ExtractFeatures(queryInfo)

	// Update clustering
	clusterID := qpl.clusterer.UpdateCluster(queryInfo.Query, features)

	// Classify the query pattern
	patternType := qpl.classifier.Classify(features)

	// Update or create pattern
	pattern := qpl.updatePattern(clusterID, patternType, queryInfo, features)

	// Update statistics
	qpl.updateLearningStatistics(time.Since(start))

	// Store pattern
	qpl.mu.Lock()
	qpl.patterns[pattern.PatternID] = pattern
	qpl.mu.Unlock()

	return nil
}

// PredictPattern predicts the next likely query pattern.
func (qpl *QueryPatternLearner) PredictPattern(currentTime time.Time) (*QueryPatternLearned, float64, error) {
	start := time.Now()

	// Get prediction from predictor
	prediction, confidence, err := qpl.predictor.Predict(currentTime, qpl.patterns)
	if err != nil {
		return nil, 0, fmt.Errorf("failed to predict pattern: %w", err)
	}

	// Update prediction statistics
	qpl.updatePredictionStatistics(time.Since(start))

	return prediction, confidence, nil
}

// GetActivePatterns returns currently active patterns.
func (qpl *QueryPatternLearner) GetActivePatterns() map[string]*QueryPatternLearned {
	qpl.mu.RLock()
	defer qpl.mu.RUnlock()

	active := make(map[string]*QueryPatternLearned)
	now := time.Now()

	for id, pattern := range qpl.patterns {
		// Consider pattern active if seen recently
		if now.Sub(pattern.LastSeen) < qpl.config.PatternWindow {
			active[id] = pattern
		}
	}

	return active
}

// GetLearningStatistics returns current learning statistics.
func (qpl *QueryPatternLearner) GetLearningStatistics() LearningStatistics {
	qpl.mu.RLock()
	defer qpl.mu.RUnlock()

	return qpl.stats
}

// GetPatternPrediction predicts resource needs based on learned patterns.
func (qpl *QueryPatternLearner) GetPatternPrediction(horizon time.Duration) (*ResourcePrediction, error) {
	// Predict patterns for the given time horizon
	predictions := make([]*QueryPatternLearned, 0)

	currentTime := time.Now()
	steps := int(horizon.Seconds() / 60) // Predict every minute

	for i := 0; i < steps; i++ {
		predictTime := currentTime.Add(time.Duration(i) * time.Minute)
		pattern, confidence, err := qpl.PredictPattern(predictTime)
		if err == nil && confidence > qpl.config.ConfidenceThreshold {
			predictions = append(predictions, pattern)
		}
	}

	// Calculate resource requirements
	prediction := &ResourcePrediction{
		TimeHorizon:   horizon,
		Predictions:   predictions,
		EstimatedLoad: qpl.calculateEstimatedLoad(predictions),
		ResourceNeeds: qpl.calculateResourceNeeds(predictions),
		Confidence:    qpl.calculateOverallConfidence(predictions),
		GeneratedAt:   time.Now(),
	}

	return prediction, nil
}

// ResourcePrediction contains predicted resource requirements.
type ResourcePrediction struct {
	TimeHorizon   time.Duration          `json:"time_horizon"`
	Predictions   []*QueryPatternLearned `json:"predictions"`
	EstimatedLoad LoadPrediction         `json:"estimated_load"`
	ResourceNeeds ResourceNeeds          `json:"resource_needs"`
	Confidence    float64                `json:"confidence"`
	GeneratedAt   time.Time              `json:"generated_at"`
}

// LoadPrediction predicts query load characteristics.
type LoadPrediction struct {
	QueriesPerSecond float64 `json:"queries_per_second"`
	AvgBatchSize     float64 `json:"avg_batch_size"`
	AvgK             float64 `json:"avg_k"`
	PeakLoad         float64 `json:"peak_load"`
	LoadVariance     float64 `json:"load_variance"`
}

// ResourceNeeds predicts resource requirements.
type ResourceNeeds struct {
	MemoryGB         float64 `json:"memory_gb"`
	CPUCores         float64 `json:"cpu_cores"`
	StorageGB        float64 `json:"storage_gb"`
	NetworkBandwidth float64 `json:"network_bandwidth"` // Mbps
	IndexPreparation bool    `json:"index_preparation"`
}

// Implementation of supporting structures

func NewOnlineClusterer(config LearnerConfig) *OnlineClusterer {
	return &OnlineClusterer{
		centers:     make([]vector.Vector, 0, config.MaxClusters),
		weights:     make([]float64, 0, config.MaxClusters),
		counts:      make([]int64, 0, config.MaxClusters),
		lastUpdate:  make([]time.Time, 0, config.MaxClusters),
		threshold:   config.ClusterThreshold,
		decay:       config.ForgetRate,
		maxClusters: config.MaxClusters,
	}
}

func (oc *OnlineClusterer) UpdateCluster(query vector.Vector, features map[string]float64) string {
	oc.mu.Lock()
	defer oc.mu.Unlock()

	now := time.Now()

	// Find closest cluster
	bestCluster := -1
	bestDistance := math.Inf(1)

	// Create vector ops for distance calculation
	vectorOps := &vector.VectorOps{}

	for i, center := range oc.centers {
		// Calculate weighted distance
		distance, err := vectorOps.EuclideanDistance(query, center)
		if err != nil {
			continue // Skip invalid distances
		}

		// Apply time decay to weights
		timeSinceUpdate := now.Sub(oc.lastUpdate[i]).Seconds()
		decayedWeight := oc.weights[i] * math.Exp(-oc.decay*timeSinceUpdate)
		oc.weights[i] = decayedWeight

		weightedDistance := float64(distance) / (1.0 + decayedWeight)

		if weightedDistance < bestDistance {
			bestDistance = weightedDistance
			bestCluster = i
		}
	}

	// Create new cluster if needed
	if bestCluster == -1 || bestDistance > oc.threshold {
		if len(oc.centers) < oc.maxClusters {
			// Create new cluster
			oc.centers = append(oc.centers, query)
			oc.weights = append(oc.weights, 1.0)
			oc.counts = append(oc.counts, 1)
			oc.lastUpdate = append(oc.lastUpdate, now)
			bestCluster = len(oc.centers) - 1
		} else {
			// Use cluster with lowest weight
			minWeight := math.Inf(1)
			for i, weight := range oc.weights {
				if weight < minWeight {
					minWeight = weight
					bestCluster = i
				}
			}

			// Replace the cluster
			oc.centers[bestCluster] = query
			oc.weights[bestCluster] = 1.0
			oc.counts[bestCluster] = 1
			oc.lastUpdate[bestCluster] = now
		}
	} else {
		// Update existing cluster
		alpha := 1.0 / float64(oc.counts[bestCluster]+1)

		// Update cluster center with exponential moving average
		for i := range oc.centers[bestCluster] {
			oc.centers[bestCluster][i] = float32((1-alpha)*float64(oc.centers[bestCluster][i]) + alpha*float64(query[i]))
		}

		oc.weights[bestCluster] += 1.0
		oc.counts[bestCluster]++
		oc.lastUpdate[bestCluster] = now
	}

	return fmt.Sprintf("cluster_%d", bestCluster)
}

func NewPatternClassifier() *PatternClassifier {
	return &PatternClassifier{
		sequentialModel:   &SequentialPatternModel{},
		randomModel:       &RandomPatternModel{},
		clusteredModel:    &ClusteredPatternModel{},
		temporalModel:     &TemporalPatternModel{},
		featureWeights:    make(map[string]float64),
		featureImportance: make(map[string]float64),
		lastUpdate:        time.Now(),
	}
}

func (pc *PatternClassifier) Classify(features map[string]float64) string {
	pc.mu.RLock()
	defer pc.mu.RUnlock()

	// Simple rule-based classification (can be replaced with ML model)

	// Check for sequential pattern
	if timeInterval, exists := features["time_interval"]; exists && timeInterval < 5.0 {
		if vectorSimilarity, exists := features["vector_similarity"]; exists && vectorSimilarity > 0.8 {
			return "sequential"
		}
	}

	// Check for temporal pattern
	if periodicity, exists := features["periodicity"]; exists && periodicity > 0.7 {
		return "temporal"
	}

	// Check for clustered pattern
	if spatialClustering, exists := features["spatial_clustering"]; exists && spatialClustering > 0.6 {
		return "clustered"
	}

	// Default to random
	return "random"
}

func NewPatternPredictor(config LearnerConfig) *PatternPredictor {
	return &PatternPredictor{
		timeSeriesModel: &TimeSeriesModel{},
		markovModel:     &MarkovModel{},
		neuralModel:     &SimpleNeuralModel{},
		modelWeights: map[string]float64{
			"timeseries": 0.4,
			"markov":     0.4,
			"neural":     0.2,
		},
		predictions:    make([]Prediction, 0, 1000),
		horizonSeconds: config.PredictionHorizon.Seconds(),
	}
}

func (pp *PatternPredictor) Predict(predictTime time.Time, patterns map[string]*QueryPatternLearned) (*QueryPatternLearned, float64, error) {
	pp.mu.RLock()
	defer pp.mu.RUnlock()

	if len(patterns) == 0 {
		return nil, 0, fmt.Errorf("no patterns available for prediction")
	}

	// Simple ensemble prediction
	// In practice, would use sophisticated prediction models

	// Find most frequent recent pattern
	var bestPattern *QueryPatternLearned
	bestScore := 0.0

	for _, pattern := range patterns {
		// Score based on frequency and recency
		timeSinceLastSeen := predictTime.Sub(pattern.LastSeen).Seconds()
		recencyScore := math.Exp(-timeSinceLastSeen / pattern.Periodicity)
		frequencyScore := pattern.Frequency / 100.0 // Normalize

		score := recencyScore * frequencyScore * pattern.Confidence

		if score > bestScore {
			bestScore = score
			bestPattern = pattern
		}
	}

	if bestPattern == nil {
		return nil, 0, fmt.Errorf("no suitable pattern found")
	}

	// Calculate prediction confidence
	confidence := math.Min(1.0, bestScore)

	return bestPattern, confidence, nil
}

func NewQueryFeatureExtractor() *QueryFeatureExtractor {
	extractor := &QueryFeatureExtractor{
		extractors: make(map[string]FeatureExtractorFunc),
		importance: make(map[string]float64),
		stats:      make(map[string]*FeatureStats),
	}

	// Register feature extractors
	extractor.registerDefaultExtractors()

	return extractor
}

func (qfe *QueryFeatureExtractor) registerDefaultExtractors() {
	// Time-based features
	qfe.extractors["time_interval"] = func(qi QueryInfo) float64 {
		if qi.PreviousQuery != nil {
			return qi.TimeFromPrev.Seconds()
		}
		return 0.0
	}

	qfe.extractors["time_of_day"] = func(qi QueryInfo) float64 {
		hour := qi.Timestamp.Hour()
		return float64(hour) / 24.0
	}

	qfe.extractors["day_of_week"] = func(qi QueryInfo) float64 {
		day := qi.Timestamp.Weekday()
		return float64(day) / 7.0
	}

	// Query characteristics
	qfe.extractors["k_value"] = func(qi QueryInfo) float64 {
		return float64(qi.K)
	}

	qfe.extractors["batch_size"] = func(qi QueryInfo) float64 {
		return float64(qi.BatchSize)
	}

	qfe.extractors["vector_magnitude"] = func(qi QueryInfo) float64 {
		magnitude := 0.0
		for _, val := range qi.Query {
			magnitude += float64(val * val)
		}
		return math.Sqrt(magnitude)
	}

	// Similarity features
	qfe.extractors["vector_similarity"] = func(qi QueryInfo) float64 {
		if qi.PreviousQuery != nil {
			vectorOps := &vector.VectorOps{}
			similarity, err := vectorOps.CosineDistance(qi.Query, qi.PreviousQuery.Query)
			if err != nil {
				return 0.0
			}
			return float64(similarity)
		}
		return 0.0
	}

	// Session features
	qfe.extractors["session_position"] = func(qi QueryInfo) float64 {
		// This would track position in session - simplified here
		return 1.0
	}

	// Periodicity detection
	qfe.extractors["periodicity"] = func(qi QueryInfo) float64 {
		// This would analyze periodicity - simplified here
		return 0.5
	}

	// Spatial clustering
	qfe.extractors["spatial_clustering"] = func(qi QueryInfo) float64 {
		// This would analyze spatial clustering - simplified here
		return 0.5
	}
}

func (qfe *QueryFeatureExtractor) ExtractFeatures(queryInfo QueryInfo) map[string]float64 {
	qfe.mu.RLock()
	defer qfe.mu.RUnlock()

	features := make(map[string]float64)

	for name, extractor := range qfe.extractors {
		value := extractor(queryInfo)
		features[name] = value

		// Update feature statistics
		qfe.updateFeatureStats(name, value)
	}

	return features
}

func (qfe *QueryFeatureExtractor) updateFeatureStats(name string, value float64) {
	if stats, exists := qfe.stats[name]; exists {
		// Update statistics using online algorithm
		count := stats.Count + 1
		delta := value - stats.Mean
		mean := stats.Mean + delta/float64(count)
		variance := stats.Variance + delta*(value-mean)

		stats.Count = count
		stats.Mean = mean
		stats.Variance = variance
		stats.Min = math.Min(stats.Min, value)
		stats.Max = math.Max(stats.Max, value)
		stats.LastUpdate = time.Now()
	} else {
		qfe.stats[name] = &FeatureStats{
			Mean:       value,
			Variance:   0.0,
			Min:        value,
			Max:        value,
			Count:      1,
			LastUpdate: time.Now(),
		}
	}
}

// Helper methods for QueryPatternLearner

func (qpl *QueryPatternLearner) updatePattern(clusterID, patternType string, queryInfo QueryInfo, features map[string]float64) *QueryPatternLearned {
	patternID := fmt.Sprintf("%s_%s", patternType, clusterID)

	qpl.mu.Lock()
	defer qpl.mu.Unlock()

	pattern, exists := qpl.patterns[patternID]
	if !exists {
		// Create new pattern
		pattern = &QueryPatternLearned{
			PatternID:     patternID,
			PatternType:   patternType,
			Confidence:    0.1, // Low initial confidence
			QueryCentroid: queryInfo.Query,
			FirstSeen:     queryInfo.Timestamp,
			LastSeen:      queryInfo.Timestamp,
			SampleCount:   1,
		}
	}

	// Update pattern with new observation
	alpha := qpl.config.LearningRate

	// Update temporal characteristics
	pattern.Frequency = (1-alpha)*pattern.Frequency + alpha*1.0 // Simplified frequency update

	// Update query characteristics
	pattern.AvgK = (1-alpha)*pattern.AvgK + alpha*float64(queryInfo.K)
	pattern.AvgBatchSize = (1-alpha)*pattern.AvgBatchSize + alpha*float64(queryInfo.BatchSize)

	// Update query centroid
	for i := range pattern.QueryCentroid {
		pattern.QueryCentroid[i] = float32((1-alpha)*float64(pattern.QueryCentroid[i]) + alpha*float64(queryInfo.Query[i]))
	}

	// Update metadata
	pattern.SampleCount++
	pattern.LastSeen = queryInfo.Timestamp
	pattern.LastUpdate = time.Now()

	// Update confidence based on sample count
	pattern.Confidence = math.Min(1.0, float64(pattern.SampleCount)/float64(qpl.config.MinClusterSize))

	return pattern
}

func (qpl *QueryPatternLearner) updateLearningStatistics(learningTime time.Duration) {
	qpl.mu.Lock()
	defer qpl.mu.Unlock()

	qpl.stats.SamplesProcessed++
	qpl.stats.LearningLatency = 0.9*qpl.stats.LearningLatency + 0.1*learningTime.Seconds()
	qpl.stats.TotalPatterns = len(qpl.patterns)
	qpl.stats.LastUpdate = time.Now()
}

func (qpl *QueryPatternLearner) updatePredictionStatistics(predictionTime time.Duration) {
	qpl.mu.Lock()
	defer qpl.mu.Unlock()

	qpl.stats.PredictionsMade++
	qpl.stats.PredictionLatency = 0.9*qpl.stats.PredictionLatency + 0.1*predictionTime.Seconds()
	qpl.stats.LastUpdate = time.Now()
}

func (qpl *QueryPatternLearner) calculateEstimatedLoad(predictions []*QueryPatternLearned) LoadPrediction {
	if len(predictions) == 0 {
		return LoadPrediction{}
	}

	totalQPS := 0.0
	totalBatchSize := 0.0
	totalK := 0.0

	for _, pattern := range predictions {
		totalQPS += pattern.Frequency
		totalBatchSize += pattern.AvgBatchSize
		totalK += pattern.AvgK
	}

	count := float64(len(predictions))

	return LoadPrediction{
		QueriesPerSecond: totalQPS,
		AvgBatchSize:     totalBatchSize / count,
		AvgK:             totalK / count,
		PeakLoad:         totalQPS * 1.5, // Assume 50% peak over average
		LoadVariance:     totalQPS * 0.3, // Assume 30% variance
	}
}

func (qpl *QueryPatternLearner) calculateResourceNeeds(predictions []*QueryPatternLearned) ResourceNeeds {
	load := qpl.calculateEstimatedLoad(predictions)

	// Simple resource calculation based on load
	// In practice, would use more sophisticated models

	memoryGB := math.Max(1.0, load.QueriesPerSecond/1000.0*load.AvgK/100.0)
	cpuCores := math.Max(1.0, load.QueriesPerSecond/10000.0)
	storageGB := memoryGB * 2.0                                                  // Assume 2x memory for storage
	bandwidth := load.QueriesPerSecond * load.AvgK * 4.0 / 1024.0 / 1024.0 * 8.0 // Mbps

	return ResourceNeeds{
		MemoryGB:         memoryGB,
		CPUCores:         cpuCores,
		StorageGB:        storageGB,
		NetworkBandwidth: bandwidth,
		IndexPreparation: load.QueriesPerSecond > 1000, // Prepare index for high load
	}
}

func (qpl *QueryPatternLearner) calculateOverallConfidence(predictions []*QueryPatternLearned) float64 {
	if len(predictions) == 0 {
		return 0.0
	}

	totalConfidence := 0.0
	for _, pattern := range predictions {
		totalConfidence += pattern.Confidence
	}

	return totalConfidence / float64(len(predictions))
}
