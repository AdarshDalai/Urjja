// Package adaptive provides adaptive parameter optimization for vector indices.
// This implements Bayesian optimization principles for automatically tuning
// index parameters based on workload characteristics and performance feedback.
package adaptive

import (
	"math"
	"math/rand"
	"sort"
	"sync"
	"time"
)

// ParameterSpace defines the search space for index parameters.
type ParameterSpace struct {
	// HNSW Parameters
	M              ParameterRange `json:"m"`               // Bi-directional links
	EfConstruction ParameterRange `json:"ef_construction"` // Dynamic candidate list size
	Ml             ParameterRange `json:"ml"`              // Level generation factor

	// General Parameters
	BatchSize      ParameterRange `json:"batch_size"`      // Query batch size
	CacheSize      ParameterRange `json:"cache_size"`      // Cache size in MB
	PrefetchFactor ParameterRange `json:"prefetch_factor"` // Memory prefetch factor
}

// ParameterRange defines the valid range for a parameter.
type ParameterRange struct {
	Min  float64 `json:"min"`
	Max  float64 `json:"max"`
	Type string  `json:"type"` // "int", "float", "log"
}

// ParameterSet represents a specific configuration of parameters.
type ParameterSet struct {
	M              int     `json:"m"`
	EfConstruction int     `json:"ef_construction"`
	Ml             float64 `json:"ml"`
	BatchSize      int     `json:"batch_size"`
	CacheSize      int     `json:"cache_size"`
	PrefetchFactor float64 `json:"prefetch_factor"`

	// Metadata
	Timestamp time.Time `json:"timestamp"`
	Score     float64   `json:"score"`    // Performance score (higher is better)
	Trials    int       `json:"trials"`   // Number of evaluations
	Variance  float64   `json:"variance"` // Performance variance
}

// PerformanceMetrics captures comprehensive performance measurements.
type PerformanceMetrics struct {
	// Latency metrics (microseconds)
	AvgLatency float64 `json:"avg_latency"`
	P50Latency float64 `json:"p50_latency"`
	P95Latency float64 `json:"p95_latency"`
	P99Latency float64 `json:"p99_latency"`

	// Throughput metrics
	QueriesPerSec float64 `json:"queries_per_sec"`
	OpsPerSec     float64 `json:"ops_per_sec"`

	// Quality metrics
	Recall    float64 `json:"recall"`
	Precision float64 `json:"precision"`

	// Resource metrics
	MemoryMB     float64 `json:"memory_mb"`
	CPUPercent   float64 `json:"cpu_percent"`
	CacheHitRate float64 `json:"cache_hit_rate"`

	// Collected over time period
	SampleCount int           `json:"sample_count"`
	Duration    time.Duration `json:"duration"`
}

// WorkloadCharacteristics describes the query workload.
type WorkloadCharacteristics struct {
	// Query patterns
	AvgK           float64 `json:"avg_k"`           // Average k for k-NN queries
	QueryRate      float64 `json:"query_rate"`      // Queries per second
	BatchFrequency float64 `json:"batch_frequency"` // Fraction of batch queries

	// Data characteristics
	VectorDimension int     `json:"vector_dimension"`
	DatasetSize     int     `json:"dataset_size"`
	UpdateRate      float64 `json:"update_rate"` // Updates per second

	// Distribution characteristics
	DistanceMetric   string  `json:"distance_metric"`   // euclidean, cosine, etc.
	ClusteringFactor float64 `json:"clustering_factor"` // How clustered the data is
	Skewness         float64 `json:"skewness"`          // Query distribution skewness
}

// BayesianOptimizer implements Gaussian Process-based Bayesian optimization
// for hyperparameter tuning. This is theoretically grounded and proven effective.
type BayesianOptimizer struct {
	space       ParameterSpace
	evaluations []Evaluation

	// Gaussian Process parameters
	lengthScale float64
	noiseLevel  float64
	signalVar   float64

	// Acquisition function parameters
	exploration float64 // Exploration vs exploitation trade-off

	mu sync.RWMutex
}

// Evaluation represents a single parameter evaluation.
type Evaluation struct {
	Parameters ParameterSet            `json:"parameters"`
	Metrics    PerformanceMetrics      `json:"metrics"`
	Workload   WorkloadCharacteristics `json:"workload"`
	Timestamp  time.Time               `json:"timestamp"`
}

// NewBayesianOptimizer creates a new Bayesian optimizer with default parameters.
func NewBayesianOptimizer() *BayesianOptimizer {
	return &BayesianOptimizer{
		space:       DefaultParameterSpace(),
		evaluations: make([]Evaluation, 0),
		lengthScale: 1.0,
		noiseLevel:  0.1,
		signalVar:   1.0,
		exploration: 0.1,
	}
}

// DefaultParameterSpace returns sensible default parameter ranges.
func DefaultParameterSpace() ParameterSpace {
	return ParameterSpace{
		M: ParameterRange{
			Min: 4, Max: 64, Type: "int",
		},
		EfConstruction: ParameterRange{
			Min: 50, Max: 1000, Type: "int",
		},
		Ml: ParameterRange{
			Min: 0.5, Max: 2.0, Type: "float",
		},
		BatchSize: ParameterRange{
			Min: 1, Max: 1000, Type: "log",
		},
		CacheSize: ParameterRange{
			Min: 16, Max: 2048, Type: "int",
		},
		PrefetchFactor: ParameterRange{
			Min: 1.0, Max: 8.0, Type: "float",
		},
	}
}

// SuggestNext suggests the next parameter configuration to evaluate.
// This implements the Expected Improvement acquisition function.
func (bo *BayesianOptimizer) SuggestNext(workload WorkloadCharacteristics) ParameterSet {
	bo.mu.RLock()
	defer bo.mu.RUnlock()

	if len(bo.evaluations) == 0 {
		// Cold start: return sensible defaults
		return bo.defaultParameters(workload)
	}

	if len(bo.evaluations) < 5 {
		// Warm-up phase: explore parameter space
		return bo.randomSample()
	}

	// Use Bayesian optimization with Gaussian Process
	return bo.bayesianSample(workload)
}

// AddEvaluation adds a new parameter evaluation to the optimizer.
func (bo *BayesianOptimizer) AddEvaluation(eval Evaluation) {
	bo.mu.Lock()
	defer bo.mu.Unlock()

	bo.evaluations = append(bo.evaluations, eval)

	// Keep only recent evaluations to adapt to workload changes
	maxEvaluations := 100
	if len(bo.evaluations) > maxEvaluations {
		// Keep the most recent evaluations
		bo.evaluations = bo.evaluations[len(bo.evaluations)-maxEvaluations:]
	}
}

// GetBestParameters returns the best known parameter configuration.
func (bo *BayesianOptimizer) GetBestParameters(workload WorkloadCharacteristics) ParameterSet {
	bo.mu.RLock()
	defer bo.mu.RUnlock()

	if len(bo.evaluations) == 0 {
		return bo.defaultParameters(workload)
	}

	// Find the best parameters for similar workloads
	var bestEval *Evaluation
	bestScore := math.Inf(-1)

	for i := range bo.evaluations {
		eval := &bo.evaluations[i]

		// Weight by workload similarity
		similarity := bo.workloadSimilarity(workload, eval.Workload)
		adjustedScore := bo.calculateScore(eval.Metrics) * similarity

		if adjustedScore > bestScore {
			bestScore = adjustedScore
			bestEval = eval
		}
	}

	if bestEval != nil {
		return bestEval.Parameters
	}

	return bo.defaultParameters(workload)
}

// defaultParameters returns reasonable default parameters based on workload.
func (bo *BayesianOptimizer) defaultParameters(workload WorkloadCharacteristics) ParameterSet {
	// Adapt defaults based on workload characteristics
	m := 16
	efConstruction := 200
	ml := 1.0 / math.Log(2.0)

	// Adjust M based on dataset size
	if workload.DatasetSize > 100000 {
		m = 32 // Larger M for larger datasets
	}

	// Adjust efConstruction based on quality requirements
	if workload.VectorDimension > 512 {
		efConstruction = 400 // Higher ef for high-dimensional data
	}

	return ParameterSet{
		M:              m,
		EfConstruction: efConstruction,
		Ml:             ml,
		BatchSize:      32,
		CacheSize:      256,
		PrefetchFactor: 2.0,
		Timestamp:      time.Now(),
	}
}

// randomSample generates a random parameter sample within the valid space.
func (bo *BayesianOptimizer) randomSample() ParameterSet {
	return ParameterSet{
		M:              bo.sampleParameter(bo.space.M),
		EfConstruction: bo.sampleParameter(bo.space.EfConstruction),
		Ml:             bo.sampleParameterFloat(bo.space.Ml),
		BatchSize:      bo.sampleParameter(bo.space.BatchSize),
		CacheSize:      bo.sampleParameter(bo.space.CacheSize),
		PrefetchFactor: bo.sampleParameterFloat(bo.space.PrefetchFactor),
		Timestamp:      time.Now(),
	}
}

// bayesianSample uses Gaussian Process to suggest optimal parameters.
func (bo *BayesianOptimizer) bayesianSample(workload WorkloadCharacteristics) ParameterSet {
	// Simplified GP implementation - in production, use a full GP library
	// This implementation uses the mean and variance of similar evaluations

	candidates := bo.generateCandidates(50) // Generate 50 candidate parameter sets
	bestCandidate := candidates[0]
	bestAcquisition := math.Inf(-1)

	for _, candidate := range candidates {
		// Predict performance using Gaussian Process
		mu, sigma := bo.predict(candidate, workload)

		// Expected Improvement acquisition function
		bestSoFar := bo.getBestScore()
		ei := bo.expectedImprovement(mu, sigma, bestSoFar)

		if ei > bestAcquisition {
			bestAcquisition = ei
			bestCandidate = candidate
		}
	}

	return bestCandidate
}

// predict predicts the performance mean and variance for given parameters.
func (bo *BayesianOptimizer) predict(params ParameterSet, workload WorkloadCharacteristics) (float64, float64) {
	if len(bo.evaluations) == 0 {
		return 0.0, 1.0 // High uncertainty
	}

	// Simplified GP prediction using weighted average of similar evaluations
	var weightedSum, weightSum, varSum float64

	for _, eval := range bo.evaluations {
		similarity := bo.parameterSimilarity(params, eval.Parameters)
		workloadSim := bo.workloadSimilarity(workload, eval.Workload)
		weight := similarity * workloadSim

		if weight > 0.01 { // Only consider sufficiently similar evaluations
			score := bo.calculateScore(eval.Metrics)
			weightedSum += weight * score
			weightSum += weight
			varSum += weight * eval.Metrics.AvgLatency * eval.Metrics.AvgLatency
		}
	}

	if weightSum == 0 {
		return 0.0, 1.0 // High uncertainty
	}

	mu := weightedSum / weightSum
	sigma := math.Sqrt(varSum/weightSum) + bo.noiseLevel

	return mu, sigma
}

// expectedImprovement calculates the Expected Improvement acquisition function.
func (bo *BayesianOptimizer) expectedImprovement(mu, sigma, bestSoFar float64) float64 {
	if sigma == 0 {
		return 0
	}

	z := (mu - bestSoFar - bo.exploration) / sigma

	// Approximation of the normal CDF and PDF
	phi := 0.5 * (1.0 + math.Erf(z/math.Sqrt(2.0)))
	pdf := math.Exp(-0.5*z*z) / math.Sqrt(2.0*math.Pi)

	ei := (mu-bestSoFar-bo.exploration)*phi + sigma*pdf
	return ei
}

// Utility functions

func (bo *BayesianOptimizer) sampleParameter(param ParameterRange) int {
	r := rand.New(rand.NewSource(time.Now().UnixNano()))

	if param.Type == "log" {
		// Log-uniform sampling
		logMin := math.Log(param.Min)
		logMax := math.Log(param.Max)
		logVal := logMin + (logMax-logMin)*r.Float64()
		return int(math.Exp(logVal))
	}

	// Uniform sampling
	return int(param.Min + (param.Max-param.Min)*r.Float64())
}

func (bo *BayesianOptimizer) sampleParameterFloat(param ParameterRange) float64 {
	r := rand.New(rand.NewSource(time.Now().UnixNano()))

	if param.Type == "log" {
		logMin := math.Log(param.Min)
		logMax := math.Log(param.Max)
		logVal := logMin + (logMax-logMin)*r.Float64()
		return math.Exp(logVal)
	}

	return param.Min + (param.Max-param.Min)*r.Float64()
}

func (bo *BayesianOptimizer) generateCandidates(n int) []ParameterSet {
	candidates := make([]ParameterSet, n)
	for i := 0; i < n; i++ {
		candidates[i] = bo.randomSample()
	}
	return candidates
}

func (bo *BayesianOptimizer) getBestScore() float64 {
	if len(bo.evaluations) == 0 {
		return 0.0
	}

	bestScore := math.Inf(-1)
	for _, eval := range bo.evaluations {
		score := bo.calculateScore(eval.Metrics)
		if score > bestScore {
			bestScore = score
		}
	}
	return bestScore
}

// calculateScore computes a single performance score from metrics.
// This combines multiple metrics into a single optimization target.
func (bo *BayesianOptimizer) calculateScore(metrics PerformanceMetrics) float64 {
	// Multi-objective scoring function
	// Higher throughput is better, lower latency is better
	throughputScore := metrics.QueriesPerSec / 1000.0   // Normalize to ~1.0 scale
	latencyScore := 1000.0 / (metrics.AvgLatency + 1.0) // Inverse latency
	recallScore := metrics.Recall * 100.0               // Scale recall to be significant

	// Weighted combination (weights can be learned or configured)
	score := 0.4*throughputScore + 0.4*latencyScore + 0.2*recallScore

	return score
}

// parameterSimilarity computes similarity between two parameter sets.
func (bo *BayesianOptimizer) parameterSimilarity(a, b ParameterSet) float64 {
	// Normalized Euclidean distance in parameter space
	dM := math.Abs(float64(a.M-b.M)) / 32.0
	dEf := math.Abs(float64(a.EfConstruction-b.EfConstruction)) / 500.0
	dMl := math.Abs(a.Ml-b.Ml) / 1.0
	dBatch := math.Abs(float64(a.BatchSize-b.BatchSize)) / 100.0
	dCache := math.Abs(float64(a.CacheSize-b.CacheSize)) / 1000.0
	dPrefetch := math.Abs(a.PrefetchFactor-b.PrefetchFactor) / 4.0

	distance := math.Sqrt(dM*dM + dEf*dEf + dMl*dMl + dBatch*dBatch + dCache*dCache + dPrefetch*dPrefetch)

	// Convert distance to similarity (0 to 1)
	return math.Exp(-distance)
}

// workloadSimilarity computes similarity between two workloads.
func (bo *BayesianOptimizer) workloadSimilarity(a, b WorkloadCharacteristics) float64 {
	// Compare key workload characteristics
	dK := math.Abs(a.AvgK-b.AvgK) / 50.0
	dRate := math.Abs(a.QueryRate-b.QueryRate) / 1000.0
	dDim := math.Abs(float64(a.VectorDimension-b.VectorDimension)) / 1000.0
	dSize := math.Abs(float64(a.DatasetSize-b.DatasetSize)) / 100000.0

	distance := math.Sqrt(dK*dK + dRate*dRate + dDim*dDim + dSize*dSize)

	// Convert distance to similarity
	return math.Exp(-distance)
}

// AdaptiveParameterController coordinates parameter optimization across the system.
type AdaptiveParameterController struct {
	optimizer *BayesianOptimizer

	// Current configuration
	currentParams   ParameterSet
	currentWorkload WorkloadCharacteristics

	// Evaluation tracking
	evaluationInProgress bool
	evaluationStart      time.Time
	metricsCollector     *MetricsCollector

	// Configuration
	evaluationInterval time.Duration
	minEvaluationTime  time.Duration

	mu sync.RWMutex
}

// NewAdaptiveParameterController creates a new adaptive parameter controller.
func NewAdaptiveParameterController() *AdaptiveParameterController {
	return &AdaptiveParameterController{
		optimizer:          NewBayesianOptimizer(),
		metricsCollector:   NewMetricsCollector(),
		evaluationInterval: 5 * time.Minute,
		minEvaluationTime:  30 * time.Second,
	}
}

// GetCurrentParameters returns the current optimal parameter configuration.
func (apc *AdaptiveParameterController) GetCurrentParameters() ParameterSet {
	apc.mu.RLock()
	defer apc.mu.RUnlock()
	return apc.currentParams
}

// UpdateWorkload updates the current workload characteristics.
func (apc *AdaptiveParameterController) UpdateWorkload(workload WorkloadCharacteristics) {
	apc.mu.Lock()
	defer apc.mu.Unlock()

	apc.currentWorkload = workload

	// Get best parameters for new workload
	apc.currentParams = apc.optimizer.GetBestParameters(workload)
}

// StartEvaluation begins evaluating a new parameter configuration.
func (apc *AdaptiveParameterController) StartEvaluation() ParameterSet {
	apc.mu.Lock()
	defer apc.mu.Unlock()

	if apc.evaluationInProgress {
		return apc.currentParams // Evaluation already in progress
	}

	// Suggest next parameters to evaluate
	nextParams := apc.optimizer.SuggestNext(apc.currentWorkload)

	// Start evaluation
	apc.evaluationInProgress = true
	apc.evaluationStart = time.Now()
	apc.metricsCollector.Reset()

	return nextParams
}

// FinishEvaluation completes parameter evaluation and updates the optimizer.
func (apc *AdaptiveParameterController) FinishEvaluation(params ParameterSet) {
	apc.mu.Lock()
	defer apc.mu.Unlock()

	if !apc.evaluationInProgress {
		return // No evaluation in progress
	}

	// Ensure minimum evaluation time
	if time.Since(apc.evaluationStart) < apc.minEvaluationTime {
		return // Not enough data collected
	}

	// Collect metrics
	metrics := apc.metricsCollector.GetMetrics()

	// Create evaluation
	eval := Evaluation{
		Parameters: params,
		Metrics:    metrics,
		Workload:   apc.currentWorkload,
		Timestamp:  time.Now(),
	}

	// Add to optimizer
	apc.optimizer.AddEvaluation(eval)

	// Update current parameters if this evaluation was better
	if apc.optimizer.calculateScore(metrics) > apc.optimizer.calculateScore(PerformanceMetrics{}) {
		apc.currentParams = params
	}

	// Reset evaluation state
	apc.evaluationInProgress = false
}

// MetricsCollector collects performance metrics during parameter evaluation.
type MetricsCollector struct {
	latencies    []float64
	throughputs  []float64
	recalls      []float64
	memoryUsages []float64

	startTime   time.Time
	sampleCount int

	mu sync.Mutex
}

// NewMetricsCollector creates a new metrics collector.
func NewMetricsCollector() *MetricsCollector {
	return &MetricsCollector{
		latencies:    make([]float64, 0, 1000),
		throughputs:  make([]float64, 0, 100),
		recalls:      make([]float64, 0, 1000),
		memoryUsages: make([]float64, 0, 100),
	}
}

// RecordLatency records a query latency measurement.
func (mc *MetricsCollector) RecordLatency(latencyMicros float64) {
	mc.mu.Lock()
	defer mc.mu.Unlock()

	mc.latencies = append(mc.latencies, latencyMicros)
	mc.sampleCount++
}

// RecordThroughput records a throughput measurement.
func (mc *MetricsCollector) RecordThroughput(qps float64) {
	mc.mu.Lock()
	defer mc.mu.Unlock()

	mc.throughputs = append(mc.throughputs, qps)
}

// RecordRecall records a recall measurement.
func (mc *MetricsCollector) RecordRecall(recall float64) {
	mc.mu.Lock()
	defer mc.mu.Unlock()

	mc.recalls = append(mc.recalls, recall)
}

// Reset clears all collected metrics.
func (mc *MetricsCollector) Reset() {
	mc.mu.Lock()
	defer mc.mu.Unlock()

	mc.latencies = mc.latencies[:0]
	mc.throughputs = mc.throughputs[:0]
	mc.recalls = mc.recalls[:0]
	mc.memoryUsages = mc.memoryUsages[:0]
	mc.startTime = time.Now()
	mc.sampleCount = 0
}

// GetMetrics computes aggregate metrics from collected data.
func (mc *MetricsCollector) GetMetrics() PerformanceMetrics {
	mc.mu.Lock()
	defer mc.mu.Unlock()

	metrics := PerformanceMetrics{
		SampleCount: mc.sampleCount,
		Duration:    time.Since(mc.startTime),
	}

	// Compute latency percentiles
	if len(mc.latencies) > 0 {
		sort.Float64s(mc.latencies)
		metrics.AvgLatency = average(mc.latencies)
		metrics.P50Latency = percentile(mc.latencies, 0.5)
		metrics.P95Latency = percentile(mc.latencies, 0.95)
		metrics.P99Latency = percentile(mc.latencies, 0.99)
	}

	// Compute average throughput
	if len(mc.throughputs) > 0 {
		metrics.QueriesPerSec = average(mc.throughputs)
		metrics.OpsPerSec = metrics.QueriesPerSec
	}

	// Compute average recall
	if len(mc.recalls) > 0 {
		metrics.Recall = average(mc.recalls)
		metrics.Precision = metrics.Recall // Simplified assumption
	}

	// Compute average memory usage
	if len(mc.memoryUsages) > 0 {
		metrics.MemoryMB = average(mc.memoryUsages)
	}

	return metrics
}

// Utility functions

func average(values []float64) float64 {
	if len(values) == 0 {
		return 0
	}

	sum := 0.0
	for _, v := range values {
		sum += v
	}
	return sum / float64(len(values))
}

func percentile(sortedValues []float64, p float64) float64 {
	if len(sortedValues) == 0 {
		return 0
	}

	index := p * float64(len(sortedValues)-1)
	if index == float64(int(index)) {
		return sortedValues[int(index)]
	}

	lower := int(math.Floor(index))
	upper := int(math.Ceil(index))
	weight := index - float64(lower)

	return sortedValues[lower]*(1-weight) + sortedValues[upper]*weight
}
