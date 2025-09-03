package clustering

import (
	"fmt"
	"math"
	"math/rand"
	"time"

	"github.com/adarshkumardalai/urjja/pkg/vector"
)

// CoarseQuantizer represents a coarse quantization system for IVF
// It divides the vector space into regions using k-means clustering
type CoarseQuantizer struct {
	// Configuration
	numClusters int     // Number of coarse clusters (typically 1000-100000)
	dimension   int     // Vector dimension
	maxIters    int     // Maximum k-means iterations
	tolerance   float64 // Convergence tolerance

	// Trained state
	centroids []vector.Vector // Cluster centroids [cluster][dimension]
	trained   bool            // Whether quantizer is trained

	// Statistics
	trainVectors int     // Number of training vectors
	iterations   int     // Actual iterations used
	distortion   float64 // Final distortion (average distance to centroids)

	// Internal
	ops *vector.VectorOps // Vector operations
}

// NewCoarseQuantizer creates a new coarse quantizer for IVF
func NewCoarseQuantizer(numClusters, dimension int) (*CoarseQuantizer, error) {
	if numClusters <= 0 {
		return nil, fmt.Errorf("numClusters must be positive, got %d", numClusters)
	}
	if dimension <= 0 {
		return nil, fmt.Errorf("dimension must be positive, got %d", dimension)
	}

	// Reasonable defaults based on common practice
	maxIters := 50
	if numClusters > 10000 {
		maxIters = 30 // Fewer iterations for very large cluster counts
	}

	return &CoarseQuantizer{
		numClusters: numClusters,
		dimension:   dimension,
		maxIters:    maxIters,
		tolerance:   1e-4,
		ops:         vector.NewVectorOps(),
	}, nil
}

// DefaultCoarseQuantizer creates a coarse quantizer with reasonable defaults
func DefaultCoarseQuantizer(dimension int, targetVectors int) (*CoarseQuantizer, error) {
	// Rule of thumb: sqrt(N) clusters for N vectors, with reasonable bounds
	numClusters := int(math.Sqrt(float64(targetVectors)))

	// Apply reasonable bounds
	if numClusters < 100 {
		numClusters = 100
	} else if numClusters > 65536 {
		numClusters = 65536
	}

	// Round to nice numbers
	if numClusters < 1000 {
		numClusters = ((numClusters + 99) / 100) * 100 // Round to hundreds
	} else {
		numClusters = ((numClusters + 999) / 1000) * 1000 // Round to thousands
	}

	return NewCoarseQuantizer(numClusters, dimension)
}

// Train trains the coarse quantizer using k-means clustering
func (cq *CoarseQuantizer) Train(vectors []vector.Vector, seed int64) error {
	if len(vectors) == 0 {
		return fmt.Errorf("no training vectors provided")
	}

	if len(vectors[0]) != cq.dimension {
		return fmt.Errorf("vector dimension mismatch: expected %d, got %d",
			cq.dimension, len(vectors[0]))
	}

	if len(vectors) < cq.numClusters {
		return fmt.Errorf("need at least %d vectors for %d clusters, got %d",
			cq.numClusters, cq.numClusters, len(vectors))
	}

	fmt.Printf("Training coarse quantizer: %d clusters for %d vectors (%dD)\n",
		cq.numClusters, len(vectors), cq.dimension)

	// Initialize random number generator
	if seed != 0 {
		rand.Seed(seed)
	} else {
		rand.Seed(time.Now().UnixNano())
	}

	// Initialize centroids using k-means++
	var err error
	cq.centroids, err = cq.initializeCentroidsKMeansPlusPlus(vectors)
	if err != nil {
		return fmt.Errorf("centroid initialization failed: %w", err)
	}

	// Track assignments and convergence
	assignments := make([]int, len(vectors))
	prevDistortion := math.Inf(1)

	for iter := 0; iter < cq.maxIters; iter++ {
		// Assignment step: assign each vector to nearest centroid
		totalDistortion := 0.0
		changed := 0

		for i, vec := range vectors {
			nearestCluster, err := cq.findNearestCentroid(vec)
			if err != nil {
				return fmt.Errorf("nearest centroid search failed: %w", err)
			}
			if assignments[i] != nearestCluster {
				changed++
				assignments[i] = nearestCluster
			}

			// Calculate contribution to distortion
			dist, err := cq.ops.EuclideanDistance(vec, cq.centroids[nearestCluster])
			if err != nil {
				return fmt.Errorf("distance calculation failed: %w", err)
			}
			totalDistortion += float64(dist * dist) // Use squared distance for distortion
		}

		avgDistortion := totalDistortion / float64(len(vectors))

		// Check for convergence
		improvement := (prevDistortion - avgDistortion) / prevDistortion
		if improvement < cq.tolerance {
			fmt.Printf("Coarse quantizer converged after %d iterations (improvement: %.6f)\n",
				iter+1, improvement)
			cq.iterations = iter + 1
			cq.distortion = avgDistortion
			break
		}

		// Update step: recompute centroids
		cq.updateCentroids(vectors, assignments)

		if (iter+1)%10 == 0 || iter == 0 {
			fmt.Printf("Iteration %d: distortion=%.6f, changed=%d (%.1f%%)\n",
				iter+1, avgDistortion, changed, float64(changed)*100/float64(len(vectors)))
		}

		prevDistortion = avgDistortion
		cq.iterations = iter + 1
		cq.distortion = avgDistortion
	}

	cq.trained = true
	cq.trainVectors = len(vectors)

	fmt.Printf("Coarse quantizer training complete: %d iterations, distortion=%.6f\n",
		cq.iterations, cq.distortion)

	return nil
}

// initializeCentroidsKMeansPlusPlus initializes centroids using k-means++ algorithm
func (cq *CoarseQuantizer) initializeCentroidsKMeansPlusPlus(vectors []vector.Vector) ([]vector.Vector, error) {
	centroids := make([]vector.Vector, cq.numClusters)

	// Choose first centroid randomly
	firstIdx := rand.Intn(len(vectors))
	centroids[0] = make(vector.Vector, cq.dimension)
	copy(centroids[0], vectors[firstIdx])

	// Choose remaining centroids with probability proportional to squared distance
	for i := 1; i < cq.numClusters; i++ {
		distances := make([]float64, len(vectors))
		totalDistance := 0.0

		// Compute minimum squared distance to existing centroids
		for j, vec := range vectors {
			minDist := math.Inf(1)
			for k := 0; k < i; k++ {
				distVal, err := cq.ops.EuclideanDistance(vec, centroids[k])
				if err != nil {
					return nil, fmt.Errorf("distance calculation failed during initialization: %w", err)
				}
				squaredDist := float64(distVal * distVal)
				if squaredDist < minDist {
					minDist = squaredDist
				}
			}
			distances[j] = minDist
			totalDistance += minDist
		}

		// Choose next centroid with probability proportional to squared distance
		target := rand.Float64() * totalDistance
		cumulative := 0.0
		chosenIdx := len(vectors) - 1

		for j, dist := range distances {
			cumulative += dist
			if cumulative >= target {
				chosenIdx = j
				break
			}
		}

		centroids[i] = make(vector.Vector, cq.dimension)
		copy(centroids[i], vectors[chosenIdx])
	}

	return centroids, nil
}

// updateCentroids recomputes centroids based on current assignments
func (cq *CoarseQuantizer) updateCentroids(vectors []vector.Vector, assignments []int) {
	// Count vectors per cluster
	counts := make([]int, cq.numClusters)
	for _, assignment := range assignments {
		counts[assignment]++
	}

	// Reset centroids
	for i := range cq.centroids {
		for j := range cq.centroids[i] {
			cq.centroids[i][j] = 0
		}
	}

	// Sum vectors by cluster
	for i, vec := range vectors {
		cluster := assignments[i]
		for j, val := range vec {
			cq.centroids[cluster][j] += val
		}
	}

	// Compute averages
	for i, count := range counts {
		if count > 0 {
			for j := range cq.centroids[i] {
				cq.centroids[i][j] /= float32(count)
			}
		} else {
			// Handle empty cluster by reinitializing randomly
			randomIdx := rand.Intn(len(vectors))
			copy(cq.centroids[i], vectors[randomIdx])
		}
	}
}

// findNearestCentroid finds the index of the nearest centroid to a vector
func (cq *CoarseQuantizer) findNearestCentroid(vec vector.Vector) (int, error) {
	if !cq.trained {
		return 0, nil
	}

	nearestIdx := 0
	nearestDist, err := cq.ops.EuclideanDistance(vec, cq.centroids[0])
	if err != nil {
		return 0, fmt.Errorf("distance calculation failed: %w", err)
	}

	for i := 1; i < len(cq.centroids); i++ {
		dist, err := cq.ops.EuclideanDistance(vec, cq.centroids[i])
		if err != nil {
			return 0, fmt.Errorf("distance calculation failed: %w", err)
		}
		if dist < nearestDist {
			nearestDist = dist
			nearestIdx = i
		}
	}

	return nearestIdx, nil
}

// Assign assigns a vector to its nearest cluster
func (cq *CoarseQuantizer) Assign(vec vector.Vector) (int, error) {
	if !cq.trained {
		return 0, fmt.Errorf("quantizer not trained")
	}

	if len(vec) != cq.dimension {
		return 0, fmt.Errorf("vector dimension mismatch: expected %d, got %d",
			cq.dimension, len(vec))
	}

	return cq.findNearestCentroid(vec)
}

// Search finds the k nearest clusters to a query vector
func (cq *CoarseQuantizer) Search(query vector.Vector, k int) ([]int, []float32, error) {
	if !cq.trained {
		return nil, nil, fmt.Errorf("quantizer not trained")
	}

	if len(query) != cq.dimension {
		return nil, nil, fmt.Errorf("query dimension mismatch: expected %d, got %d",
			cq.dimension, len(query))
	}

	if k <= 0 || k > cq.numClusters {
		k = cq.numClusters
	}

	// Compute distances to all centroids
	type clusterDist struct {
		index    int
		distance float32
	}

	distances := make([]clusterDist, cq.numClusters)
	for i, centroid := range cq.centroids {
		dist, err := cq.ops.EuclideanDistance(query, centroid)
		if err != nil {
			return nil, nil, fmt.Errorf("distance calculation failed: %w", err)
		}
		distances[i] = clusterDist{
			index:    i,
			distance: dist,
		}
	}

	// Sort by distance (simple bubble sort for now, can optimize later)
	for i := 0; i < k; i++ {
		for j := i + 1; j < len(distances); j++ {
			if distances[i].distance > distances[j].distance {
				distances[i], distances[j] = distances[j], distances[i]
			}
		}
	}

	// Extract results
	indices := make([]int, k)
	dists := make([]float32, k)
	for i := 0; i < k; i++ {
		indices[i] = distances[i].index
		dists[i] = distances[i].distance
	}

	return indices, dists, nil
}

// GetCentroid returns the centroid of a specific cluster
func (cq *CoarseQuantizer) GetCentroid(clusterIdx int) (vector.Vector, error) {
	if !cq.trained {
		return nil, fmt.Errorf("quantizer not trained")
	}

	if clusterIdx < 0 || clusterIdx >= cq.numClusters {
		return nil, fmt.Errorf("cluster index out of range: %d", clusterIdx)
	}

	centroid := make(vector.Vector, cq.dimension)
	copy(centroid, cq.centroids[clusterIdx])
	return centroid, nil
}

// GetCentroids returns all centroids
func (cq *CoarseQuantizer) GetCentroids() []vector.Vector {
	if !cq.trained {
		return nil
	}

	centroids := make([]vector.Vector, cq.numClusters)
	for i, centroid := range cq.centroids {
		centroids[i] = make(vector.Vector, cq.dimension)
		copy(centroids[i], centroid)
	}
	return centroids
}

// IsTrained returns whether the quantizer has been trained
func (cq *CoarseQuantizer) IsTrained() bool {
	return cq.trained
}

// GetStats returns training statistics
func (cq *CoarseQuantizer) GetStats() CoarseQuantizerStats {
	return CoarseQuantizerStats{
		NumClusters:  cq.numClusters,
		Dimension:    cq.dimension,
		Trained:      cq.trained,
		TrainVectors: cq.trainVectors,
		Iterations:   cq.iterations,
		Distortion:   cq.distortion,
		MemoryUsage:  int64(cq.numClusters * cq.dimension * 4), // 4 bytes per float32
	}
}

// CoarseQuantizerStats contains statistics about the quantizer
type CoarseQuantizerStats struct {
	NumClusters  int     // Number of clusters
	Dimension    int     // Vector dimension
	Trained      bool    // Whether trained
	TrainVectors int     // Number of training vectors
	Iterations   int     // Training iterations used
	Distortion   float64 // Final distortion
	MemoryUsage  int64   // Memory usage in bytes
}
