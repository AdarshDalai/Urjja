// Package quantization provides vector compression techniques including Product Quantization (PQ)
// for efficient storage and fast similarity search with minimal accuracy loss.
package quantization

import (
	"errors"
	"fmt"
	"math"
	"math/rand"

	"github.com/adarshkumardalai/urjja/pkg/vector"
)

var (
	ErrInvalidDimension = errors.New("invalid vector dimension")
	ErrInvalidCodebook  = errors.New("invalid codebook configuration")
	ErrNotTrained       = errors.New("quantizer not trained")
)

// ProductQuantizer implements Product Quantization for vector compression
type ProductQuantizer struct {
	// Configuration
	dimension   int     // Original vector dimension
	subvectors  int     // Number of subvectors (m)
	subvecDim   int     // Dimension of each subvector (d/m)
	clusterBits int     // Bits per cluster (typically 8 for 256 clusters)
	clusters    int     // Number of clusters per subvector (2^clusterBits)
	
	// Training data
	codebooks   [][]vector.Vector // [subvector][cluster][values] - the centroids
	trained     bool              // Whether the quantizer has been trained
	
	// Statistics
	trainVectors int     // Number of vectors used for training
	distortion   float64 // Quantization distortion (MSE)
}

// NewProductQuantizer creates a new Product Quantizer
func NewProductQuantizer(dimension, subvectors, clusterBits int) (*ProductQuantizer, error) {
	if dimension <= 0 || subvectors <= 0 {
		return nil, ErrInvalidDimension
	}
	
	if dimension%subvectors != 0 {
		return nil, fmt.Errorf("dimension %d must be divisible by subvectors %d", dimension, subvectors)
	}
	
	if clusterBits < 4 || clusterBits > 16 {
		return nil, fmt.Errorf("clusterBits must be between 4 and 16, got %d", clusterBits)
	}
	
	subvecDim := dimension / subvectors
	clusters := 1 << clusterBits // 2^clusterBits
	
	return &ProductQuantizer{
		dimension:   dimension,
		subvectors:  subvectors,
		subvecDim:   subvecDim,
		clusterBits: clusterBits,
		clusters:    clusters,
		codebooks:   make([][]vector.Vector, subvectors),
		trained:     false,
	}, nil
}

// DefaultPQConfig returns a sensible default PQ configuration
func DefaultPQConfig(dimension int) (*ProductQuantizer, error) {
	// Common configurations:
	// - 768D -> 96 subvectors of 8D each, 8 bits (256 clusters)
	// - 384D -> 48 subvectors of 8D each, 8 bits
	// - 128D -> 16 subvectors of 8D each, 8 bits
	
	subvectors := dimension / 8 // 8-dimensional subvectors
	if subvectors == 0 {
		subvectors = 1
	}
	
	// Ensure dimension is divisible by subvectors
	for dimension%subvectors != 0 {
		subvectors--
		if subvectors == 0 {
			return nil, fmt.Errorf("cannot find suitable subvector count for dimension %d", dimension)
		}
	}
	
	return NewProductQuantizer(dimension, subvectors, 8) // 8 bits = 256 clusters per subvector
}

// Train trains the Product Quantizer using k-means clustering on training vectors
func (pq *ProductQuantizer) Train(trainingVectors []vector.Vector, maxIter int) error {
	if len(trainingVectors) == 0 {
		return fmt.Errorf("no training vectors provided")
	}
	
	// Validate vector dimensions
	for i, vec := range trainingVectors {
		if len(vec) != pq.dimension {
			return fmt.Errorf("vector %d has dimension %d, expected %d", i, len(vec), pq.dimension)
		}
	}
	
	pq.trainVectors = len(trainingVectors)
	
	// Initialize codebooks
	for m := 0; m < pq.subvectors; m++ {
		pq.codebooks[m] = make([]vector.Vector, pq.clusters)
		for k := 0; k < pq.clusters; k++ {
			pq.codebooks[m][k] = make(vector.Vector, pq.subvecDim)
		}
	}
	
	// Train each subvector independently
	totalDistortion := 0.0
	
	for m := 0; m < pq.subvectors; m++ {
		// Extract subvectors for this partition
		subvectors := make([]vector.Vector, len(trainingVectors))
		startIdx := m * pq.subvecDim
		endIdx := startIdx + pq.subvecDim
		
		for i, vec := range trainingVectors {
			subvectors[i] = make(vector.Vector, pq.subvecDim)
			copy(subvectors[i], vec[startIdx:endIdx])
		}
		
		// Run k-means clustering on subvectors
		distortion, err := pq.trainKMeans(subvectors, m, maxIter)
		if err != nil {
			return fmt.Errorf("k-means training failed for subvector %d: %w", m, err)
		}
		
		totalDistortion += distortion
		
		fmt.Printf("PQ: Trained subvector %d/%d (distortion: %.6f)\n", 
			m+1, pq.subvectors, distortion)
	}
	
	pq.distortion = totalDistortion / float64(pq.subvectors)
	pq.trained = true
	
	fmt.Printf("PQ: Training complete - Average distortion: %.6f\n", pq.distortion)
	return nil
}

// trainKMeans performs k-means clustering for a single subvector
func (pq *ProductQuantizer) trainKMeans(subvectors []vector.Vector, subvecIdx int, maxIter int) (float64, error) {
	if len(subvectors) < pq.clusters {
		return 0, fmt.Errorf("not enough training vectors (%d) for %d clusters", len(subvectors), pq.clusters)
	}
	
	// Initialize centroids using k-means++
	centroids := pq.codebooks[subvecIdx]
	if err := pq.initKMeansPlusPlus(subvectors, centroids); err != nil {
		return 0, err
	}
	
	assignments := make([]int, len(subvectors))
	
	for iter := 0; iter < maxIter; iter++ {
		changed := false
		
		// Assignment step
		for i, vec := range subvectors {
			bestCluster := 0
			bestDistance := pq.euclideanDistance(vec, centroids[0])
			
			for k := 1; k < pq.clusters; k++ {
				distance := pq.euclideanDistance(vec, centroids[k])
				if distance < bestDistance {
					bestDistance = distance
					bestCluster = k
				}
			}
			
			if assignments[i] != bestCluster {
				assignments[i] = bestCluster
				changed = true
			}
		}
		
		if !changed {
			break
		}
		
		// Update step
		clusterCounts := make([]int, pq.clusters)
		clusterSums := make([]vector.Vector, pq.clusters)
		for k := 0; k < pq.clusters; k++ {
			clusterSums[k] = make(vector.Vector, pq.subvecDim)
		}
		
		// Sum vectors in each cluster
		for i, vec := range subvectors {
			cluster := assignments[i]
			clusterCounts[cluster]++
			for d := 0; d < pq.subvecDim; d++ {
				clusterSums[cluster][d] += vec[d]
			}
		}
		
		// Update centroids
		for k := 0; k < pq.clusters; k++ {
			if clusterCounts[k] > 0 {
				for d := 0; d < pq.subvecDim; d++ {
					centroids[k][d] = clusterSums[k][d] / float32(clusterCounts[k])
				}
			}
		}
	}
	
	// Calculate final distortion
	totalDistortion := 0.0
	for i, vec := range subvectors {
		cluster := assignments[i]
		distance := pq.euclideanDistance(vec, centroids[cluster])
		totalDistortion += float64(distance * distance)
	}
	
	return totalDistortion / float64(len(subvectors)), nil
}

// initKMeansPlusPlus initializes centroids using k-means++ algorithm
func (pq *ProductQuantizer) initKMeansPlusPlus(vectors []vector.Vector, centroids []vector.Vector) error {
	if len(vectors) == 0 || len(centroids) == 0 {
		return fmt.Errorf("empty vectors or centroids")
	}
	
	// Choose first centroid randomly
	firstIdx := rand.Intn(len(vectors))
	copy(centroids[0], vectors[firstIdx])
	
	// Choose remaining centroids
	for k := 1; k < len(centroids); k++ {
		// Calculate distances to nearest existing centroid
		distances := make([]float32, len(vectors))
		totalDistance := float32(0)
		
		for i, vec := range vectors {
			minDistance := pq.euclideanDistance(vec, centroids[0])
			for j := 1; j < k; j++ {
				distance := pq.euclideanDistance(vec, centroids[j])
				if distance < minDistance {
					minDistance = distance
				}
			}
			distances[i] = minDistance * minDistance // Squared distance
			totalDistance += distances[i]
		}
		
		// Choose next centroid with probability proportional to squared distance
		target := rand.Float32() * totalDistance
		cumulative := float32(0)
		
		for i, distance := range distances {
			cumulative += distance
			if cumulative >= target {
				copy(centroids[k], vectors[i])
				break
			}
		}
	}
	
	return nil
}

// euclideanDistance calculates Euclidean distance between two vectors
func (pq *ProductQuantizer) euclideanDistance(a, b vector.Vector) float32 {
	if len(a) != len(b) {
		return float32(math.Inf(1))
	}
	
	sum := float32(0)
	for i := range a {
		diff := a[i] - b[i]
		sum += diff * diff
	}
	return float32(math.Sqrt(float64(sum)))
}

// Encode compresses a vector using the trained quantizer
func (pq *ProductQuantizer) Encode(vec vector.Vector) ([]byte, error) {
	if !pq.trained {
		return nil, ErrNotTrained
	}
	
	if len(vec) != pq.dimension {
		return nil, fmt.Errorf("vector dimension %d, expected %d", len(vec), pq.dimension)
	}
	
	// Calculate number of bytes needed
	bitsPerCode := pq.clusterBits
	totalBits := pq.subvectors * bitsPerCode
	numBytes := (totalBits + 7) / 8 // Round up to nearest byte
	
	codes := make([]byte, numBytes)
	
	// Encode each subvector
	for m := 0; m < pq.subvectors; m++ {
		startIdx := m * pq.subvecDim
		endIdx := startIdx + pq.subvecDim
		subvec := vec[startIdx:endIdx]
		
		// Find closest centroid
		bestCluster := 0
		bestDistance := pq.euclideanDistance(subvec, pq.codebooks[m][0])
		
		for k := 1; k < pq.clusters; k++ {
			distance := pq.euclideanDistance(subvec, pq.codebooks[m][k])
			if distance < bestDistance {
				bestDistance = distance
				bestCluster = k
			}
		}
		
		// Pack the cluster index into bytes
		pq.packClusterIndex(codes, m, bestCluster)
	}
	
	return codes, nil
}

// packClusterIndex packs a cluster index into the byte array
func (pq *ProductQuantizer) packClusterIndex(codes []byte, subvecIdx, clusterIdx int) {
	if pq.clusterBits == 8 {
		// Simple case: one byte per cluster
		codes[subvecIdx] = byte(clusterIdx)
		return
	}
	
	// General case: pack bits
	bitOffset := subvecIdx * pq.clusterBits
	byteOffset := bitOffset / 8
	bitInByte := bitOffset % 8
	
	// Handle cases where cluster index spans multiple bytes
	remainingBits := pq.clusterBits
	value := uint32(clusterIdx)
	
	for remainingBits > 0 && byteOffset < len(codes) {
		bitsToWrite := min(remainingBits, 8-bitInByte)
		mask := byte((1 << bitsToWrite) - 1)
		
		codes[byteOffset] |= byte(value&uint32(mask)) << bitInByte
		
		value >>= bitsToWrite
		remainingBits -= bitsToWrite
		bitInByte = 0
		byteOffset++
	}
}

// Decode decompresses codes back to a vector using the trained quantizer
func (pq *ProductQuantizer) Decode(codes []byte) (vector.Vector, error) {
	if !pq.trained {
		return nil, ErrNotTrained
	}
	
	// Check if we have enough bytes
	expectedBits := pq.subvectors * pq.clusterBits
	expectedBytes := (expectedBits + 7) / 8
	if len(codes) < expectedBytes {
		return nil, fmt.Errorf("insufficient codes: got %d bytes, need %d", len(codes), expectedBytes)
	}
	
	vec := make(vector.Vector, pq.dimension)
	
	// Decode each subvector
	for m := 0; m < pq.subvectors; m++ {
		clusterIdx := pq.unpackClusterIndex(codes, m)
		if clusterIdx >= pq.clusters {
			return nil, fmt.Errorf("invalid cluster index %d for subvector %d", clusterIdx, m)
		}
		
		// Copy centroid values to output vector
		startIdx := m * pq.subvecDim
		centroid := pq.codebooks[m][clusterIdx]
		copy(vec[startIdx:startIdx+pq.subvecDim], centroid)
	}
	
	return vec, nil
}

// unpackClusterIndex extracts a cluster index from the byte array
func (pq *ProductQuantizer) unpackClusterIndex(codes []byte, subvecIdx int) int {
	if pq.clusterBits == 8 {
		// Simple case: one byte per cluster
		return int(codes[subvecIdx])
	}
	
	// General case: unpack bits
	bitOffset := subvecIdx * pq.clusterBits
	byteOffset := bitOffset / 8
	bitInByte := bitOffset % 8
	
	value := uint32(0)
	bitsRead := 0
	
	for bitsRead < pq.clusterBits && byteOffset < len(codes) {
		bitsToRead := min(pq.clusterBits-bitsRead, 8-bitInByte)
		mask := byte((1 << bitsToRead) - 1)
		
		bits := (codes[byteOffset] >> bitInByte) & mask
		value |= uint32(bits) << bitsRead
		
		bitsRead += bitsToRead
		bitInByte = 0
		byteOffset++
	}
	
	return int(value)
}

// CompressionRatio returns the compression ratio achieved by the quantizer
func (pq *ProductQuantizer) CompressionRatio() float64 {
	originalBits := pq.dimension * 32 // 32 bits per float32
	compressedBits := pq.subvectors * pq.clusterBits
	return float64(originalBits) / float64(compressedBits)
}

// GetStats returns statistics about the quantizer
func (pq *ProductQuantizer) GetStats() PQStats {
	return PQStats{
		Dimension:       pq.dimension,
		Subvectors:      pq.subvectors,
		SubvectorDim:    pq.subvecDim,
		ClustersPerSV:   pq.clusters,
		ClusterBits:     pq.clusterBits,
		CompressionRatio: pq.CompressionRatio(),
		Trained:         pq.trained,
		TrainingVectors: pq.trainVectors,
		Distortion:      pq.distortion,
	}
}

// PQStats contains statistics about a Product Quantizer
type PQStats struct {
	Dimension        int     // Original vector dimension
	Subvectors       int     // Number of subvectors
	SubvectorDim     int     // Dimension of each subvector
	ClustersPerSV    int     // Clusters per subvector
	ClusterBits      int     // Bits per cluster
	CompressionRatio float64 // Compression ratio (originalSize/compressedSize)
	Trained          bool    // Whether the quantizer is trained
	TrainingVectors  int     // Number of training vectors used
	Distortion       float64 // Quantization distortion (MSE)
}

// IsTrained returns whether the quantizer has been trained
func (pq *ProductQuantizer) IsTrained() bool {
	return pq.trained
}

// GetCodebookSize returns the total memory size of all codebooks in bytes
func (pq *ProductQuantizer) GetCodebookSize() int {
	if !pq.trained {
		return 0
	}
	
	// Each centroid is subvecDim float32s, each subvector has 'clusters' centroids
	return pq.subvectors * pq.clusters * pq.subvecDim * 4 // 4 bytes per float32
}

// Utility function
func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}
