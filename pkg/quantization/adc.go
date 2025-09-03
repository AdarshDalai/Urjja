// Asymmetric Distance Computation (ADC) for efficient similarity search
// with Product Quantized vectors. This allows fast distance computation
// between a full-precision query and compressed database vectors.
package quantization

import (
	"fmt"
	"math"

	"github.com/adarshkumardalai/urjja/pkg/vector"
)

// ADCComputer handles Asymmetric Distance Computation for PQ-compressed vectors
type ADCComputer struct {
	pq             *ProductQuantizer
	distanceTables [][]float32 // [subvector][cluster] -> distance
	query          vector.Vector
	prepared       bool
}

// NewADCComputer creates a new ADC computer for the given Product Quantizer
func NewADCComputer(pq *ProductQuantizer) *ADCComputer {
	if !pq.IsTrained() {
		return nil
	}

	return &ADCComputer{
		pq:             pq,
		distanceTables: make([][]float32, pq.subvectors),
		prepared:       false,
	}
}

// PrepareQuery precomputes distance tables for efficient ADC computation
// This should be called once per query vector before computing distances
func (adc *ADCComputer) PrepareQuery(query vector.Vector) error {
	if len(query) != adc.pq.dimension {
		return fmt.Errorf("query dimension %d, expected %d", len(query), adc.pq.dimension)
	}

	adc.query = make(vector.Vector, len(query))
	copy(adc.query, query)

	// Precompute distance tables for each subvector
	for m := 0; m < adc.pq.subvectors; m++ {
		adc.distanceTables[m] = make([]float32, adc.pq.clusters)

		startIdx := m * adc.pq.subvecDim
		endIdx := startIdx + adc.pq.subvecDim
		querySubvec := query[startIdx:endIdx]

		// Compute distance from query subvector to each centroid
		for k := 0; k < adc.pq.clusters; k++ {
			centroid := adc.pq.codebooks[m][k]
			adc.distanceTables[m][k] = adc.squaredDistance(querySubvec, centroid)
		}
	}

	adc.prepared = true
	return nil
}

// ComputeDistance computes the distance between the prepared query and a PQ-compressed vector
func (adc *ADCComputer) ComputeDistance(codes []byte) (float32, error) {
	if !adc.prepared {
		return 0, fmt.Errorf("query not prepared - call PrepareQuery first")
	}

	// Calculate expected number of bytes
	expectedBits := adc.pq.subvectors * adc.pq.clusterBits
	expectedBytes := (expectedBits + 7) / 8
	if len(codes) < expectedBytes {
		return 0, fmt.Errorf("insufficient codes: got %d bytes, need %d", len(codes), expectedBytes)
	}

	totalDistance := float32(0)

	// Sum up precomputed distances from each subvector
	for m := 0; m < adc.pq.subvectors; m++ {
		clusterIdx := adc.pq.unpackClusterIndex(codes, m)
		if clusterIdx >= adc.pq.clusters {
			return 0, fmt.Errorf("invalid cluster index %d for subvector %d", clusterIdx, m)
		}

		totalDistance += adc.distanceTables[m][clusterIdx]
	}

	return float32(math.Sqrt(float64(totalDistance))), nil
}

// ComputeDistanceBatch efficiently computes distances to multiple compressed vectors
func (adc *ADCComputer) ComputeDistanceBatch(codesBatch [][]byte) ([]float32, error) {
	if !adc.prepared {
		return nil, fmt.Errorf("query not prepared - call PrepareQuery first")
	}

	distances := make([]float32, len(codesBatch))

	for i, codes := range codesBatch {
		dist, err := adc.ComputeDistance(codes)
		if err != nil {
			return nil, fmt.Errorf("error computing distance for vector %d: %w", i, err)
		}
		distances[i] = dist
	}

	return distances, nil
}

// squaredDistance computes squared Euclidean distance between two vectors
func (adc *ADCComputer) squaredDistance(a, b vector.Vector) float32 {
	if len(a) != len(b) {
		return float32(math.Inf(1))
	}

	sum := float32(0)
	for i := range a {
		diff := a[i] - b[i]
		sum += diff * diff
	}
	return sum
}

// PQIndex represents a vector index using Product Quantization for compression
type PQIndex struct {
	pq             *ProductQuantizer
	compressedVecs [][]byte        // Compressed vectors
	ids            []uint64        // Vector IDs
	originalVecs   []vector.Vector // Optional: keep some original vectors for refinement
	keepOriginals  bool            // Whether to keep original vectors
}

// NewPQIndex creates a new PQ-based index
func NewPQIndex(pq *ProductQuantizer, keepOriginals bool) *PQIndex {
	return &PQIndex{
		pq:             pq,
		compressedVecs: make([][]byte, 0),
		ids:            make([]uint64, 0),
		originalVecs:   make([]vector.Vector, 0),
		keepOriginals:  keepOriginals,
	}
}

// Add adds a vector to the PQ index
func (pqIdx *PQIndex) Add(id uint64, vec vector.Vector) error {
	// Compress the vector
	codes, err := pqIdx.pq.Encode(vec)
	if err != nil {
		return fmt.Errorf("failed to encode vector: %w", err)
	}

	pqIdx.ids = append(pqIdx.ids, id)
	pqIdx.compressedVecs = append(pqIdx.compressedVecs, codes)

	// Optionally keep original for refinement
	if pqIdx.keepOriginals {
		vecCopy := make(vector.Vector, len(vec))
		copy(vecCopy, vec)
		pqIdx.originalVecs = append(pqIdx.originalVecs, vecCopy)
	}

	return nil
}

// Search performs k-NN search using ADC
func (pqIdx *PQIndex) Search(query vector.Vector, k int, refine bool) ([]PQSearchResult, error) {
	if len(pqIdx.compressedVecs) == 0 {
		return []PQSearchResult{}, nil
	}

	// Create ADC computer and prepare query
	adc := NewADCComputer(pqIdx.pq)
	if adc == nil {
		return nil, fmt.Errorf("failed to create ADC computer - PQ not trained")
	}

	if err := adc.PrepareQuery(query); err != nil {
		return nil, fmt.Errorf("failed to prepare query: %w", err)
	}

	// Compute distances to all compressed vectors
	distances, err := adc.ComputeDistanceBatch(pqIdx.compressedVecs)
	if err != nil {
		return nil, fmt.Errorf("failed to compute distances: %w", err)
	}

	// Create result candidates
	candidates := make([]PQSearchResult, len(distances))
	for i, dist := range distances {
		candidates[i] = PQSearchResult{
			ID:       pqIdx.ids[i],
			Distance: dist,
			Index:    i,
		}
	}

	// Sort by distance
	for i := 0; i < len(candidates); i++ {
		for j := i + 1; j < len(candidates); j++ {
			if candidates[i].Distance > candidates[j].Distance {
				candidates[i], candidates[j] = candidates[j], candidates[i]
			}
		}
	}

	// Take top k results
	if k > len(candidates) {
		k = len(candidates)
	}
	results := candidates[:k]

	// Optional refinement with original vectors
	if refine && pqIdx.keepOriginals {
		ops := vector.NewVectorOps()
		for i := range results {
			idx := results[i].Index
			if idx < len(pqIdx.originalVecs) {
				// Recompute distance with original vector
				distance, err := ops.EuclideanDistance(query, pqIdx.originalVecs[idx])
				if err != nil {
					continue // Skip on error
				}
				results[i].Distance = distance
				results[i].Refined = true
			}
		}

		// Re-sort after refinement
		for i := 0; i < len(results); i++ {
			for j := i + 1; j < len(results); j++ {
				if results[i].Distance > results[j].Distance {
					results[i], results[j] = results[j], results[i]
				}
			}
		}
	}

	return results, nil
}

// Size returns the number of vectors in the index
func (pqIdx *PQIndex) Size() int {
	return len(pqIdx.compressedVecs)
}

// GetCompressionStats returns compression statistics
func (pqIdx *PQIndex) GetCompressionStats() PQIndexStats {
	if len(pqIdx.compressedVecs) == 0 {
		return PQIndexStats{}
	}

	originalSize := int64(len(pqIdx.compressedVecs)) * int64(pqIdx.pq.dimension) * 4 // 4 bytes per float32
	pqCodesSize := int64(len(pqIdx.compressedVecs)) * int64(len(pqIdx.compressedVecs[0]))

	// Compression ratio is based on PQ codes vs original vectors
	// (not including original vectors kept for refinement)
	actualCompressedSize := pqCodesSize
	if pqIdx.keepOriginals {
		actualCompressedSize += originalSize // Total storage includes originals
	}

	return PQIndexStats{
		VectorCount:      len(pqIdx.compressedVecs),
		OriginalSize:     originalSize,
		CompressedSize:   actualCompressedSize,                         // Total storage size
		CompressionRatio: float64(originalSize) / float64(pqCodesSize), // PQ compression ratio
		CodebookSize:     int64(pqIdx.pq.GetCodebookSize()),
		KeepsOriginals:   pqIdx.keepOriginals,
	}
}

// PQSearchResult represents a search result from PQ index
type PQSearchResult struct {
	ID       uint64  // Vector ID
	Distance float32 // Distance to query
	Index    int     // Internal index (for refinement)
	Refined  bool    // Whether distance was refined with original vector
}

// PQIndexStats contains statistics about a PQ index
type PQIndexStats struct {
	VectorCount      int     // Number of vectors
	OriginalSize     int64   // Size if stored uncompressed (bytes)
	CompressedSize   int64   // Actual storage size (bytes)
	CompressionRatio float64 // Compression ratio
	CodebookSize     int64   // Size of codebooks (bytes)
	KeepsOriginals   bool    // Whether original vectors are kept for refinement
}

// EstimateAccuracyLoss estimates the accuracy loss due to quantization
func (pqIdx *PQIndex) EstimateAccuracyLoss(testVectors []vector.Vector, queries []vector.Vector, k int) (float64, error) {
	if !pqIdx.keepOriginals {
		return 0, fmt.Errorf("cannot estimate accuracy loss without original vectors")
	}

	if len(testVectors) != len(pqIdx.originalVecs) {
		return 0, fmt.Errorf("test vector count mismatch")
	}

	totalRecall := 0.0
	ops := vector.NewVectorOps()

	for _, query := range queries {
		// Get ground truth results using original vectors
		groundTruth := make([]struct {
			ID       uint64
			Distance float32
		}, len(testVectors))

		for i, vec := range testVectors {
			groundTruth[i].ID = pqIdx.ids[i]
			distance, err := ops.EuclideanDistance(query, vec)
			if err != nil {
				distance = float32(math.Inf(1)) // Use infinity as distance on error
			}
			groundTruth[i].Distance = distance
		}

		// Sort ground truth by distance
		for i := 0; i < len(groundTruth); i++ {
			for j := i + 1; j < len(groundTruth); j++ {
				if groundTruth[i].Distance > groundTruth[j].Distance {
					groundTruth[i], groundTruth[j] = groundTruth[j], groundTruth[i]
				}
			}
		}

		// Get PQ results (without refinement for fair comparison)
		pqResults, err := pqIdx.Search(query, k, false)
		if err != nil {
			return 0, err
		}

		// Calculate recall@k
		groundTruthSet := make(map[uint64]bool)
		for i := 0; i < min(k, len(groundTruth)); i++ {
			groundTruthSet[groundTruth[i].ID] = true
		}

		matches := 0
		for _, result := range pqResults {
			if groundTruthSet[result.ID] {
				matches++
			}
		}

		recall := float64(matches) / float64(min(k, len(groundTruth)))
		totalRecall += recall
	}

	averageRecall := totalRecall / float64(len(queries))
	accuracyLoss := 1.0 - averageRecall

	return accuracyLoss, nil
}
