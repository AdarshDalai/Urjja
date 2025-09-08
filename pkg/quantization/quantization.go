// Package quantization provides advanced vector quantization techniques
// for memory-efficient storage and fast similarity search.
package quantization

import (
	"fmt"
	"math"

	"github.com/adarshkumardalai/urjja/pkg/vector"
)

// Quantizer interface defines the contract for vector quantization methods
type Quantizer interface {
	// Encode quantizes a vector into compressed representation
	Encode(vec vector.Vector) ([]byte, error)

	// Decode reconstructs a vector from quantized representation
	Decode(data []byte) (vector.Vector, error)

	// Train trains the quantizer on sample vectors
	Train(vectors []vector.Vector) error

	// ComputeDistance computes distance between query vector and quantized vector
	ComputeDistance(query vector.Vector, quantized []byte) (float32, error)

	// GetCompressionRatio returns the compression ratio achieved
	GetCompressionRatio() float64

	// IsTrained returns whether the quantizer has been trained
	IsTrained() bool
}

// INT8Quantizer implements 8-bit uniform quantization
// This provides 4x memory reduction with minimal accuracy loss
type INT8Quantizer struct {
	dimension int
	trained   bool

	// Quantization parameters per dimension
	scales  []float32 // Scale factors for each dimension
	offsets []float32 // Offset values for each dimension

	// Statistics
	trainingVectors int
}

// NewINT8Quantizer creates a new 8-bit quantizer
func NewINT8Quantizer(dimension int) *INT8Quantizer {
	return &INT8Quantizer{
		dimension: dimension,
		scales:    make([]float32, dimension),
		offsets:   make([]float32, dimension),
	}
}

// Train trains the INT8 quantizer using min-max normalization per dimension
func (q *INT8Quantizer) Train(vectors []vector.Vector) error {
	if len(vectors) == 0 {
		return fmt.Errorf("no training vectors provided")
	}

	if len(vectors[0]) != q.dimension {
		return fmt.Errorf("vector dimension mismatch: expected %d, got %d",
			q.dimension, len(vectors[0]))
	}

	// Find min/max values per dimension
	mins := make([]float32, q.dimension)
	maxs := make([]float32, q.dimension)

	// Initialize with first vector
	copy(mins, vectors[0])
	copy(maxs, vectors[0])

	// Find actual min/max across all vectors
	for _, vec := range vectors[1:] {
		for i, val := range vec {
			if val < mins[i] {
				mins[i] = val
			}
			if val > maxs[i] {
				maxs[i] = val
			}
		}
	}

	// Compute scale and offset for each dimension
	// Map [min, max] to [0, 255]
	for i := 0; i < q.dimension; i++ {
		range_ := maxs[i] - mins[i]
		if range_ > 0 {
			q.scales[i] = 255.0 / range_
			q.offsets[i] = mins[i]
		} else {
			// Constant dimension
			q.scales[i] = 1.0
			q.offsets[i] = mins[i]
		}
	}

	q.trained = true
	q.trainingVectors = len(vectors)

	return nil
}

// Encode quantizes a vector to 8-bit representation
func (q *INT8Quantizer) Encode(vec vector.Vector) ([]byte, error) {
	if !q.trained {
		return nil, fmt.Errorf("quantizer not trained")
	}

	if len(vec) != q.dimension {
		return nil, fmt.Errorf("vector dimension mismatch")
	}

	quantized := make([]byte, q.dimension)

	for i, val := range vec {
		// Normalize to [0, 255] range
		normalized := (val - q.offsets[i]) * q.scales[i]

		// Clamp to valid range
		if normalized < 0 {
			normalized = 0
		} else if normalized > 255 {
			normalized = 255
		}

		quantized[i] = byte(normalized + 0.5) // Round to nearest
	}

	return quantized, nil
}

// Decode reconstructs a vector from quantized representation
func (q *INT8Quantizer) Decode(data []byte) (vector.Vector, error) {
	if !q.trained {
		return nil, fmt.Errorf("quantizer not trained")
	}

	if len(data) != q.dimension {
		return nil, fmt.Errorf("quantized data dimension mismatch")
	}

	vec := make(vector.Vector, q.dimension)

	for i, quantized := range data {
		// Reconstruct original value
		vec[i] = float32(quantized)/q.scales[i] + q.offsets[i]
	}

	return vec, nil
}

// ComputeDistance computes distance between query and quantized vector
// This is optimized to work directly with quantized data when possible
func (q *INT8Quantizer) ComputeDistance(query vector.Vector, quantized []byte) (float32, error) {
	if !q.trained {
		return 0, fmt.Errorf("quantizer not trained")
	}

	if len(query) != q.dimension || len(quantized) != q.dimension {
		return 0, fmt.Errorf("dimension mismatch")
	}

	// Compute distance directly in quantized space for efficiency
	var sum float32

	for i, qVal := range quantized {
		// Convert query to quantized space
		queryQuantized := (query[i] - q.offsets[i]) * q.scales[i]

		// Clamp query to valid range
		if queryQuantized < 0 {
			queryQuantized = 0
		} else if queryQuantized > 255 {
			queryQuantized = 255
		}

		diff := queryQuantized - float32(qVal)
		sum += diff * diff
	}

	// Scale back to original space
	avgScale := float32(0)
	for _, scale := range q.scales {
		avgScale += scale
	}
	avgScale /= float32(q.dimension)

	return float32(math.Sqrt(float64(sum))) / avgScale, nil
}

// GetCompressionRatio returns the compression ratio (4x for INT8)
func (q *INT8Quantizer) GetCompressionRatio() float64 {
	return 4.0 // 32-bit float to 8-bit int = 4x compression
}

// IsTrained returns whether the quantizer has been trained
func (q *INT8Quantizer) IsTrained() bool {
	return q.trained
}

// BinaryQuantizer implements binary (1-bit) quantization
// This provides 32x memory reduction with higher accuracy loss
type BinaryQuantizer struct {
	dimension int
	trained   bool

	// Thresholds for binary quantization (typically mean values)
	thresholds []float32

	// Statistics
	trainingVectors int
}

// NewBinaryQuantizer creates a new binary quantizer
func NewBinaryQuantizer(dimension int) *BinaryQuantizer {
	return &BinaryQuantizer{
		dimension:  dimension,
		thresholds: make([]float32, dimension),
	}
}

// Train trains the binary quantizer using mean values as thresholds
func (q *BinaryQuantizer) Train(vectors []vector.Vector) error {
	if len(vectors) == 0 {
		return fmt.Errorf("no training vectors provided")
	}

	if len(vectors[0]) != q.dimension {
		return fmt.Errorf("vector dimension mismatch")
	}

	// Compute mean values per dimension
	sums := make([]float64, q.dimension)

	for _, vec := range vectors {
		for i, val := range vec {
			sums[i] += float64(val)
		}
	}

	for i := 0; i < q.dimension; i++ {
		q.thresholds[i] = float32(sums[i] / float64(len(vectors)))
	}

	q.trained = true
	q.trainingVectors = len(vectors)

	return nil
}

// Encode quantizes a vector to binary representation
func (q *BinaryQuantizer) Encode(vec vector.Vector) ([]byte, error) {
	if !q.trained {
		return nil, fmt.Errorf("quantizer not trained")
	}

	if len(vec) != q.dimension {
		return nil, fmt.Errorf("vector dimension mismatch")
	}

	// Pack bits into bytes
	numBytes := (q.dimension + 7) / 8
	quantized := make([]byte, numBytes)

	for i, val := range vec {
		if val >= q.thresholds[i] {
			byteIdx := i / 8
			bitIdx := i % 8
			quantized[byteIdx] |= 1 << bitIdx
		}
	}

	return quantized, nil
}

// Decode reconstructs a vector from binary representation
func (q *BinaryQuantizer) Decode(data []byte) (vector.Vector, error) {
	if !q.trained {
		return nil, fmt.Errorf("quantizer not trained")
	}

	expectedBytes := (q.dimension + 7) / 8
	if len(data) != expectedBytes {
		return nil, fmt.Errorf("quantized data size mismatch")
	}

	vec := make(vector.Vector, q.dimension)

	for i := 0; i < q.dimension; i++ {
		byteIdx := i / 8
		bitIdx := i % 8

		if data[byteIdx]&(1<<bitIdx) != 0 {
			vec[i] = 1.0 // Above threshold
		} else {
			vec[i] = -1.0 // Below threshold
		}
	}

	return vec, nil
}

// ComputeDistance computes Hamming distance for binary vectors
func (q *BinaryQuantizer) ComputeDistance(query vector.Vector, quantized []byte) (float32, error) {
	if !q.trained {
		return 0, fmt.Errorf("quantizer not trained")
	}

	// Encode query to binary for comparison
	queryBinary, err := q.Encode(query)
	if err != nil {
		return 0, fmt.Errorf("failed to encode query: %w", err)
	}

	// Compute Hamming distance
	hammingDistance := 0

	for i := 0; i < len(queryBinary); i++ {
		// XOR to find differing bits
		diff := queryBinary[i] ^ quantized[i]

		// Count set bits (population count)
		for diff != 0 {
			hammingDistance++
			diff = diff & (diff - 1) // Clear lowest set bit
		}
	}

	// Normalize by dimension
	return float32(hammingDistance) / float32(q.dimension), nil
}

// GetCompressionRatio returns the compression ratio (32x for binary)
func (q *BinaryQuantizer) GetCompressionRatio() float64 {
	return 32.0 // 32-bit float to 1 bit = 32x compression
}

// IsTrained returns whether the quantizer has been trained
func (q *BinaryQuantizer) IsTrained() bool {
	return q.trained
}

// QuantizerStats contains statistics about quantization performance
type QuantizerStats struct {
	CompressionRatio  float64 // Achieved compression ratio
	TrainingVectors   int     // Number of training vectors used
	QuantizationError float64 // Average reconstruction error
	MemoryUsage       int64   // Memory usage in bytes
}

// GetStats returns quantization statistics for INT8 quantizer
func (q *INT8Quantizer) GetStats() QuantizerStats {
	memoryUsage := int64(q.dimension * 8) // 4 bytes each for scales and offsets

	return QuantizerStats{
		CompressionRatio: q.GetCompressionRatio(),
		TrainingVectors:  q.trainingVectors,
		MemoryUsage:      memoryUsage,
	}
}

// GetStats returns quantization statistics for binary quantizer
func (q *BinaryQuantizer) GetStats() QuantizerStats {
	memoryUsage := int64(q.dimension * 4) // 4 bytes per threshold

	return QuantizerStats{
		CompressionRatio: q.GetCompressionRatio(),
		TrainingVectors:  q.trainingVectors,
		MemoryUsage:      memoryUsage,
	}
}
