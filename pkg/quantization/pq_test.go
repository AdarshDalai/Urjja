package quantization

import (
	"math"
	"math/rand"
	"testing"

	"github.com/adarshkumardalai/urjja/pkg/vector"
)

// Helper function to generate test vectors
func generateTestVectors(count, dimension int, seed int64) []vector.Vector {
	rand.Seed(seed)
	vectors := make([]vector.Vector, count)

	for i := range vectors {
		vectors[i] = make(vector.Vector, dimension)
		for j := range vectors[i] {
			vectors[i][j] = rand.Float32()*2 - 1 // [-1, 1] range
		}
	}

	return vectors
}

// Test basic Product Quantizer creation and configuration
func TestProductQuantizer_Creation(t *testing.T) {
	// Test valid configuration
	pq, err := NewProductQuantizer(128, 16, 8)
	if err != nil {
		t.Fatalf("Failed to create PQ: %v", err)
	}

	stats := pq.GetStats()
	if stats.Dimension != 128 {
		t.Errorf("Expected dimension 128, got %d", stats.Dimension)
	}
	if stats.Subvectors != 16 {
		t.Errorf("Expected 16 subvectors, got %d", stats.Subvectors)
	}
	if stats.SubvectorDim != 8 {
		t.Errorf("Expected subvector dimension 8, got %d", stats.SubvectorDim)
	}
	if stats.ClustersPerSV != 256 {
		t.Errorf("Expected 256 clusters per subvector, got %d", stats.ClustersPerSV)
	}

	expectedRatio := 128.0 * 32.0 / (16.0 * 8.0) // 32 bits per float, 8 bits per code
	if math.Abs(stats.CompressionRatio-expectedRatio) > 0.001 {
		t.Errorf("Expected compression ratio %.3f, got %.3f", expectedRatio, stats.CompressionRatio)
	}

	// Test invalid configurations
	if _, err := NewProductQuantizer(127, 16, 8); err == nil {
		t.Error("Should fail when dimension not divisible by subvectors")
	}

	if _, err := NewProductQuantizer(128, 0, 8); err == nil {
		t.Error("Should fail with zero subvectors")
	}

	if _, err := NewProductQuantizer(128, 16, 3); err == nil {
		t.Error("Should fail with invalid cluster bits")
	}
}

// Test default PQ configuration
func TestProductQuantizer_DefaultConfig(t *testing.T) {
	testCases := []struct {
		dimension int
		expected  bool
	}{
		{768, true}, // Should work
		{384, true}, // Should work
		{128, true}, // Should work
		{64, true},  // Should work
		{7, false},  // Too small, might not work well
	}

	for _, tc := range testCases {
		pq, err := DefaultPQConfig(tc.dimension)
		if tc.expected {
			if err != nil {
				t.Errorf("DefaultPQConfig(%d) failed: %v", tc.dimension, err)
			} else if pq == nil {
				t.Errorf("DefaultPQConfig(%d) returned nil", tc.dimension)
			} else {
				stats := pq.GetStats()
				if stats.Dimension != tc.dimension {
					t.Errorf("DefaultPQConfig(%d) dimension mismatch: got %d", tc.dimension, stats.Dimension)
				}
			}
		}
	}
}

// Test PQ training
func TestProductQuantizer_Training(t *testing.T) {
	pq, err := NewProductQuantizer(64, 8, 8) // 64D -> 8 subvectors of 8D each
	if err != nil {
		t.Fatalf("Failed to create PQ: %v", err)
	}

	// Generate training data
	trainingVecs := generateTestVectors(1000, 64, 42)

	// Train the quantizer
	err = pq.Train(trainingVecs, 20) // 20 k-means iterations
	if err != nil {
		t.Fatalf("Training failed: %v", err)
	}

	// Verify training completed
	if !pq.IsTrained() {
		t.Error("PQ should be trained after calling Train()")
	}

	stats := pq.GetStats()
	if stats.TrainingVectors != 1000 {
		t.Errorf("Expected 1000 training vectors, got %d", stats.TrainingVectors)
	}

	if stats.Distortion <= 0 {
		t.Errorf("Expected positive distortion, got %f", stats.Distortion)
	}

	// Test that we can't train with mismatched dimensions
	wrongDimVecs := generateTestVectors(100, 32, 123)
	if err := pq.Train(wrongDimVecs, 10); err == nil {
		t.Error("Should fail training with wrong dimension vectors")
	}
}

// Test encoding and decoding
func TestProductQuantizer_EncodeDecode(t *testing.T) {
	pq, err := NewProductQuantizer(32, 4, 8) // Small for testing
	if err != nil {
		t.Fatalf("Failed to create PQ: %v", err)
	}

	// Train with test data
	trainingVecs := generateTestVectors(500, 32, 555)
	if err := pq.Train(trainingVecs, 15); err != nil {
		t.Fatalf("Training failed: %v", err)
	}

	// Test encoding/decoding
	testVec := trainingVecs[0]

	// Encode
	codes, err := pq.Encode(testVec)
	if err != nil {
		t.Fatalf("Encoding failed: %v", err)
	}

	// Verify code size
	expectedBytes := (4*8 + 7) / 8 // 4 subvectors * 8 bits, rounded up to bytes
	if len(codes) != expectedBytes {
		t.Errorf("Expected %d bytes, got %d", expectedBytes, len(codes))
	}

	// Decode
	decoded, err := pq.Decode(codes)
	if err != nil {
		t.Fatalf("Decoding failed: %v", err)
	}

	// Verify decoded vector dimension
	if len(decoded) != 32 {
		t.Errorf("Decoded vector has wrong dimension: expected 32, got %d", len(decoded))
	}

	// Calculate reconstruction error
	ops := vector.NewVectorOps()
	distance, err := ops.EuclideanDistance(testVec, decoded)
	if err != nil {
		t.Errorf("Failed to compute reconstruction error: %v", err)
	}

	// Distance should be reasonable (not zero due to quantization, but not too large)
	if distance > 10.0 { // Reasonable threshold for normalized vectors
		t.Errorf("Reconstruction distance too large: %f", distance)
	}

	// Test error cases
	if _, err := pq.Encode(make(vector.Vector, 31)); err == nil {
		t.Error("Should fail encoding vector with wrong dimension")
	}

	if _, err := pq.Decode(make([]byte, 1)); err == nil {
		t.Error("Should fail decoding with insufficient bytes")
	}
}

// Test ADC functionality
func TestADCComputer(t *testing.T) {
	// Create and train PQ
	pq, err := NewProductQuantizer(64, 8, 8)
	if err != nil {
		t.Fatalf("Failed to create PQ: %v", err)
	}

	trainingVecs := generateTestVectors(800, 64, 777)
	if err := pq.Train(trainingVecs, 15); err != nil {
		t.Fatalf("Training failed: %v", err)
	}

	// Create ADC computer
	adc := NewADCComputer(pq)
	if adc == nil {
		t.Fatal("Failed to create ADC computer")
	}

	// Prepare query
	query := trainingVecs[0]
	if err := adc.PrepareQuery(query); err != nil {
		t.Fatalf("Failed to prepare query: %v", err)
	}

	// Encode some test vectors
	testVecs := trainingVecs[1:11] // Use 10 test vectors
	allCodes := make([][]byte, len(testVecs))

	for i, vec := range testVecs {
		codes, err := pq.Encode(vec)
		if err != nil {
			t.Fatalf("Failed to encode vector %d: %v", i, err)
		}
		allCodes[i] = codes
	}

	// Test single distance computation
	dist1, err := adc.ComputeDistance(allCodes[0])
	if err != nil {
		t.Fatalf("Failed to compute distance: %v", err)
	}

	if dist1 < 0 {
		t.Errorf("Distance should be non-negative, got %f", dist1)
	}

	// Test batch distance computation
	distances, err := adc.ComputeDistanceBatch(allCodes)
	if err != nil {
		t.Fatalf("Failed to compute batch distances: %v", err)
	}

	if len(distances) != len(testVecs) {
		t.Errorf("Expected %d distances, got %d", len(testVecs), len(distances))
	}

	// Verify that single and batch give same result for first vector
	if math.Abs(float64(dist1-distances[0])) > 1e-6 {
		t.Errorf("Single vs batch distance mismatch: %f vs %f", dist1, distances[0])
	}

	// Compare ADC distances with ground truth (should be approximately equal)
	ops := vector.NewVectorOps()
	for i, vec := range testVecs {
		groundTruth, err := ops.EuclideanDistance(query, vec)
		if err != nil {
			t.Errorf("Failed to compute ground truth distance: %v", err)
			continue
		}
		adcDistance := distances[i]

		// ADC distance should be reasonably close to ground truth
		// (exact match not expected due to quantization)
		relativeError := math.Abs(float64(adcDistance-groundTruth)) / float64(groundTruth)
		if relativeError > 0.5 { // 50% relative error threshold
			t.Errorf("ADC distance %f too far from ground truth %f (relative error: %.2f)",
				adcDistance, groundTruth, relativeError)
		}
	}
}

// Test PQ Index functionality
func TestPQIndex(t *testing.T) {
	// Create and train PQ
	pq, err := NewProductQuantizer(128, 16, 8)
	if err != nil {
		t.Fatalf("Failed to create PQ: %v", err)
	}

	trainingVecs := generateTestVectors(1000, 128, 888)
	if err := pq.Train(trainingVecs, 20); err != nil {
		t.Fatalf("Training failed: %v", err)
	}

	// Create PQ index with original vectors kept for refinement
	pqIndex := NewPQIndex(pq, true)

	// Add vectors to index
	testVecs := generateTestVectors(500, 128, 999)
	for i, vec := range testVecs {
		if err := pqIndex.Add(uint64(i), vec); err != nil {
			t.Fatalf("Failed to add vector %d: %v", i, err)
		}
	}

	// Verify index size
	if pqIndex.Size() != 500 {
		t.Errorf("Expected index size 500, got %d", pqIndex.Size())
	}

	// Test search without refinement
	query := testVecs[0]
	results, err := pqIndex.Search(query, 10, false)
	if err != nil {
		t.Fatalf("Search without refinement failed: %v", err)
	}

	if len(results) != 10 {
		t.Errorf("Expected 10 results, got %d", len(results))
	}

	// First result should be the same vector (ID 0), but distance > 0 due to quantization
	if results[0].ID != 0 {
		t.Errorf("First result should be the query vector: ID=%d", results[0].ID)
	}

	// Distance should be small but not zero due to quantization
	if results[0].Distance > 5.0 { // Reasonable threshold for quantized distance
		t.Errorf("Quantized distance too large: %f", results[0].Distance)
	}

	// Test search with refinement
	refinedResults, err := pqIndex.Search(query, 10, true)
	if err != nil {
		t.Fatalf("Search with refinement failed: %v", err)
	}

	// Refinement should improve accuracy (especially for the exact match)
	if refinedResults[0].Distance > results[0].Distance {
		t.Errorf("Refinement should not increase distance: original=%f, refined=%f",
			results[0].Distance, refinedResults[0].Distance)
	}

	// Check that refinement flag is set
	if !refinedResults[0].Refined {
		t.Error("First result should be marked as refined")
	}

	// Test compression stats
	stats := pqIndex.GetCompressionStats()
	if stats.VectorCount != 500 {
		t.Errorf("Stats vector count mismatch: expected 500, got %d", stats.VectorCount)
	}

	if stats.CompressionRatio <= 1.0 {
		t.Errorf("Should have compression ratio > 1.0, got %f", stats.CompressionRatio)
	}

	// When keeping originals, compressed size should be larger than original
	// (but CompressionRatio is still based on PQ codes alone)
	if stats.CompressedSize <= stats.OriginalSize {
		t.Errorf("Compressed size should include originals: compressed=%d, original=%d",
			stats.CompressedSize, stats.OriginalSize)
	}

	if !stats.KeepsOriginals {
		t.Error("Should indicate that originals are kept")
	}
}

// Test accuracy loss estimation
func TestPQIndex_AccuracyLoss(t *testing.T) {
	// Create small PQ for testing
	pq, err := NewProductQuantizer(32, 8, 6) // Lower precision for noticeable accuracy loss
	if err != nil {
		t.Fatalf("Failed to create PQ: %v", err)
	}

	trainingVecs := generateTestVectors(300, 32, 101)
	if err := pq.Train(trainingVecs, 15); err != nil {
		t.Fatalf("Training failed: %v", err)
	}

	// Create index with originals kept
	pqIndex := NewPQIndex(pq, true)

	testVecs := generateTestVectors(100, 32, 202)
	for i, vec := range testVecs {
		pqIndex.Add(uint64(i), vec)
	}

	// Generate query vectors
	queries := generateTestVectors(10, 32, 303)

	// Estimate accuracy loss
	accuracyLoss, err := pqIndex.EstimateAccuracyLoss(testVecs, queries, 5)
	if err != nil {
		t.Fatalf("Failed to estimate accuracy loss: %v", err)
	}

	// Accuracy loss should be reasonable (0-50% for this low-precision setup)
	if accuracyLoss < 0 || accuracyLoss > 0.8 {
		t.Errorf("Accuracy loss seems unreasonable: %f", accuracyLoss)
	}

	t.Logf("Estimated accuracy loss: %.2f%%", accuracyLoss*100)
}

// Benchmark PQ encoding
func BenchmarkPQ_Encode(b *testing.B) {
	pq, _ := NewProductQuantizer(768, 96, 8) // Standard configuration
	trainingVecs := generateTestVectors(1000, 768, 12345)
	pq.Train(trainingVecs, 20)

	testVec := trainingVecs[0]

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		pq.Encode(testVec)
	}
}

// Benchmark ADC distance computation
func BenchmarkADC_ComputeDistance(b *testing.B) {
	pq, _ := NewProductQuantizer(768, 96, 8)
	trainingVecs := generateTestVectors(1000, 768, 12345)
	pq.Train(trainingVecs, 20)

	adc := NewADCComputer(pq)
	query := trainingVecs[0]
	adc.PrepareQuery(query)

	codes, _ := pq.Encode(trainingVecs[1])

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		adc.ComputeDistance(codes)
	}
}

// Benchmark PQ Index search
func BenchmarkPQIndex_Search(b *testing.B) {
	pq, _ := NewProductQuantizer(768, 96, 8)
	trainingVecs := generateTestVectors(1000, 768, 12345)
	pq.Train(trainingVecs, 20)

	pqIndex := NewPQIndex(pq, false) // Don't keep originals for pure PQ performance

	// Add vectors to index
	testVecs := generateTestVectors(1000, 768, 54321)
	for i, vec := range testVecs {
		pqIndex.Add(uint64(i), vec)
	}

	query := testVecs[0]

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		pqIndex.Search(query, 10, false)
	}
}
