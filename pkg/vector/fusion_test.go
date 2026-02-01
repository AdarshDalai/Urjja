package vector

import (
	"math"
	"testing"
)

func TestMultiModalVector_WeightedFusion(t *testing.T) {
	mmv := NewMultiModalVector()

	vec1 := Vector{1.0, 2.0, 3.0}
	vec2 := Vector{4.0, 5.0, 6.0}

	mmv.Add(ModalityText, vec1)
	mmv.Add(ModalityImage, vec2)

	weights := FusionWeights{
		ModalityText:  0.5,
		ModalityImage: 0.5,
	}

	fused, err := mmv.WeightedFusion(weights)
	if err != nil {
		t.Fatalf("WeightedFusion failed: %v", err)
	}

	expected := Vector{2.5, 3.5, 4.5} // (1*0.5 + 4*0.5), ...

	if len(fused) != len(expected) {
		t.Fatalf("Expected len %d, got %d", len(expected), len(fused))
	}

	for i := range fused {
		if math.Abs(float64(fused[i]-expected[i])) > 1e-6 {
			t.Errorf("Index %d: expected %f, got %f", i, expected[i], fused[i])
		}
	}
}

func TestMultiModalVector_WeightedFusion_UnevenWeights(t *testing.T) {
	mmv := NewMultiModalVector()

	vec1 := Vector{1.0, 1.0}
	vec2 := Vector{10.0, 10.0}

	mmv.Add(ModalityText, vec1)
	mmv.Add(ModalityImage, vec2)

	weights := FusionWeights{
		ModalityText:  0.9,
		ModalityImage: 0.1,
	}

	fused, err := mmv.WeightedFusion(weights)
	if err != nil {
		t.Fatalf("WeightedFusion failed: %v", err)
	}

	// (1*0.9 + 10*0.1) / (0.9 + 0.1) = (0.9 + 1.0) / 1.0 = 1.9
	expected := Vector{1.9, 1.9}

	for i := range fused {
		if math.Abs(float64(fused[i]-expected[i])) > 1e-6 {
			t.Errorf("Index %d: expected %f, got %f", i, expected[i], fused[i])
		}
	}
}

func TestMultiModalVector_WeightedFusion_DimensionMismatch(t *testing.T) {
	mmv := NewMultiModalVector()

	vec1 := Vector{1.0, 2.0}
	vec2 := Vector{1.0, 2.0, 3.0}

	mmv.Add(ModalityText, vec1)
	mmv.Add(ModalityImage, vec2)

	weights := FusionWeights{
		ModalityText:  0.5,
		ModalityImage: 0.5,
	}

	_, err := mmv.WeightedFusion(weights)
	if err == nil {
		t.Error("Expected error for dimension mismatch, got nil")
	}
}
