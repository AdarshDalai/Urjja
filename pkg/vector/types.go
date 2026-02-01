package vector

import (
	"fmt"
)

// Modality represents the type of data a vector represents
type Modality string

const (
	ModalityText  Modality = "text"
	ModalityImage Modality = "image"
	ModalityAudio Modality = "audio"
	ModalityVideo Modality = "video"
	ModalityOther Modality = "other"
)

// MultiModalVector represents a collection of vectors from different modalities
// for the same entity (e.g., a document with text and images).
type MultiModalVector struct {
	Vectors map[Modality]Vector
}

// NewMultiModalVector creates a new empty MultiModalVector
func NewMultiModalVector() *MultiModalVector {
	return &MultiModalVector{
		Vectors: make(map[Modality]Vector),
	}
}

// Add adds a vector for a specific modality
func (mmv *MultiModalVector) Add(modality Modality, vec Vector) {
	mmv.Vectors[modality] = vec
}

// Get retrieves the vector for a specific modality
func (mmv *MultiModalVector) Get(modality Modality) (Vector, bool) {
	vec, exists := mmv.Vectors[modality]
	return vec, exists
}

// FusionWeights maps modalities to their importance weights (0.0 to 1.0)
type FusionWeights map[Modality]float32

// WeightedFusion combines vectors from different modalities into a single vector
// using a weighted average strategy.
// Note: All vectors involved in fusion must have the same dimension.
func (mmv *MultiModalVector) WeightedFusion(weights FusionWeights) (Vector, error) {
	if len(mmv.Vectors) == 0 {
		return nil, ErrVectorEmpty
	}

	var dim int
	var fusedVector Vector
	var totalWeight float32

	// First pass: validate dimensions and initialize
	for mod, _ := range weights {
		vec, exists := mmv.Vectors[mod]
		if !exists {
			continue // Skip modalities we don't have vectors for
		}

		if dim == 0 {
			dim = len(vec)
			fusedVector = make(Vector, dim)
		} else if len(vec) != dim {
			return nil, fmt.Errorf("dimension mismatch: expected %d, got %d for modality %s", dim, len(vec), mod)
		}
	}

	if dim == 0 {
		return nil, fmt.Errorf("no valid vectors found for the provided weights")
	}

	// Second pass: compute weighted sum
	for mod, weight := range weights {
		vec, exists := mmv.Vectors[mod]
		if !exists {
			continue
		}

		totalWeight += weight
		for i := 0; i < dim; i++ {
			fusedVector[i] += vec[i] * weight
		}
	}

	if totalWeight == 0 {
		return nil, fmt.Errorf("total weight is zero")
	}

	// Normalize by total weight
	for i := 0; i < dim; i++ {
		fusedVector[i] /= totalWeight
	}

	return fusedVector, nil
}
