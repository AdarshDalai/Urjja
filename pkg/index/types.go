package index

import "github.com/adarshkumardalai/urjja/pkg/vector"

// IndexConfig provides common configuration for all index types
type IndexConfig struct {
	Distance vector.Distance // Distance metric to use
}

// SearchResult represents a single search result
type SearchResult struct {
	ID       uint64  // Vector ID
	Distance float32 // Distance to query
}

// DistanceFunc is a function type that computes distance between vectors
type DistanceFunc func(a, b vector.Vector) (float32, error)

// GetDistanceFunc returns the appropriate distance function for a metric
func GetDistanceFunc(metric vector.Distance, ops *vector.VectorOps) DistanceFunc {
	switch metric {
	case vector.EuclideanDistance:
		return ops.EuclideanDistance
	case vector.CosineDistance:
		return ops.CosineDistance
	case vector.DotProductDistance:
		return func(a, b vector.Vector) (float32, error) {
			result, err := ops.DotProduct(a, b)
			if err != nil {
				return 0, err
			}
			return -result, nil // Negative for maximum similarity
		}
	default:
		// Default to Euclidean
		return ops.EuclideanDistance
	}
}
