package neural

import (
	"context"
	"testing"
	"time"
)

func TestONNXProvider(t *testing.T) {
	config := ONNXConfig{
		ModelPath: "/path/to/model.onnx",
		Threads:   4,
	}

	provider, err := NewONNXProvider(config)
	if err != nil {
		t.Fatalf("Failed to create provider: %v", err)
	}

	if provider.Dimension() != 384 {
		t.Errorf("Expected dimension 384, got %d", provider.Dimension())
	}

	ctx, cancel := context.WithTimeout(context.Background(), 1*time.Second)
	defer cancel()

	vectors, err := provider.Embed(ctx, []string{"Hello world", "Urjja search"})
	if err != nil {
		t.Fatalf("Embed failed: %v", err)
	}

	if len(vectors) != 2 {
		t.Errorf("Expected 2 vectors, got %d", len(vectors))
	}

	if len(vectors[0]) != 384 {
		t.Errorf("Vector dimension mismatch: %d", len(vectors[0]))
	}
}
