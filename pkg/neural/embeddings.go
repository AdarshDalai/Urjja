// Package neural provides AI model integration and embedding generation capabilities
// for Urjja's AI-first vector search engine.
package neural

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"time"

	"github.com/adarshkumardalai/urjja/pkg/vector"
)

// EmbeddingProvider defines the interface for AI embedding models
type EmbeddingProvider interface {
	// Embed generates embeddings for input texts
	Embed(ctx context.Context, texts []string) ([]vector.Vector, error)

	// EmbedSingle generates embedding for a single text
	EmbedSingle(ctx context.Context, text string) (vector.Vector, error)

	// Dimension returns the embedding dimension
	Dimension() int

	// ModelName returns the model identifier
	ModelName() string

	// MaxTokens returns the maximum input tokens supported
	MaxTokens() int
}

// OpenAIProvider implements EmbeddingProvider for OpenAI models
type OpenAIProvider struct {
	apiKey    string
	model     string
	baseURL   string
	dimension int
	maxTokens int

	// Rate limiting
	rateLimiter chan struct{}

	// HTTP client with timeouts
	client *http.Client

	// Security limits
	maxResponseSize int64 // Maximum response body size
}

// OpenAIConfig holds configuration for OpenAI embedding provider
type OpenAIConfig struct {
	APIKey          string
	Model           string        // e.g., "text-embedding-3-large"
	BaseURL         string        // Optional custom base URL
	Timeout         time.Duration // Request timeout
	MaxRequests     int           // Rate limiting
	MaxResponseSize int64         // Maximum response body size (security)
}

// NewOpenAIProvider creates a new OpenAI embedding provider
func NewOpenAIProvider(config OpenAIConfig) (*OpenAIProvider, error) {
	if config.APIKey == "" {
		return nil, fmt.Errorf("OpenAI API key is required")
	}

	if config.Model == "" {
		config.Model = "text-embedding-3-large"
	}

	if config.BaseURL == "" {
		config.BaseURL = "https://api.openai.com/v1"
	}

	if config.Timeout == 0 {
		config.Timeout = 30 * time.Second
	}

	if config.MaxRequests == 0 {
		config.MaxRequests = 100
	}

	if config.MaxResponseSize == 0 {
		config.MaxResponseSize = 50 * 1024 * 1024 // 50MB default limit
	}

	// Determine dimension based on model
	dimension := getDimensionForModel(config.Model)
	maxTokens := getMaxTokensForModel(config.Model)

	provider := &OpenAIProvider{
		apiKey:          config.APIKey,
		model:           config.Model,
		baseURL:         config.BaseURL,
		dimension:       dimension,
		maxTokens:       maxTokens,
		rateLimiter:     make(chan struct{}, config.MaxRequests),
		maxResponseSize: config.MaxResponseSize,
		client: &http.Client{
			Timeout: config.Timeout,
		},
	}

	// Initialize rate limiter lazily - don't block constructor
	go func() {
		for i := 0; i < config.MaxRequests; i++ {
			provider.rateLimiter <- struct{}{}
		}
	}()

	return provider, nil
}

// Embed generates embeddings for multiple texts
func (p *OpenAIProvider) Embed(ctx context.Context, texts []string) ([]vector.Vector, error) {
	if len(texts) == 0 {
		return nil, fmt.Errorf("no texts provided")
	}

	// Rate limiting
	select {
	case <-p.rateLimiter:
		defer func() { p.rateLimiter <- struct{}{} }()
	case <-ctx.Done():
		return nil, ctx.Err()
	}

	// Prepare request
	reqBody := map[string]interface{}{
		"input": texts,
		"model": p.model,
	}

	jsonData, err := json.Marshal(reqBody)
	if err != nil {
		return nil, fmt.Errorf("failed to marshal request: %w", err)
	}

	// Make HTTP request
	url := p.baseURL + "/embeddings" // TODO: Use url.JoinPath for proper URL handling
	req, err := http.NewRequestWithContext(ctx, "POST", url,
		bytes.NewReader(jsonData))
	if err != nil {
		return nil, fmt.Errorf("failed to create request: %w", err)
	}

	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+p.apiKey)

	resp, err := p.client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("request failed: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		// Limit error response size for security
		limitedBody := io.LimitReader(resp.Body, 4096) // 4KB limit for error messages
		body, _ := io.ReadAll(limitedBody)
		return nil, fmt.Errorf("API error %d: %s", resp.StatusCode, string(body))
	}

	// Limit response body size to prevent OOM attacks
	limitedReader := io.LimitReader(resp.Body, p.maxResponseSize)

	// Parse response
	var response struct {
		Data []struct {
			Embedding []float32 `json:"embedding"`
			Index     int       `json:"index"`
		} `json:"data"`
		Usage struct {
			TotalTokens int `json:"total_tokens"`
		} `json:"usage"`
	}

	if err := json.NewDecoder(limitedReader).Decode(&response); err != nil {
		return nil, fmt.Errorf("failed to decode response: %w", err)
	}

	// Convert to vector format with proper validation
	if len(response.Data) == 0 {
		return nil, fmt.Errorf("no embeddings returned from API")
	}

	embeddings := make([]vector.Vector, len(response.Data))
	usedIndices := make(map[int]bool)

	for _, item := range response.Data {
		if item.Index >= len(embeddings) || item.Index < 0 {
			return nil, fmt.Errorf("invalid embedding index %d", item.Index)
		}

		if usedIndices[item.Index] {
			return nil, fmt.Errorf("duplicate embedding index %d", item.Index)
		}

		if len(item.Embedding) == 0 {
			return nil, fmt.Errorf("empty embedding at index %d", item.Index)
		}

		embeddings[item.Index] = vector.Vector(item.Embedding)
		usedIndices[item.Index] = true
	}

	// Verify all indices are present
	for i := 0; i < len(embeddings); i++ {
		if !usedIndices[i] {
			return nil, fmt.Errorf("missing embedding for index %d", i)
		}
	}

	return embeddings, nil
}

// EmbedSingle generates embedding for a single text
func (p *OpenAIProvider) EmbedSingle(ctx context.Context, text string) (vector.Vector, error) {
	embeddings, err := p.Embed(ctx, []string{text})
	if err != nil {
		return nil, err
	}

	if len(embeddings) == 0 {
		return nil, fmt.Errorf("no embedding returned")
	}

	return embeddings[0], nil
}

// Dimension returns the embedding dimension
func (p *OpenAIProvider) Dimension() int {
	return p.dimension
}

// ModelName returns the model identifier
func (p *OpenAIProvider) ModelName() string {
	return p.model
}

// MaxTokens returns the maximum input tokens supported
func (p *OpenAIProvider) MaxTokens() int {
	return p.maxTokens
}

// Helper functions for model configuration
func getDimensionForModel(model string) int {
	switch model {
	case "text-embedding-3-large":
		return 3072
	case "text-embedding-3-small":
		return 1536
	case "text-embedding-ada-002":
		return 1536
	default:
		return 1536 // Default fallback
	}
}

func getMaxTokensForModel(model string) int {
	switch model {
	case "text-embedding-3-large", "text-embedding-3-small":
		return 8192
	case "text-embedding-ada-002":
		return 8192
	default:
		return 8192 // Default fallback
	}
}

// LocalEmbeddingProvider implements EmbeddingProvider for local models
// This is a placeholder for future implementation of local model support
type LocalEmbeddingProvider struct {
	// TODO: Add local model inference capabilities
	// Future fields:
	// - modelPath string
	// - dimension int
	// - inferenceEngine interface{}
}

// TODO: Implement local embedding providers using:
// - ONNX Runtime Go bindings
// - TensorFlow Lite Go
// - Custom model formats
