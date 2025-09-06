// Package query provides multimodal AI search capabilities
package query

import (
	"context"
	"encoding/base64"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/adarshkumardalai/urjja/pkg/neural"
	"github.com/adarshkumardalai/urjja/pkg/vector"
)

// MultiModalSearchEngine extends SearchEngine with multi-modal capabilities
type MultiModalSearchEngine struct {
	*SearchEngine

	// Modal-specific embedders
	textEmbedder  neural.EmbeddingProvider
	imageEmbedder neural.EmbeddingProvider
	audioEmbedder neural.EmbeddingProvider

	// Configuration
	modalConfig MultiModalConfig
}

// MultiModalConfig holds configuration for multi-modal search
type MultiModalConfig struct {
	// Supported modalities
	EnableText  bool
	EnableImage bool
	EnableAudio bool

	// Cross-modal search settings
	EnableCrossModal bool
	CrossModalWeight float32

	// Processing limits
	MaxImageSize int64 // Maximum image size in bytes
	MaxAudioSize int64 // Maximum audio size in bytes

	// Timeouts
	ImageProcessingTimeout time.Duration
	AudioProcessingTimeout time.Duration
}

// DefaultMultiModalConfig returns sensible defaults
func DefaultMultiModalConfig() MultiModalConfig {
	return MultiModalConfig{
		EnableText:             true,
		EnableImage:            true,
		EnableAudio:            false, // Usually requires specialized models
		EnableCrossModal:       true,
		CrossModalWeight:       0.7,
		MaxImageSize:           10 * 1024 * 1024, // 10MB
		MaxAudioSize:           50 * 1024 * 1024, // 50MB
		ImageProcessingTimeout: 30 * time.Second,
		AudioProcessingTimeout: 60 * time.Second,
	}
}

// MultiModalQuery represents a query that can contain multiple modalities
type MultiModalQuery struct {
	// Text component
	Text string `json:"text,omitempty"`

	// Image component (base64 encoded or URL)
	Image     string `json:"image,omitempty"`
	ImageType string `json:"image_type,omitempty"` // "base64", "url", "file"

	// Audio component (base64 encoded or URL)
	Audio     string `json:"audio,omitempty"`
	AudioType string `json:"audio_type,omitempty"` // "base64", "url", "file"

	// Query metadata
	Modality string                 `json:"modality"`          // Primary modality
	Weights  map[string]float32     `json:"weights,omitempty"` // Modal weights
	Metadata map[string]interface{} `json:"metadata,omitempty"`
}

// MultiModalResult extends SearchResult with modal information
type MultiModalResult struct {
	SearchResult

	// Modal information
	SourceModality  string             `json:"source_modality"`
	ModalityScores  map[string]float32 `json:"modality_scores,omitempty"`
	CrossModalScore float32            `json:"cross_modal_score,omitempty"`
}

// NewMultiModalSearchEngine creates a new multi-modal search engine
func NewMultiModalSearchEngine(
	base *SearchEngine,
	textEmbedder neural.EmbeddingProvider,
	imageEmbedder neural.EmbeddingProvider,
	audioEmbedder neural.EmbeddingProvider,
	config MultiModalConfig,
) *MultiModalSearchEngine {
	return &MultiModalSearchEngine{
		SearchEngine:  base,
		textEmbedder:  textEmbedder,
		imageEmbedder: imageEmbedder,
		audioEmbedder: audioEmbedder,
		modalConfig:   config,
	}
}

// SearchMultiModal performs multi-modal semantic search
func (mse *MultiModalSearchEngine) SearchMultiModal(ctx context.Context, query *MultiModalQuery, options *SearchOptions) (*SearchResponse, error) {
	if query == nil {
		return nil, fmt.Errorf("query cannot be nil")
	}

	if mse.SearchEngine == nil {
		return nil, fmt.Errorf("base search engine is nil")
	}

	if options == nil {
		options = &SearchOptions{K: 10}
	}

	startTime := time.Now()

	// Validate that at least one modality is provided
	if query.Text == "" && query.Image == "" && query.Audio == "" {
		return nil, fmt.Errorf("at least one modality must be provided")
	}

	// Generate embeddings for each modality
	embeddings, err := mse.generateMultiModalEmbeddings(ctx, query)
	if err != nil {
		return nil, fmt.Errorf("failed to generate embeddings: %w", err)
	}

	// Combine embeddings based on weights
	queryEmbedding, err := mse.combineEmbeddings(embeddings, query.Weights)
	if err != nil {
		return nil, fmt.Errorf("failed to combine embeddings: %w", err)
	}

	// Use the base SearchEngine to perform the search with the combined embedding
	baseResponse, err := mse.SearchEngine.SearchWithEmbedding(ctx, queryEmbedding, options.K)
	if err != nil {
		return nil, fmt.Errorf("vector search failed: %w", err)
	}

	// Convert to multi-modal results
	multiModalResults := baseResponse.Results

	// Apply multi-modal specific post-processing
	if mse.modalConfig.EnableCrossModal {
		multiModalResults = mse.applyCrossModalBoosts(multiModalResults, query)
	}

	queryText := mse.constructQueryDescription(query)

	return &SearchResponse{
		Results:    multiModalResults,
		Query:      queryText,
		QueryTime:  time.Since(startTime),
		ResultSize: len(multiModalResults),
		Metadata: map[string]interface{}{
			"modalities_used": mse.getUsedModalities(query),
			"embedding_dims":  len(queryEmbedding),
		},
	}, nil
}

// generateMultiModalEmbeddings generates embeddings for each modality in the query
func (mse *MultiModalSearchEngine) generateMultiModalEmbeddings(ctx context.Context, query *MultiModalQuery) (map[string]vector.Vector, error) {
	embeddings := make(map[string]vector.Vector)

	// Generate text embedding
	if query.Text != "" && mse.modalConfig.EnableText && mse.textEmbedder != nil {
		textEmbedding, err := mse.textEmbedder.EmbedSingle(ctx, query.Text)
		if err != nil {
			return nil, fmt.Errorf("failed to generate text embedding: %w", err)
		}
		embeddings["text"] = textEmbedding
	}

	// Generate image embedding
	if query.Image != "" && mse.modalConfig.EnableImage && mse.imageEmbedder != nil {
		imageData, err := mse.processImageInput(query.Image, query.ImageType)
		if err != nil {
			return nil, fmt.Errorf("failed to process image: %w", err)
		}

		// Create context with timeout for image processing
		imageCtx, cancel := context.WithTimeout(ctx, mse.modalConfig.ImageProcessingTimeout)
		defer cancel()

		imageEmbedding, err := mse.generateImageEmbedding(imageCtx, imageData)
		if err != nil {
			return nil, fmt.Errorf("failed to generate image embedding: %w", err)
		}
		embeddings["image"] = imageEmbedding
	}

	// Generate audio embedding
	if query.Audio != "" && mse.modalConfig.EnableAudio && mse.audioEmbedder != nil {
		audioData, err := mse.processAudioInput(query.Audio, query.AudioType)
		if err != nil {
			return nil, fmt.Errorf("failed to process audio: %w", err)
		}

		// Create context with timeout for audio processing
		audioCtx, cancel := context.WithTimeout(ctx, mse.modalConfig.AudioProcessingTimeout)
		defer cancel()

		audioEmbedding, err := mse.generateAudioEmbedding(audioCtx, audioData)
		if err != nil {
			return nil, fmt.Errorf("failed to generate audio embedding: %w", err)
		}
		embeddings["audio"] = audioEmbedding
	}

	if len(embeddings) == 0 {
		return nil, fmt.Errorf("no embeddings could be generated")
	}

	return embeddings, nil
}

// processImageInput processes different types of image input
func (mse *MultiModalSearchEngine) processImageInput(image, imageType string) ([]byte, error) {
	switch imageType {
	case "base64":
		return base64.StdEncoding.DecodeString(image)
	case "url":
		return mse.downloadFromURL(image, mse.modalConfig.MaxImageSize)
	case "file":
		// TODO: Implement file reading
		return nil, fmt.Errorf("file input not yet implemented")
	default:
		// Try to auto-detect
		if strings.HasPrefix(image, "http://") || strings.HasPrefix(image, "https://") {
			return mse.downloadFromURL(image, mse.modalConfig.MaxImageSize)
		}
		// Assume base64
		return base64.StdEncoding.DecodeString(image)
	}
}

// processAudioInput processes different types of audio input
func (mse *MultiModalSearchEngine) processAudioInput(audio, audioType string) ([]byte, error) {
	switch audioType {
	case "base64":
		return base64.StdEncoding.DecodeString(audio)
	case "url":
		return mse.downloadFromURL(audio, mse.modalConfig.MaxAudioSize)
	case "file":
		// TODO: Implement file reading
		return nil, fmt.Errorf("file input not yet implemented")
	default:
		// Try to auto-detect
		if strings.HasPrefix(audio, "http://") || strings.HasPrefix(audio, "https://") {
			return mse.downloadFromURL(audio, mse.modalConfig.MaxAudioSize)
		}
		// Assume base64
		return base64.StdEncoding.DecodeString(audio)
	}
}

// downloadFromURL downloads content from a URL with size limits
func (mse *MultiModalSearchEngine) downloadFromURL(url string, maxSize int64) ([]byte, error) {
	resp, err := http.Get(url)
	if err != nil {
		return nil, fmt.Errorf("failed to download from URL: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("HTTP error %d when downloading from URL", resp.StatusCode)
	}

	// Read with size limit
	limitedReader := io.LimitReader(resp.Body, maxSize)
	data, err := io.ReadAll(limitedReader)
	if err != nil {
		return nil, fmt.Errorf("failed to read response body: %w", err)
	}

	return data, nil
}

// generateImageEmbedding generates embedding from image data
func (mse *MultiModalSearchEngine) generateImageEmbedding(ctx context.Context, imageData []byte) (vector.Vector, error) {
	// This is a placeholder - in reality, you'd use a vision model like CLIP
	// For now, we'll use the text embedder with a description
	imageDescription := fmt.Sprintf("image_data_size_%d_bytes", len(imageData))
	return mse.imageEmbedder.EmbedSingle(ctx, imageDescription)
}

// generateAudioEmbedding generates embedding from audio data
func (mse *MultiModalSearchEngine) generateAudioEmbedding(ctx context.Context, audioData []byte) (vector.Vector, error) {
	// This is a placeholder - in reality, you'd use an audio model
	// For now, we'll use the text embedder with a description
	audioDescription := fmt.Sprintf("audio_data_size_%d_bytes", len(audioData))
	return mse.audioEmbedder.EmbedSingle(ctx, audioDescription)
}

// combineEmbeddings combines multiple modal embeddings into a single vector
func (mse *MultiModalSearchEngine) combineEmbeddings(embeddings map[string]vector.Vector, weights map[string]float32) (vector.Vector, error) {
	if len(embeddings) == 0 {
		return nil, fmt.Errorf("no embeddings to combine")
	}

	// If only one embedding, return it directly
	if len(embeddings) == 1 {
		for _, embedding := range embeddings {
			return embedding, nil
		}
	}

	// Default weights if not provided
	if weights == nil {
		weights = make(map[string]float32)
		equalWeight := float32(1.0) / float32(len(embeddings))
		for modality := range embeddings {
			weights[modality] = equalWeight
		}
	}

	// Normalize weights
	totalWeight := float32(0)
	for modality := range embeddings {
		if weight, exists := weights[modality]; exists {
			totalWeight += weight
		} else {
			weights[modality] = 1.0
			totalWeight += 1.0
		}
	}

	for modality := range weights {
		weights[modality] /= totalWeight
	}

	// Determine output dimension (use maximum dimension)
	var maxDim int
	for _, embedding := range embeddings {
		if len(embedding) > maxDim {
			maxDim = len(embedding)
		}
	}

	// Combine embeddings
	combined := make(vector.Vector, maxDim)
	for modality, embedding := range embeddings {
		weight := weights[modality]

		// Add weighted embedding (pad with zeros if needed)
		for i := 0; i < len(embedding) && i < maxDim; i++ {
			combined[i] += embedding[i] * weight
		}
	}

	return combined, nil
}

// applyCrossModalBoosts applies cross-modal ranking boosts
func (mse *MultiModalSearchEngine) applyCrossModalBoosts(results []SearchResult, query *MultiModalQuery) []SearchResult {
	// This is a placeholder for sophisticated cross-modal ranking
	// In practice, you'd analyze the results based on their source modality
	// and apply boosts based on the query's modalities

	crossModalBoost := mse.modalConfig.CrossModalWeight

	for i := range results {
		// Apply a simple cross-modal boost
		results[i].Score *= (1.0 + crossModalBoost)
	}

	return results
}

// constructQueryDescription creates a human-readable description of the multi-modal query
func (mse *MultiModalSearchEngine) constructQueryDescription(query *MultiModalQuery) string {
	var parts []string

	if query.Text != "" {
		parts = append(parts, fmt.Sprintf("text: \"%s\"", query.Text))
	}

	if query.Image != "" {
		parts = append(parts, "image: [provided]")
	}

	if query.Audio != "" {
		parts = append(parts, "audio: [provided]")
	}

	return fmt.Sprintf("Multi-modal query (%s)", strings.Join(parts, ", "))
}

// getUsedModalities returns a list of modalities used in the query
func (mse *MultiModalSearchEngine) getUsedModalities(query *MultiModalQuery) []string {
	var modalities []string

	if query.Text != "" {
		modalities = append(modalities, "text")
	}

	if query.Image != "" {
		modalities = append(modalities, "image")
	}

	if query.Audio != "" {
		modalities = append(modalities, "audio")
	}

	return modalities
}

// SearchByImage performs image-to-text or image-to-image search
func (mse *MultiModalSearchEngine) SearchByImage(ctx context.Context, imageData []byte, options *SearchOptions) (*SearchResponse, error) {
	query := &MultiModalQuery{
		Image:     base64.StdEncoding.EncodeToString(imageData),
		ImageType: "base64",
		Modality:  "image",
	}

	return mse.SearchMultiModal(ctx, query, options)
}

// SearchByAudio performs audio-to-text or audio-to-audio search
func (mse *MultiModalSearchEngine) SearchByAudio(ctx context.Context, audioData []byte, options *SearchOptions) (*SearchResponse, error) {
	query := &MultiModalQuery{
		Audio:     base64.StdEncoding.EncodeToString(audioData),
		AudioType: "base64",
		Modality:  "audio",
	}

	return mse.SearchMultiModal(ctx, query, options)
}

// SearchCrossModal performs cross-modal search (e.g., text query for images)
func (mse *MultiModalSearchEngine) SearchCrossModal(ctx context.Context, text string, targetModality string, options *SearchOptions) (*SearchResponse, error) {
	query := &MultiModalQuery{
		Text:     text,
		Modality: "text",
		Metadata: map[string]interface{}{
			"target_modality": targetModality,
		},
	}

	return mse.SearchMultiModal(ctx, query, options)
}
