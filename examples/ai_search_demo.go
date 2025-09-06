// Package main demonstrates AI-powered search capabilities in Urjja
package main

import (
	"context"
	"fmt"
	"log"

	"github.com/adarshkumardalai/urjja/pkg/index"
	"github.com/adarshkumardalai/urjja/pkg/neural"
	"github.com/adarshkumardalai/urjja/pkg/query"
	"github.com/adarshkumardalai/urjja/pkg/vector"
)

func main() {
	fmt.Println("🤖 Urjja AI-Powered Search Engine Demo")
	fmt.Println("=====================================")

	// Initialize the AI-powered search stack
	searchEngine, err := initializeAISearchEngine()
	if err != nil {
		log.Fatalf("Failed to initialize AI search engine: %v", err)
	}

	// Run demonstration scenarios
	fmt.Println("\n🚀 Running AI Search Demonstrations...")

	// Demo 1: Basic semantic search
	fmt.Println("\n1️⃣ Basic Semantic Search")
	demonstrateSemanticSearch(searchEngine)

	// Demo 2: Multi-modal search
	fmt.Println("\n2️⃣ Multi-Modal Search")
	demonstrateMultiModalSearch(searchEngine)

	// Demo 3: AI Agent workflow
	fmt.Println("\n3️⃣ AI Agent Workflow")
	demonstrateAgentWorkflow(searchEngine)

	// Demo 4: Conversational search
	fmt.Println("\n4️⃣ Conversational Search")
	demonstrateConversationalSearch(searchEngine)

	fmt.Println("\n✅ AI Search Engine Demo Complete!")
}

func initializeAISearchEngine() (*query.AgentSearchEngine, error) {
	fmt.Println("🔧 Initializing AI Search Components...")

	// 1. Create vector index
	fmt.Println("   • Creating HNSW vector index...")
	hnswConfig := index.DefaultHNSWConfig()
	hnswConfig.M = 16
	hnswConfig.EfConstruction = 200
	vectorIndex := index.NewHNSWIndex(hnswConfig)

	// 2. Initialize embedding provider (mock for demo)
	fmt.Println("   • Setting up embedding provider...")
	embeddingProvider := &MockEmbeddingProvider{
		dimension: 768,
		model:     "demo-embeddings-v1",
	}

	// 3. Create base search engine
	fmt.Println("   • Creating base search engine...")
	searchConfig := query.DefaultSearchConfig()
	searchConfig.DefaultK = 10
	searchConfig.EnableCache = true
	baseEngine := query.NewSearchEngine(vectorIndex, embeddingProvider, searchConfig)

	// 4. Create multi-modal search engine
	fmt.Println("   • Setting up multi-modal capabilities...")
	multiModalConfig := query.DefaultMultiModalConfig()
	multiModalEngine := query.NewMultiModalSearchEngine(
		baseEngine,
		embeddingProvider, // text embedder
		embeddingProvider, // image embedder (mock)
		embeddingProvider, // audio embedder (mock)
		multiModalConfig,
	)

	// 5. Create AI agent search engine
	fmt.Println("   • Setting up AI agent interface...")
	agentConfig := query.DefaultAgentConfig()
	agentConfig.EnableExplanations = true
	agentConfig.ExplanationStyle = "detailed"
	agentEngine := query.NewAgentSearchEngine(multiModalEngine, agentConfig)

	// 6. Populate with sample data
	fmt.Println("   • Adding sample documents...")
	if err := populateSampleData(vectorIndex, embeddingProvider); err != nil {
		return nil, fmt.Errorf("failed to populate sample data: %w", err)
	}

	fmt.Println("✅ AI Search Engine initialized successfully!")
	return agentEngine, nil
}

func populateSampleData(index index.VectorIndex, embedder neural.EmbeddingProvider) error {
	ctx := context.Background()

	// Sample documents to index
	documents := []struct {
		id      uint64
		content string
	}{
		{1, "Machine learning is a subset of artificial intelligence that focuses on algorithms that learn from data"},
		{2, "Deep learning uses neural networks with multiple layers to model complex patterns"},
		{3, "Natural language processing enables computers to understand and generate human language"},
		{4, "Computer vision allows machines to interpret and analyze visual information"},
		{5, "Reinforcement learning teaches agents to make decisions through trial and error"},
		{6, "Vector databases store and search high-dimensional embeddings efficiently"},
		{7, "Transformer models revolutionized natural language understanding and generation"},
		{8, "Large language models like GPT can perform various text generation tasks"},
		{9, "Embeddings capture semantic meaning in numerical vector representations"},
		{10, "Similarity search finds the most relevant items based on vector distance"},
	}

	// Generate embeddings and add to index
	for _, doc := range documents {
		embedding, err := embedder.EmbedSingle(ctx, doc.content)
		if err != nil {
			return fmt.Errorf("failed to generate embedding for doc %d: %w", doc.id, err)
		}

		err = index.Add(doc.id, embedding)
		if err != nil {
			return fmt.Errorf("failed to add doc %d to index: %w", doc.id, err)
		}
	}

	return nil
}

func demonstrateSemanticSearch(engine *query.AgentSearchEngine) {
	ctx := context.Background()

	// Perform semantic search
	response, err := engine.Search(ctx, "neural networks and deep learning", nil)
	if err != nil {
		fmt.Printf("❌ Search failed: %v\n", err)
		return
	}

	fmt.Printf("   Query: \"%s\"\n", response.Query)
	fmt.Printf("   Found %d results in %v\n", response.ResultSize, response.QueryTime)

	for i, result := range response.Results[:min(3, len(response.Results))] {
		fmt.Printf("   %d. ID=%d, Score=%.4f, Distance=%.4f\n",
			i+1, result.ID, result.Score, result.Distance)
	}
}

func demonstrateMultiModalSearch(engine *query.AgentSearchEngine) {
	ctx := context.Background()

	// Create a multi-modal query
	multiQuery := &query.MultiModalQuery{
		Text:     "artificial intelligence and machine learning",
		Modality: "text",
		Weights: map[string]float32{
			"text": 1.0,
		},
	}

	options := &query.SearchOptions{
		K: 5,
	}

	response, err := engine.SearchMultiModal(ctx, multiQuery, options)
	if err != nil {
		fmt.Printf("❌ Multi-modal search failed: %v\n", err)
		return
	}

	fmt.Printf("   Multi-modal query processed in %v\n", response.QueryTime)
	fmt.Printf("   Modalities used: %v\n", response.Metadata["modalities_used"])
	fmt.Printf("   Found %d results\n", response.ResultSize)
}

func demonstrateAgentWorkflow(engine *query.AgentSearchEngine) {
	ctx := context.Background()

	// Create an agent search request
	agentRequest := &query.AgentSearchRequest{
		Query:          "How do neural networks learn from data?",
		QueryType:      "informational",
		AgentID:        "demo-agent-001",
		SessionID:      "session-123",
		ConversationID: "conv-456",
		Options: &query.SearchOptions{
			K:               5,
			IncludeMetadata: true,
			ExplainScoring:  true,
		},
		PreviousQueries: []string{"What is machine learning?"},
		CurrentContext: map[string]interface{}{
			"topic":      "AI education",
			"user_level": "beginner",
		},
	}

	response, err := engine.SearchForAgent(ctx, agentRequest)
	if err != nil {
		fmt.Printf("❌ Agent search failed: %v\n", err)
		return
	}

	fmt.Printf("   Agent Query: \"%s\"\n", agentRequest.Query)
	fmt.Printf("   Reasoning: %s\n", response.Reasoning)
	fmt.Printf("   Explanation: %s\n", response.Explanation)
	fmt.Printf("   Confidence: %.2f\n", response.Confidence)
	fmt.Printf("   Memory Updated: %v\n", response.MemoryUpdated)

	if len(response.Suggestions) > 0 {
		fmt.Printf("   Suggestions: %v\n", response.Suggestions)
	}

	if len(response.RelatedQueries) > 0 {
		fmt.Printf("   Related Queries: %v\n", response.RelatedQueries[:min(3, len(response.RelatedQueries))])
	}
}

func demonstrateConversationalSearch(engine *query.AgentSearchEngine) {
	ctx := context.Background()

	// Simulate a conversation flow
	conversations := []struct {
		query   string
		context string
	}{
		{"What is machine learning?", "introduction"},
		{"How does it relate to AI?", "clarification"},
		{"What are some practical applications?", "deep dive"},
	}

	for i, conv := range conversations {
		fmt.Printf("   Turn %d: \"%s\" (%s)\n", i+1, conv.query, conv.context)

		agentRequest := &query.AgentSearchRequest{
			Query:          conv.query,
			QueryType:      "informational",
			AgentID:        "demo-agent-conversation",
			SessionID:      "conv-session-789",
			ConversationID: "conv-demo",
			Options:        &query.SearchOptions{K: 3},
		}

		// Add previous queries for context
		if i > 0 {
			prevQueries := make([]string, i)
			for j := 0; j < i; j++ {
				prevQueries[j] = conversations[j].query
			}
			agentRequest.PreviousQueries = prevQueries
		}

		response, err := engine.SearchForAgent(ctx, agentRequest)
		if err != nil {
			fmt.Printf("      ❌ Failed: %v\n", err)
			continue
		}

		fmt.Printf("      → Found %d results (%.2f confidence)\n",
			response.ResultSize, response.Confidence)

		// Show top result
		if len(response.Results) > 0 {
			top := response.Results[0]
			fmt.Printf("      → Top: ID=%d, Score=%.3f\n", top.ID, top.Score)
		}
	}
}

// Mock embedding provider for demonstration
type MockEmbeddingProvider struct {
	dimension int
	model     string
}

func (m *MockEmbeddingProvider) Embed(ctx context.Context, texts []string) ([]vector.Vector, error) {
	embeddings := make([]vector.Vector, len(texts))
	for i, text := range texts {
		embedding, err := m.EmbedSingle(ctx, text)
		if err != nil {
			return nil, err
		}
		embeddings[i] = embedding
	}
	return embeddings, nil
}

func (m *MockEmbeddingProvider) EmbedSingle(ctx context.Context, text string) (vector.Vector, error) {
	// Generate deterministic embeddings based on text content
	embedding := make(vector.Vector, m.dimension)

	// Simple hash-based embedding generation for demo
	hash := simpleHash(text)
	for i := 0; i < m.dimension; i++ {
		// Create pseudo-random values based on text and position
		seed := hash + uint32(i)
		embedding[i] = float32(pseudoRandom(seed)) * 0.1
	}

	// Normalize the vector
	return normalizeVector(embedding), nil
}

func (m *MockEmbeddingProvider) Dimension() int {
	return m.dimension
}

func (m *MockEmbeddingProvider) ModelName() string {
	return m.model
}

func (m *MockEmbeddingProvider) MaxTokens() int {
	return 8192
}

// Utility functions
func simpleHash(s string) uint32 {
	hash := uint32(2166136261)
	for _, c := range s {
		hash ^= uint32(c)
		hash *= 16777619
	}
	return hash
}

func pseudoRandom(seed uint32) float64 {
	// Simple linear congruential generator
	seed = (seed*1103515245 + 12345) & 0x7fffffff
	return float64(seed) / float64(0x7fffffff)
}

func normalizeVector(v vector.Vector) vector.Vector {
	var norm float32
	for _, val := range v {
		norm += val * val
	}
	norm = float32(1.0 / (float64(norm) + 1e-8)) // Add small epsilon to avoid division by zero

	normalized := make(vector.Vector, len(v))
	for i, val := range v {
		normalized[i] = val * norm
	}
	return normalized
}

func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}
