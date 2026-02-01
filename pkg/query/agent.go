// Package query provides AI agent integration for autonomous search workflows
package query

import (
	"context"
	"fmt"
	"strings"
	"time"

	"github.com/adarshkumardalai/urjja/pkg/vector"
)

// Tool defines an action that the agent can execute
type Tool interface {
	Name() string
	Description() string
	Execute(ctx context.Context, args map[string]interface{}) (interface{}, error)
}

// AgentSearchEngine provides AI agent-aware search capabilities with tool use
type AgentSearchEngine struct {
	// Composition instead of embedding for clearer ownership
	multiModalEngine *MultiModalSearchEngine

	// Agent-specific configuration
	agentConfig AgentConfig

	// Memory and context
	conversationMemory *ConversationMemory
	contextWindow      *ContextWindow

	// Available tools
	tools map[string]Tool
}

// RegisterTool adds a tool to the agent's capabilities
func (ase *AgentSearchEngine) RegisterTool(tool Tool) {
	if ase.tools == nil {
		ase.tools = make(map[string]Tool)
	}
	ase.tools[tool.Name()] = tool
}

// AgentConfig holds configuration for AI agent integration
type AgentConfig struct {
	// Agent behavior settings
	EnableMemory        bool // Enable conversation memory
	EnableContextWindow bool // Enable context window management
	MaxMemoryEntries    int  // Maximum memory entries
	ContextWindowSize   int  // Context window size

	// Search personalization
	EnablePersonalization bool    // Enable search personalization
	LearningRate          float32 // Learning rate for personalization

	// Response generation
	EnableExplanations bool   // Generate search explanations
	ExplanationStyle   string // "detailed", "concise", "technical"

	// Timeouts
	ReasoningTimeout time.Duration // Timeout for reasoning steps
	MemoryTimeout    time.Duration // Timeout for memory operations
}

// DefaultAgentConfig returns sensible defaults for AI agents
func DefaultAgentConfig() AgentConfig {
	return AgentConfig{
		EnableMemory:          true,
		EnableContextWindow:   true,
		MaxMemoryEntries:      1000,
		ContextWindowSize:     10,
		EnablePersonalization: true,
		LearningRate:          0.1,
		EnableExplanations:    true,
		ExplanationStyle:      "detailed",
		ReasoningTimeout:      10 * time.Second,
		MemoryTimeout:         5 * time.Second,
	}
}

// ConversationMemory maintains agent conversation history
type ConversationMemory struct {
	entries []MemoryEntry
	maxSize int
}

// MemoryEntry represents a single memory entry
type MemoryEntry struct {
	Timestamp time.Time              `json:"timestamp"`
	Query     string                 `json:"query"`
	Results   []SearchResult         `json:"results"`
	Context   map[string]interface{} `json:"context,omitempty"`
	Feedback  *SearchFeedback        `json:"feedback,omitempty"`
}

// ContextWindow maintains recent search context
type ContextWindow struct {
	queries []string
	maxSize int
}

// SearchFeedback represents user feedback on search results
type SearchFeedback struct {
	Relevance map[uint64]float32 `json:"relevance"` // ID -> relevance score
	Clicks    []uint64           `json:"clicks"`    // Clicked result IDs
	Dwell     map[uint64]float32 `json:"dwell"`     // ID -> dwell time
	Explicit  string             `json:"explicit"`  // Explicit feedback text
}

// AgentSearchRequest represents a search request from an AI agent
type AgentSearchRequest struct {
	// Query information
	Query     string `json:"query"`
	QueryType string `json:"query_type"` // "informational", "navigational", "transactional"

	// Agent context
	AgentID        string `json:"agent_id"`
	SessionID      string `json:"session_id"`
	ConversationID string `json:"conversation_id"`

	// Search preferences
	Options     *SearchOptions         `json:"options,omitempty"`
	Preferences map[string]interface{} `json:"preferences,omitempty"`

	// Context from previous interactions
	PreviousQueries []string               `json:"previous_queries,omitempty"`
	CurrentContext  map[string]interface{} `json:"current_context,omitempty"`

	// Multi-modal components
	MultiModal *MultiModalQuery `json:"multimodal,omitempty"`
}

// AgentSearchResponse extends SearchResponse with agent-specific information
type AgentSearchResponse struct {
	*SearchResponse

	// Agent-specific data
	Reasoning      string   `json:"reasoning,omitempty"`
	Explanation    string   `json:"explanation,omitempty"`
	Confidence     float32  `json:"confidence"`
	Suggestions    []string `json:"suggestions,omitempty"`
	RelatedQueries []string `json:"related_queries,omitempty"`

	// Memory and learning
	MemoryUpdated  bool            `json:"memory_updated"`
	LearningSignal *LearningSignal `json:"learning_signal,omitempty"`
}

// LearningSignal contains information for model improvement
type LearningSignal struct {
	QueryEmbedding      vector.Vector          `json:"-"` // Don't serialize large vectors
	ResultRelevance     map[uint64]float32     `json:"result_relevance"`
	SearchPatterns      []string               `json:"search_patterns"`
	UserPreferences     map[string]interface{} `json:"user_preferences"`
	ImprovalSuggestions []string               `json:"improvement_suggestions"`
}

// NewAgentSearchEngine creates a new AI agent-aware search engine
func NewAgentSearchEngine(
	multiModal *MultiModalSearchEngine,
	config AgentConfig,
) *AgentSearchEngine {
	engine := &AgentSearchEngine{
		multiModalEngine: multiModal,
		agentConfig:      config,
	}

	if config.EnableMemory {
		engine.conversationMemory = &ConversationMemory{
			entries: make([]MemoryEntry, 0),
			maxSize: config.MaxMemoryEntries,
		}
	}

	if config.EnableContextWindow {
		engine.contextWindow = &ContextWindow{
			queries: make([]string, 0),
			maxSize: config.ContextWindowSize,
		}
	}

	return engine
}

// Delegation methods to maintain API compatibility
func (ase *AgentSearchEngine) Search(ctx context.Context, query string, options *SearchOptions) (*SearchResponse, error) {
	return ase.multiModalEngine.Search(ctx, query, options)
}

func (ase *AgentSearchEngine) SearchMultiModal(ctx context.Context, query *MultiModalQuery, options *SearchOptions) (*SearchResponse, error) {
	return ase.multiModalEngine.SearchMultiModal(ctx, query, options)
}

func (ase *AgentSearchEngine) SearchWithEmbedding(ctx context.Context, embedding vector.Vector, k int) (*SearchResponse, error) {
	return ase.multiModalEngine.SearchWithEmbedding(ctx, embedding, k)
}

// SearchForAgent performs search optimized for AI agents
func (ase *AgentSearchEngine) SearchForAgent(ctx context.Context, request *AgentSearchRequest) (*AgentSearchResponse, error) {
	if request == nil {
		return nil, fmt.Errorf("search request cannot be nil")
	}

	startTime := time.Now()

	// Update context window
	if ase.contextWindow != nil {
		ase.contextWindow.Add(request.Query)
	}

	// Generate reasoning about the query
	reasoning, err := ase.generateReasoning(ctx, request)
	if err != nil {
		return nil, fmt.Errorf("failed to generate reasoning: %w", err)
	}

	// Enhance query based on agent context
	enhancedQuery, err := ase.enhanceQuery(ctx, request)
	if err != nil {
		return nil, fmt.Errorf("failed to enhance query: %w", err)
	}

	// Perform the search
	var response *SearchResponse
	if request.MultiModal != nil {
		response, err = ase.multiModalEngine.SearchMultiModal(ctx, request.MultiModal, request.Options)
	} else {
		response, err = ase.multiModalEngine.Search(ctx, enhancedQuery, request.Options)
	}

	if err != nil {
		return nil, fmt.Errorf("search failed: %w", err)
	}

	// Generate explanation if enabled
	var explanation string
	if ase.agentConfig.EnableExplanations {
		explanation = ase.generateExplanation(request, response, reasoning)
	}

	// Calculate confidence score
	confidence := ase.calculateConfidence(response, request)

	// Generate suggestions and related queries
	suggestions := ase.generateSuggestions(request, response)
	relatedQueries := ase.generateRelatedQueries(request, response)

	// Update memory
	memoryUpdated := false
	if ase.conversationMemory != nil {
		ase.updateMemory(request, response.Results)
		memoryUpdated = true
	}

	// Generate learning signal
	learningSignal := ase.generateLearningSignal(request, response)

	agentResponse := &AgentSearchResponse{
		SearchResponse: response,
		Reasoning:      reasoning,
		Explanation:    explanation,
		Confidence:     confidence,
		Suggestions:    suggestions,
		RelatedQueries: relatedQueries,
		MemoryUpdated:  memoryUpdated,
		LearningSignal: learningSignal,
	}

	// Update timing
	agentResponse.QueryTime = time.Since(startTime)

	return agentResponse, nil
}

// generateReasoning generates reasoning about the search query
func (ase *AgentSearchEngine) generateReasoning(ctx context.Context, request *AgentSearchRequest) (string, error) {
	// Create reasoning context with timeout
	reasoningCtx, cancel := context.WithTimeout(ctx, ase.agentConfig.ReasoningTimeout)
	defer cancel()

	// Analyze query type and intent
	queryType := ase.analyzeQueryType(request.Query)
	intent := ase.extractIntent(request.Query)

	// Consider conversation context
	contextualFactors := ase.analyzeContext(request)

	reasoning := fmt.Sprintf(
		"Query Analysis: Type=%s, Intent=%s. Context: %s. Search strategy: %s",
		queryType,
		intent,
		contextualFactors,
		ase.determineSearchStrategy(queryType, intent),
	)

	// Check if reasoning context was cancelled
	select {
	case <-reasoningCtx.Done():
		return reasoning + " (reasoning truncated due to timeout)", reasoningCtx.Err()
	default:
		return reasoning, nil
	}
}

// enhanceQuery enhances the query based on agent context and memory
func (ase *AgentSearchEngine) enhanceQuery(ctx context.Context, request *AgentSearchRequest) (string, error) {
	enhanced := request.Query

	// Add context from conversation memory
	if ase.conversationMemory != nil && len(ase.conversationMemory.entries) > 0 {
		recentEntries := ase.conversationMemory.GetRecent(3)
		contextTerms := ase.extractContextTerms(recentEntries)

		if len(contextTerms) > 0 {
			enhanced = fmt.Sprintf("%s (context: %s)", enhanced, strings.Join(contextTerms, ", "))
		}
	}

	// Add personalization based on previous searches
	if ase.agentConfig.EnablePersonalization {
		personalizedTerms := ase.extractPersonalizationTerms(request.AgentID)
		if len(personalizedTerms) > 0 {
			enhanced = fmt.Sprintf("%s %s", enhanced, strings.Join(personalizedTerms, " "))
		}
	}

	return enhanced, nil
}

// generateExplanation generates a human-readable explanation of the search results
func (ase *AgentSearchEngine) generateExplanation(request *AgentSearchRequest, response *SearchResponse, reasoning string) string {
	var explanation strings.Builder

	switch ase.agentConfig.ExplanationStyle {
	case "concise":
		explanation.WriteString(fmt.Sprintf("Found %d results in %v. ",
			response.ResultSize, response.QueryTime))

	case "technical":
		explanation.WriteString(fmt.Sprintf("Vector search completed: %d results, %v latency. ",
			response.ResultSize, response.QueryTime))
		explanation.WriteString(fmt.Sprintf("Reasoning: %s. ", reasoning))

	default: // detailed
		explanation.WriteString(fmt.Sprintf("I searched for \"%s\" and found %d relevant results in %v. ",
			response.Query, response.ResultSize, response.QueryTime))
		explanation.WriteString(fmt.Sprintf("My reasoning: %s. ", reasoning))

		if response.ResultSize > 0 {
			explanation.WriteString("The top results appear highly relevant based on semantic similarity. ")
		}
	}

	return explanation.String()
}

// calculateConfidence calculates confidence in the search results
func (ase *AgentSearchEngine) calculateConfidence(response *SearchResponse, request *AgentSearchRequest) float32 {
	if len(response.Results) == 0 {
		return 0.0
	}

	// Base confidence on top result score and result diversity
	topScore := response.Results[0].Score

	// Calculate score distribution
	var avgScore float32
	for _, result := range response.Results {
		avgScore += result.Score
	}
	avgScore /= float32(len(response.Results))

	// Higher confidence if top result is significantly better than average
	scoreSpread := topScore - avgScore
	confidence := topScore * (1.0 + scoreSpread)

	// Cap at 1.0
	if confidence > 1.0 {
		confidence = 1.0
	}

	return confidence
}

// generateSuggestions generates search suggestions for the agent
func (ase *AgentSearchEngine) generateSuggestions(request *AgentSearchRequest, response *SearchResponse) []string {
	suggestions := []string{}

	// Suggest query refinements based on results
	if len(response.Results) == 0 {
		suggestions = append(suggestions, "Try broader search terms")
		suggestions = append(suggestions, "Check spelling and try synonyms")
	} else if len(response.Results) > 50 {
		suggestions = append(suggestions, "Add more specific terms to narrow results")
		suggestions = append(suggestions, "Use filters to refine results")
	}

	// Context-based suggestions
	if ase.contextWindow != nil && len(ase.contextWindow.queries) > 1 {
		suggestions = append(suggestions, "Try combining with previous query terms")
	}

	return suggestions
}

// generateRelatedQueries generates related query suggestions
func (ase *AgentSearchEngine) generateRelatedQueries(request *AgentSearchRequest, response *SearchResponse) []string {
	related := []string{}

	// Simple related query generation based on query terms
	queryTerms := strings.Fields(strings.ToLower(request.Query))

	if len(queryTerms) > 1 {
		// Suggest partial queries
		for i := range queryTerms {
			if i < len(queryTerms)-1 {
				related = append(related, strings.Join(queryTerms[:i+1], " "))
			}
		}
	}

	// Add domain-specific related queries based on results
	if len(response.Results) > 0 {
		related = append(related, fmt.Sprintf("%s examples", request.Query))
		related = append(related, fmt.Sprintf("%s tutorial", request.Query))
		related = append(related, fmt.Sprintf("how to %s", request.Query))
	}

	return related
}

// updateMemory updates the conversation memory with the search interaction
func (ase *AgentSearchEngine) updateMemory(request *AgentSearchRequest, results []SearchResult) {
	if ase.conversationMemory == nil {
		return
	}

	entry := MemoryEntry{
		Timestamp: time.Now(),
		Query:     request.Query,
		Results:   results,
		Context: map[string]interface{}{
			"agent_id":        request.AgentID,
			"session_id":      request.SessionID,
			"conversation_id": request.ConversationID,
		},
	}

	ase.conversationMemory.Add(entry)
}

// generateLearningSignal generates signals for improving the search engine
func (ase *AgentSearchEngine) generateLearningSignal(request *AgentSearchRequest, response *SearchResponse) *LearningSignal {
	signal := &LearningSignal{
		ResultRelevance:     make(map[uint64]float32),
		SearchPatterns:      []string{},
		UserPreferences:     make(map[string]interface{}),
		ImprovalSuggestions: []string{},
	}

	// Extract relevance signals from result scores
	for _, result := range response.Results {
		signal.ResultRelevance[result.ID] = result.Score
	}

	// Identify search patterns
	if ase.contextWindow != nil {
		signal.SearchPatterns = ase.contextWindow.queries
	}

	// Extract user preferences
	if request.Preferences != nil {
		signal.UserPreferences = request.Preferences
	}

	// Generate improvement suggestions
	if response.ResultSize == 0 {
		signal.ImprovalSuggestions = append(signal.ImprovalSuggestions,
			"Consider expanding the index with more diverse content")
	}

	return signal
}

// Helper methods for query analysis

func (ase *AgentSearchEngine) analyzeQueryType(query string) string {
	query = strings.ToLower(query)

	if strings.Contains(query, "how to") || strings.Contains(query, "what is") {
		return "informational"
	}
	if strings.Contains(query, "buy") || strings.Contains(query, "purchase") {
		return "transactional"
	}
	if strings.Contains(query, "find") || strings.Contains(query, "locate") {
		return "navigational"
	}

	return "informational" // default
}

func (ase *AgentSearchEngine) extractIntent(query string) string {
	// Simple intent extraction - in practice, use NLP models
	if strings.Contains(strings.ToLower(query), "learn") {
		return "learning"
	}
	if strings.Contains(strings.ToLower(query), "solve") {
		return "problem-solving"
	}

	return "general"
}

func (ase *AgentSearchEngine) analyzeContext(request *AgentSearchRequest) string {
	factors := []string{}

	if len(request.PreviousQueries) > 0 {
		factors = append(factors, fmt.Sprintf("%d previous queries", len(request.PreviousQueries)))
	}

	if len(request.CurrentContext) > 0 {
		factors = append(factors, "rich context available")
	}

	if len(factors) == 0 {
		return "minimal context"
	}

	return strings.Join(factors, ", ")
}

func (ase *AgentSearchEngine) determineSearchStrategy(queryType, intent string) string {
	return fmt.Sprintf("semantic search optimized for %s queries with %s intent", queryType, intent)
}

func (ase *AgentSearchEngine) extractContextTerms(entries []MemoryEntry) []string {
	terms := []string{}

	for _, entry := range entries {
		queryWords := strings.Fields(strings.ToLower(entry.Query))
		terms = append(terms, queryWords...)
	}

	// Remove duplicates and limit
	uniqueTerms := make(map[string]bool)
	for _, term := range terms {
		if len(term) > 2 { // Skip very short terms
			uniqueTerms[term] = true
		}
	}

	result := []string{}
	for term := range uniqueTerms {
		result = append(result, term)
		if len(result) >= 5 { // Limit context terms
			break
		}
	}

	return result
}

func (ase *AgentSearchEngine) extractPersonalizationTerms(agentID string) []string {
	// Placeholder for personalization - would use machine learning models
	return []string{}
}

// Memory and Context Window methods

func (cm *ConversationMemory) Add(entry MemoryEntry) {
	cm.entries = append(cm.entries, entry)

	// Remove oldest entries if exceeding max size
	if len(cm.entries) > cm.maxSize {
		cm.entries = cm.entries[len(cm.entries)-cm.maxSize:]
	}
}

func (cm *ConversationMemory) GetRecent(count int) []MemoryEntry {
	if count > len(cm.entries) {
		count = len(cm.entries)
	}

	if count == 0 {
		return []MemoryEntry{}
	}

	return cm.entries[len(cm.entries)-count:]
}

func (cw *ContextWindow) Add(query string) {
	cw.queries = append(cw.queries, query)

	// Remove oldest queries if exceeding max size
	if len(cw.queries) > cw.maxSize {
		cw.queries = cw.queries[len(cw.queries)-cw.maxSize:]
	}
}

func (cw *ContextWindow) GetQueries() []string {
	return cw.queries
}

// PlanStep represents a single step in the agent's plan
type PlanStep struct {
	ToolName string
	Args     map[string]interface{}
	Reason   string
}

// Solve executes a complex goal by breaking it down into steps and executing tools
// This implements the Plan -> Execute -> Refine loop
func (ase *AgentSearchEngine) Solve(ctx context.Context, goal string) (string, error) {
	// 1. Plan: For now, we use a simple heuristic planner for demonstration.
	// In a real system, this would call an LLM.
	plan, err := ase.plan(ctx, goal)
	if err != nil {
		return "", err
	}

	results := make([]string, 0)

	// 2. Execute
	for i, step := range plan {
		tool, exists := ase.tools[step.ToolName]
		if !exists {
			return "", fmt.Errorf("tool not found: %s", step.ToolName)
		}

		output, err := tool.Execute(ctx, step.Args)
		if err != nil {
			return "", fmt.Errorf("step %d (%s) failed: %w", i, step.ToolName, err)
		}

		results = append(results, fmt.Sprintf("Step %d: %v", i+1, output))

		// Refine / Update context (simplified)
		// ase.updateContext(output)
	}

	// 3. Synthesize final answer
	return fmt.Sprintf("Executed %d steps. Results: %v", len(plan), results), nil
}

// plan generates a sequence of actions based on the goal
// This acts as a mock "LLM Planner"
func (ase *AgentSearchEngine) plan(ctx context.Context, goal string) ([]PlanStep, error) {
	// Logic to decompose "Find X and then Y"
	// Hardcoded rule for the example: "Find red dress and shoes"

	steps := []PlanStep{}

	if strings.Contains(strings.ToLower(goal), "red dress") && strings.Contains(strings.ToLower(goal), "shoes") {
		// Step 1: Search for dress
		steps = append(steps, PlanStep{
			ToolName: "search",
			Args: map[string]interface{}{
				"query": "red dress",
			},
			Reason: "First find the main item",
		})

		// Step 2: Search for matching shoes (mock logic: assuming we take the vector from result 1)
		steps = append(steps, PlanStep{
			ToolName: "recommend_similar",
			Args: map[string]interface{}{
				"category": "shoes",
				"context":  "red dress result",
			},
			Reason: "Find complementary item",
		})
	} else {
		// Default: simple search
		steps = append(steps, PlanStep{
			ToolName: "search",
			Args: map[string]interface{}{
				"query": goal,
			},
			Reason: "Direct search",
		})
	}

	return steps, nil
}
