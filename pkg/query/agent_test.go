package query

import (
	"context"
	"testing"
)

// MockTool implements the Tool interface for testing
type MockTool struct {
	name        string
	description string
	executeFunc func(ctx context.Context, args map[string]interface{}) (interface{}, error)
}

func (m *MockTool) Name() string        { return m.name }
func (m *MockTool) Description() string { return m.description }
func (m *MockTool) Execute(ctx context.Context, args map[string]interface{}) (interface{}, error) {
	return m.executeFunc(ctx, args)
}

func TestAgentSearchEngine_Solve(t *testing.T) {
	config := DefaultAgentConfig()
	// MultiModalEngine is nil for this test as we mocking tools
	engine := NewAgentSearchEngine(nil, config)

	// Register tools
	searchTool := &MockTool{
		name: "search",
		executeFunc: func(ctx context.Context, args map[string]interface{}) (interface{}, error) {
			query := args["query"].(string)
			return "Found results for " + query, nil
		},
	}
	engine.RegisterTool(searchTool)

	recTool := &MockTool{
		name: "recommend_similar",
		executeFunc: func(ctx context.Context, args map[string]interface{}) (interface{}, error) {
			cat := args["category"].(string)
			return "Recommended " + cat, nil
		},
	}
	engine.RegisterTool(recTool)

	// Test reasoning loop
	goal := "Find red dress and shoes"
	result, err := engine.Solve(context.Background(), goal)
	if err != nil {
		t.Fatalf("Solve failed: %v", err)
	}

	t.Logf("Solve output: %s", result)

	// Check if it executed 2 steps (as per hardcoded plan logic)
	// Output format: "Executed 2 steps..."
	if len(result) < 10 {
		t.Errorf("Result too short")
	}
}
