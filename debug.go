package main

import (
	"fmt"
	"os"

	"github.com/adarshkumardalai/urjja/pkg/index"
	"github.com/adarshkumardalai/urjja/pkg/vector"
)

func main() {
	config := index.DefaultHNSWConfig()
	hnswIndex := index.NewHNSWIndex(config)

	// Simple test with 3 vectors
	testVectors := []vector.Vector{
		{1, 0, 0}, // ID: 0
		{0, 1, 0}, // ID: 1
		{0, 0, 1}, // ID: 2
	}

	// Add vectors with debugging
	for i, vec := range testVectors {
		fmt.Printf("Adding vector %d: %v\n", i, vec)
		err := hnswIndex.Add(uint64(i), vec)
		if err != nil {
			fmt.Printf("Failed to add vector %d: %v\n", i, err)
			os.Exit(1)
		}
		fmt.Printf("Successfully added vector %d\n", i)
	}

	// Debug graph structure
	fmt.Printf("\n=== Graph Structure ===\n")
	fmt.Printf("Total nodes: %d\n", hnswIndex.Size())
	// We can't access private fields, so let's check through search

	// Try searching for each vector to see what we get
	fmt.Printf("\n=== Search Tests ===\n")
	for i, vec := range testVectors {
		fmt.Printf("Searching for vector %d: %v\n", i, vec)
		results, err := hnswIndex.Search(vec, 3)
		if err != nil {
			fmt.Printf("  Search failed: %v\n", err)
			continue
		}

		fmt.Printf("  Results:\n")
		for j, result := range results {
			fmt.Printf("    [%d] ID: %d, Distance: %f\n", j, result.ID, result.Distance)
		}

		if len(results) > 0 && results[0].ID != uint64(i) {
			fmt.Printf("  WARNING: Expected ID %d first, got ID %d\n", i, results[0].ID)
		}
		fmt.Println()
	}

	// Final test: search for first vector
	fmt.Printf("\n=== Final Test ===\n")
	query := testVectors[0] // Should find ID: 0 with distance 0
	fmt.Printf("Searching for: %v\n", query)

	results, err := hnswIndex.Search(query, 3)
	if err != nil {
		fmt.Printf("Search failed: %v\n", err)
		os.Exit(1)
	}

	fmt.Printf("Found %d results:\n", len(results))
	for i, result := range results {
		fmt.Printf("  [%d] ID: %d, Distance: %f\n", i, result.ID, result.Distance)
	}

	// Check if first result is exact match
	if len(results) > 0 && results[0].Distance > 1e-6 {
		fmt.Printf("Expected exact match, got distance %f\n", results[0].Distance)
	} else if len(results) > 0 {
		fmt.Printf("SUCCESS: Found exact match with distance %f\n", results[0].Distance)
	} else {
		fmt.Printf("ERROR: No results found\n")
	}
}
