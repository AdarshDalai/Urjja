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

	// Test vectors
	testVectors := []vector.Vector{
		{1, 0, 0}, // ID: 0
		{0, 1, 0}, // ID: 1
		{0, 0, 1}, // ID: 2
	}

	// Add vectors one by one and test search after each
	for i, vec := range testVectors {
		fmt.Printf("\n=== Adding vector %d: %v ===\n", i, vec)

		err := hnswIndex.Add(uint64(i), vec)
		if err != nil {
			fmt.Printf("Failed to add vector %d: %v\n", i, err)
			os.Exit(1)
		}

		fmt.Printf("Index now has %d vectors\n", hnswIndex.Size())

		// Search for all vectors added so far
		for j := 0; j <= i; j++ {
			query := testVectors[j]
			fmt.Printf("  Searching for vector %d: %v\n", j, query)

			results, err := hnswIndex.Search(query, 5)
			if err != nil {
				fmt.Printf("    Search failed: %v\n", err)
				continue
			}

			if len(results) == 0 {
				fmt.Printf("    No results found!\n")
				continue
			}

			fmt.Printf("    Found %d results:\n", len(results))
			for k, result := range results {
				fmt.Printf("      [%d] ID: %d, Distance: %f", k, result.ID, result.Distance)
				if result.ID == uint64(j) && result.Distance < 1e-6 {
					fmt.Printf(" ✓ EXACT MATCH")
				} else if result.ID == uint64(j) {
					fmt.Printf(" ⚠ SAME ID BUT WRONG DISTANCE")
				}
				fmt.Printf("\n")
			}

			// Check if we found the exact match
			found_exact := false
			for _, result := range results {
				if result.ID == uint64(j) && result.Distance < 1e-6 {
					found_exact = true
					break
				}
			}

			if !found_exact {
				fmt.Printf("    ❌ ERROR: Could not find exact match for vector %d\n", j)
			}
		}
	}
}
