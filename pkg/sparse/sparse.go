// Package sparse provides sparse vector search using TF-IDF and BM25 algorithms
// for high-quality lexical/keyword search capabilities.
package sparse

import (
	"fmt"
	"math"
	"sort"
	"strings"
	"unicode"

	"github.com/adarshkumardalai/urjja/pkg/index"
)

// SparseIndex implements sparse vector search using TF-IDF and BM25 algorithms
type SparseIndex struct {
	// Document storage
	documents map[uint64]Document

	// Inverted index: term -> document IDs and frequencies
	invertedIndex map[string]PostingList

	// Vocabulary and statistics
	vocabulary   map[string]int // term -> term ID
	termCounts   map[string]int // term -> total document frequency
	docCount     int            // Total number of documents
	avgDocLength float64        // Average document length

	// Configuration
	config SparseConfig
}

// Document represents a document with its terms and frequencies
type Document struct {
	ID     uint64
	Terms  map[string]int // term -> frequency in this document
	Length int            // Total number of terms in document
}

// PostingList represents the posting list for a term
type PostingList struct {
	DocumentFreqs map[uint64]int // document ID -> term frequency in that document
	DocFreq       int            // Number of documents containing this term
}

// SparseConfig holds configuration for sparse search
type SparseConfig struct {
	// BM25 parameters
	K1 float64 // Term frequency saturation parameter (typically 1.2-2.0)
	B  float64 // Length normalization parameter (typically 0.75)

	// Text processing
	MinTermLength int  // Minimum term length to index
	MaxTermLength int  // Maximum term length to index
	CaseSensitive bool // Whether to preserve case

	// Performance
	MaxTermsPerDoc int // Maximum terms to consider per document
}

// DefaultSparseConfig returns sensible defaults for sparse search
func DefaultSparseConfig() SparseConfig {
	return SparseConfig{
		K1:             1.2,  // Standard BM25 parameter
		B:              0.75, // Standard BM25 parameter
		MinTermLength:  2,    // Ignore single characters
		MaxTermLength:  50,   // Ignore very long tokens
		CaseSensitive:  false,
		MaxTermsPerDoc: 10000, // Reasonable limit for memory usage
	}
}

// NewSparseIndex creates a new sparse vector search index
func NewSparseIndex() *SparseIndex {
	return NewSparseIndexWithConfig(DefaultSparseConfig())
}

// NewSparseIndexWithConfig creates a sparse index with custom configuration
func NewSparseIndexWithConfig(config SparseConfig) *SparseIndex {
	return &SparseIndex{
		documents:     make(map[uint64]Document),
		invertedIndex: make(map[string]PostingList),
		vocabulary:    make(map[string]int),
		termCounts:    make(map[string]int),
		config:        config,
	}
}

// Add adds a document to the sparse index
func (s *SparseIndex) Add(id uint64, text string) error {
	// Tokenize and process text
	terms := s.tokenize(text)
	if len(terms) == 0 {
		return nil // Empty document, skip
	}

	// Limit terms per document for memory safety
	if len(terms) > s.config.MaxTermsPerDoc {
		terms = terms[:s.config.MaxTermsPerDoc]
	}

	// Count term frequencies
	termFreqs := make(map[string]int)
	for _, term := range terms {
		termFreqs[term]++
	}

	// Remove existing document if it exists
	if existingDoc, exists := s.documents[id]; exists {
		s.removeDocumentFromIndex(existingDoc)
		s.docCount--
	}

	// Create new document
	doc := Document{
		ID:     id,
		Terms:  termFreqs,
		Length: len(terms),
	}

	// Add to documents
	s.documents[id] = doc
	s.docCount++

	// Update inverted index
	for term, freq := range termFreqs {
		// Add to vocabulary if new
		if _, exists := s.vocabulary[term]; !exists {
			s.vocabulary[term] = len(s.vocabulary)
		}

		// Update inverted index
		if postingList, exists := s.invertedIndex[term]; exists {
			// Term exists, update posting list
			if _, docExists := postingList.DocumentFreqs[id]; !docExists {
				postingList.DocFreq++
			}
			postingList.DocumentFreqs[id] = freq
			s.invertedIndex[term] = postingList
		} else {
			// New term, create posting list
			s.invertedIndex[term] = PostingList{
				DocumentFreqs: map[uint64]int{id: freq},
				DocFreq:       1,
			}
		}

		// Update term counts
		s.termCounts[term]++
	}

	// Update average document length
	s.updateAvgDocLength()

	return nil
}

// tokenize converts text into normalized terms
func (s *SparseIndex) tokenize(text string) []string {
	if !s.config.CaseSensitive {
		text = strings.ToLower(text)
	}

	var terms []string
	var currentTerm strings.Builder

	for _, r := range text {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			currentTerm.WriteRune(r)
		} else {
			// End of term
			if currentTerm.Len() > 0 {
				term := currentTerm.String()
				if len(term) >= s.config.MinTermLength && len(term) <= s.config.MaxTermLength {
					terms = append(terms, term)
				}
				currentTerm.Reset()
			}
		}
	}

	// Handle final term
	if currentTerm.Len() > 0 {
		term := currentTerm.String()
		if len(term) >= s.config.MinTermLength && len(term) <= s.config.MaxTermLength {
			terms = append(terms, term)
		}
	}

	return terms
}

// removeDocumentFromIndex removes a document from the inverted index
func (s *SparseIndex) removeDocumentFromIndex(doc Document) {
	for term := range doc.Terms {
		if postingList, exists := s.invertedIndex[term]; exists {
			delete(postingList.DocumentFreqs, doc.ID)
			postingList.DocFreq--

			if postingList.DocFreq <= 0 {
				// Remove term entirely if no documents contain it
				delete(s.invertedIndex, term)
				delete(s.vocabulary, term)
				delete(s.termCounts, term)
			} else {
				s.invertedIndex[term] = postingList
				s.termCounts[term]--
			}
		}
	}
}

// updateAvgDocLength recalculates the average document length
func (s *SparseIndex) updateAvgDocLength() {
	if s.docCount == 0 {
		s.avgDocLength = 0
		return
	}

	totalLength := 0
	for _, doc := range s.documents {
		totalLength += doc.Length
	}

	s.avgDocLength = float64(totalLength) / float64(s.docCount)
}

// Search performs BM25-based sparse vector search
func (s *SparseIndex) Search(query string, k int) (index.SearchResults, error) {
	if k <= 0 {
		return nil, fmt.Errorf("k must be positive")
	}

	if s.docCount == 0 {
		return index.SearchResults{}, nil
	}

	// Tokenize query
	queryTerms := s.tokenize(query)
	if len(queryTerms) == 0 {
		return index.SearchResults{}, nil
	}

	// Calculate BM25 scores for all candidate documents
	scores := make(map[uint64]float64)

	for _, term := range queryTerms {
		if postingList, exists := s.invertedIndex[term]; exists {
			// Calculate IDF for this term
			idf := s.calculateIDF(postingList.DocFreq)

			// Score all documents containing this term
			for docID, termFreq := range postingList.DocumentFreqs {
				doc := s.documents[docID]

				// Calculate BM25 component for this term
				bm25Component := s.calculateBM25Component(termFreq, doc.Length, idf)

				scores[docID] += bm25Component
			}
		}
	}

	// Convert scores to search results
	results := make(index.SearchResults, 0, len(scores))
	for docID, score := range scores {
		results = append(results, index.SearchResult{
			ID:       docID,
			Distance: float32(score), // For sparse search, higher scores are better
		})
	}

	// Sort by score (descending - higher is better for sparse search)
	sort.Slice(results, func(i, j int) bool {
		return results[i].Distance > results[j].Distance
	})

	// Return top k results
	if len(results) > k {
		results = results[:k]
	}

	return results, nil
}

// calculateIDF calculates the Inverse Document Frequency
func (s *SparseIndex) calculateIDF(docFreq int) float64 {
	if docFreq <= 0 {
		return 0.0
	}

	// Standard IDF formula: log((N - df + 0.5) / (df + 0.5))
	// where N is total documents and df is document frequency
	numerator := float64(s.docCount-docFreq) + 0.5
	denominator := float64(docFreq) + 0.5

	if denominator <= 0 {
		return 0.0
	}

	return math.Log(numerator / denominator)
}

// calculateBM25Component calculates the BM25 component for a term
func (s *SparseIndex) calculateBM25Component(termFreq int, docLength int, idf float64) float64 {
	// BM25 formula: IDF * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * (|d| / avgdl)))
	tf := float64(termFreq)
	dl := float64(docLength)

	numerator := tf * (s.config.K1 + 1.0)
	denominator := tf + s.config.K1*(1.0-s.config.B+s.config.B*(dl/s.avgDocLength))

	if denominator <= 0 {
		return 0.0
	}

	return idf * (numerator / denominator)
}

// Remove removes a document from the sparse index
func (s *SparseIndex) Remove(id uint64) error {
	if doc, exists := s.documents[id]; exists {
		s.removeDocumentFromIndex(doc)
		delete(s.documents, id)
		s.docCount--
		s.updateAvgDocLength()
	}

	return nil // No error even if document doesn't exist
}

// Size returns the number of documents in the index
func (s *SparseIndex) Size() int {
	return s.docCount
}

// Build optimizes the sparse index (no-op for now)
func (s *SparseIndex) Build() error {
	return nil // Sparse index doesn't require building
}

// SparseIndexStats contains statistics about the sparse index
type SparseIndexStats struct {
	DocumentCount  int     // Number of documents
	VocabularySize int     // Number of unique terms
	AvgDocLength   float64 // Average document length
	TotalTerms     int     // Total number of term occurrences
	MemoryUsage    int64   // Estimated memory usage
}

// Stats returns statistics about the sparse index
func (s *SparseIndex) Stats() SparseIndexStats {
	totalTerms := 0
	for _, count := range s.termCounts {
		totalTerms += count
	}

	// Estimate memory usage
	memoryUsage := int64(0)
	memoryUsage += int64(len(s.documents)) * 32     // Document overhead
	memoryUsage += int64(len(s.vocabulary)) * 16    // Vocabulary overhead
	memoryUsage += int64(len(s.invertedIndex)) * 64 // Inverted index overhead

	return SparseIndexStats{
		DocumentCount:  s.docCount,
		VocabularySize: len(s.vocabulary),
		AvgDocLength:   s.avgDocLength,
		TotalTerms:     totalTerms,
		MemoryUsage:    memoryUsage,
	}
}
