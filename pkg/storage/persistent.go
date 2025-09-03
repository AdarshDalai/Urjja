// Package storage provides persistent storage capabilities for vector indexes,
// enabling save/load functionality with memory-mapped performance.
package storage

import (
	"bufio"
	"encoding/binary"
	"encoding/gob"
	"fmt"
	"os"
	"path/filepath"

	"github.com/adarshkumardalai/urjja/pkg/index"
	"github.com/adarshkumardalai/urjja/pkg/vector"
)

const (
	// Index file extensions
	HNSWIndexExt    = ".hnsw"
	FlatIndexExt    = ".flat"
	VectorDataExt   = ".vectors"
	MetadataExt     = ".meta"
)

// IndexMetadata contains metadata about a stored index
type IndexMetadata struct {
	IndexType    string              // "hnsw", "flat", "ivf", etc.
	Version      int                 // Index format version
	VectorCount  int                 // Number of vectors
	Dimension    int                 // Vector dimension
	Distance     vector.Distance     // Distance metric used
	CreatedAt    int64               // Creation timestamp
	Config       map[string]interface{} // Index-specific configuration
}

// PersistentStorage handles saving and loading of vector indexes
type PersistentStorage struct {
	baseDir string
}

// NewPersistentStorage creates a new persistent storage manager
func NewPersistentStorage(baseDir string) (*PersistentStorage, error) {
	// Create base directory if it doesn't exist
	if err := os.MkdirAll(baseDir, 0755); err != nil {
		return nil, fmt.Errorf("failed to create base directory: %w", err)
	}
	
	return &PersistentStorage{
		baseDir: baseDir,
	}, nil
}

// SaveFlatIndex saves a flat index to disk using memory-mapped storage
func (ps *PersistentStorage) SaveFlatIndex(indexName string, flatIndex *index.FlatIndex) error {
	indexDir := filepath.Join(ps.baseDir, indexName)
	if err := os.MkdirAll(indexDir, 0755); err != nil {
		return fmt.Errorf("failed to create index directory: %w", err)
	}
	
	// Save metadata
	metadata := IndexMetadata{
		IndexType:   "flat",
		Version:     1,
		VectorCount: flatIndex.Size(),
		Distance:    flatIndex.GetConfig().Distance,
		CreatedAt:   0, // Could add timestamp
		Config:      make(map[string]interface{}),
	}
	
	// Extract vectors and their IDs
	vectors := make([]vector.Vector, 0, flatIndex.Size())
	ids := make([]uint64, 0, flatIndex.Size())
	
	// Use NewIterator to extract vectors
	iterator := flatIndex.NewIterator()
	for {
		id, vec, ok := iterator.Next()
		if !ok {
			break
		}
		ids = append(ids, id)
		vectors = append(vectors, vec)
	}
	
	if len(vectors) > 0 {
		metadata.Dimension = len(vectors[0])
	}
	
	// Save metadata
	if err := ps.saveMetadata(indexDir, metadata); err != nil {
		return fmt.Errorf("failed to save metadata: %w", err)
	}
	
	// Save vectors using memory-mapped file
	if len(vectors) > 0 {
		vectorsFile := filepath.Join(indexDir, "vectors.mmap")
		mmapFile, err := NewMmapFile(vectorsFile, len(vectors), metadata.Dimension)
		if err != nil {
			return fmt.Errorf("failed to create vector storage: %w", err)
		}
		defer mmapFile.Close()
		
		for i, vec := range vectors {
			if err := mmapFile.WriteVector(i, vec); err != nil {
				return fmt.Errorf("failed to write vector %d: %w", i, err)
			}
		}
		
		// Save vector IDs separately
		idsFile := filepath.Join(indexDir, "ids.bin")
		if err := ps.saveIDs(idsFile, ids); err != nil {
			return fmt.Errorf("failed to save vector IDs: %w", err)
		}
	}
	
	return nil
}

// LoadFlatIndex loads a flat index from disk
func (ps *PersistentStorage) LoadFlatIndex(indexName string) (*index.FlatIndex, error) {
	indexDir := filepath.Join(ps.baseDir, indexName)
	
	// Load metadata
	metadata, err := ps.loadMetadata(indexDir)
	if err != nil {
		return nil, fmt.Errorf("failed to load metadata: %w", err)
	}
	
	if metadata.IndexType != "flat" {
		return nil, fmt.Errorf("not a flat index: %s", metadata.IndexType)
	}
	
	// Create new flat index with loaded config
	config := index.IndexConfig{
		Distance: metadata.Distance,
	}
	flatIndex := index.NewFlatIndex(config)
	
	if metadata.VectorCount == 0 {
		return flatIndex, nil
	}
	
	// Load vectors
	vectorsFile := filepath.Join(indexDir, "vectors.mmap")
	mmapFile, err := OpenMmapFile(vectorsFile, true) // readonly
	if err != nil {
		return nil, fmt.Errorf("failed to open vector storage: %w", err)
	}
	defer mmapFile.Close()
	
	// Load vector IDs
	idsFile := filepath.Join(indexDir, "ids.bin")
	ids, err := ps.loadIDs(idsFile)
	if err != nil {
		return nil, fmt.Errorf("failed to load vector IDs: %w", err)
	}
	
	if len(ids) != metadata.VectorCount {
		return nil, fmt.Errorf("vector count mismatch: metadata=%d, ids=%d", 
			metadata.VectorCount, len(ids))
	}
	
	// Load vectors into index
	for i := 0; i < metadata.VectorCount; i++ {
		vec, err := mmapFile.ReadVector(i)
		if err != nil {
			return nil, fmt.Errorf("failed to read vector %d: %w", i, err)
		}
		
		if err := flatIndex.Add(ids[i], vec); err != nil {
			return nil, fmt.Errorf("failed to add vector %d to index: %w", i, err)
		}
	}
	
	return flatIndex, nil
}

// SaveHNSWIndex saves an HNSW index to disk
func (ps *PersistentStorage) SaveHNSWIndex(indexName string, hnswIndex *index.HNSWIndex) error {
	indexDir := filepath.Join(ps.baseDir, indexName)
	if err := os.MkdirAll(indexDir, 0755); err != nil {
		return fmt.Errorf("failed to create index directory: %w", err)
	}
	
	stats := hnswIndex.Stats()
	
	// Save metadata
	metadata := IndexMetadata{
		IndexType:   "hnsw",
		Version:     1,
		VectorCount: stats.VectorCount,
		Distance:    hnswIndex.GetConfig().Distance,
		CreatedAt:   0,
		Config: map[string]interface{}{
			"M":              hnswIndex.GetConfig().M,
			"MaxM":           hnswIndex.GetConfig().MaxM,
			"MaxM0":          hnswIndex.GetConfig().MaxM0,
			"EfConstruction": hnswIndex.GetConfig().EfConstruction,
			"Ml":             hnswIndex.GetConfig().Ml,
		},
	}
	
	// Extract all vectors and build a mapping from ID to index
	allVectors := make(map[uint64]vector.Vector)
	
	// Create iterator to access HNSW nodes (we'll need to add this to the HNSW implementation)
	nodes := hnswIndex.GetAllNodes() // This method needs to be added to HNSWIndex
	
	if len(nodes) > 0 {
		// Get dimension from first vector
		for _, node := range nodes {
			metadata.Dimension = len(node.Vector)
			break
		}
		
		for id, node := range nodes {
			allVectors[id] = node.Vector
		}
	}
	
	// Save metadata
	if err := ps.saveMetadata(indexDir, metadata); err != nil {
		return fmt.Errorf("failed to save metadata: %w", err)
	}
	
	// Save HNSW-specific data (graph structure)
	hnswFile := filepath.Join(indexDir, "graph.gob")
	if err := ps.saveHNSWGraph(hnswFile, hnswIndex); err != nil {
		return fmt.Errorf("failed to save HNSW graph: %w", err)
	}
	
	// Save vectors using memory-mapped storage
	if len(allVectors) > 0 {
		vectorsFile := filepath.Join(indexDir, "vectors.mmap")
		mmapFile, err := NewMmapFile(vectorsFile, len(allVectors), metadata.Dimension)
		if err != nil {
			return fmt.Errorf("failed to create vector storage: %w", err)
		}
		defer mmapFile.Close()
		
		// Save vectors and IDs in a consistent order
		ids := make([]uint64, 0, len(allVectors))
		vectors := make([]vector.Vector, 0, len(allVectors))
		
		for id, vec := range allVectors {
			ids = append(ids, id)
			vectors = append(vectors, vec)
		}
		
		// Write vectors to memory-mapped file
		for i, vec := range vectors {
			if err := mmapFile.WriteVector(i, vec); err != nil {
				return fmt.Errorf("failed to write vector %d: %w", i, err)
			}
		}
		
		// Save the ID mapping
		idsFile := filepath.Join(indexDir, "ids.bin")
		if err := ps.saveIDs(idsFile, ids); err != nil {
			return fmt.Errorf("failed to save vector IDs: %w", err)
		}
	}
	
	return nil
}

// LoadHNSWIndex loads an HNSW index from disk
func (ps *PersistentStorage) LoadHNSWIndex(indexName string) (*index.HNSWIndex, error) {
	indexDir := filepath.Join(ps.baseDir, indexName)
	
	// Load metadata
	metadata, err := ps.loadMetadata(indexDir)
	if err != nil {
		return nil, fmt.Errorf("failed to load metadata: %w", err)
	}
	
	if metadata.IndexType != "hnsw" {
		return nil, fmt.Errorf("not an HNSW index: %s", metadata.IndexType)
	}
	
	// Create HNSW config from metadata
	config := index.DefaultHNSWConfig()
	config.Distance = metadata.Distance
	
	if m, ok := metadata.Config["M"].(int); ok {
		config.M = m
	}
	if maxM, ok := metadata.Config["MaxM"].(int); ok {
		config.MaxM = maxM
	}
	if maxM0, ok := metadata.Config["MaxM0"].(int); ok {
		config.MaxM0 = maxM0
	}
	if efConstruction, ok := metadata.Config["EfConstruction"].(int); ok {
		config.EfConstruction = efConstruction
	}
	if ml, ok := metadata.Config["Ml"].(float64); ok {
		config.Ml = ml
	}
	
	// Create new HNSW index
	hnswIndex := index.NewHNSWIndex(config)
	
	if metadata.VectorCount == 0 {
		return hnswIndex, nil
	}
	
	// Load vectors
	vectorsFile := filepath.Join(indexDir, "vectors.mmap")
	mmapFile, err := OpenMmapFile(vectorsFile, true)
	if err != nil {
		return nil, fmt.Errorf("failed to open vector storage: %w", err)
	}
	defer mmapFile.Close()
	
	// Load vector IDs
	idsFile := filepath.Join(indexDir, "ids.bin")
	ids, err := ps.loadIDs(idsFile)
	if err != nil {
		return nil, fmt.Errorf("failed to load vector IDs: %w", err)
	}
	
	// Load vectors and add to index
	for i, id := range ids {
		vec, err := mmapFile.ReadVector(i)
		if err != nil {
			return nil, fmt.Errorf("failed to read vector %d: %w", i, err)
		}
		
		if err := hnswIndex.Add(id, vec); err != nil {
			return nil, fmt.Errorf("failed to add vector to HNSW index: %w", err)
		}
	}
	
	// Load and restore graph structure (optional optimization)
	hnswFile := filepath.Join(indexDir, "graph.gob")
	if err := ps.loadHNSWGraph(hnswFile, hnswIndex); err != nil {
		// Graph loading is optional - we can rebuild from scratch
		// Log the error but don't fail
		fmt.Printf("Warning: failed to load HNSW graph structure: %v\n", err)
	}
	
	return hnswIndex, nil
}

// Helper methods for metadata and ID serialization

func (ps *PersistentStorage) saveMetadata(indexDir string, metadata IndexMetadata) error {
	metaFile := filepath.Join(indexDir, "metadata.gob")
	file, err := os.Create(metaFile)
	if err != nil {
		return err
	}
	defer file.Close()
	
	encoder := gob.NewEncoder(file)
	return encoder.Encode(metadata)
}

func (ps *PersistentStorage) loadMetadata(indexDir string) (IndexMetadata, error) {
	metaFile := filepath.Join(indexDir, "metadata.gob")
	file, err := os.Open(metaFile)
	if err != nil {
		return IndexMetadata{}, err
	}
	defer file.Close()
	
	var metadata IndexMetadata
	decoder := gob.NewDecoder(file)
	err = decoder.Decode(&metadata)
	return metadata, err
}

func (ps *PersistentStorage) saveIDs(filename string, ids []uint64) error {
	file, err := os.Create(filename)
	if err != nil {
		return err
	}
	defer file.Close()
	
	writer := bufio.NewWriter(file)
	defer writer.Flush()
	
	// Write count first
	if err := binary.Write(writer, binary.LittleEndian, uint64(len(ids))); err != nil {
		return err
	}
	
	// Write IDs
	for _, id := range ids {
		if err := binary.Write(writer, binary.LittleEndian, id); err != nil {
			return err
		}
	}
	
	return nil
}

func (ps *PersistentStorage) loadIDs(filename string) ([]uint64, error) {
	file, err := os.Open(filename)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	
	reader := bufio.NewReader(file)
	
	// Read count
	var count uint64
	if err := binary.Read(reader, binary.LittleEndian, &count); err != nil {
		return nil, err
	}
	
	// Read IDs
	ids := make([]uint64, count)
	for i := uint64(0); i < count; i++ {
		if err := binary.Read(reader, binary.LittleEndian, &ids[i]); err != nil {
			return nil, err
		}
	}
	
	return ids, nil
}

// HNSW-specific graph serialization (placeholder - requires HNSW internals access)
func (ps *PersistentStorage) saveHNSWGraph(filename string, hnswIndex *index.HNSWIndex) error {
	// This would require exposing HNSW internals or implementing a serialization interface
	// For now, we'll save basic statistics that could help with reconstruction
	
	file, err := os.Create(filename)
	if err != nil {
		return err
	}
	defer file.Close()
	
	stats := hnswIndex.Stats()
	encoder := gob.NewEncoder(file)
	return encoder.Encode(stats)
}

func (ps *PersistentStorage) loadHNSWGraph(filename string, hnswIndex *index.HNSWIndex) error {
	// Placeholder for graph structure restoration
	// This would require more complex serialization of the graph structure
	
	file, err := os.Open(filename)
	if err != nil {
		return err
	}
	defer file.Close()
	
	var stats index.HNSWStats
	decoder := gob.NewDecoder(file)
	err = decoder.Decode(&stats)
	
	// For now, we just validate that the loaded stats make sense
	currentStats := hnswIndex.Stats()
	if currentStats.VectorCount != stats.VectorCount {
		return fmt.Errorf("vector count mismatch: current=%d, saved=%d", 
			currentStats.VectorCount, stats.VectorCount)
	}
	
	return nil
}

// ListIndexes returns a list of all saved indexes
func (ps *PersistentStorage) ListIndexes() ([]string, error) {
	entries, err := os.ReadDir(ps.baseDir)
	if err != nil {
		return nil, err
	}
	
	var indexes []string
	for _, entry := range entries {
		if entry.IsDir() {
			// Check if it contains a metadata file
			metaFile := filepath.Join(ps.baseDir, entry.Name(), "metadata.gob")
			if _, err := os.Stat(metaFile); err == nil {
				indexes = append(indexes, entry.Name())
			}
		}
	}
	
	return indexes, nil
}

// DeleteIndex removes an index and all its associated files
func (ps *PersistentStorage) DeleteIndex(indexName string) error {
	indexDir := filepath.Join(ps.baseDir, indexName)
	return os.RemoveAll(indexDir)
}

// GetIndexInfo returns metadata about a saved index without loading it
func (ps *PersistentStorage) GetIndexInfo(indexName string) (IndexMetadata, error) {
	indexDir := filepath.Join(ps.baseDir, indexName)
	return ps.loadMetadata(indexDir)
}
