package storage

import (
	"os"
	"testing"
	"path/filepath"
	"math/rand"

	"github.com/adarshkumardalai/urjja/pkg/vector"
)

// Helper function to create test vectors
func generateTestVectors(count, dimension int, seed int64) []vector.Vector {
	rand.Seed(seed)
	vectors := make([]vector.Vector, count)
	
	for i := range vectors {
		vectors[i] = make(vector.Vector, dimension)
		for j := range vectors[i] {
			vectors[i][j] = rand.Float32()*2 - 1 // [-1, 1] range
		}
	}
	
	return vectors
}

func TestMmapFile_CreateAndWrite(t *testing.T) {
	tempDir := t.TempDir()
	filename := filepath.Join(tempDir, "test.mmap")
	
	vectorCount := 100
	dimension := 128
	testVectors := generateTestVectors(vectorCount, dimension, 42)
	
	// Create memory-mapped file
	mmapFile, err := NewMmapFile(filename, vectorCount, dimension)
	if err != nil {
		t.Fatalf("Failed to create mmap file: %v", err)
	}
	defer mmapFile.Close()
	
	// Verify header
	header := mmapFile.GetHeader()
	if header.Magic != FileMagic {
		t.Errorf("Wrong magic number: expected %x, got %x", FileMagic, header.Magic)
	}
	if header.Version != FileFormatVersion {
		t.Errorf("Wrong version: expected %d, got %d", FileFormatVersion, header.Version)
	}
	if int(header.VectorCount) != vectorCount {
		t.Errorf("Wrong vector count: expected %d, got %d", vectorCount, header.VectorCount)
	}
	if int(header.Dimension) != dimension {
		t.Errorf("Wrong dimension: expected %d, got %d", dimension, header.Dimension)
	}
	
	// Write test vectors
	for i, vec := range testVectors {
		if err := mmapFile.WriteVector(i, vec); err != nil {
			t.Fatalf("Failed to write vector %d: %v", i, err)
		}
	}
	
	// Verify vectors can be read back immediately
	for i, expectedVec := range testVectors {
		vec, err := mmapFile.ReadVector(i)
		if err != nil {
			t.Fatalf("Failed to read vector %d: %v", i, err)
		}
		
		if len(vec) != len(expectedVec) {
			t.Errorf("Vector %d: wrong length: expected %d, got %d", 
				i, len(expectedVec), len(vec))
			continue
		}
		
		for j, val := range vec {
			if val != expectedVec[j] {
				t.Errorf("Vector %d[%d]: expected %f, got %f", 
					i, j, expectedVec[j], val)
				break
			}
		}
	}
}

func TestMmapFile_OpenAndRead(t *testing.T) {
	tempDir := t.TempDir()
	filename := filepath.Join(tempDir, "test.mmap")
	
	vectorCount := 50
	dimension := 64
	testVectors := generateTestVectors(vectorCount, dimension, 123)
	
	// Create and write vectors
	{
		mmapFile, err := NewMmapFile(filename, vectorCount, dimension)
		if err != nil {
			t.Fatalf("Failed to create mmap file: %v", err)
		}
		
		for i, vec := range testVectors {
			if err := mmapFile.WriteVector(i, vec); err != nil {
				t.Fatalf("Failed to write vector %d: %v", i, err)
			}
		}
		
		if err := mmapFile.Close(); err != nil {
			t.Fatalf("Failed to close mmap file: %v", err)
		}
	}
	
	// Open file for reading
	mmapFile, err := OpenMmapFile(filename, true) // readonly
	if err != nil {
		t.Fatalf("Failed to open mmap file: %v", err)
	}
	defer mmapFile.Close()
	
	// Verify header
	if mmapFile.VectorCount() != vectorCount {
		t.Errorf("Wrong vector count: expected %d, got %d", 
			vectorCount, mmapFile.VectorCount())
	}
	if mmapFile.Dimension() != dimension {
		t.Errorf("Wrong dimension: expected %d, got %d", 
			dimension, mmapFile.Dimension())
	}
	
	// Verify vectors
	for i, expectedVec := range testVectors {
		vec, err := mmapFile.ReadVector(i)
		if err != nil {
			t.Fatalf("Failed to read vector %d: %v", i, err)
		}
		
		for j, val := range vec {
			if val != expectedVec[j] {
				t.Errorf("Vector %d[%d]: expected %f, got %f", 
					i, j, expectedVec[j], val)
				break
			}
		}
	}
}

func TestMmapFile_Iterator(t *testing.T) {
	tempDir := t.TempDir()
	filename := filepath.Join(tempDir, "test.mmap")
	
	vectorCount := 25
	dimension := 32
	testVectors := generateTestVectors(vectorCount, dimension, 456)
	
	// Create and write vectors
	mmapFile, err := NewMmapFile(filename, vectorCount, dimension)
	if err != nil {
		t.Fatalf("Failed to create mmap file: %v", err)
	}
	defer mmapFile.Close()
	
	for i, vec := range testVectors {
		if err := mmapFile.WriteVector(i, vec); err != nil {
			t.Fatalf("Failed to write vector %d: %v", i, err)
		}
	}
	
	// Test iterator
	iterator := mmapFile.NewIterator()
	index := 0
	
	for iterator.HasNext() {
		vec, ok := iterator.Next()
		if !ok {
			t.Fatalf("Iterator returned false but HasNext was true")
		}
		
		expectedVec := testVectors[index]
		for j, val := range vec {
			if val != expectedVec[j] {
				t.Errorf("Iterator vector %d[%d]: expected %f, got %f", 
					index, j, expectedVec[j], val)
				break
			}
		}
		
		index++
	}
	
	if index != vectorCount {
		t.Errorf("Iterator didn't iterate through all vectors: expected %d, got %d", 
			vectorCount, index)
	}
	
	// Test iterator reset
	iterator.Reset()
	if !iterator.HasNext() {
		t.Error("Iterator should have items after reset")
	}
	
	vec, ok := iterator.Next()
	if !ok {
		t.Error("Iterator should return first vector after reset")
	}
	
	// Verify first vector
	expectedVec := testVectors[0]
	for j, val := range vec {
		if val != expectedVec[j] {
			t.Errorf("Reset iterator vector[%d]: expected %f, got %f", 
				j, expectedVec[j], val)
			break
		}
	}
}

func TestMmapFile_BoundsChecking(t *testing.T) {
	tempDir := t.TempDir()
	filename := filepath.Join(tempDir, "test.mmap")
	
	vectorCount := 10
	dimension := 16
	
	mmapFile, err := NewMmapFile(filename, vectorCount, dimension)
	if err != nil {
		t.Fatalf("Failed to create mmap file: %v", err)
	}
	defer mmapFile.Close()
	
	// Test out-of-bounds writes
	wrongDimVec := make(vector.Vector, dimension+1)
	if err := mmapFile.WriteVector(0, wrongDimVec); err == nil {
		t.Error("Should fail when writing vector with wrong dimension")
	}
	
	validVec := make(vector.Vector, dimension)
	if err := mmapFile.WriteVector(-1, validVec); err == nil {
		t.Error("Should fail when writing to negative index")
	}
	
	if err := mmapFile.WriteVector(vectorCount, validVec); err == nil {
		t.Error("Should fail when writing beyond vector count")
	}
	
	// Test out-of-bounds reads
	if _, err := mmapFile.ReadVector(-1); err == nil {
		t.Error("Should fail when reading negative index")
	}
	
	if _, err := mmapFile.ReadVector(vectorCount); err == nil {
		t.Error("Should fail when reading beyond vector count")
	}
}

func TestMmapFile_MemoryUsage(t *testing.T) {
	tempDir := t.TempDir()
	filename := filepath.Join(tempDir, "test.mmap")
	
	vectorCount := 100
	dimension := 128
	testVectors := generateTestVectors(vectorCount, dimension, 789)
	
	mmapFile, err := NewMmapFile(filename, vectorCount, dimension)
	if err != nil {
		t.Fatalf("Failed to create mmap file: %v", err)
	}
	defer mmapFile.Close()
	
	// Initially, no vectors should be cached
	cached, mapped := mmapFile.MemoryUsage()
	if cached != 0 {
		t.Errorf("Expected 0 cached memory initially, got %d", cached)
	}
	if mapped <= 0 {
		t.Errorf("Expected positive mapped memory, got %d", mapped)
	}
	
	// Write and read some vectors
	numToProcess := 10
	for i := 0; i < numToProcess; i++ {
		mmapFile.WriteVector(i, testVectors[i])
		mmapFile.ReadVector(i)
	}
	
	// Check memory usage after caching
	cached, _ = mmapFile.MemoryUsage()
	expectedCached := int64(numToProcess) * int64(dimension) * 4 // 4 bytes per float32
	if cached != expectedCached {
		t.Errorf("Expected cached memory %d, got %d", expectedCached, cached)
	}
}

func TestMmapFile_Prefetch(t *testing.T) {
	tempDir := t.TempDir()
	filename := filepath.Join(tempDir, "test.mmap")
	
	vectorCount := 100
	dimension := 64
	
	mmapFile, err := NewMmapFile(filename, vectorCount, dimension)
	if err != nil {
		t.Fatalf("Failed to create mmap file: %v", err)
	}
	defer mmapFile.Close()
	
	// Test prefetch - should not fail even if not effective
	if err := mmapFile.Prefetch(0, 10); err != nil {
		t.Errorf("Prefetch failed: %v", err)
	}
	
	// Test prefetch with bounds
	if err := mmapFile.Prefetch(90, 20); err != nil {
		t.Errorf("Prefetch with bounds should not fail: %v", err)
	}
	
	// Test prefetch with invalid index
	if err := mmapFile.Prefetch(-1, 10); err == nil {
		t.Error("Prefetch should fail with negative start index")
	}
	
	if err := mmapFile.Prefetch(vectorCount, 10); err == nil {
		t.Error("Prefetch should fail with start index beyond vector count")
	}
}

func TestMmapFile_InvalidFile(t *testing.T) {
	tempDir := t.TempDir()
	
	// Test opening non-existent file
	if _, err := OpenMmapFile(filepath.Join(tempDir, "nonexistent.mmap"), true); err == nil {
		t.Error("Should fail when opening non-existent file")
	}
	
	// Test opening file with wrong magic
	wrongMagicFile := filepath.Join(tempDir, "wrong_magic.mmap")
	file, err := os.Create(wrongMagicFile)
	if err != nil {
		t.Fatalf("Failed to create test file: %v", err)
	}
	
	// Write wrong magic number
	wrongData := make([]byte, HeaderSize)
	file.Write(wrongData) // All zeros, wrong magic
	file.Close()
	
	if _, err := OpenMmapFile(wrongMagicFile, true); err == nil {
		t.Error("Should fail when opening file with wrong magic number")
	}
	
	// Test opening too small file
	smallFile := filepath.Join(tempDir, "small.mmap")
	if file, err := os.Create(smallFile); err == nil {
		file.Write([]byte("small"))
		file.Close()
		
		if _, err := OpenMmapFile(smallFile, true); err == nil {
			t.Error("Should fail when opening file too small for header")
		}
	}
}

// Benchmark tests for performance validation
func BenchmarkMmapFile_WriteVector(b *testing.B) {
	tempDir := b.TempDir()
	filename := filepath.Join(tempDir, "bench.mmap")
	
	vectorCount := b.N
	dimension := 768
	testVectors := generateTestVectors(min(vectorCount, 1000), dimension, 999)
	
	mmapFile, err := NewMmapFile(filename, vectorCount, dimension)
	if err != nil {
		b.Fatalf("Failed to create mmap file: %v", err)
	}
	defer mmapFile.Close()
	
	b.ResetTimer()
	
	for i := 0; i < b.N; i++ {
		vecIndex := i % len(testVectors)
		mmapFile.WriteVector(i%vectorCount, testVectors[vecIndex])
	}
}

func BenchmarkMmapFile_ReadVector(b *testing.B) {
	tempDir := b.TempDir()
	filename := filepath.Join(tempDir, "bench.mmap")
	
	vectorCount := 1000
	dimension := 768
	testVectors := generateTestVectors(vectorCount, dimension, 999)
	
	// Pre-populate file
	mmapFile, err := NewMmapFile(filename, vectorCount, dimension)
	if err != nil {
		b.Fatalf("Failed to create mmap file: %v", err)
	}
	
	for i, vec := range testVectors {
		mmapFile.WriteVector(i, vec)
	}
	
	b.ResetTimer()
	
	for i := 0; i < b.N; i++ {
		mmapFile.ReadVector(i % vectorCount)
	}
	
	mmapFile.Close()
}

func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}
