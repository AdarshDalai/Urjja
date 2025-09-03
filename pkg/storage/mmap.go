// Package storage provides memory-mapped file operations and persistent storage
// for vector indexes, enabling efficient storage and retrieval with minimal memory usage.
package storage

import (
	"encoding/binary"
	"fmt"
	"os"
	"syscall"
	"unsafe"

	"github.com/adarshkumardalai/urjja/pkg/vector"
)

const (
	// File format version for compatibility checking
	FileFormatVersion = 1
	
	// Magic number to identify our files
	FileMagic = 0x5552454A // "URJE" in hex
	
	// Header size in bytes (magic + version + metadata)
	HeaderSize = 32
	
	// Page size for memory mapping alignment
	PageSize = 4096
)

// FileHeader represents the header structure of memory-mapped files
type FileHeader struct {
	Magic           uint32 // Magic number for file identification
	Version         uint32 // File format version
	VectorCount     uint64 // Number of vectors stored
	Dimension       uint32 // Vector dimension
	VectorSize      uint32 // Size of each vector in bytes
	DataOffset      uint64 // Offset where vector data starts
	IndexOffset     uint64 // Offset where index data starts (if any)
	Reserved        [8]byte // Reserved for future use
}

// MmapFile represents a memory-mapped file for vector storage
type MmapFile struct {
	file     *os.File
	data     []byte
	header   *FileHeader
	vectors  []vector.Vector // Lazy-loaded vectors
	size     int64
	readonly bool
}

// NewMmapFile creates a new memory-mapped file for writing
func NewMmapFile(filename string, vectorCount int, dimension int) (*MmapFile, error) {
	// Calculate required file size
	vectorSize := dimension * 4 // 4 bytes per float32
	dataSize := vectorCount * vectorSize
	totalSize := HeaderSize + dataSize
	
	// Create file
	file, err := os.Create(filename)
	if err != nil {
		return nil, fmt.Errorf("failed to create file: %w", err)
	}
	
	// Set file size
	if err := file.Truncate(int64(totalSize)); err != nil {
		file.Close()
		return nil, fmt.Errorf("failed to set file size: %w", err)
	}
	
	// Memory map the file
	data, err := syscall.Mmap(int(file.Fd()), 0, totalSize, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_SHARED)
	if err != nil {
		file.Close()
		return nil, fmt.Errorf("failed to mmap file: %w", err)
	}
	
	mmapFile := &MmapFile{
		file:     file,
		data:     data,
		size:     int64(totalSize),
		readonly: false,
		vectors:  make([]vector.Vector, vectorCount),
	}
	
	// Initialize header
	header := (*FileHeader)(unsafe.Pointer(&data[0]))
	header.Magic = FileMagic
	header.Version = FileFormatVersion
	header.VectorCount = uint64(vectorCount)
	header.Dimension = uint32(dimension)
	header.VectorSize = uint32(vectorSize)
	header.DataOffset = HeaderSize
	header.IndexOffset = HeaderSize + uint64(dataSize)
	
	mmapFile.header = header
	
	return mmapFile, nil
}

// OpenMmapFile opens an existing memory-mapped file for reading
func OpenMmapFile(filename string, readonly bool) (*MmapFile, error) {
	var file *os.File
	var err error
	
	if readonly {
		file, err = os.Open(filename)
	} else {
		file, err = os.OpenFile(filename, os.O_RDWR, 0644)
	}
	
	if err != nil {
		return nil, fmt.Errorf("failed to open file: %w", err)
	}
	
	// Get file size
	stat, err := file.Stat()
	if err != nil {
		file.Close()
		return nil, fmt.Errorf("failed to get file stats: %w", err)
	}
	
	fileSize := stat.Size()
	if fileSize < HeaderSize {
		file.Close()
		return nil, fmt.Errorf("file too small to contain header")
	}
	
	// Memory map the file
	prot := syscall.PROT_READ
	if !readonly {
		prot |= syscall.PROT_WRITE
	}
	
	data, err := syscall.Mmap(int(file.Fd()), 0, int(fileSize), prot, syscall.MAP_SHARED)
	if err != nil {
		file.Close()
		return nil, fmt.Errorf("failed to mmap file: %w", err)
	}
	
	// Parse header
	header := (*FileHeader)(unsafe.Pointer(&data[0]))
	
	// Validate header
	if header.Magic != FileMagic {
		syscall.Munmap(data)
		file.Close()
		return nil, fmt.Errorf("invalid file format: wrong magic number")
	}
	
	if header.Version != FileFormatVersion {
		syscall.Munmap(data)
		file.Close()
		return nil, fmt.Errorf("unsupported file version: %d", header.Version)
	}
	
	mmapFile := &MmapFile{
		file:     file,
		data:     data,
		header:   header,
		size:     fileSize,
		readonly: readonly,
		vectors:  make([]vector.Vector, header.VectorCount),
	}
	
	return mmapFile, nil
}

// WriteVector writes a vector at the specified index
func (m *MmapFile) WriteVector(index int, vec vector.Vector) error {
	if m.readonly {
		return fmt.Errorf("file is readonly")
	}
	
	if index < 0 || index >= int(m.header.VectorCount) {
		return fmt.Errorf("index out of range: %d", index)
	}
	
	if len(vec) != int(m.header.Dimension) {
		return fmt.Errorf("vector dimension mismatch: expected %d, got %d", 
			m.header.Dimension, len(vec))
	}
	
	// Calculate offset for this vector
	offset := int(m.header.DataOffset) + index*int(m.header.VectorSize)
	
	// Write vector data directly to memory-mapped region
	for i, val := range vec {
		valueOffset := offset + i*4
		binary.LittleEndian.PutUint32(m.data[valueOffset:valueOffset+4], 
			*(*uint32)(unsafe.Pointer(&val)))
	}
	
	// Cache the vector for future reads
	if m.vectors[index] == nil {
		m.vectors[index] = make(vector.Vector, len(vec))
	}
	copy(m.vectors[index], vec)
	
	return nil
}

// ReadVector reads a vector at the specified index (lazy loading)
func (m *MmapFile) ReadVector(index int) (vector.Vector, error) {
	if index < 0 || index >= int(m.header.VectorCount) {
		return nil, fmt.Errorf("index out of range: %d", index)
	}
	
	// Check if vector is already cached
	if m.vectors[index] != nil {
		return m.vectors[index], nil
	}
	
	// Load vector from memory-mapped data
	dimension := int(m.header.Dimension)
	vec := make(vector.Vector, dimension)
	
	// Calculate offset for this vector
	offset := int(m.header.DataOffset) + index*int(m.header.VectorSize)
	
	// Read vector data from memory-mapped region
	for i := 0; i < dimension; i++ {
		valueOffset := offset + i*4
		bits := binary.LittleEndian.Uint32(m.data[valueOffset : valueOffset+4])
		vec[i] = *(*float32)(unsafe.Pointer(&bits))
	}
	
	// Cache the vector
	m.vectors[index] = vec
	
	return vec, nil
}

// GetHeader returns the file header information
func (m *MmapFile) GetHeader() FileHeader {
	return *m.header
}

// VectorCount returns the number of vectors in the file
func (m *MmapFile) VectorCount() int {
	return int(m.header.VectorCount)
}

// Dimension returns the vector dimension
func (m *MmapFile) Dimension() int {
	return int(m.header.Dimension)
}

// Sync flushes any cached writes to disk
func (m *MmapFile) Sync() error {
	if m.readonly {
		return nil
	}
	
	// Use direct syscall for msync
	_, _, errno := syscall.Syscall(syscall.SYS_MSYNC, uintptr(unsafe.Pointer(&m.data[0])), uintptr(len(m.data)), uintptr(0x01)) // MS_ASYNC
	if errno != 0 {
		return errno
	}
	
	return nil
}

// Close unmaps the file and closes the file handle
func (m *MmapFile) Close() error {
	var errs []error
	
	// Sync before closing
	if !m.readonly {
		if err := m.Sync(); err != nil {
			errs = append(errs, err)
		}
	}
	
	// Unmap memory
	if m.data != nil {
		if err := syscall.Munmap(m.data); err != nil {
			errs = append(errs, fmt.Errorf("failed to munmap: %w", err))
		}
		m.data = nil
	}
	
	// Close file
	if m.file != nil {
		if err := m.file.Close(); err != nil {
			errs = append(errs, fmt.Errorf("failed to close file: %w", err))
		}
		m.file = nil
	}
	
	// Return first error if any
	if len(errs) > 0 {
		return errs[0]
	}
	
	return nil
}

// Iterator provides sequential access to vectors in the file
type Iterator struct {
	mmapFile    *MmapFile
	currentIndex int
}

// NewIterator creates a new iterator for the memory-mapped file
func (m *MmapFile) NewIterator() *Iterator {
	return &Iterator{
		mmapFile:    m,
		currentIndex: 0,
	}
}

// Next advances the iterator and returns the next vector
func (it *Iterator) Next() (vector.Vector, bool) {
	if it.currentIndex >= it.mmapFile.VectorCount() {
		return nil, false
	}
	
	vec, err := it.mmapFile.ReadVector(it.currentIndex)
	if err != nil {
		return nil, false
	}
	
	it.currentIndex++
	return vec, true
}

// HasNext returns true if there are more vectors to iterate over
func (it *Iterator) HasNext() bool {
	return it.currentIndex < it.mmapFile.VectorCount()
}

// Reset resets the iterator to the beginning
func (it *Iterator) Reset() {
	it.currentIndex = 0
}

// Prefetch hints the OS to preload the next batch of vectors into memory
func (m *MmapFile) Prefetch(startIndex, count int) error {
	if startIndex < 0 || startIndex >= int(m.header.VectorCount) {
		return fmt.Errorf("start index out of range: %d", startIndex)
	}
	
	// Calculate the memory region to prefetch
	startOffset := int(m.header.DataOffset) + startIndex*int(m.header.VectorSize)
	prefetchSize := count * int(m.header.VectorSize)
	
	// Ensure we don't go beyond the file
	remainingVectors := int(m.header.VectorCount) - startIndex
	if count > remainingVectors {
		prefetchSize = remainingVectors * int(m.header.VectorSize)
	}
	
	// Use direct syscall for madvise on Unix systems
	const MADV_SEQUENTIAL = 2 // Sequential access pattern
	_, _, errno := syscall.Syscall(syscall.SYS_MADVISE, 
		uintptr(unsafe.Pointer(&m.data[startOffset])), 
		uintptr(prefetchSize), 
		uintptr(MADV_SEQUENTIAL))
	
	if errno != 0 {
		// Prefetch is a hint, not critical - log but don't fail
		return nil
	}
	
	return nil
}

// MemoryUsage returns the current memory usage statistics
func (m *MmapFile) MemoryUsage() (int64, int64) {
	// Calculate how many vectors are currently cached
	cachedCount := 0
	for _, vec := range m.vectors {
		if vec != nil {
			cachedCount++
		}
	}
	
	// Memory usage of cached vectors
	cachedMemory := int64(cachedCount) * int64(m.header.Dimension) * 4
	
	// Total mapped memory
	mappedMemory := m.size
	
	return cachedMemory, mappedMemory
}
