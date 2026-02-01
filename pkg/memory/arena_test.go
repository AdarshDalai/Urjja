package memory

import (
	"testing"
)

func TestArena_Alloc(t *testing.T) {
	arena := NewArena(1024)

	// Test small allocation
	b1 := arena.Alloc(100)
	if len(b1) != 100 {
		t.Errorf("Expected length 100, got %d", len(b1))
	}

	// Test allocation that fits in remaining space
	b2 := arena.Alloc(500)
	if len(b2) != 500 {
		t.Errorf("Expected length 500, got %d", len(b2))
	}

	// Test allocation that triggers new chunk
	b3 := arena.Alloc(500) // 100+500+500 > 1024, should force new chunk
	if len(b3) != 500 {
		t.Errorf("Expected length 500, got %d", len(b3))
	}

	if arena.TotalUsed() != 1100 {
		t.Errorf("Expected total used 1100, got %d", arena.TotalUsed())
	}
}

func TestArena_Reset(t *testing.T) {
	arena := NewArena(1024)
	arena.Alloc(500)
	arena.Reset()

	if arena.TotalUsed() != 0 {
		t.Errorf("Expected total used 0 after reset, got %d", arena.TotalUsed())
	}

	// Allocate again to ensure it works
	b := arena.Alloc(100)
	if len(b) != 100 {
		t.Errorf("Allocation failed after reset")
	}
}

func TestArena_AllocTypes(t *testing.T) {
	arena := NewArena(1024)

	floats := arena.AllocFloat32(10)
	if len(floats) != 10 {
		t.Errorf("Expected 10 floats, got %d", len(floats))
	}

	// Write to verifying memory safety
	for i := range floats {
		floats[i] = float32(i)
	}

	if floats[9] != 9.0 {
		t.Errorf("Memory write failed")
	}
}

func BenchmarkArena_Alloc(b *testing.B) {
	arena := NewArena(64 * 1024)
	b.ResetTimer()

	for i := 0; i < b.N; i++ {
		arena.Alloc(128)
		if i%1000 == 0 {
			arena.Reset()
		}
	}
}
