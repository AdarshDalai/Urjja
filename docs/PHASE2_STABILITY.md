# PHASE 2: CORE STABILITY FIXES

## 2.1 CPU Feature Detection Improvements

### Issue
Current CPU detection is incomplete and may fail on systems where OS doesn't support SIMD registers.

### Files to Fix
- `pkg/vector/vector_amd64.s`
- `pkg/vector/vector_amd64.go`

### Required Changes

```go
// pkg/vector/cpu_detection.go (NEW FILE)
package vector

import "golang.org/x/sys/cpu"

// CPUFeatures represents available CPU SIMD capabilities
type CPUFeatures struct {
    HasAVX2   bool
    HasAVX512 bool
    HasNEON   bool
}

// DetectCPUFeatures safely detects available SIMD features
func DetectCPUFeatures() CPUFeatures {
    return CPUFeatures{
        HasAVX2:   cpu.X86.HasAVX2 && cpu.X86.HasOSXSAVE,
        HasAVX512: cpu.X86.HasAVX512F && cpu.X86.HasOSXSAVE,
        HasNEON:   cpu.ARM64.HasASIMD, // ARM64 NEON
    }
}
```

### Priority: HIGH - prevents crashes on some systems

## 2.2 Error Handling in Critical Paths

### Issue
Vector operations panic on dimension mismatches instead of returning errors.

### Files to Fix
- `pkg/vector/vector.go`

### Required Changes

```go
// Replace panics with proper error returns
func (vo *VectorOps) EuclideanDistance(a, b Vector) (float32, error) {
    if len(a) != len(b) {
        return 0, fmt.Errorf("dimension mismatch: %d != %d", len(a), len(b))
    }
    // ... rest of implementation
}
```

### Priority: HIGH - production systems should not panic

## 2.3 Concurrency Control in Batch Operations

### Issue
`BatchSearch` spawns unlimited goroutines, can overwhelm system.

### Files to Fix
- `pkg/index/flat.go`

### Required Changes

```go
import "golang.org/x/sync/semaphore"

func (f *FlatIndex) BatchSearch(queries []vector.Vector, k int) ([]SearchResults, error) {
    maxConcurrency := int64(runtime.NumCPU())
    sem := semaphore.NewWeighted(maxConcurrency)
    
    results := make([]SearchResults, len(queries))
    var wg sync.WaitGroup
    
    for i, query := range queries {
        wg.Add(1)
        go func(idx int, q vector.Vector) {
            defer wg.Done()
            
            ctx := context.Background()
            sem.Acquire(ctx, 1)
            defer sem.Release(1)
            
            result, err := f.Search(q, k)
            if err != nil {
                results[idx] = nil
            } else {
                results[idx] = result
            }
        }(i, query)
    }
    
    wg.Wait()
    return results, nil
}
```

### Priority: HIGH - prevents system resource exhaustion

## 2.4 Input Validation

### Issue
No bounds checking or validation on vector dimensions and parameters.

### Files to Fix
- All index files
- `pkg/vector/vector.go`

### Required Changes
- Add comprehensive input validation
- Check vector dimensions before SIMD operations
- Validate k values in search operations
- Add length checks before assembly calls

### Priority: MEDIUM - improves robustness

## 2.5 K-means Clustering Error Handling

### Issue
K-means++ can fail with duplicate vectors or numerical issues.

### Files to Fix
- `pkg/clustering/coarse.go`

### Required Changes
- Add error handling for degenerate cases
- Implement fallback for duplicate centroids
- Add numerical stability checks
- Handle edge cases in distance calculations

### Priority: MEDIUM - improves clustering reliability

## Estimated Time: 1-2 weeks
## Impact: Eliminates crashes, improves stability
