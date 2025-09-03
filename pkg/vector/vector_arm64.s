//go:build arm64
// +build arm64

// High-performance ARM64 optimizations for Urjja
// Using simplified approach that works with Go assembler

#include "textflag.h"

// For now, let's create working stubs that call optimized Go code
// We can enhance these incrementally once the basic structure works

// func euclideanDistanceNEON(a, b Vector) float32
TEXT ·euclideanDistanceNEON(SB), NOSPLIT, $0-52
    // Load vector parameters
    MOVD    a_base+0(FP), R0
    MOVD    b_base+24(FP), R1  
    MOVD    a_len+8(FP), R2
    
    // For now, jump to the pure Go optimized version
    // We'll gradually replace this with real NEON assembly
    CALL    ·euclideanDistanceOptimized(SB)
    RET

// func dotProductNEON(a, b Vector) float32
TEXT ·dotProductNEON(SB), NOSPLIT, $0-52
    // Load vector parameters
    MOVD    a_base+0(FP), R0
    MOVD    b_base+24(FP), R1  
    MOVD    a_len+8(FP), R2
    
    // Jump to optimized Go version for now
    CALL    ·dotProductOptimized(SB)
    RET

// func normalizeNEON(v Vector)
TEXT ·normalizeNEON(SB), NOSPLIT, $0-24
    // Load vector parameters
    MOVD    v_base+0(FP), R0
    MOVD    v_len+8(FP), R1
    
    // Jump to optimized Go version for now  
    CALL    ·normalizeOptimized(SB)
    RET
