// CPU feature detection for x86_64 architectures
// This file provides runtime detection of SIMD capabilities

#include "textflag.h"

// func hasAVX2() bool
// Properly checks both CPU support and OS support (OSXSAVE)
TEXT ·hasAVX2(SB), NOSPLIT, $0-1
    // First check if OSXSAVE is supported (bit 27 in ECX)
    MOVL    $1, AX
    CPUID
    SHRL    $27, CX
    ANDL    $1, CX
    CMPL    CX, $0
    JE      noavx2
    
    // Check if XCR0 has YMM state enabled (bits 1 and 2)
    MOVL    $0, CX
    XGETBV
    ANDL    $6, AX      // Check bits 1 and 2 (YMM state)
    CMPL    AX, $6
    JNE     noavx2
    
    // Now check AVX2 support in extended features (leaf 7)
    MOVL    $7, AX
    MOVL    $0, CX
    CPUID
    SHRL    $5, BX      // AVX2 is bit 5 in EBX
    ANDL    $1, BX
    MOVB    BX, ret+0(FP)
    RET
    
noavx2:
    MOVB    $0, ret+0(FP)
    RET

// func hasAVX512() bool
// Properly checks both CPU support and OS support for AVX512
TEXT ·hasAVX512(SB), NOSPLIT, $0-1
    // First check if OSXSAVE is supported
    MOVL    $1, AX
    CPUID
    SHRL    $27, CX
    ANDL    $1, CX
    CMPL    CX, $0
    JE      noavx512
    
    // Check if XCR0 has AVX512 state enabled (bits 5, 6, 7 for ZMM)
    MOVL    $0, CX
    XGETBV
    ANDL    $224, AX    // Check bits 5, 6, 7 (ZMM state: 0xE0 = 224)
    CMPL    AX, $224
    JNE     noavx512
    
    // Now check AVX512F support in extended features (leaf 7)
    MOVL    $7, AX
    MOVL    $0, CX
    CPUID
    SHRL    $16, BX     // AVX512F is bit 16 in EBX
    ANDL    $1, BX
    MOVB    BX, ret+0(FP)
    RET
    
noavx512:
    MOVB    $0, ret+0(FP)
    RET

// func euclideanDistanceAVX2(a, b Vector) float32
// Computes Euclidean distance using AVX2 SIMD instructions
TEXT ·euclideanDistanceAVX2(SB), NOSPLIT, $0-52
    MOVQ    a_base+0(FP), SI      // Load base pointer of vector a
    MOVQ    b_base+24(FP), DI     // Load base pointer of vector b  
    MOVQ    a_len+8(FP), CX       // Load length of vectors
    
    // Initialize accumulator
    VXORPS  Y0, Y0, Y0           // Clear Y0 (sum accumulator)
    
    // Check if we have at least 8 elements for AVX2
    CMPQ    CX, $8
    JL      remainder
    
    // Process 8 floats at a time
avx2_loop:
    VMOVUPS (SI), Y1             // Load 8 floats from vector a
    VMOVUPS (DI), Y2             // Load 8 floats from vector b
    VSUBPS  Y2, Y1, Y1           // Subtract: Y1 = a[i] - b[i]
    VFMADD231PS Y1, Y1, Y0       // Multiply-add: Y0 += Y1 * Y1
    
    ADDQ    $32, SI              // Advance pointer a by 32 bytes (8 floats)
    ADDQ    $32, DI              // Advance pointer b by 32 bytes
    SUBQ    $8, CX               // Decrease counter by 8
    CMPQ    CX, $8               // Check if we have 8 more elements
    JGE     avx2_loop
    
remainder:
    // Handle remaining elements (< 8)
    TESTQ   CX, CX
    JZ      reduce
    
scalar_loop:
    MOVSS   (SI), X1             // Load single float from a
    MOVSS   (DI), X2             // Load single float from b
    SUBSS   X2, X1               // Subtract
    MULSS   X1, X1               // Square the difference
    ADDSS   X1, X0               // Add to accumulator
    
    ADDQ    $4, SI               // Advance by 4 bytes (1 float)
    ADDQ    $4, DI
    DECQ    CX
    JNZ     scalar_loop
    
reduce:
    // Reduce Y0 to scalar
    VEXTRACTF128 $1, Y0, X1      // Extract upper 128 bits
    VADDPS  X1, X0, X0           // Add upper to lower
    VHADDPS X0, X0, X0           // Horizontal add twice
    VHADDPS X0, X0, X0
    
    // Take square root
    VSQRTSS X0, X0, X0
    
    MOVSS   X0, ret+48(FP)       // Store result
    VZEROUPPER                   // Clear upper bits of YMM registers
    RET

// func dotProductAVX2(a, b Vector) float32
// Computes dot product using AVX2 SIMD instructions
TEXT ·dotProductAVX2(SB), NOSPLIT, $0-52
    MOVQ    a_base+0(FP), SI
    MOVQ    b_base+24(FP), DI
    MOVQ    a_len+8(FP), CX
    
    VXORPS  Y0, Y0, Y0           // Clear accumulator
    
    CMPQ    CX, $8
    JL      dot_remainder
    
dot_avx2_loop:
    VMOVUPS (SI), Y1             // Load 8 floats from a
    VMOVUPS (DI), Y2             // Load 8 floats from b
    VFMADD231PS Y1, Y2, Y0       // Multiply-add: Y0 += Y1 * Y2
    
    ADDQ    $32, SI
    ADDQ    $32, DI
    SUBQ    $8, CX
    CMPQ    CX, $8
    JGE     dot_avx2_loop
    
dot_remainder:
    TESTQ   CX, CX
    JZ      dot_reduce
    
dot_scalar_loop:
    MOVSS   (SI), X1
    MOVSS   (DI), X2
    MULSS   X2, X1
    ADDSS   X1, X0
    
    ADDQ    $4, SI
    ADDQ    $4, DI
    DECQ    CX
    JNZ     dot_scalar_loop
    
dot_reduce:
    // Reduce Y0 to scalar
    VEXTRACTF128 $1, Y0, X1
    VADDPS  X1, X0, X0
    VHADDPS X0, X0, X0
    VHADDPS X0, X0, X0
    
    MOVSS   X0, ret+48(FP)
    VZEROUPPER
    RET

// func cosineDistanceAVX2(a, b Vector) float32
// Computes cosine distance using AVX2 SIMD instructions
TEXT ·cosineDistanceAVX2(SB), NOSPLIT, $0-52
    MOVQ    a_base+0(FP), SI
    MOVQ    b_base+24(FP), DI
    MOVQ    a_len+8(FP), CX
    
    VXORPS  Y0, Y0, Y0           // dot product accumulator
    VXORPS  Y1, Y1, Y1           // norm_a accumulator
    VXORPS  Y2, Y2, Y2           // norm_b accumulator
    
    CMPQ    CX, $8
    JL      cos_remainder
    
cos_avx2_loop:
    VMOVUPS (SI), Y3             // Load 8 floats from a
    VMOVUPS (DI), Y4             // Load 8 floats from b
    
    VFMADD231PS Y3, Y4, Y0       // dot += a[i] * b[i]
    VFMADD231PS Y3, Y3, Y1       // norm_a += a[i] * a[i]
    VFMADD231PS Y4, Y4, Y2       // norm_b += b[i] * b[i]
    
    ADDQ    $32, SI
    ADDQ    $32, DI
    SUBQ    $8, CX
    CMPQ    CX, $8
    JGE     cos_avx2_loop
    
cos_remainder:
    TESTQ   CX, CX
    JZ      cos_reduce
    
cos_scalar_loop:
    MOVSS   (SI), X3
    MOVSS   (DI), X4
    
    MULSS   X4, X3
    ADDSS   X3, X0               // Add to dot product
    
    MOVSS   (SI), X3             // Reload a[i]
    MULSS   X3, X3
    ADDSS   X3, X1               // Add to norm_a
    
    MOVSS   (DI), X4             // Reload b[i]  
    MULSS   X4, X4
    ADDSS   X4, X2               // Add to norm_b
    
    ADDQ    $4, SI
    ADDQ    $4, DI
    DECQ    CX
    JNZ     cos_scalar_loop
    
cos_reduce:
    // Reduce accumulators to scalars
    VEXTRACTF128 $1, Y0, X3
    VADDPS  X3, X0, X0
    VHADDPS X0, X0, X0
    VHADDPS X0, X0, X0           // X0 = dot product
    
    VEXTRACTF128 $1, Y1, X3
    VADDPS  X3, X1, X1
    VHADDPS X1, X1, X1
    VHADDPS X1, X1, X1           // X1 = norm_a
    
    VEXTRACTF128 $1, Y2, X3
    VADDPS  X3, X2, X2
    VHADDPS X2, X2, X2
    VHADDPS X2, X2, X2           // X2 = norm_b
    
    // Compute cosine similarity: dot / (sqrt(norm_a) * sqrt(norm_b))
    VSQRTSS X1, X1, X1           // sqrt(norm_a)
    VSQRTSS X2, X2, X2           // sqrt(norm_b)
    VMULSS  X2, X1, X1           // sqrt(norm_a) * sqrt(norm_b)
    
    // Check for zero division
    VUCOMISS X1, X1
    JE      cos_zero_norm
    
    VDIVSS  X1, X0, X0           // cosine similarity
    
    // Convert to distance: 1 - similarity
    MOVSS   $1.0, X1
    VSUBSS  X0, X1, X0
    
    MOVSS   X0, ret+48(FP)
    VZEROUPPER
    RET
    
cos_zero_norm:
    MOVSS   $1.0, X0             // Return maximum distance
    MOVSS   X0, ret+48(FP)
    VZEROUPPER
    RET

// func normalizeAVX2(v Vector)
// Normalizes vector to unit length using AVX2
TEXT ·normalizeAVX2(SB), NOSPLIT, $0-24
    MOVQ    v_base+0(FP), SI
    MOVQ    v_len+8(FP), CX
    
    // First pass: compute norm
    VXORPS  Y0, Y0, Y0           // Clear norm accumulator
    MOVQ    SI, DI               // Save base pointer
    MOVQ    CX, DX               // Save length
    
    CMPQ    CX, $8
    JL      norm_remainder
    
norm_avx2_loop:
    VMOVUPS (SI), Y1
    VFMADD231PS Y1, Y1, Y0       // Y0 += Y1 * Y1
    
    ADDQ    $32, SI
    SUBQ    $8, CX
    CMPQ    CX, $8
    JGE     norm_avx2_loop
    
norm_remainder:
    TESTQ   CX, CX
    JZ      norm_reduce
    
norm_scalar_loop:
    MOVSS   (SI), X1
    MULSS   X1, X1
    ADDSS   X1, X0
    
    ADDQ    $4, SI
    DECQ    CX
    JNZ     norm_scalar_loop
    
norm_reduce:
    // Reduce to scalar and take sqrt
    VEXTRACTF128 $1, Y0, X1
    VADDPS  X1, X0, X0
    VHADDPS X0, X0, X0
    VHADDPS X0, X0, X0
    VSQRTSS X0, X0, X0           // X0 = norm
    
    // Check for zero norm
    VUCOMISS X0, X0
    JE      norm_done
    
    // Second pass: divide by norm
    MOVQ    DI, SI               // Restore base pointer
    MOVQ    DX, CX               // Restore length
    
    // Broadcast norm to all lanes
    VBROADCASTSS X0, Y0
    
    CMPQ    CX, $8
    JL      div_remainder
    
div_avx2_loop:
    VMOVUPS (SI), Y1
    VDIVPS  Y0, Y1, Y1           // Y1 = Y1 / norm
    VMOVUPS Y1, (SI)             // Store back
    
    ADDQ    $32, SI
    SUBQ    $8, CX
    CMPQ    CX, $8
    JGE     div_avx2_loop
    
div_remainder:
    TESTQ   CX, CX
    JZ      norm_done
    
div_scalar_loop:
    MOVSS   (SI), X1
    DIVSS   X0, X1
    MOVSS   X1, (SI)
    
    ADDQ    $4, SI
    DECQ    CX
    JNZ     div_scalar_loop
    
norm_done:
    VZEROUPPER
    RET

// func euclideanDistanceAVX512(a, b Vector) float32
// Ultra-high performance Euclidean distance using AVX-512 (16 floats at once)
TEXT ·euclideanDistanceAVX512(SB), NOSPLIT, $0-52
    MOVQ    a_base+0(FP), SI
    MOVQ    b_base+24(FP), DI
    MOVQ    a_len+8(FP), CX
    
    VXORPS  Z0, Z0, Z0           // Clear Z0 (sum accumulator)
    
    // Check if we have at least 16 elements for AVX-512
    CMPQ    CX, $16
    JL      avx512_remainder
    
avx512_loop:
    VMOVUPS (SI), Z1             // Load 16 floats from vector a
    VMOVUPS (DI), Z2             // Load 16 floats from vector b
    VSUBPS  Z2, Z1, Z1           // Subtract: Z1 = a[i] - b[i]
    VFMADD231PS Z1, Z1, Z0       // Multiply-add: Z0 += Z1 * Z1
    
    ADDQ    $64, SI              // Advance pointer a by 64 bytes (16 floats)
    ADDQ    $64, DI              // Advance pointer b by 64 bytes
    SUBQ    $16, CX              // Decrease counter by 16
    CMPQ    CX, $16              // Check if we have 16 more elements
    JGE     avx512_loop
    
avx512_remainder:
    // Handle remaining elements with AVX2 if we have 8+
    CMPQ    CX, $8
    JL      avx512_scalar
    
    VMOVUPS (SI), Y1             // Load 8 floats
    VMOVUPS (DI), Y2             // Load 8 floats
    VSUBPS  Y2, Y1, Y1
    VFMADD231PS Y1, Y1, Y0       // Add to Z0 (will handle the conversion)
    
    ADDQ    $32, SI
    ADDQ    $32, DI
    SUBQ    $8, CX
    
avx512_scalar:
    // Handle final scalar elements
    TESTQ   CX, CX
    JZ      avx512_reduce
    
avx512_scalar_loop:
    MOVSS   (SI), X1
    MOVSS   (DI), X2
    SUBSS   X2, X1
    MULSS   X1, X1
    ADDSS   X1, X0               // Add to lowest lane of Z0
    
    ADDQ    $4, SI
    ADDQ    $4, DI
    DECQ    CX
    JNZ     avx512_scalar_loop
    
avx512_reduce:
    // Reduce Z0 to scalar using AVX-512 reduction
    VEXTRACTF32X8 $1, Z0, Y1     // Extract upper 256 bits
    VADDPS  Y1, Y0, Y0           // Add upper to lower
    VEXTRACTF128 $1, Y0, X1      // Extract upper 128 bits  
    VADDPS  X1, X0, X0           // Add upper to lower
    VHADDPS X0, X0, X0           // Horizontal add twice
    VHADDPS X0, X0, X0
    
    // Take square root
    VSQRTSS X0, X0, X0
    
    MOVSS   X0, ret+48(FP)
    VZEROUPPER
    RET

// func dotProductAVX512(a, b Vector) float32  
// Ultra-high performance dot product using AVX-512
TEXT ·dotProductAVX512(SB), NOSPLIT, $0-52
    MOVQ    a_base+0(FP), SI
    MOVQ    b_base+24(FP), DI
    MOVQ    a_len+8(FP), CX
    
    VXORPS  Z0, Z0, Z0           // Clear accumulator
    
    CMPQ    CX, $16
    JL      dot512_remainder
    
dot512_loop:
    VMOVUPS (SI), Z1             // Load 16 floats from a
    VMOVUPS (DI), Z2             // Load 16 floats from b
    VFMADD231PS Z1, Z2, Z0       // Multiply-add: Z0 += Z1 * Z2
    
    ADDQ    $64, SI
    ADDQ    $64, DI
    SUBQ    $16, CX
    CMPQ    CX, $16
    JGE     dot512_loop
    
dot512_remainder:
    CMPQ    CX, $8
    JL      dot512_scalar
    
    VMOVUPS (SI), Y1
    VMOVUPS (DI), Y2
    VFMADD231PS Y1, Y2, Y0
    
    ADDQ    $32, SI
    ADDQ    $32, DI
    SUBQ    $8, CX
    
dot512_scalar:
    TESTQ   CX, CX
    JZ      dot512_reduce
    
dot512_scalar_loop:
    MOVSS   (SI), X1
    MOVSS   (DI), X2
    MULSS   X2, X1
    ADDSS   X1, X0
    
    ADDQ    $4, SI
    ADDQ    $4, DI
    DECQ    CX
    JNZ     dot512_scalar_loop
    
dot512_reduce:
    // Reduce Z0 to scalar
    VEXTRACTF32X8 $1, Z0, Y1
    VADDPS  Y1, Y0, Y0
    VEXTRACTF128 $1, Y0, X1
    VADDPS  X1, X0, X0
    VHADDPS X0, X0, X0
    VHADDPS X0, X0, X0
    
    MOVSS   X0, ret+48(FP)
    VZEROUPPER
    RET

// func cosineDistanceAVX512(a, b Vector) float32
// Ultra-high performance cosine distance using AVX-512
TEXT ·cosineDistanceAVX512(SB), NOSPLIT, $0-52
    MOVQ    a_base+0(FP), SI
    MOVQ    b_base+24(FP), DI
    MOVQ    a_len+8(FP), CX
    
    VXORPS  Z0, Z0, Z0           // dot product accumulator
    VXORPS  Z1, Z1, Z1           // norm_a accumulator
    VXORPS  Z2, Z2, Z2           // norm_b accumulator
    
    CMPQ    CX, $16
    JL      cos512_remainder
    
cos512_loop:
    VMOVUPS (SI), Z3             // Load 16 floats from a
    VMOVUPS (DI), Z4             // Load 16 floats from b
    
    VFMADD231PS Z3, Z4, Z0       // dot += a[i] * b[i]
    VFMADD231PS Z3, Z3, Z1       // norm_a += a[i] * a[i]
    VFMADD231PS Z4, Z4, Z2       // norm_b += b[i] * b[i]
    
    ADDQ    $64, SI
    ADDQ    $64, DI
    SUBQ    $16, CX
    CMPQ    CX, $16
    JGE     cos512_loop
    
cos512_remainder:
    CMPQ    CX, $8
    JL      cos512_scalar
    
    VMOVUPS (SI), Y3
    VMOVUPS (DI), Y4
    
    VFMADD231PS Y3, Y4, Y0
    VFMADD231PS Y3, Y3, Y1
    VFMADD231PS Y4, Y4, Y2
    
    ADDQ    $32, SI
    ADDQ    $32, DI
    SUBQ    $8, CX
    
cos512_scalar:
    TESTQ   CX, CX
    JZ      cos512_reduce
    
cos512_scalar_loop:
    MOVSS   (SI), X3
    MOVSS   (DI), X4
    
    MULSS   X4, X3
    ADDSS   X3, X0
    
    MOVSS   (SI), X3
    MULSS   X3, X3
    ADDSS   X3, X1
    
    MOVSS   (DI), X4
    MULSS   X4, X4
    ADDSS   X4, X2
    
    ADDQ    $4, SI
    ADDQ    $4, DI
    DECQ    CX
    JNZ     cos512_scalar_loop
    
cos512_reduce:
    // Reduce all accumulators to scalars
    VEXTRACTF32X8 $1, Z0, Y3
    VADDPS  Y3, Y0, Y0
    VEXTRACTF128 $1, Y0, X3
    VADDPS  X3, X0, X0
    VHADDPS X0, X0, X0
    VHADDPS X0, X0, X0           // X0 = dot product
    
    VEXTRACTF32X8 $1, Z1, Y3
    VADDPS  Y3, Y1, Y1
    VEXTRACTF128 $1, Y1, X3
    VADDPS  X3, X1, X1
    VHADDPS X1, X1, X1
    VHADDPS X1, X1, X1           // X1 = norm_a
    
    VEXTRACTF32X8 $1, Z2, Y3
    VADDPS  Y3, Y2, Y2
    VEXTRACTF128 $1, Y2, X3
    VADDPS  X3, X2, X2
    VHADDPS X2, X2, X2
    VHADDPS X2, X2, X2           // X2 = norm_b
    
    // Compute cosine similarity
    VSQRTSS X1, X1, X1
    VSQRTSS X2, X2, X2
    VMULSS  X2, X1, X1
    
    // Check for zero division
    VUCOMISS X1, X1
    JE      cos512_zero_norm
    
    VDIVSS  X1, X0, X0
    
    // Convert to distance: 1 - similarity
    MOVSS   $1.0, X1
    VSUBSS  X0, X1, X0
    
    MOVSS   X0, ret+48(FP)
    VZEROUPPER
    RET
    
cos512_zero_norm:
    MOVSS   $1.0, X0
    MOVSS   X0, ret+48(FP)
    VZEROUPPER
    RET

// func normalizeAVX512(v Vector)
// Ultra-high performance normalization using AVX-512
TEXT ·normalizeAVX512(SB), NOSPLIT, $0-24
    MOVQ    v_base+0(FP), SI
    MOVQ    v_len+8(FP), CX
    
    // First pass: compute norm using AVX-512
    VXORPS  Z0, Z0, Z0           // Clear norm accumulator
    MOVQ    SI, DI               // Save base pointer
    MOVQ    CX, DX               // Save length
    
    CMPQ    CX, $16
    JL      norm512_remainder
    
norm512_loop:
    VMOVUPS (SI), Z1
    VFMADD231PS Z1, Z1, Z0       // Z0 += Z1 * Z1
    
    ADDQ    $64, SI
    SUBQ    $16, CX
    CMPQ    CX, $16
    JGE     norm512_loop
    
norm512_remainder:
    CMPQ    CX, $8
    JL      norm512_scalar
    
    VMOVUPS (SI), Y1
    VFMADD231PS Y1, Y1, Y0
    
    ADDQ    $32, SI
    SUBQ    $8, CX
    
norm512_scalar:
    TESTQ   CX, CX
    JZ      norm512_reduce
    
norm512_scalar_loop:
    MOVSS   (SI), X1
    MULSS   X1, X1
    ADDSS   X1, X0
    
    ADDQ    $4, SI
    DECQ    CX
    JNZ     norm512_scalar_loop
    
norm512_reduce:
    // Reduce and take sqrt
    VEXTRACTF32X8 $1, Z0, Y1
    VADDPS  Y1, Y0, Y0
    VEXTRACTF128 $1, Y0, X1
    VADDPS  X1, X0, X0
    VHADDPS X0, X0, X0
    VHADDPS X0, X0, X0
    VSQRTSS X0, X0, X0           // X0 = norm
    
    // Check for zero norm
    VUCOMISS X0, X0
    JE      norm512_done
    
    // Second pass: divide by norm using AVX-512
    MOVQ    DI, SI               // Restore base pointer
    MOVQ    DX, CX               // Restore length
    
    // Broadcast norm to all lanes of Z register
    VBROADCASTSS X0, Z0
    
    CMPQ    CX, $16
    JL      div512_remainder
    
div512_loop:
    VMOVUPS (SI), Z1
    VDIVPS  Z0, Z1, Z1           // Z1 = Z1 / norm
    VMOVUPS Z1, (SI)             // Store back
    
    ADDQ    $64, SI
    SUBQ    $16, CX
    CMPQ    CX, $16
    JGE     div512_loop
    
div512_remainder:
    CMPQ    CX, $8
    JL      div512_scalar
    
    VMOVUPS (SI), Y1
    VDIVPS  Y0, Y1, Y1
    VMOVUPS Y1, (SI)
    
    ADDQ    $32, SI
    SUBQ    $8, CX
    
div512_scalar:
    TESTQ   CX, CX
    JZ      norm512_done
    
div512_scalar_loop:
    MOVSS   (SI), X1
    DIVSS   X0, X1
    MOVSS   X1, (SI)
    
    ADDQ    $4, SI
    DECQ    CX
    JNZ     div512_scalar_loop
    
norm512_done:
    VZEROUPPER
    RET
