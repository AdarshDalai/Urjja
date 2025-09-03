// CPU feature detection for the main package
// This provides the same functionality as the vector package
// but for the main CLI application

#include "textflag.h"

// func hasAVX2() bool
TEXT ·hasAVX2(SB), NOSPLIT, $0-1
    MOVL    $7, AX
    MOVL    $0, CX
    CPUID
    SHRL    $5, BX
    ANDL    $1, BX
    MOVB    BX, ret+0(FP)
    RET

// func hasAVX512() bool  
TEXT ·hasAVX512(SB), NOSPLIT, $0-1
    MOVL    $7, AX
    MOVL    $0, CX
    CPUID
    SHRL    $16, BX
    ANDL    $1, BX
    MOVB    BX, ret+0(FP)
    RET
