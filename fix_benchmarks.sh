#!/bin/bash
# Fix benchmark file by replacing function calls with error handling

file="pkg/vector/vector_bench_test.go"

# Replace single line calls like: _ = ops.Function(...)
perl -i -pe '
  if (/^(\s+)_ = ((?:ops|localOps)\.(?:EuclideanDistance|CosineDistance|DotProduct))\(([^)]+)\)/) {
    my $indent = $1;
    my $func = $2; 
    my $args = $3;
    s/.*/${indent}result, err := ${func}(${args})\n${indent}if err != nil {\n${indent}\tb.Fatal(err)\n${indent}}\n${indent}_ = result/;
  }
' "$file"

# Replace assignments like: dist := ops.Function(...)  
perl -i -pe '
  if (/^(\s+)(\w+) := ((?:ops|localOps)\.(?:EuclideanDistance|CosineDistance|DotProduct))\(([^)]+)\)/) {
    my $indent = $1;
    my $var = $2;
    my $func = $3; 
    my $args = $4;
    s/.*/${indent}${var}, err := ${func}(${args})\n${indent}if err != nil {\n${indent}\tb.Fatal(err)\n${indent}}/;
  }
' "$file"

# Replace batch distance calls
perl -i -pe '
  if (/^(\s+)(\w+) := ((?:ops|localOps)\.BatchDistance)\(([^)]+)\)/) {
    my $indent = $1;
    my $var = $2;
    my $func = $3; 
    my $args = $4;
    s/.*/${indent}${var}, err := ${func}(${args})\n${indent}if err != nil {\n${indent}\tb.Fatal(err)\n${indent}}/;
  }
' "$file"

perl -i -pe '
  if (/^(\s+)_ = ((?:ops|localOps)\.BatchDistance)\(([^)]+)\)/) {
    my $indent = $1;
    my $func = $2; 
    my $args = $3;
    s/.*/${indent}result, err := ${func}(${args})\n${indent}if err != nil {\n${indent}\tb.Fatal(err)\n${indent}}\n${indent}_ = result/;
  }
' "$file"
