#!/bin/bash

# URJJA TORTURE TEST RUNNER
# Comprehensive testing script for production readiness assessment

echo "🔥 URJJA COMPREHENSIVE TORTURE TEST SUITE 🔥"
echo "==============================================="
echo

echo "📊 System Information:"
echo "Platform: $(uname -s) $(uname -m)"
echo "Go Version: $(go version)"
echo "CPUs: $(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 'unknown')"
echo

echo "🚀 Running System Capabilities Test..."
go test -v ./pkg/vector -run TestSystemCapabilitiesReport -timeout 30s
echo

echo "🔥 Running Brutal Torture Tests (may take several minutes)..."
echo "This will stress test ALL aspects of the system..."
go test -v ./pkg/vector -run TestLinusBrutalTorture -timeout 10m
echo

echo "🔍 Running Focused Investigation Tests..."
go test -v ./pkg/vector -run "TestConcurrencyRootCause|TestMemoryLeakRootCause|TestFloatingPointHandling|TestSIMDPrecisionIssues" -timeout 5m
echo

echo "🏃 Running Race Condition Detection..."
go test -race -v ./pkg/vector -run TestPoolDataRaces -timeout 2m
echo

echo "📈 Running Performance Benchmarks..."
go test -bench=BenchmarkEuclideanDistance -benchtime=3s ./pkg/vector -run=^$
echo

echo "🎯 Testing Index Performance..."
go test -bench=. ./pkg/index -run=^$ -benchtime=1s
echo

echo "📋 FINAL SUMMARY:"
echo "=================="
echo "✅ If all tests PASS: System is ready for production"
echo "⚠️  If tests show WARNINGS: Review and fix before production"
echo "❌ If tests FAIL: Critical issues must be fixed"
echo
echo "See FINAL_LINUS_ASSESSMENT.md for detailed analysis"
echo "See TORTURE_TEST_RESULTS.md for complete findings"
