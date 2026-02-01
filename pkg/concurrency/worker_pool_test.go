package concurrency

import (
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestWorkerPool(t *testing.T) {
	poolSize := 5
	pool := NewWorkerPool(poolSize)
	defer pool.Stop()

	var counter int32
	numTasks := 100
	var wg sync.WaitGroup
	wg.Add(numTasks)

	for i := 0; i < numTasks; i++ {
		pool.Submit(func() {
			defer wg.Done()
			atomic.AddInt32(&counter, 1)
			time.Sleep(time.Millisecond) // Simulate work
		})
	}

	wg.Wait()

	if counter != int32(numTasks) {
		t.Errorf("Expected %d tasks executed, got %d", numTasks, counter)
	}
}

func TestWorkerPool_PanicRecovery(t *testing.T) {
	pool := NewWorkerPool(1)
	defer pool.Stop()

	var wg sync.WaitGroup
	wg.Add(1)

	// Submit a task that panics
	pool.Submit(func() {
		defer wg.Done()
		panic("oops")
	})

	wg.Wait()

	// Ensure pool is still running by submitting another task
	done := make(chan bool)
	pool.Submit(func() {
		done <- true
	})

	select {
	case <-done:
		// Success
	case <-time.After(time.Second):
		t.Error("Worker pool died after panic")
	}
}
