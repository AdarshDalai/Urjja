package concurrency

import (
	"sync"
)

// WorkerPool manages a pool of workers to execute tasks concurrently.
// It is useful for limiting the number of goroutines when processing large batches of tasks.
type WorkerPool struct {
	maxWorkers int
	taskChan   chan func()
	wg         sync.WaitGroup
	quit       chan struct{}
}

// NewWorkerPool creates a new WorkerPool with the specified number of workers.
func NewWorkerPool(maxWorkers int) *WorkerPool {
	if maxWorkers <= 0 {
		maxWorkers = 1
	}

	pool := &WorkerPool{
		maxWorkers: maxWorkers,
		taskChan:   make(chan func(), maxWorkers*2), // Buffer to allow some queuing
		quit:       make(chan struct{}),
	}

	pool.start()
	return pool
}

// start initializes the workers.
func (p *WorkerPool) start() {
	for i := 0; i < p.maxWorkers; i++ {
		p.wg.Add(1)
		go func() {
			defer p.wg.Done()
			for {
				select {
				case task, ok := <-p.taskChan:
					if !ok {
						return
					}
					p.executeSafe(task)
				case <-p.quit:
					return
				}
			}
		}()
	}
}

// executeSafe runs a task with panic recovery.
func (p *WorkerPool) executeSafe(task func()) {
	defer func() {
		if r := recover(); r != nil {
			// In production, we should log this panic
			// For now, we just ensure the worker doesn't die and the pool keeps running
		}
	}()
	task()
}

// Submit adds a task to the pool. Use a WaitGroup in the task itself if you need to wait for individual completion.
// This call blocks if the task buffer is full.
func (p *WorkerPool) Submit(task func()) {
	select {
	case p.taskChan <- task:
	case <-p.quit:
		// Pool is shutting down, don't accept new tasks
	}
}

// Stop stops the worker pool and waits for all workers to finish.
// It does NOT wait for all submitted tasks to complete if they haven't been picked up yet,
// unless you use a separate coordination mechanism (like an external WaitGroup).
// To process all remaining tasks, close the task channel instead.
func (p *WorkerPool) Stop() {
	close(p.quit)
	p.wg.Wait()
}

// StopAndWait stops accepting new tasks and waits for all buffered tasks to execute.
func (p *WorkerPool) StopAndWait() {
	close(p.taskChan)
	p.wg.Wait()
}
