import time
import random

class PerformanceTracker:
    def __init__(self):
        self.baseline_avg = 3.5  # Seconds for manual/keyword search
        
    def measure_latency(self, func, *args):
        """Run a function and measure its execution time"""
        start_time = time.time()
        result = func(*args)
        end_time = time.time()
        latency = end_time - start_time
        return result, latency

    def calculate_improvement(self, actual_latency):
        """Calculate percentage improvement over baseline"""
        if actual_latency == 0: return 0
        improvement = ((self.baseline_avg - actual_latency) / self.baseline_avg) * 100
        return improvement

# Mock for standalone testing without AWS
def mock_retrieval(query):
    time.sleep(random.uniform(1.5, 2.5)) # Simulate network/LLM latency
    return "This is a simulated RAG response."

if __name__ == "__main__":
    tracker = PerformanceTracker()
    print("--- RAG Performance Benchmark ---")
    
    print(f"Baseline (Manual Search): {tracker.baseline_avg}s")
    
    # Simulate a query
    print("Running RAG Query...")
    _, latency = tracker.measure_latency(mock_retrieval, "test query")
    
    print(f"RAG Latency: {latency:.2f}s")
    print(f"Improvement: {tracker.calculate_improvement(latency):.1f}%")
