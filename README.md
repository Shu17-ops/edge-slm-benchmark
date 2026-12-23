# Edge-SLM Hardware Benchmark: INT4 vs. INT8 on x86 CPU

Benchmarking memory footprint, load latency, and token throughput of quantized Small Language Models (`Qwen2.5-0.5B-Instruct`) locally on an 8 GB RAM BOSS Linux laptop (`n_threads=4`, `llama.cpp`).

## Measured Hardware Benchmarks
| Precision | Disk Size | Load Time | Peak RAM | Inference Speed | Trade-Off |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **INT4 (`Q4_K_M`)** | 491 MB | 2.39 s | **559.65 MB (-30%)** | 7.08 tok/s | Lowest RAM; CPU bit-unpacking overhead |
| **INT8 (`Q8_0`)** | 676 MB | **2.22 s** | 798.76 MB | **10.74 tok/s (+51%)** | Native 8-bit vector math; higher RAM |

## How to Run
    pip install -r requirements.txt
    python compare.py
