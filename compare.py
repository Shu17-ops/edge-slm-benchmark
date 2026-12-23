import os, time, psutil
from huggingface_hub import hf_hub_download
from llama_cpp import Llama

process = psutil.Process(os.getpid())
prompt = "Explain in 3 short bullet points why decoupling capacitors are placed near microcontroller power pins."

models = [
    ("INT4 (Q4_K_M)", "qwen2.5-0.5b-instruct-q4_k_m.gguf"),
    ("INT8 (Q8_0)",   "qwen2.5-0.5b-instruct-q8_0.gguf")
]

print("\n=== RUNNING INT4 vs INT8 EDGE HARDWARE BENCHMARK ===")
for label, fname in models:
    ram_before = process.memory_info().rss / (1024 * 1024)
    path = hf_hub_download(repo_id="Qwen/Qwen2.5-0.5B-Instruct-GGUF", filename=fname)
    
    t0 = time.time()
    llm = Llama(model_path=path, n_ctx=1024, n_threads=4, verbose=False)
    load_s = time.time() - t0
    
    ram_after = process.memory_info().rss / (1024 * 1024)
    mem_mb = ram_after - ram_before
    
    t1 = time.time()
    out = llm.create_chat_completion(messages=[{"role": "user", "content": prompt}], max_tokens=150)
    gen_s = time.time() - t1
    
    tokens = out["usage"]["completion_tokens"]
    tps = tokens / gen_s
    print(f"\n[{label}] Load: {load_s:.2f}s | RAM: {mem_mb:.2f} MB | Speed: {tps:.2f} tok/s")
    del llm
