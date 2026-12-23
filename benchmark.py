import os, time, psutil
from huggingface_hub import hf_hub_download
from llama_cpp import Llama

process = psutil.Process(os.getpid())
ram_before = process.memory_info().rss / (1024 * 1024)
print(f"[1/4] Baseline Python RAM: {ram_before:.2f} MB")

print("[2/4] Downloading 4-bit quantized Qwen2.5-0.5B model (~400 MB)...")
model_path = hf_hub_download(
    repo_id="Qwen/Qwen2.5-0.5B-Instruct-GGUF",
    filename="qwen2.5-0.5b-instruct-q4_k_m.gguf"
)

print("[3/4] Loading INT4 model into RAM...")
start_load = time.time()
llm = Llama(model_path=model_path, n_ctx=1024, n_threads=4, verbose=False)
load_time = time.time() - start_load

ram_after = process.memory_info().rss / (1024 * 1024)
model_ram = ram_after - ram_before
print(f"      Loaded in {load_time:.2f}s | Model RAM Footprint: {model_ram:.2f} MB")

print("[4/4] Running ECE inference benchmark...\n")
prompt = "Explain in 3 short bullet points why decoupling capacitors are placed near microcontroller power pins."
start_gen = time.time()
output = llm.create_chat_completion(messages=[{"role": "user", "content": prompt}], max_tokens=150)
gen_time = time.time() - start_gen

reply = output["choices"][0]["message"]["content"]
tokens = output["usage"]["completion_tokens"]
tps = tokens / gen_time

print("--- AI RESPONSE ---")
print(reply.strip())
print("\n--- YOUR HARDWARE BENCHMARK ---")
print(f"Quantization     : INT4 (Q4_K_M)")
print(f"Model RAM Used   : {model_ram:.2f} MB")
print(f"Tokens Generated : {tokens}")
print(f"Inference Speed  : {tps:.2f} tokens/sec")
