import os
os.environ.setdefault("RANK", "0")
os.environ.setdefault("LOCAL_RANK", "0")
from transformers import AutoTokenizer
from src.model_memory_llama import CustomLlamaConfig, LlamaMem
import torch

tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B")

config = CustomLlamaConfig(
    use_memory=True,
    memory_slots=32,      # 🔴 УМЕНЬШИЛИ
    num_mem_heads=2,       # 🔴 УМЕНЬШИЛИ
    hidden_size=2048,      # убедись, что совпадает с моделью
)

torch.cuda.reset_peak_memory_stats()

model = LlamaMem.from_config(config, tokenizer)
model = model.to("cuda", dtype=torch.float16)

print("OK, loaded")
print("peak MB:", torch.cuda.max_memory_allocated() / 1024**2)
