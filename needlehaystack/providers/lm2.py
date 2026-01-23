from .model import ModelProvider

import os
import torch
from transformers import AutoTokenizer, AutoConfig

from src.model_memory_llama import CustomLlamaConfig, LlamaMem


class LM2(ModelProvider):
    """
    Provider для LM2 (LlamaMem), совместимый с LLMNeedleHaystackTester.
    """

    def __init__(
        self,
        model_name: str,
        ckpt_path: str,
        sequence_length: int = 2048,
        memory_slots: int = 2048,
        num_mem_heads: int = 8,
        use_memory: bool = True,
        device: str = "cuda",
    ):
        # ---- make inference-safe environment ----
        os.environ.setdefault("RANK", "0")
        os.environ.setdefault("LOCAL_RANK", "0")

        self.model_name = model_name
        self.sequence_length = sequence_length
        self.device = device

        # Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        # Base HF config
        base_cfg = AutoConfig.from_pretrained(model_name).to_dict()

        # LM2 config
        config = CustomLlamaConfig(
            use_memory=use_memory,
            memory_slots=memory_slots,
            num_mem_heads=num_mem_heads,
            **base_cfg,
        )

        # Load model via LM2-native loader
        self.model = LlamaMem.from_ckpt(
            ckpt_path,
            config=config,
            tokenizer=self.tokenizer,
            rank=0,
            load_memory=use_memory,
            resume_training=False,
        )

        self.model = self.model.to(self.device)
        self.model.eval()

    # ------------------------------------------------------------------
    # REQUIRED PROVIDER API (аналог RWKVX)
    # ------------------------------------------------------------------

    def encode_text_to_tokens(self, text: str):
        """
        Encode text → token ids
        """
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode_tokens(self, tokens, max_tokens: int | None = None):
        """
        Decode tokens → text
        """
        if max_tokens is not None:
            tokens = tokens[:max_tokens]
        return self.tokenizer.decode(tokens, skip_special_tokens=True)

    def generate_prompt(self, context: str, question: str) -> str:
        """
        Build NIaH prompt
        """
        return f"{context}\n\n{question}\nAnswer:"

    async def evaluate_model(self, prompt: str) -> str:
        """
        Async wrapper (for compatibility)
        """
        return self.generate(prompt, max_new_tokens=128)

    # ------------------------------------------------------------------
    # CORE GENERATION (LM2-SPECIFIC)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int) -> str:
        """
        LM2 generation:
        - single forward
        - full-length padded context
        - NO autoregressive loop
        """

        enc = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            padding="max_length",           # 🔴 КРИТИЧЕСКИ ВАЖНО
            max_length=self.sequence_length,
        )

        input_ids = enc["input_ids"].to(self.device)

        # Single forward pass
        logits, _, _ = self.model(input_ids, input_ids)

        # Take last tokens as "generated answer"
        next_tokens = torch.argmax(
            logits[:, -max_new_tokens:, :],
            dim=-1
        )

        output_ids = torch.cat(
            [input_ids[:, :-max_new_tokens], next_tokens],
            dim=1
        )

        return self.tokenizer.decode(
            output_ids[0],
            skip_special_tokens=True
        ).strip()
