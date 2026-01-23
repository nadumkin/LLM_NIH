import os
from typing import List, Optional

import torch
from transformers import AutoTokenizer, AutoConfig

from src.model_memory_llama import CustomLlamaConfig, LlamaMem
from .model import ModelProvider


class StreamingLM2(ModelProvider):
    """
    Correct LM2 streaming provider.

    Protocol (LM2-style NIaH):
      reset_memory()
      ingest_context(context)      # streaming, NO generation
      answer_question(question)    # chunk-wise generation (T == M)

    Key constraints:
      - fixed sequence length T = chunk_size
      - memory length M == T
      - no token-by-token generation
      - attention_mask ALWAYS provided
    """

    def __init__(
        self,
        model_name: str,
        ckpt_path: str,
        chunk_size: int = 2048,
        memory_slots: int = 2048,
        num_mem_heads: int = 8,
        device: str = "cuda",
        dtype: Optional[torch.dtype] = torch.float16,
    ):
        # ------------------ env ------------------
        os.environ.setdefault("RANK", "0")
        os.environ.setdefault("LOCAL_RANK", "0")

        self.model_name = model_name
        self.chunk_size = int(chunk_size)
        self.device = device

        # ---------------- tokenizer ----------------
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # ---------------- config -------------------
        base_cfg = AutoConfig.from_pretrained(model_name).to_dict()
        config = CustomLlamaConfig(
            **base_cfg,
            use_memory=True,
            memory_slots=memory_slots,
            num_mem_heads=num_mem_heads,
        )

        # ---------------- model --------------------
        self.model = LlamaMem.from_ckpt(
            ckpt_path,
            config=config,
            tokenizer=self.tokenizer,
            rank=0,
            load_memory=True,
            resume_training=False,
        )


        self.model = self.model.to(self.device, dtype=dtype)
        self.model.eval()

        # reusable masks
        self._full_mask = torch.ones(
            (1, self.chunk_size), device=self.device
        )
        
        model_dtype = next(self.model.parameters()).dtype
        if hasattr(self.model, "memory"):
            self.model.memory.data = self.model.memory.data.to(model_dtype)

    # ============================================================
    # Required abstract methods (compatibility)
    # ============================================================
    def generate_prompt(self, context: str, question: str) -> str:
        # legacy compatibility ONLY
        return f"{context}\n\n{question}"

    async def evaluate_model(self, prompt: str) -> str:
        # legacy compatibility ONLY
        return self.generate(prompt)

    # ============================================================
    # Token helpers (NeedleHaystack compatibility)
    # ============================================================
    def encode_text_to_tokens(self, text: str):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode_tokens(self, tokens, max_tokens=None):
        if max_tokens is not None:
            tokens = tokens[:max_tokens]
        return self.tokenizer.decode(tokens, skip_special_tokens=True)

    # ============================================================
    # LM2 core API
    # ============================================================
    def reset_memory(self):
        if hasattr(self.model, "memory"):
            self.model.memory.zero_()
            self.model.memory.data = self.model.memory.data.to(
                dtype=next(self.model.parameters()).dtype
            )



    def _chunk(self, tokens: List[int]) -> List[List[int]]:
        return [
            tokens[i : i + self.chunk_size]
            for i in range(0, len(tokens), self.chunk_size)
        ]
    
    def _ensure_memory_dtype(self):
        if hasattr(self.model, "memory"):
            dt = next(self.model.parameters()).dtype
            if self.model.memory.dtype != dt:
                self.model.memory.data = self.model.memory.data.to(dt)

    @torch.no_grad()
    def _forward_chunk(self, chunk):
        t = len(chunk)
        if t == 0:
            return

        padded = chunk + [self.tokenizer.pad_token_id] * (self.chunk_size - t)
        input_ids = torch.tensor(padded, device=self.device).unsqueeze(0)

        attention_mask = torch.zeros((1, self.chunk_size), device=self.device)
        attention_mask[:, :t] = 1

        position_ids = torch.arange(
            0,
            self.chunk_size,
            device=self.device
        ).unsqueeze(0)

        _ = self.model(
            input_ids,
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        self._ensure_memory_dtype()


    # ============================================================
    # Context ingestion (NO generation)
    # ============================================================
    async def ingest_context(self, context: str):
        tokens = self.tokenizer.encode(context, add_special_tokens=False)

        for chunk in self._chunk(tokens):
            self._forward_chunk(chunk)

    # ============================================================
    # Question + generation (chunk-wise, LM2-correct)
    # ============================================================
    @torch.no_grad()
    def answer_question(
        self,
        question: str,
        max_new_tokens: int = 128,
    ) -> str:
        """
        LM2-correct generation:
        - question streamed into memory
        - generation done in fixed-size chunks
        - M == T always
        """

        # 1) ingest question text
        q_tokens = self.tokenizer.encode(
            question + "\nAnswer:",
            add_special_tokens=False,
        )

        for chunk in self._chunk(q_tokens):
            self._forward_chunk(chunk)

        # 2) generation loop (CHUNK-WISE)
        generated: List[int] = []

        # initial generation chunk = EOS repeated
        cur_chunk = torch.full(
            (1, self.chunk_size),
            self.tokenizer.eos_token_id,
            device=self.device,
            dtype=torch.long,
        )

        attention_mask = self._full_mask

        steps = max_new_tokens
        
        position_ids = torch.arange(0, self.chunk_size, device=self.device).unsqueeze(0)
        
        while steps > 0:
            logits, _, _ = self.model(
                cur_chunk,
                cur_chunk,
                attention_mask=attention_mask,
                position_ids=position_ids,
            )
            self._ensure_memory_dtype()

            # take last position
            next_token = logits[:, -1].argmax(dim=-1)
            token_id = int(next_token.item())
            generated.append(token_id)

            # shift window
            cur_chunk.zero_()
            cur_chunk[0, -1] = next_token

            steps -= 1
            if token_id == self.tokenizer.eos_token_id:
                break

        return self.tokenizer.decode(
            generated, skip_special_tokens=True
        ).strip()

    # ============================================================
    # Legacy combined-prompt generation (DO NOT USE FOR NIaH)
    # ============================================================
    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = 128) -> str:
        self.reset_memory()
        tokens = self.tokenizer.encode(prompt, add_special_tokens=False)

        for chunk in self._chunk(tokens):
            self._forward_chunk(chunk)

        return self.answer_question("", max_new_tokens=max_new_tokens)
