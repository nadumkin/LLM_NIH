# llm_needle_haystack_tester.py

import asyncio
import glob
import json
import os
import time
from asyncio import Semaphore
from datetime import datetime, timezone

import numpy as np

from .evaluators import Evaluator
from .providers import ModelProvider


class LLMNeedleHaystackTester:
    """
    LM2-style Needle In A Haystack tester.

    Core protocol:
      1) reset_memory()
      2) ingest_context(context_with_needle)
      3) answer_question(retrieval_question)

    Context and question are NEVER concatenated.
    """

    def __init__(
        self,
        model_to_test: ModelProvider,
        evaluator: Evaluator,
        needle: str,
        haystack_dir: str,
        retrieval_question: str,
        results_version: int = 1,
        context_lengths_min: int = 1000,
        context_lengths_max: int = 16000,
        context_lengths_num_intervals: int = 35,
        context_lengths=None,
        document_depth_percent_min: int = 0,
        document_depth_percent_max: int = 100,
        document_depth_percent_intervals: int = 35,
        document_depth_percents=None,
        document_depth_percent_interval_type: str = "linear",
        num_concurrent_requests: int = 1,
        save_results: bool = True,
        save_contexts: bool = True,
        final_context_length_buffer: int = 200,
        seconds_to_sleep_between_completions=None,
        print_ongoing_status: bool = True,
    ):
        if not model_to_test:
            raise ValueError("model_to_test must be provided")
        if not evaluator:
            raise ValueError("evaluator must be provided")
        if not needle or not haystack_dir or not retrieval_question:
            raise ValueError("needle, haystack_dir and retrieval_question are required")

        self.model_to_test = model_to_test
        self.model_name = model_to_test.model_name
        self.evaluator = evaluator

        self.needle = needle
        self.haystack_dir = haystack_dir
        self.retrieval_question = retrieval_question
        self.results_version = results_version

        self.num_concurrent_requests = num_concurrent_requests
        self.save_results = save_results
        self.save_contexts = save_contexts
        self.final_context_length_buffer = final_context_length_buffer
        self.seconds_to_sleep_between_completions = seconds_to_sleep_between_completions
        self.print_ongoing_status = print_ongoing_status

        # ---- context lengths ----
        if context_lengths is None:
            self.context_lengths = np.round(
                np.linspace(
                    context_lengths_min,
                    context_lengths_max,
                    num=context_lengths_num_intervals,
                    endpoint=True,
                )
            ).astype(int)
        else:
            self.context_lengths = context_lengths

        # ---- depth percents ----
        if document_depth_percents is None:
            if document_depth_percent_interval_type == "linear":
                self.document_depth_percents = np.round(
                    np.linspace(
                        document_depth_percent_min,
                        document_depth_percent_max,
                        num=document_depth_percent_intervals,
                        endpoint=True,
                    )
                ).astype(int)
            elif document_depth_percent_interval_type == "sigmoid":
                self.document_depth_percents = [
                    self._logistic(x)
                    for x in np.linspace(
                        document_depth_percent_min,
                        document_depth_percent_max,
                        document_depth_percent_intervals,
                    )
                ]
            else:
                raise ValueError("depth interval type must be linear or sigmoid")
        else:
            self.document_depth_percents = document_depth_percents

        self.testing_results = []

    # ------------------------------------------------------------------
    # math helpers
    # ------------------------------------------------------------------
    def _logistic(self, x, L=100, x0=50, k=0.1):
        if x in [0, 100]:
            return x
        x = -k * (x - x0)
        return np.round(L / (1 + np.exp(-x)), 3)

    # ------------------------------------------------------------------
    # async orchestration
    # ------------------------------------------------------------------
    async def bound_evaluate_and_log(self, sem, *args):
        async with sem:
            await self.evaluate_and_log(*args)

    async def run_test(self):
        sem = Semaphore(self.num_concurrent_requests)
        tasks = []

        for context_length in self.context_lengths:
            for depth_percent in self.document_depth_percents:
                tasks.append(
                    self.bound_evaluate_and_log(sem, context_length, depth_percent)
                )

        await asyncio.gather(*tasks)

    def start_test(self):
        if self.print_ongoing_status:
            self.print_start_test_summary()
        asyncio.run(self.run_test())

    # ------------------------------------------------------------------
    # main evaluation logic (LM2-style)
    # ------------------------------------------------------------------
    async def evaluate_and_log(self, context_length, depth_percent):

        if self.save_results and self.result_exists(context_length, depth_percent):
            return

        # 1) build context with needle
        context = await self.generate_context(context_length, depth_percent)

        # 2) reset memory ONCE
        if hasattr(self.model_to_test, "reset_memory"):
            self.model_to_test.reset_memory()

        # 3) ingest context (NO generation)
        await self.model_to_test.ingest_context(context)

        test_start = time.time()

        # 4) ask question separately
        response = self.model_to_test.answer_question(self.retrieval_question)

        test_end = time.time()

        score = self.evaluator.evaluate_response(response)

        results = {
            "model": self.model_name,
            "context_length": int(context_length),
            "depth_percent": float(depth_percent),
            "version": self.results_version,
            "needle": self.needle,
            "model_response": response,
            "score": score,
            "test_duration_seconds": test_end - test_start,
            "test_timestamp_utc": datetime.now(timezone.utc).strftime(
                "%Y-%m-%d %H:%M:%S%z"
            ),
        }

        self.testing_results.append(results)

        if self.print_ongoing_status:
            print("-- Test Summary --")
            print(f"Context length: {context_length}")
            print(f"Depth: {depth_percent}%")
            print(f"Score: {score}")
            print(f"Response: {response}\n")

        fname = f"{self.model_name.replace('.', '_')}_len_{context_length}_depth_{int(depth_percent)}"

        if self.save_contexts:
            os.makedirs("contexts", exist_ok=True)
            with open(f"contexts/{fname}_context.txt", "w") as f:
                f.write(context)
            results["file_name"] = fname

        if self.save_results:
            os.makedirs("results", exist_ok=True)
            with open(f"results/{fname}_results.json", "w") as f:
                json.dump(results, f, indent=2)

        if self.seconds_to_sleep_between_completions:
            await asyncio.sleep(self.seconds_to_sleep_between_completions)

    # ------------------------------------------------------------------
    # context construction
    # ------------------------------------------------------------------
    async def generate_context(self, context_length, depth_percent):
        context = self.read_context_files()
        context = self.encode_and_trim(context, context_length)
        context = self.insert_needle(context, depth_percent, context_length)
        return context

    def insert_needle(self, context, depth_percent, context_length):
        tokens_context = self.model_to_test.encode_text_to_tokens(context)
        tokens_needle = self.model_to_test.encode_text_to_tokens(self.needle)

        context_length -= self.final_context_length_buffer

        if len(tokens_context) + len(tokens_needle) > context_length:
            tokens_context = tokens_context[: context_length - len(tokens_needle)]

        if depth_percent == 100:
            tokens_new = tokens_context + tokens_needle
        else:
            insertion_point = int(len(tokens_context) * (depth_percent / 100))
            tokens_new = tokens_context[:insertion_point]

            period_tokens = self.model_to_test.encode_text_to_tokens(".")
            while tokens_new and tokens_new[-1] not in period_tokens:
                insertion_point -= 1
                tokens_new = tokens_context[:insertion_point]

            tokens_new += tokens_needle + tokens_context[insertion_point:]

        return self.model_to_test.decode_tokens(tokens_new)

    # ------------------------------------------------------------------
    # haystack utils
    # ------------------------------------------------------------------
    def read_context_files(self):
        context = ""
        max_len = max(self.context_lengths)
        base_dir = os.path.abspath(os.path.dirname(__file__))

        while self.get_context_length_in_tokens(context) < max_len:
            for file in glob.glob(os.path.join(base_dir, self.haystack_dir, "*.txt")):
                with open(file, "r") as f:
                    context += f.read()

        return context

    def encode_and_trim(self, context, context_length):
        tokens = self.model_to_test.encode_text_to_tokens(context)
        if len(tokens) > context_length:
            tokens = tokens[:context_length]
            context = self.model_to_test.decode_tokens(tokens)
        return context

    def get_context_length_in_tokens(self, context):
        return len(self.model_to_test.encode_text_to_tokens(context))

    # ------------------------------------------------------------------
    # bookkeeping
    # ------------------------------------------------------------------
    def result_exists(self, context_length, depth_percent):
        if not os.path.exists("results"):
            return False

        for fn in os.listdir("results"):
            if not fn.endswith(".json"):
                continue
            with open(os.path.join("results", fn)) as f:
                r = json.load(f)
                if (
                    r["model"] == self.model_name
                    and r["context_length"] == context_length
                    and r["depth_percent"] == depth_percent
                    and r.get("version", 1) == self.results_version
                ):
                    return True
        return False

    def get_results(self):
        return self.testing_results

    def print_start_test_summary(self):
        print("\nStarting LM2-style Needle In A Haystack")
        print(f"Model: {self.model_name}")
        print(
            f"Context lengths: {min(self.context_lengths)} → {max(self.context_lengths)}"
        )
        print(
            f"Depths: {min(self.document_depth_percents)}% → {max(self.document_depth_percents)}%"
        )
        print(f"Needle: {self.needle.strip()}\n")
