from providers.lm2 import LM2
from needlehaystack.llm_needle_haystack_tester import LLMNeedleHaystackTester
from needlehaystack.evaluators.qwen import QwenEvaluator


provider = LM2(
    model_name="meta-llama/Llama-3.2-1B",
    ckpt_path="/home/ndumkin/lm2/check_points/ckpts_20251222_165123/ckpt_iter_2000.pth", #lm2/check_points/ckpts_20251222_165123/ckpt_iter_2000.pth
    sequence_length=2048,
    memory_slots=2048,
    use_memory=True,
)

evaluator = QwenEvaluator(
    endpoint_url="http://127.0.0.1:8000/evaluate",
    true_answer="The best thing to do in San Francisco is eat a sandwich and sit in Dolores Park on a sunny day."
)

tester = LLMNeedleHaystackTester(
    model_to_test=provider,
    evaluator=evaluator,

    needle="The best thing to do in San Francisco is eat a sandwich and sit in Dolores Park on a sunny day.",
    haystack_dir="PaulGrahamEssays",
    retrieval_question="What is the best thing to do in San Fransisco?",

    context_lengths=[2048],  # ⚠️ ТОЛЬКО 2048 для LM2
    document_depth_percents=[1, 5, 10, 25, 50, 75, 90, 95, 99],

    num_concurrent_requests=1,
    print_ongoing_status=True,

    save_results=True,
    save_contexts=True
)

tester.start_test()
