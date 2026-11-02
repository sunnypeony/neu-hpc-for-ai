"""Shared by test_server.py and test_generate.py: the batch of real prompts, max_new_tokens and the HF reference model."""
from transformers import AutoModelForCausalLM

MAX_NEW_TOKENS = 32
# Chinese and English, all of different lengths. The chat prompt asks for a one-word answer, so that sequence reaches
# eos within a few steps while the others keep generating.
RAW_PROMPTS = [
    "The quick brown fox jumps over the lazy dog. This sentence is famous because",
    "北京是中国的",
    "Once upon a time, in a small village at the foot of the mountains, there lived an old clockmaker who",
]
CHAT_QUESTION = "中国的首都是哪个城市？只用一个词回答。"


def test_prompts(tokenizer):
    """The 4 prompts; the third is the chat template text (enable_thinking=False) of CHAT_QUESTION."""
    chat = tokenizer.apply_chat_template([{"role": "user", "content": CHAT_QUESTION}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
    return [RAW_PROMPTS[0], RAW_PROMPTS[1], chat, RAW_PROMPTS[2]]


def hf_model(directory, dtype):
    """HF Qwen3ForCausalLM with eager attention, loaded on the CPU and moved to the GPU."""
    model = AutoModelForCausalLM.from_pretrained(directory, dtype=dtype, attn_implementation="eager")
    return model.cuda()

# Generation comparison (E, G): a divergence from HF is accepted when HF's top1 - top2 logit gap at the first divergent
# step is below NEAR_TIE; the comparison stops there. The top logits of Qwen3 are about 16-64, where one bf16 step is
# 0.125-0.25; HF bf16 and this implementation round independently, so a gap within 2 of the larger steps is a tie.
# (Stage 0 of week_07: on the H100, HF bf16 flipped at a gap of 0.125 where the A10 run agreed with ours.)
# Measured in Stage 0 on Qwen3-0.6B (prompt '北京是中国的'): gap 0.125 at the divergent step; max|ours - HF| over the
# vocabulary at the steps of that row up to the divergence is 0.25-0.41.
NEAR_TIE = 0.5


def compare_generation(hf, ours, hf_step_logits):
    """Compare token ids up to and including the first eos (hf, ours) given HF's logits of every step (steps x vocab).
    Returns (status, step, gap): "same"; "near tie" (diverge at step with HF gap < NEAR_TIE: pass); "differs" (fail)."""
    if hf == ours:
        return "same", None, None
    step = 0
    while hf[step] == ours[step]:
        step += 1
    top2 = hf_step_logits[step].float().topk(2).values
    gap = (top2[0] - top2[1]).item()
    return ("near tie" if gap < NEAR_TIE else "differs"), step, gap
