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
