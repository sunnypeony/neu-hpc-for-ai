"""Shared by test_server.py, test_generate.py and the long-context tests (test_long_context.py, test_needle.py): the batch of
real prompts, max_new_tokens, the HF reference model and the long-context (needle) prompt."""
import json
import random
from pathlib import Path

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


# Prompts of exactly BOUNDARY_PROMPT_TOKENS tokens (the first tokens of BOUNDARY_TEXT): with MAX_NEW_TOKENS new tokens each
# crosses a KV block boundary (64 tokens) during decode: 60 at slot 64 (decode step 5), 64 at its first decode step, 110
# (2 blocks after the prefill) at slot 128; each needs at least 2 blocks.
BOUNDARY_PROMPT_TOKENS = [60, 64, 110]
BOUNDARY_TEXT = (
    "The old lighthouse stood at the edge of the cliff, where the land ended and the grey sea began. For more than a "
    "hundred years its lamp had turned every night, warning the fishing boats away from the rocks below. The keeper, a "
    "quiet woman named Elena, climbed the spiral stairs each evening at sunset, cleaned the great glass lens, and checked "
    "the oil in the reservoir. She kept a logbook on a wooden desk by the window, and in it she wrote the weather, the "
    "ships she saw passing on the horizon, and the birds that rested on the railing during storms. One winter night, a "
    "small boat appeared out of the fog, drifting without lights toward the northern reef. Elena watched it through her "
    "telescope, then ran down the stairs, lit a lantern, and hurried along the narrow path to the harbor, where the "
    "fishermen were still mending their nets beside the fire."
)


def boundary_prompts(tokenizer):
    """The BOUNDARY_PROMPT_TOKENS prompts: the first n tokens of BOUNDARY_TEXT, decoded back to text."""
    ids = tokenizer.encode(BOUNDARY_TEXT)
    return [tokenizer.decode(ids[:n]) for n in BOUNDARY_PROMPT_TOKENS]


def test_prompts(tokenizer):
    """The 4 prompts; the third is the chat template text (enable_thinking=False) of CHAT_QUESTION."""
    chat = tokenizer.apply_chat_template([{"role": "user", "content": CHAT_QUESTION}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
    return [RAW_PROMPTS[0], RAW_PROMPTS[1], chat, RAW_PROMPTS[2]]


def hf_model(directory, dtype, rope_scaling=None, attn_implementation="eager"):
    """HF Qwen3ForCausalLM (eager attention unless given), loaded on the CPU and moved to the GPU; rope_scaling (the
    --rope-scaling dict) overrides the config's rope_parameters (YaRN). Qwen3MoeForCausalLM (a config with num_experts,
    final Stage 6): experts_implementation "eager" (HF's per-expert loop; its default is grouped_mm), loaded straight to
    the GPU (the fp32 model, about 122 GB, would not fit in the container's memory)."""
    overrides = {"rope_parameters": dict(rope_scaling)} if rope_scaling else {}
    if json.loads((Path(directory) / "config.json").read_text()).get("num_experts"):
        return AutoModelForCausalLM.from_pretrained(directory, dtype=dtype, attn_implementation=attn_implementation,
                                                    experts_implementation="eager", device_map="cuda", **overrides)
    model = AutoModelForCausalLM.from_pretrained(directory, dtype=dtype, attn_implementation=attn_implementation, **overrides)
    return model.cuda()

# Generation comparison (E, G): a divergence from HF is accepted when HF's top1 - top2 logit gap at the first divergent
# step is at most NEAR_TIE (below or equal; final Stage 3); the comparison stops there. The top logits of Qwen3 are about 16-64, where one bf16 step is
# 0.125-0.25; HF bf16 and this implementation round independently, so a gap within 2 of the larger steps is a tie.
# (week_07 Stage 0: on the H100, HF bf16 flipped at a gap of 0.125 where the A10 run agreed with ours.)
# Measured in Stage 0 on Qwen3-0.6B (prompt '北京是中国的'): gap 0.125 at the divergent step; max|ours - HF| over the
# vocabulary at the steps of that row up to the divergence is 0.25-0.41.
# final Stage 3 (user decision: a gap of exactly NEAR_TIE is a near tie): 40K long-context test (Qwen3-4B, YaRN), decode
# step 7, ' above' against ' is': HF bf16 generate gap 0.5000 (36.75 / 36.25), HF bf16 single-forward gap 0.25, HF fp32 gap
# 0.1474 (both pick ' above'); ours an exact tie at 37.0 (argmax takes ' is'); max|ours - fp32| 0.4322 against 0.8746 for
# HF bf16, L ratio 0.494.
NEAR_TIE = 0.5


def compare_generation(hf, ours, hf_step_logits):
    """Compare token ids up to and including the first eos (hf, ours) given HF's logits of every step (steps x vocab).
    Returns (status, step, gap): "same"; "near tie" (diverge at step with HF gap <= NEAR_TIE: pass); "differs" (fail)."""
    if hf == ours:
        return "same", None, None
    step = 0
    while hf[step] == ours[step]:
        step += 1
    top2 = hf_step_logits[step].float().topk(2).values
    gap = (top2[0] - top2[1]).item()
    return ("near tie" if gap <= NEAR_TIE else "differs"), step, gap


# Long-context prompt (final Stage 2): filler of plain sentences built in code from these word lists with a fixed seed, one
# fact (NEEDLE_FACT) at NEEDLE_DEPTH of the filler, and a question at the end, in the chat template with thinking disabled.
NEEDLE_WORD = "violet-anchor-73"
NEEDLE_FACT = f"The secret passphrase is {NEEDLE_WORD}."
NEEDLE_QUESTION = "What is the secret passphrase mentioned in the text above? Answer with the passphrase only."
NEEDLE_DEPTH = 0.25
FILLER_SUBJECTS = ["The old librarian", "A young engineer", "The farmer", "My neighbor", "The ship's captain", "A tired student",
                   "The baker on the corner", "Our teacher", "The mayor", "A traveling musician", "The night guard",
                   "The gardener", "An elderly painter", "The station master", "A curious child", "The mechanic"]
FILLER_VERBS = ["walked slowly to", "carefully repaired", "wrote a long letter about", "painted a picture of",
                "talked for hours about", "searched everywhere for", "quietly cleaned", "made a small model of",
                "read an old book about", "took a photograph of", "forgot all about", "sang a song about"]
FILLER_OBJECTS = ["the quiet harbor", "a wooden bridge", "the empty market", "an iron gate", "the village clock",
                  "a basket of apples", "the narrow river", "an abandoned mill", "the red tram", "a field of sunflowers",
                  "the stone tower", "a broken umbrella", "the morning train", "a pile of letters"]
FILLER_TAILS = ["before sunrise", "in the heavy rain", "with great care", "after a long day", "during the festival",
                "without saying a word", "on a cold Tuesday", "while the bells were ringing", "under the grey sky",
                "just before dinner", "for the third time", "in the late afternoon"]


def filler_text(sentences, seed=0):
    """sentences plain sentences, each a random subject, verb, object and ending (random.Random(seed))."""
    rng = random.Random(seed)
    return " ".join(f"{rng.choice(FILLER_SUBJECTS)} {rng.choice(FILLER_VERBS)} {rng.choice(FILLER_OBJECTS)} "
                    f"{rng.choice(FILLER_TAILS)}." for _ in range(sentences))


def needle_prompt(tokenizer, total_tokens):
    """A chat prompt (enable_thinking=False) of exactly total_tokens tokens (tokenizer.encode): filler with NEEDLE_FACT at
    NEEDLE_DEPTH of it, then NEEDLE_QUESTION. The filler is cut at a token count that is adjusted until the whole prompt
    has exactly total_tokens tokens."""
    def prompt(first, second):
        content = f"Read the following text.\n\n{first} {NEEDLE_FACT} {second}\n\n{NEEDLE_QUESTION}"
        return tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)

    filler = tokenizer.encode(filler_text(total_tokens // 8))
    budget = total_tokens - len(tokenizer.encode(prompt("", "")))
    for _ in range(20):
        cut = int(budget * NEEDLE_DEPTH)
        text = prompt(tokenizer.decode(filler[:cut]).strip(), tokenizer.decode(filler[cut:budget]).strip())
        count = len(tokenizer.encode(text))
        if count == total_tokens:
            return text
        budget += total_tokens - count
    raise RuntimeError(f"needle prompt: {count} tokens, not {total_tokens}")

