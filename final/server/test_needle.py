"""Needle test at 131072 tokens (final Stage 2; no HF reference at this length, CLAUDE.md "Long-context correctness"): send
test_inputs.needle_prompt of PROMPT_TOKENS tokens to the server on localhost (ours or vLLM), MAX_TOKENS greedy tokens,
ignore_eos off. Passes when the answer contains the passphrase. Prints the answer, the token ids and the usage, and one line
"NEEDLE_RESULT <json>" for the comparison between servers.

Usage (from final/, with the server running): python -m server.test_needle Qwen/Qwen3-4B
"""
import json
import sys
import urllib.request

from transformers import AutoTokenizer

from modal_jobs.aiperf_common import PORT
from server.server import checkpoint_dir
from server.test_inputs import NEEDLE_WORD, needle_prompt

PROMPT_TOKENS = 131072
MAX_TOKENS = 64

model_name = sys.argv[1]
tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir(model_name))
prompt = needle_prompt(tokenizer, PROMPT_TOKENS)
print(f"needle prompt: {len(tokenizer.encode(prompt))} tokens", flush=True)
# return_token_ids: our server's test field; vLLM 0.32 accepts it too (otherwise the ids come from re-tokenizing the text).
body = {"model": model_name, "prompt": prompt, "max_tokens": MAX_TOKENS, "temperature": 0, "stream": False,
        "return_token_ids": True}
request = urllib.request.Request(f"http://localhost:{PORT}/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
with urllib.request.urlopen(request, timeout=7200) as response:
    result = json.loads(response.read())
choice = result["choices"][0]
text = choice["text"]
ids = choice.get("token_ids") or tokenizer.encode(text)
ok = NEEDLE_WORD in text
print(f"answer: {text!r}")
print(f"token ids: {ids}")
print(f"finish_reason {choice.get('finish_reason')}, usage {result.get('usage')}")
print("NEEDLE_RESULT " + json.dumps({"text": text, "token_ids": ids, "from_server": "token_ids" in choice,
                                     "usage": result.get("usage"), "finish_reason": choice.get("finish_reason")}))
print(f"needle {NEEDLE_WORD!r}: {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
