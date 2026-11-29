"""Generate Qwen3ForCausalLM (Qwen3Model + lm_head) test cases with random bf16 weights and store them in SQLite.
Inputs input_ids, position_ids, attention_mask; the expected output is logits.

Usage (from final/): python -m tests.generate_model_test build/model_test.db
"""
import copy
import sys

import torch
from safetensors.torch import save
from sqlalchemy.orm import Session
from transformers import Qwen3Config, Qwen3ForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM

from schema import db
from tests.attention_inputs import MASKS, padding_mask, position_ids_for
from tests.layer_init import init_decoder_layer, init_moe_decoder_layer, projections
from tests.moe_inputs import MOE_LAYER_ARGS, MOE_MODEL_MASKS, draw_without_near_ties

# Qwen3-0.6B sizes (from its config.json); the small decoder layer configuration (hidden_size != q heads * head_dim,
# groups = 2, hidden_size and intermediate_size not multiples of the tiles).
MODULE_ARGS = [
    {"hidden_size": 1024, "intermediate_size": 3072, "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 128,
     "rope_theta": 1e6},
    {"hidden_size": 200, "intermediate_size": 328, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64,
     "rope_theta": 1e4},
]
# Every scalar the forward uses besides the sizes above (all layers global attention, default RoPE).
# An odd number of layers checks that the result is taken from the right one of the two alternating hidden buffers;
# vocab_size is not a multiple of the tiles; the embedding is tied to lm_head as in Qwen3-0.6B and Qwen3-4B.
COMMON_MODULE_ARGS = {"vocab_size": 1000, "num_hidden_layers": 3, "tie_word_embeddings": True, "rms_norm_eps": 1e-6,
                      "hidden_act": "silu", "attention_bias": False, "use_sliding_window": False, "use_cache": False}
# On top of the decoder layer init, v_proj and o_proj are scaled by ATTN_SCALE (q_proj and k_proj do not set the size of
# the attention output, since q_norm and k_norm follow them). The residual grows from layer to layer, and with the decoder
# layer init alone the attention output of layers 1 and 2 falls to 0.21 of the residual (RMS, long sequences); scaling all
# projections instead makes it worse, as the MLP output grows faster. With ATTN_SCALE the RMS ratio sublayer / residual
# is 0.38 - 3.2 (attention) and 0.35 - 1.7 (MLP) over every layer and case.
ATTN_SCALE = 1.2

torch.manual_seed(0)
engine = db.connect(sys.argv[1])
num_cases = 0

with Session(engine) as session:
    for sizes in MODULE_ARGS:
        args = sizes | COMMON_MODULE_ARGS
        config = Qwen3Config(**args, attn_implementation="eager")
        model = Qwen3ForCausalLM(config)
        # Replace HF's init (normal with std 0.02, norm weights 1): the embedding (and so the tied lm_head) and the final
        # norm are randn; every layer gets its own weights, initialized as in the decoder layer test.
        model.model.embed_tokens.weight.data = torch.randn(args["vocab_size"], args["hidden_size"])
        model.model.norm.weight.data = torch.randn(args["hidden_size"])
        for layer in model.model.layers:
            for projection in projections(layer):
                projection.reset_parameters()
            init_decoder_layer(layer)
            layer.self_attn.v_proj.weight.data *= ATTN_SCALE
            layer.self_attn.o_proj.weight.data *= ATTN_SCALE
        model = model.to(torch.bfloat16)

        # With tied embeddings lm_head.weight is the same tensor as model.embed_tokens.weight; store it once.
        weights = model.state_dict()
        del weights["lm_head.weight"]
        module = db.Module(class_name="Qwen3ForCausalLM", weights=save(weights))
        for name, value in args.items():
            module.args.append(db.ModuleArg(name=name, value=value))

        for seq_len, lengths in MASKS:
            batch = len(lengths)
            attention_mask = padding_mask(seq_len, lengths)
            position_ids = position_ids_for(attention_mask)
            # Pad positions get random token ids as well.
            input_ids = torch.randint(args["vocab_size"], (batch, seq_len))
            with torch.no_grad():
                output = model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, use_cache=False)
            inputs = {"input_ids": input_ids, "position_ids": position_ids, "attention_mask": attention_mask}
            module.cases.append(db.TestCase(inputs=save(inputs), outputs=save({"logits": output.logits})))
            num_cases += 1

        session.add(module)

    # Qwen3MoeForCausalLM (final Stage 6, after the dense modules): the MoE decoder layer configuration with 3 layers,
    # layer 1 in mlp_only_layers (a dense Qwen3MoeMLP of intermediate_size), lm_head not tied (as Qwen3-30B-A3B);
    # HF experts_implementation "eager"; a case is drawn again while a valid token's router is a near tie in layer 0 or 2
    # (tests/moe_inputs.py layer_near_ties, against an fp32 copy of the model).
    args = MOE_LAYER_ARGS | COMMON_MODULE_ARGS | {"tie_word_embeddings": False, "mlp_only_layers": [1],
                                                  "decoder_sparse_step": 1}
    config = Qwen3MoeConfig(**args, attn_implementation="eager", experts_implementation="eager")
    model = Qwen3MoeForCausalLM(config)
    model.model.embed_tokens.weight.data = torch.randn(args["vocab_size"], args["hidden_size"])
    model.lm_head.weight.data = torch.randn(args["vocab_size"], args["hidden_size"])
    model.model.norm.weight.data = torch.randn(args["hidden_size"])
    for layer in model.model.layers:
        if hasattr(layer.mlp, "gate_proj"):
            for projection in projections(layer):
                projection.reset_parameters()
            init_decoder_layer(layer)
        else:
            init_moe_decoder_layer(layer)
        layer.self_attn.v_proj.weight.data *= ATTN_SCALE
        layer.self_attn.o_proj.weight.data *= ATTN_SCALE
    model = model.to(torch.bfloat16)
    module = db.Module(class_name="Qwen3MoeForCausalLM", weights=save(model.state_dict()))
    for name, value in args.items():
        # mlp_only_layers is stored as text (a module argument is a scalar); tests/run_model.py reads it back.
        module.args.append(db.ModuleArg(name=name, value=",".join(map(str, value)) if isinstance(value, list) else value))
    model_fp32 = copy.deepcopy(model).float()
    moe_blocks = [layer.mlp for layer in model.model.layers if not hasattr(layer.mlp, "gate_proj")]
    moe_blocks_fp32 = [layer.mlp for layer in model_fp32.model.layers if not hasattr(layer.mlp, "gate_proj")]
    draws = []
    for seq_len, lengths in MOE_MODEL_MASKS:
        batch = len(lengths)
        attention_mask = padding_mask(seq_len, lengths)
        position_ids = position_ids_for(attention_mask)
        case = {}

        def draw():
            case["input_ids"] = torch.randint(args["vocab_size"], (batch, seq_len))
            with torch.no_grad():
                model_fp32(input_ids=case["input_ids"], attention_mask=attention_mask, position_ids=position_ids,
                           use_cache=False)
                return model(input_ids=case["input_ids"], attention_mask=attention_mask, position_ids=position_ids,
                             use_cache=False).logits

        logits, n = draw_without_near_ties(moe_blocks, moe_blocks_fp32, args["num_experts_per_tok"], attention_mask != 0,
                                           draw)
        draws.append(n)
        inputs = {"input_ids": case["input_ids"], "position_ids": position_ids, "attention_mask": attention_mask}
        module.cases.append(db.TestCase(inputs=save(inputs), outputs=save({"logits": logits})))
        num_cases += 1
    session.add(module)
    session.commit()

print(f"wrote {len(MODULE_ARGS) + 1} modules, {num_cases} cases to {sys.argv[1]} (MoE draws per case {draws})")
