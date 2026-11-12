// Self-contained Qwen3 text generation (no Python at run time): reads a HF checkpoint directory (config.json,
// generation_config.json, *.safetensors, tokenizer.json), tokenizes with the C++ tokenizer (tokenizer.h), runs the CUDA
// Tile forward (model.cuh) and generates greedily without a KV cache, exactly as server.generate does: left padding;
// position ids = cumsum(mask) - 1 with 0 at pad positions; every step recomputes the full sequence and takes the argmax of
// the last position's logits; a finished sequence gets pad tokens (mask 1); stop when every sequence has produced an eos
// or after max_new_tokens.
// Usage: qwen3_generate <model_dir> <max_new_tokens> <prompt> [<prompt> ...]
// Output: one JSON line per prompt: {"prompt_ids": [...], "ids": [...], "text": "..."}, where ids are the new tokens up
// to and including the first eos and text is their decoding without special tokens.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>

#include <nlohmann/json.hpp>

#include "model.cuh"
#include "tokenizer.h"

using json = nlohmann::json;

// The config scalars and the GPU weights, assembled as in model_lib.forward.
struct Model {
    int hidden;
    int inter;
    int q_heads;
    int kv_heads;
    int head_dim;
    int vocab;
    int num_layers;
    float eps;
    float theta;
    float scale;
    const void* embed_w;
    const void* norm_w;
    const void* lm_head_w;
    std::vector<const void*> input_norm_w;
    std::vector<const void*> post_norm_w;
    std::vector<const void*> q_w;
    std::vector<const void*> k_w;
    std::vector<const void*> v_w;
    std::vector<const void*> o_w;
    std::vector<const void*> q_norm_w;
    std::vector<const void*> k_norm_w;
    std::vector<const void*> gate_w;
    std::vector<const void*> up_w;
    std::vector<const void*> down_w;
};

// Copies every tensor of a .safetensors file (8-byte little-endian header length, JSON header, raw data) to the GPU under
// its state_dict name. Data offsets are relative to the end of the header.
void load_safetensors(const std::string& path, std::map<std::string, void*>& weights) {
    std::ifstream file(path, std::ios::binary);
    uint64_t header_len;
    file.read((char*)&header_len, 8);
    std::string header(header_len, '\0');
    file.read(header.data(), header_len);
    json tensors = json::parse(header);
    for (const auto& [name, info] : tensors.items()) {
        if (name == "__metadata__") {
            continue;
        }
        uint64_t begin = info["data_offsets"][0];
        uint64_t end = info["data_offsets"][1];
        std::vector<char> data(end - begin);
        file.seekg(8 + header_len + begin);
        file.read(data.data(), end - begin);
        void* device;
        cudaMalloc(&device, end - begin);
        cudaMemcpy(device, data.data(), end - begin, cudaMemcpyHostToDevice);
        weights[name] = device;
    }
}

// Device pointers of weight model.layers.<i>.<name>.weight, one per layer.
std::vector<const void*> layer_pointers(std::map<std::string, void*>& weights, const std::string& name, int num_layers) {
    std::vector<const void*> pointers;
    for (int i = 0; i < num_layers; i++) {
        pointers.push_back(weights["model.layers." + std::to_string(i) + "." + name + ".weight"]);
    }
    return pointers;
}

Model load_model(const std::string& dir) {
    json config = json::parse(read_file(dir + "/config.json"));
    Model m;
    m.hidden = config["hidden_size"];
    m.inter = config["intermediate_size"];
    m.q_heads = config["num_attention_heads"];
    m.kv_heads = config["num_key_value_heads"];
    m.head_dim = config["head_dim"];
    m.vocab = config["vocab_size"];
    m.num_layers = config["num_hidden_layers"];
    m.eps = config["rms_norm_eps"];
    m.theta = config["rope_theta"];
    m.scale = std::pow((double)m.head_dim, -0.5);  // Qwen3Attention.scaling, rounded to float as model_lib passes it
    std::map<std::string, void*> weights;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        if (entry.path().extension() == ".safetensors") {
            load_safetensors(entry.path().string(), weights);
        }
    }
    m.embed_w = weights["model.embed_tokens.weight"];
    m.norm_w = weights["model.norm.weight"];
    // With tie_word_embeddings, lm_head uses the embedding weight.
    if (config["tie_word_embeddings"]) {
        m.lm_head_w = m.embed_w;
    } else {
        m.lm_head_w = weights["lm_head.weight"];
    }
    m.input_norm_w = layer_pointers(weights, "input_layernorm", m.num_layers);
    m.post_norm_w = layer_pointers(weights, "post_attention_layernorm", m.num_layers);
    m.q_w = layer_pointers(weights, "self_attn.q_proj", m.num_layers);
    m.k_w = layer_pointers(weights, "self_attn.k_proj", m.num_layers);
    m.v_w = layer_pointers(weights, "self_attn.v_proj", m.num_layers);
    m.o_w = layer_pointers(weights, "self_attn.o_proj", m.num_layers);
    m.q_norm_w = layer_pointers(weights, "self_attn.q_norm", m.num_layers);
    m.k_norm_w = layer_pointers(weights, "self_attn.k_norm", m.num_layers);
    m.gate_w = layer_pointers(weights, "mlp.gate_proj", m.num_layers);
    m.up_w = layer_pointers(weights, "mlp.up_proj", m.num_layers);
    m.down_w = layer_pointers(weights, "mlp.down_proj", m.num_layers);
    return m;
}

// cudaMalloc(bytes), recorded in buffers so that the caller can free it.
void* device_buffer(std::vector<void*>& buffers, size_t bytes) {
    void* p;
    cudaMalloc(&p, bytes);
    buffers.push_back(p);
    return p;
}

// Copies the (batch, seq_len) rows to a new int64 GPU buffer.
void* device_rows(std::vector<void*>& buffers, const std::vector<std::vector<long long>>& rows) {
    std::vector<long long> flat;
    for (const auto& row : rows) {
        flat.insert(flat.end(), row.begin(), row.end());
    }
    void* p = device_buffer(buffers, flat.size() * sizeof(long long));
    cudaMemcpy(p, flat.data(), flat.size() * sizeof(long long), cudaMemcpyHostToDevice);
    return p;
}

// One full forward over the (batch, seq_len) sequences, then the greedy choice: for each row the argmax of the last
// position's logits (the first maximum, as torch.argmax), computed on the host from the copied-back last row. The scratch
// buffers are allocated for this (batch, seq_len) and freed afterwards.
std::vector<long long> next_tokens(const Model& m, const std::vector<std::vector<long long>>& ids,
                                   const std::vector<std::vector<long long>>& mask,
                                   const std::vector<std::vector<long long>>& positions) {
    int batch = ids.size();
    int seq_len = ids[0].size();
    size_t tokens = (size_t)batch * seq_len;
    size_t act = tokens * sizeof(bf16);
    std::vector<void*> buffers;
    void* ids_d = device_rows(buffers, ids);
    void* positions_d = device_rows(buffers, positions);
    void* mask_d = device_rows(buffers, mask);
    void* hidden_a = device_buffer(buffers, act * m.hidden);
    void* hidden_b = device_buffer(buffers, act * m.hidden);
    void* normed = device_buffer(buffers, act * m.hidden);
    void* sublayer = device_buffer(buffers, act * m.hidden);
    void* h1 = device_buffer(buffers, act * m.hidden);
    void* q = device_buffer(buffers, act * m.q_heads * m.head_dim);
    void* q_tmp = device_buffer(buffers, act * m.q_heads * m.head_dim);
    void* attn = device_buffer(buffers, act * m.q_heads * m.head_dim);
    void* k = device_buffer(buffers, act * m.kv_heads * m.head_dim);
    void* k_tmp = device_buffer(buffers, act * m.kv_heads * m.head_dim);
    void* v = device_buffer(buffers, act * m.kv_heads * m.head_dim);
    void* mlp_h = device_buffer(buffers, act * m.inter);
    void* logits = device_buffer(buffers, act * m.vocab);
    launch_qwen3_model(ids_d, positions_d, mask_d, m.embed_w, m.input_norm_w.data(), m.post_norm_w.data(),
                       m.q_w.data(), m.k_w.data(), m.v_w.data(), m.o_w.data(), m.q_norm_w.data(), m.k_norm_w.data(),
                       m.gate_w.data(), m.up_w.data(), m.down_w.data(), m.norm_w, m.lm_head_w,
                       hidden_a, hidden_b, normed, sublayer, h1, q, k, v, q_tmp, k_tmp, attn, mlp_h, logits,
                       batch, seq_len, m.hidden, m.inter, m.q_heads, m.kv_heads, m.head_dim, m.vocab, m.num_layers,
                       m.eps, Rope{m.theta, nullptr, 1.0f}, m.scale);
    int err = finish_launches();
    if (err != 0) {
        fprintf(stderr, "CUDA error %d\n", err);
        exit(1);
    }
    std::vector<long long> next(batch);
    std::vector<bf16> last(m.vocab);
    for (int r = 0; r < batch; r++) {
        const bf16* row = (const bf16*)logits + ((size_t)r * seq_len + seq_len - 1) * m.vocab;
        cudaMemcpy(last.data(), row, m.vocab * sizeof(bf16), cudaMemcpyDeviceToHost);
        int best = 0;
        for (int i = 1; i < m.vocab; i++) {
            if (__bfloat162float(last[i]) > __bfloat162float(last[best])) {
                best = i;
            }
        }
        next[r] = best;
    }
    for (void* p : buffers) {
        cudaFree(p);
    }
    return next;
}

int main(int argc, char** argv) {
    std::string dir = argv[1];
    int max_new_tokens = std::stoi(argv[2]);
    std::vector<std::string> prompts(argv + 3, argv + argc);
    int batch = prompts.size();

    json generation_config = json::parse(read_file(dir + "/generation_config.json"));
    std::vector<long long> eos_ids = generation_config["eos_token_id"];
    long long pad_id = generation_config["pad_token_id"];
    TokenizerHandle tokenizer = load_tokenizer(dir + "/tokenizer.json");
    Model m = load_model(dir);

    // Left padding to the longest prompt.
    std::vector<std::vector<long long>> prompt_ids;
    size_t prompt_len = 0;
    for (const auto& prompt : prompts) {
        prompt_ids.push_back(encode(tokenizer, prompt));
        prompt_len = std::max(prompt_len, prompt_ids.back().size());
    }
    std::vector<std::vector<long long>> ids(batch);
    std::vector<std::vector<long long>> mask(batch);
    std::vector<std::vector<long long>> positions(batch);
    for (int r = 0; r < batch; r++) {
        size_t pad_len = prompt_len - prompt_ids[r].size();
        for (size_t j = 0; j < pad_len; j++) {
            ids[r].push_back(pad_id);
            mask[r].push_back(0);
            positions[r].push_back(0);
        }
        for (size_t j = 0; j < prompt_ids[r].size(); j++) {
            ids[r].push_back(prompt_ids[r][j]);
            mask[r].push_back(1);
            positions[r].push_back(j);
        }
    }

    std::vector<bool> finished(batch, false);
    std::vector<std::vector<long long>> new_ids(batch);
    for (int step = 0; step < max_new_tokens; step++) {
        std::vector<long long> next = next_tokens(m, ids, mask, positions);
        int num_finished = 0;
        for (int r = 0; r < batch; r++) {
            long long token = next[r];
            if (finished[r]) {
                token = pad_id;
            } else {
                new_ids[r].push_back(token);
            }
            ids[r].push_back(token);
            mask[r].push_back(1);
            positions[r].push_back(positions[r].back() + 1);
            if (std::find(eos_ids.begin(), eos_ids.end(), token) != eos_ids.end()) {
                finished[r] = true;
            }
            num_finished += finished[r];
        }
        if (num_finished == batch) {
            break;
        }
    }

    for (int r = 0; r < batch; r++) {
        json line;
        line["prompt_ids"] = prompt_ids[r];
        line["ids"] = new_ids[r];
        line["text"] = decode(tokenizer, new_ids[r], true);
        std::cout << line.dump() << std::endl;
    }
    tokenizers_free(tokenizer);
    return 0;
}
