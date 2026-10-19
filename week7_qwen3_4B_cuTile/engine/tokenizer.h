// Qwen3 tokenizer through the C API of mlc-ai/tokenizers-cpp (a C binding of the HF tokenizers Rust library), loaded
// from the checkpoint's tokenizer.json. Host code shared by qwen3_generate.cu and qwen3_tokenize.cpp.
#pragma once
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "tokenizers_c.h"

inline std::string read_file(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    std::stringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
}

inline TokenizerHandle load_tokenizer(const std::string& path) {
    std::string json = read_file(path);
    return tokenizers_new_from_str(json.data(), json.size());
}

// add_special_tokens = 1, as HF tokenizer(text) by default (Qwen3's post-processor adds no token).
inline std::vector<long long> encode(TokenizerHandle tokenizer, const std::string& text) {
    TokenizerEncodeResult result;
    tokenizers_encode(tokenizer, text.data(), text.size(), 1, &result);
    std::vector<long long> ids(result.token_ids, result.token_ids + result.len);
    tokenizers_free_encode_results(&result, 1);
    return ids;
}

inline std::string decode(TokenizerHandle tokenizer, const std::vector<long long>& ids, bool skip_special_tokens) {
    std::vector<uint32_t> ids32(ids.begin(), ids.end());
    tokenizers_decode(tokenizer, ids32.data(), ids32.size(), skip_special_tokens);
    const char* data;
    size_t len;
    tokenizers_get_decode_str(tokenizer, &data, &len);
    return std::string(data, len);
}
