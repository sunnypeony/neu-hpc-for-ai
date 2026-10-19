// Encode and decode with the C++ tokenizer (tokenizer.h), for test F of test_generate.py.
// Usage: qwen3_tokenize <tokenizer.json> <cases.json>
// cases.json is a list of {"text": ..., "hf_ids": [...]}. Prints a JSON list with, for each case, "ids" = encode(text)
// and "text" = decode(hf_ids) with special tokens kept (as HF tokenizer.decode does by default).
#include <iostream>

#include <nlohmann/json.hpp>

#include "tokenizer.h"

int main(int argc, char** argv) {
    TokenizerHandle tokenizer = load_tokenizer(argv[1]);
    nlohmann::json cases = nlohmann::json::parse(read_file(argv[2]));
    nlohmann::json results = nlohmann::json::array();
    for (const auto& c : cases) {
        nlohmann::json result;
        result["ids"] = encode(tokenizer, c["text"].get<std::string>());
        result["text"] = decode(tokenizer, c["hf_ids"].get<std::vector<long long>>(), false);
        results.push_back(result);
    }
    std::cout << results.dump() << std::endl;
    tokenizers_free(tokenizer);
    return 0;
}
