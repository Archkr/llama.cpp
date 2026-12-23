// Standalone parity CLI for verifying 1:1 exact match between C++ llama-engram-graft
// and nxtlvltech's run_engram_pytorch.py (donor token IDs, 24-head hash indices,
// FP8 E4M3+UE8M0 row dequantization, and Layer-1 gate + residual outputs).

#include "llama.h"
#include "llama-engram-graft.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static std::string hex_encode(const char * data, size_t len) {
    static const char hex[] = "0123456789abcdef";
    std::string out;
    out.resize(len * 2);
    for (size_t i = 0; i < len; ++i) {
        const uint8_t b = (uint8_t) data[i];
        out[2 * i]     = hex[b >> 4];
        out[2 * i + 1] = hex[b & 0xF];
    }
    return out;
}

static std::string hex_decode(const std::string & s) {
    auto val = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return 0;
    };
    std::string out;
    out.reserve(s.size() / 2);
    for (size_t i = 0; i + 1 < s.size(); i += 2) {
        out.push_back((char) ((val(s[i]) << 4) | val(s[i + 1])));
    }
    return out;
}

int main(int argc, char ** argv) {
    std::string model_path;
    std::string graft_path;
    std::string table_path;
    std::string mode = "bridge"; // "bridge" | "hash_text" | "layer1"
    std::string input_file;
    float alpha = 1.0f;
    uint32_t cache_mb = 64;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (a == "--graft" && i + 1 < argc) {
            graft_path = argv[++i];
        } else if (a == "--table" && i + 1 < argc) {
            table_path = argv[++i];
        } else if (a == "--mode" && i + 1 < argc) {
            mode = argv[++i];
        } else if (a == "--input" && i + 1 < argc) {
            input_file = argv[++i];
        } else if (a == "--alpha" && i + 1 < argc) {
            alpha = std::strtof(argv[++i], nullptr);
        } else if (a == "--cache-mb" && i + 1 < argc) {
            cache_mb = (uint32_t) std::strtoul(argv[++i], nullptr, 10);
        }
    }

    if (graft_path.empty()) {
        std::fprintf(stderr, "Usage: test-engram-graft-parity --graft <gguf> [--model <muse-gguf>] [--table <safetensors>] [--mode bridge|hash_text|layer1] [--input <file>]\n");
        return 2;
    }

    // Quiet llama logs to stderr only on errors
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_ERROR) {
            std::fputs(text, stderr);
        }
    }, nullptr);

    llama_backend_init();

    llama_model * model = nullptr;
    if (!model_path.empty()) {
        llama_model_params mp = llama_model_default_params();
        mp.vocab_only = true;
        model = llama_model_load_from_file(model_path.c_str(), mp);
        if (!model) {
            std::fprintf(stderr, "Failed to load vocab from %s\n", model_path.c_str());
            return 1;
        }
    }

    auto * h = llama_engram_graft_debug_open(model, graft_path.c_str(), table_path.c_str(), alpha, cache_mb);
    if (!h) {
        std::fprintf(stderr, "Failed to open Engram graft %s\n", graft_path.c_str());
        if (model) llama_model_free(model);
        return 1;
    }

    std::istream * in = &std::cin;
    std::ifstream ifs;
    if (!input_file.empty()) {
        ifs.open(input_file, std::ios::binary);
        if (!ifs) {
            std::fprintf(stderr, "Failed to open input file %s\n", input_file.c_str());
            return 1;
        }
        in = &ifs;
    }

    if (mode == "hash_text") {
        // Each line is hex-encoded UTF-8 text; outputs: donor_ids_csv \t hids24_csv [\t gathered_f32_first8_and_sum]
        std::string line;
        std::vector<llama_token> donor_ids(1024);
        int32_t hids[24];
        std::vector<float> gathered(6144);
        while (std::getline(*in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            std::string text = hex_decode(line);
            int32_t n_donor = 0;
            int32_t ok = llama_engram_graft_debug_hash_text(
                h, text.data(), (int32_t) text.size(),
                donor_ids.data(), (int32_t) donor_ids.size(), &n_donor,
                hids, table_path.empty() ? nullptr : gathered.data());
            if (!ok) {
                std::printf("NONE\n");
                continue;
            }
            for (int32_t j = 0; j < n_donor; ++j) {
                std::printf("%s%d", j ? "," : "", donor_ids[(size_t) j]);
            }
            std::printf("\t");
            for (int j = 0; j < 24; ++j) {
                std::printf("%s%d", j ? "," : "", hids[j]);
            }
            if (!table_path.empty()) {
                double sum = 0.0;
                double sq = 0.0;
                for (float v : gathered) {
                    sum += v;
                    sq += (double) v * (double) v;
                }
                std::printf("\t%.9g,%.9g,%.9g,%.9g,%.9g",
                    gathered[0], gathered[31], gathered[256], sum, sq);
            }
            std::printf("\n");
        }
    } else if (mode == "bridge") {
        // Each line is hex-encoded prompt text. Tokenizes with Muse vocab (prepend BOS),
        // steps every token through CausalUtf8Bridge -> donor tokenizer -> 24-head hash.
        if (!model) {
            std::fprintf(stderr, "--model is required for bridge mode\n");
            return 1;
        }
        const llama_vocab * vocab = llama_model_get_vocab(model);
        const llama_token bos = llama_vocab_bos(vocab);

        std::string line;
        char win_buf[512];
        std::vector<llama_token> donor_ids(1024);
        int32_t hids[24];
        std::vector<float> gathered(6144);

        while (std::getline(*in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            std::string prompt = hex_decode(line);

            int32_t n_tok = llama_tokenize(vocab, prompt.data(), (int32_t) prompt.size(), nullptr, 0, /*add_special=*/false, /*parse_special=*/true);
            n_tok = -n_tok;
            std::vector<llama_token> toks((size_t) n_tok + 1);
            toks[0] = bos;
            if (n_tok > 0) {
                llama_tokenize(vocab, prompt.data(), (int32_t) prompt.size(), toks.data() + 1, n_tok, /*add_special=*/false, /*parse_special=*/true);
            }

            llama_engram_graft_debug_reset_bridge(h);
            std::printf("CASE %zu\n", toks.size());
            for (size_t i = 0; i < toks.size(); ++i) {
                int32_t win_len = 0;
                int32_t n_donor = 0;
                int32_t ok = llama_engram_graft_debug_step_token(
                    h, toks[i],
                    win_buf, (int32_t) sizeof(win_buf), &win_len,
                    donor_ids.data(), (int32_t) donor_ids.size(), &n_donor,
                    hids, table_path.empty() ? nullptr : gathered.data());
                std::printf("TOK %zu %d %d", i, toks[i], ok);
                if (ok) {
                    std::printf(" %s ", hex_encode(win_buf, (size_t) win_len).c_str());
                    for (int32_t j = 0; j < n_donor; ++j) {
                        std::printf("%s%d", j ? "," : "", donor_ids[(size_t) j]);
                    }
                    std::printf(" ");
                    for (int j = 0; j < 24; ++j) {
                        std::printf("%s%d", j ? "," : "", hids[j]);
                    }
                }
                std::printf("\n");
            }
            std::printf("ENDCASE\n");
        }
    } else if (mode == "layer1") {
        // Binary input file: [float h[6656]][float e[6144]]
        // Runs both CPU reference and ggml graph (alpha=1.0 and alpha=0.0) and prints results.
        std::vector<float> hidden(6656);
        std::vector<float> engram(6144);
        in->read(reinterpret_cast<char *>(hidden.data()), (std::streamsize) (hidden.size() * sizeof(float)));
        in->read(reinterpret_cast<char *>(engram.data()), (std::streamsize) (engram.size() * sizeof(float)));
        if (!(*in)) {
            std::fprintf(stderr, "Failed to read binary hidden+engram vectors\n");
            return 1;
        }

        std::vector<float> h_cpu(6656), h_ggml(6656);
        std::vector<float> h_cpu0(6656), h_ggml0(6656);
        float z1 = 0.0f, g1 = 0.0f, z0 = 0.0f, g0 = 0.0f;

        llama_engram_graft_debug_compute_layer1(h, hidden.data(), engram.data(), 1.0f, alpha, &z1, &g1, h_cpu.data(), h_ggml.data());
        llama_engram_graft_debug_compute_layer1(h, hidden.data(), engram.data(), 1.0f, 0.0f,  &z0, &g0, h_cpu0.data(), h_ggml0.data());

        double max_diff_cpu_ggml = 0.0;
        double max_diff_alpha0   = 0.0;
        double sum_cpu = 0.0, sq_cpu = 0.0;
        double sum_ggml = 0.0, sq_ggml = 0.0;
        for (size_t i = 0; i < 6656; ++i) {
            max_diff_cpu_ggml = std::max(max_diff_cpu_ggml, (double) std::fabs(h_cpu[i] - h_ggml[i]));
            max_diff_alpha0   = std::max(max_diff_alpha0,   (double) std::fabs(h_ggml0[i] - hidden[i]));
            sum_cpu  += h_cpu[i];
            sq_cpu   += (double) h_cpu[i] * (double) h_cpu[i];
            sum_ggml += h_ggml[i];
            sq_ggml  += (double) h_ggml[i] * (double) h_ggml[i];
        }

        std::printf("Z %.9g\n", z1);
        std::printf("G %.9g\n", g1);
        std::printf("CPU_STATS %.9g %.9g %.9g %.9g %.9g\n", h_cpu[0], h_cpu[1], h_cpu[6655], sum_cpu, sq_cpu);
        std::printf("GGML_STATS %.9g %.9g %.9g %.9g %.9g\n", h_ggml[0], h_ggml[1], h_ggml[6655], sum_ggml, sq_ggml);
        std::printf("DIFF_CPU_GGML %.9g\n", max_diff_cpu_ggml);
        std::printf("DIFF_ALPHA0 %.9g\n", max_diff_alpha0);
    }

    llama_engram_graft_debug_close(h);
    if (model) {
        llama_model_free(model);
    }
    llama_backend_free();
    return 0;
}
