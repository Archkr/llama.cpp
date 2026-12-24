#pragma once

#include "llama.h"
#include "llama-vocab.h"

#include "ggml-cpp.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

struct llama_model;
struct llama_ubatch;

//
// RFC 3629 causal byte-to-UTF-8 suffix window with incomplete-codepoint holdback.
// Mirrors CausalUtf8Bridge in nxtlvltech's run_engram_pytorch.py.
//
struct llama_engram_utf8_bridge {
    size_t max_bytes = 256;
    std::vector<uint8_t> win;
    std::vector<uint8_t> pend;

    explicit llama_engram_utf8_bridge(size_t max_bytes_ = 256) : max_bytes(max_bytes_) {
        win.reserve(max_bytes_ + 64);
        pend.reserve(4);
    }

    void reset() {
        win.clear();
        pend.clear();
    }

    // Feed raw token bytes; returns a valid UTF-8 view when no codepoint is pending and win is non-empty.
    std::string_view step(const uint8_t * data, size_t len);
};

//
// Lightweight persistent worker pool for parallel donor BPE tokenization and high-QD positioned I/O.
//
class llama_engram_pool {
public:
    llama_engram_pool() = default;
    ~llama_engram_pool() { stop(); }

    llama_engram_pool(const llama_engram_pool &) = delete;
    llama_engram_pool & operator=(const llama_engram_pool &) = delete;

    // Total parallelism = n_threads (spawns n_threads - 1 background workers; calling thread also participates).
    void start(uint32_t n_threads);
    void stop();

    uint32_t num_threads() const { return (uint32_t) workers.size() + 1u; }

    void parallel_for(size_t n_items, const std::function<void(size_t)> & fn);

private:
    std::mutex              call_mtx;
    std::mutex              mtx;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::vector<std::thread> workers;

    bool                                stopping       = false;
    uint64_t                            job_gen        = 0;
    size_t                              job_n          = 0;
    const std::function<void(size_t)> * job_fn         = nullptr;
    std::atomic<size_t>                 next_idx{0};
    uint32_t                            active_workers = 0;
    uint32_t                            done_workers   = 0;
};

//
// Positioned-I/O FP8 E4M3 + UE8M0 Layer-1 Engram table reader with a fixed-size in-RAM LRU RowCache.
// Uses ReadFile+OVERLAPPED on Windows and pread on POSIX to avoid OS mmap standby bloat on ~95 GiB shards.
//
class llama_engram_table_reader {
public:
    static constexpr uint32_t ROW_DIM     = 256;
    static constexpr uint32_t SCALE_COLS  = 8;
    static constexpr uint32_t BLOCK_SIZE  = 32;
    static constexpr uint32_t NUM_HEADS   = 24;
    static constexpr uint32_t GATHER_DIM  = ROW_DIM * NUM_HEADS; // 6144

    llama_engram_table_reader();
    ~llama_engram_table_reader();

    llama_engram_table_reader(const llama_engram_table_reader &) = delete;
    llama_engram_table_reader & operator=(const llama_engram_table_reader &) = delete;

    // Open a Layer-1 safetensors shard directly or discover it inside a tables directory.
    // Validates tensor dtypes/shapes and row count against expected_min_rows (sum of primes).
    void open(const std::string & path_or_dir, uint64_t expected_min_rows, uint32_t cache_mb);
    void close();

    // Optionally preload the ~2.86 GiB UE8M0 scale table sequentially into host RAM (halves disk IOPS per miss).
    bool preload_scales();
    bool has_preloaded_scales() const { return !preloaded_scales.empty(); }

    bool is_open() const;
    uint64_t n_rows() const { return total_rows; }
    const std::string & file_path() const { return resolved_path; }

    // Dequantize a single 256-dim row (cached in LRU).
    bool read_row(uint64_t row_id, float out_256[ROW_DIM]);

    // Gather 24 head rows into out_6144 (shape [6144]).
    bool gather_6144(const int32_t hids[NUM_HEADS], float * out_6144);

    // Parallel, batch-deduplicated, offset-sorted gather for n_tokens x 24 heads (used for both prefill and decode).
    void gather_batch(
        const int32_t * all_hids,    // [n_tokens * 24]
        const uint8_t * valid_flags, // [n_tokens]
        uint32_t        n_tokens,
        float *         e_buf,       // [n_tokens * 6144]
        float *         v_buf);      // [n_tokens]

    // Expose worker pool so llama_engram_graft can parallelize donor BPE tokenization too.
    void parallel_for(size_t n_items, const std::function<void(size_t)> & fn) {
        pool.parallel_for(n_items, fn);
    }
    uint32_t num_io_threads() const { return pool.num_threads(); }

    // Public LUT helpers (also used by parity tests).
    static void init_luts(float e4_lut[256], float e8_lut[256]);

    uint64_t cache_hits() const { return stat_hits.load(std::memory_order_relaxed); }
    uint64_t cache_misses() const { return stat_misses.load(std::memory_order_relaxed); }
    size_t   cache_capacity_rows() const { return max_cache_rows; }

private:
    bool read_at(uint64_t offset, void * dst, size_t nbytes) const;
    bool read_and_dequant_uncached(uint64_t row_id, float out_256[ROW_DIM]) const;

    struct lru_node {
        uint64_t row_id = UINT64_MAX;
        int32_t  prev   = -1;
        int32_t  next   = -1;
    };

    void lru_move_to_front(int32_t slot);
    int32_t lru_evict_or_alloc();

    std::string resolved_path;
    uint64_t total_rows = 0;
    uint64_t w_off      = 0;
    uint64_t s_off      = 0;

    float e4_lut[256] = {};
    float e8_lut[256] = {};

#ifdef _WIN32
    void * file_handle = nullptr; // HANDLE
    mutable std::mutex io_mtx;
#else
    int file_fd = -1;
#endif

    // Optional full UE8M0 scale table in RAM (total_rows * 8 bytes, ~2.86 GiB)
    std::vector<uint8_t> preloaded_scales;

    // Persistent worker pool for parallel BPE hashing + parallel pread()
    llama_engram_pool pool;

    // Fixed-capacity flat LRU row cache (zero heap allocs per miss)
    mutable std::mutex cache_mtx;
    size_t max_cache_rows = 0;
    size_t used_slots     = 0;
    int32_t lru_head      = -1;
    int32_t lru_tail      = -1;
    std::vector<lru_node> lru_nodes;
    std::vector<float>    lru_data; // [max_cache_rows * ROW_DIM]
    std::unordered_map<uint64_t, int32_t> row_to_slot;

    std::atomic<uint64_t> stat_hits{0};
    std::atomic<uint64_t> stat_misses{0};
};

//
// Sidecar Layer-1 Sparse Engram Graft adapter loaded alongside an untouched base GGUF.
//
struct llama_engram_graft {
    // Metadata
    uint32_t insertion_layer = 1;
    uint32_t d_engram        = 6144;
    uint32_t d_model         = 6656;
    float    eps             = 1e-5f;
    float    calibrated_tau  = 0.40f;
    float    alpha           = 1.0f;
    float    gate_bias_val   = 0.0f;
    float    gamma_val       = 0.0f;

    uint32_t max_bytes       = 256;
    uint32_t ngram_size      = 4;
    uint32_t heads_per_ngram = 8;
    uint32_t head_dim        = 256;
    uint32_t pad_id          = 2;
    uint32_t comp_vocab_size = 0;

    std::vector<uint64_t> primes;      // [24]
    std::vector<uint64_t> offsets;     // [24]
    std::vector<uint64_t> multipliers; // [4]
    std::vector<int32_t>  token_map;   // [donor_vocab_size]
    uint64_t total_table_rows = 0;

    // Donor tokenizer (DeepSeek-V4.1 BPE) loaded directly from the sidecar GGUF
    llama_vocab donor_vocab;

    // Recipient vocab token_id -> raw UTF-8/byte sequence (empty for BOS and non-normal/special tokens)
    llama_token recipient_bos_id = LLAMA_TOKEN_NULL;
    std::vector<std::string> recipient_id2b;

    // Layer-1 FP8 table reader (optional if only running tokenizer/hash parity tests)
    llama_engram_table_reader table;

    // Debug telemetry (LLAMA_ENGRAM_DEBUG=1: periodic gate/cache summary; =2: also log each firing token)
    int debug_level = 0;
    mutable std::atomic<bool> logged_clean_l0_gate{false};

    mutable std::mutex debug_mtx;
    mutable uint64_t   dbg_n_tokens  = 0;
    mutable uint64_t   dbg_n_active  = 0;
    mutable double     dbg_sum_g     = 0.0;
    mutable float      dbg_max_g     = 0.0f;
    mutable uint64_t   dbg_since_log = 0;
    mutable std::atomic<float> last_gather_ms{0.0f};

    // Adapter weight tensors placed on target layer's backend buffer (GPU or CPU)
    ggml_context_ptr        ctx;
    ggml_backend_buffer_ptr buf;

    ggml_tensor * norm_e = nullptr; // F32 [d_engram]
    ggml_tensor * norm_h = nullptr; // F32 [d_model]
    ggml_tensor * norm_k = nullptr; // F32 [d_model]
    ggml_tensor * w_key  = nullptr; // BF16/F16/F32 [d_engram, d_model]
    ggml_tensor * w_val  = nullptr; // BF16/F16/F32 [d_engram, d_model]

    // Host copies of F32/BF16 weights kept only when explicitly requested by parity tests
    // (normal runtime does not keep duplicate host copies)
    std::vector<float> host_norm_e;
    std::vector<float> host_norm_h;
    std::vector<float> host_norm_k;
    std::vector<float> host_w_key;
    std::vector<float> host_w_val;

    // Load sidecar GGUF and optional Layer-1 safetensors shard.
    // If model != nullptr, validates d_model / insertion_layer, allocates tensors on model->select_buft(insertion_layer),
    // and initializes recipient_id2b from model->vocab.
    void load(
        const llama_model * model,
        const std::string & path_graft_gguf,
        const std::string & path_table_or_dir,
        float               alpha_override,
        uint32_t            cache_mb,
        bool                keep_host_weights = false);

    void init_recipient_vocab(const llama_vocab & vocab);

    // Tokenize UTF-8 window with donor_vocab and compute 24-head Layer-1 row IDs.
    bool hash_window(
        std::string_view          text,
        std::vector<llama_token> * donor_ids_out,
        int32_t                   out_hids[24]) const;

    // Gather 6144-dim FP32 row for a single recipient token given an active bridge state.
    bool step_and_gather(
        llama_engram_utf8_bridge & bridge,
        llama_token                tid,
        float *                    out_6144,
        std::vector<llama_token> * donor_ids_out = nullptr,
        int32_t *                  hids_out      = nullptr);

    // Parallel batch donor-tokenize, hash, dedup, offset-sorted pread(), and gather for a ubatch of UTF-8 windows.
    void gather_batch(
        const std::vector<std::string> & windows,
        float *                          e_buf,  // [windows.size() * d_engram]
        float *                          v_buf); // [windows.size()]

    // Build Layer-1 residual injection graph nodes:
    //   h_resid: [d_model, n_tokens] (residual stream to update; may include Layer-0 LoRA)
    //   h_gate:  [d_model, n_tokens] (clean hidden state driving the sparse gate; defaults to h_resid if nullptr)
    //   e_t:     [d_engram, n_tokens] (F32 input tensor gathered on CPU)
    //   v_mask:  [1, n_tokens]        (F32 input tensor, 0.0f or 1.0f)
    //   out_g_tilde: optional output pointer receiving the [1, n_tokens] g_tilde tensor (for LLAMA_ENGRAM_DEBUG)
    ggml_tensor * build_graph(
        ggml_context *  ctx0,
        ggml_tensor  *  h_resid,
        ggml_tensor  *  h_gate,
        ggml_tensor  *  e_t,
        ggml_tensor  *  v_mask,
        ggml_tensor  ** out_g_tilde = nullptr) const;

    // Log live gate & RowCache telemetry when LLAMA_ENGRAM_DEBUG >= 1
    void log_debug_stats(
        const llama_vocab  & vocab,
        const llama_ubatch & ubatch,
        const float        * g_vals,
        uint32_t             n_tokens,
        bool                 clean_l0_gate) const;

    // Reference CPU implementation of the Layer-1 adapter math (for Python-vs-C++ parity tests; requires keep_host_weights=true).
    void compute_layer1_cpu(
        const float * h,        // [d_model]
        const float * e_t,      // [d_engram]
        float         valid,    // 0.0f or 1.0f
        float *       out_z,    // optional
        float *       out_g,    // optional
        float *       out_h) const; // [d_model]
};

// Exported helpers for standalone parity testing against run_engram_pytorch.py (works with BUILD_SHARED_LIBS=ON).
extern "C" {
    struct llama_engram_graft_debug_handle;

    LLAMA_API struct llama_engram_graft_debug_handle * llama_engram_graft_debug_open(
            const struct llama_model * recipient_model, // may be nullptr if only testing raw UTF-8 windows
            const char               * path_graft_gguf,
            const char               * path_table_or_dir,
            float                      alpha,
            uint32_t                   cache_mb);

    LLAMA_API void llama_engram_graft_debug_close(struct llama_engram_graft_debug_handle * h);

    LLAMA_API void llama_engram_graft_debug_reset_bridge(struct llama_engram_graft_debug_handle * h);

    // Step recipient token through CausalUtf8Bridge -> donor tokenizer -> 24-head hash -> optional table gather.
    // Returns 1 if valid hash produced, 0 if skipped/incomplete UTF-8.
    LLAMA_API int32_t llama_engram_graft_debug_step_token(
            struct llama_engram_graft_debug_handle * h,
            llama_token                              tid,
            char                                   * win_buf,
            int32_t                                  win_buf_cap,
            int32_t                                * win_len_out,
            llama_token                            * donor_ids_buf,
            int32_t                                  donor_ids_cap,
            int32_t                                * donor_ids_len_out,
            int32_t                                  hids_out[24],
            float                                  * gathered_6144_out); // nullable

    // Directly hash a UTF-8 window string through donor tokenizer -> 24-head hash -> optional table gather.
    LLAMA_API int32_t llama_engram_graft_debug_hash_text(
            struct llama_engram_graft_debug_handle * h,
            const char                             * text,
            int32_t                                  text_len,
            llama_token                            * donor_ids_buf,
            int32_t                                  donor_ids_cap,
            int32_t                                * donor_ids_len_out,
            int32_t                                  hids_out[24],
            float                                  * gathered_6144_out); // nullable

    // Run Layer-1 adapter math on CPU (reference) and via ggml graph (CPU backend) and return z_t, g_tilde, h_out.
    LLAMA_API void llama_engram_graft_debug_compute_layer1(
            struct llama_engram_graft_debug_handle * h,
            const float                            * hidden_6656,
            const float                            * engram_6144,
            float                                    valid,
            float                                    alpha_override,
            float                                  * out_z,
            float                                  * out_g,
            float                                  * out_h_cpu_6656,
            float                                  * out_h_ggml_6656); // nullable
}
