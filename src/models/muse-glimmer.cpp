#include "models.h"
#include "llama-adapter.h"
#include "llama-engram-graft.h"
#include "llama-impl.h"
#include "llama-kv-cache-iswa.h"

#include <unordered_map>
#include <vector>

namespace {

static bool has_active_lora_on(const llama_adapter_loras * loras, ggml_tensor * w) {
    if (!loras || !w) {
        return false;
    }
    for (const auto & lora : *loras) {
        if (lora.second != 0.0f && lora.first->get_weight(w) != nullptr) {
            return true;
        }
    }
    return false;
}

static bool has_engram_l0_lora(const llama_model & model, const llama_adapter_loras * loras) {
    if (!loras || loras->empty() || model.layers.empty()) {
        return false;
    }
    const auto & l0 = model.layers[0];
    return has_active_lora_on(loras, model.tok_embd) ||
           has_active_lora_on(loras, l0.wqkv)        ||
           has_active_lora_on(loras, l0.wq)          ||
           has_active_lora_on(loras, l0.wk)          ||
           has_active_lora_on(loras, l0.wv)          ||
           has_active_lora_on(loras, l0.wqkv_gate)   ||
           has_active_lora_on(loras, l0.wo)          ||
           has_active_lora_on(loras, l0.ffn_up)      ||
           has_active_lora_on(loras, l0.ffn_gate)    ||
           has_active_lora_on(loras, l0.ffn_down);
}

// CPU-side input builder for the Layer-1 Sparse Engram Graft:
// reconstructs each sequence's causal UTF-8 suffix window from the base KV cache,
// tokenizes with DeepSeek-V4.1 donor vocab, hashes 24 heads, gathers + dequantizes
// FP8 E4M3+UE8M0 rows via positioned I/O + LRU cache, and uploads only [d_engram, n_tokens] F32.
class llm_graph_input_engram_graft : public llm_graph_input_i {
public:
    llm_graph_input_engram_graft(
            llama_engram_graft *             graft,
            const llama_kv_cache_context *   kv_base,
            int64_t                          n_tokens,
            float                            built_alpha,
            bool                             built_clean_l0_gate,
            int                              built_debug_level) :
        graft(graft),
        kv_base(kv_base),
        n_tokens(n_tokens),
        built_alpha(built_alpha),
        built_clean_l0_gate(built_clean_l0_gate),
        built_debug_level(built_debug_level) {}

    void set_input(const llama_ubatch * ubatch) override {
        if (!t_engram || !t_valid) {
            return;
        }
        const int64_t d_engram = (int64_t) graft->d_engram;
        const uint32_t nt      = ubatch->n_tokens;

        std::vector<float> e_buf((size_t) nt * (size_t) d_engram, 0.0f);
        std::vector<float> v_buf((size_t) nt, 0.0f);

        if (ubatch->token && ubatch->pos && ubatch->seq_id && ubatch->n_seq_id && graft->alpha != 0.0f && graft->table.is_open()) {
            struct seq_state {
                llama_engram_utf8_bridge bridge;
                llama_pos                last_pos = -2;
                bool                     inited   = false;
            };
            std::unordered_map<llama_seq_id, seq_state> seq_states;
            std::vector<llama_token> prev_toks;
            // 256 committed UTF-8 bytes take at most 256 non-special tokens; 320 covers extra special tokens too
            const uint32_t max_hist = graft->max_bytes + 64u;

            // Phase 1: fast sequential causal UTF-8 suffix bridge across the ubatch
            std::vector<std::string> windows(nt);
            for (uint32_t i = 0; i < nt; ++i) {
                const bool is_embd = ubatch->is_mixed() && ubatch->type[i];
                if (is_embd || !ubatch->seq_id[i] || ubatch->n_seq_id[i] <= 0) {
                    continue;
                }

                const llama_seq_id seq_id = ubatch->seq_id[i][0];
                const llama_pos    pos    = ubatch->pos[i];

                auto & st = seq_states[seq_id];
                if (!st.inited || pos != st.last_pos + 1) {
                    st.bridge = llama_engram_utf8_bridge(graft->max_bytes);
                    st.inited = true;

                    if (kv_base && pos > 0) {
                        kv_base->get_seq_prev_tokens(seq_id, pos, max_hist, prev_toks);
                        for (llama_token pt : prev_toks) {
                            if (pt == graft->recipient_bos_id || pt < 0 || (size_t) pt >= graft->recipient_id2b.size()) {
                                continue;
                            }
                            const std::string & raw = graft->recipient_id2b[(size_t) pt];
                            if (!raw.empty()) {
                                st.bridge.step(reinterpret_cast<const uint8_t *>(raw.data()), raw.size());
                            }
                        }
                    }
                }

                const llama_token tid = ubatch->token[i];
                if (tid != graft->recipient_bos_id && tid >= 0 && (size_t) tid < graft->recipient_id2b.size()) {
                    const std::string & raw = graft->recipient_id2b[(size_t) tid];
                    if (!raw.empty()) {
                        const std::string_view win = st.bridge.step(
                                reinterpret_cast<const uint8_t *>(raw.data()), raw.size());
                        if (!win.empty()) {
                            windows[i].assign(win.data(), win.size());
                        }
                    }
                }
                st.last_pos = pos;
            }

            // Phase 2+3: parallel donor BPE tokenization + 24-head hashing + deduped offset-sorted parallel pread()
            graft->gather_batch(windows, e_buf.data(), v_buf.data());
        }

        if (t_engram && t_engram->buffer) {
            ggml_backend_tensor_set(t_engram, e_buf.data(), 0, e_buf.size() * sizeof(float));
        }
        if (t_valid && t_valid->buffer) {
            ggml_backend_tensor_set(t_valid, v_buf.data(), 0, v_buf.size() * sizeof(float));
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        // Refresh ephemeral per-batch KV cache context pointer before reuse (matches llm_graph_input_attn_kv_iswa)
        const auto * mctx_iswa = static_cast<const llama_kv_cache_iswa_context *>(params.mctx);
        this->kv_base = mctx_iswa ? mctx_iswa->get_base() : nullptr;

        if ((int64_t) params.ubatch.n_tokens != n_tokens) {
            return false;
        }
        const auto * g = params.model ? params.model->engram_graft.get() : nullptr;
        if (g != graft) {
            return false;
        }
        if (!g || g->alpha != built_alpha || g->debug_level != built_debug_level) {
            return false;
        }
        const bool cur_clean_l0_gate =
            g->alpha != 0.0f &&
            g->insertion_layer == 1 &&
            mctx_iswa != nullptr &&
            mctx_iswa->get_engram_l0() != nullptr &&
            has_engram_l0_lora(*params.model, params.loras);
        if (cur_clean_l0_gate != built_clean_l0_gate) {
            return false;
        }
        return true;
    }

    ggml_tensor * t_engram = nullptr; // F32 [d_engram, n_tokens]
    ggml_tensor * t_valid  = nullptr; // F32 [1, n_tokens]

private:
    llama_engram_graft *           graft;
    const llama_kv_cache_context * kv_base;
    int64_t                        n_tokens;
    float                          built_alpha;
    bool                           built_clean_l0_gate;
    int                            built_debug_level;
};

} // namespace

void llama_model_muse_glimmer::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,    hparams.n_swa);
    ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING,     hparams.f_final_logit_softcapping, false);
    ml.get_key(LLM_KV_LOGIT_SCALE,                 hparams.f_logit_scale);

    hparams.rope_freq_base_train_swa = hparams.rope_freq_base_train;
    ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA, hparams.rope_freq_base_train_swa, false);

    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    load_swa_pattern(ml, 4);
    hparams.rope_pattern = hparams.is_swa_impl;

    switch (hparams.n_layer()) {
        case 52: type = LLM_TYPE_30B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_muse_glimmer::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    tok_embd    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,  "weight"), {n_embd, n_vocab}, 0);
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, 0);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        // Pre/post-attention norms (Muse Glimmer's `weight + 1` applied at conversion time).
        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", i), {n_embd}, 0);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", i), {n_embd}, 0);

        // Q/K/V/O projections.
        create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_k_gqa, n_embd_v_gqa, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_k * n_head, n_embd}, 0);

        // QK-norm. Weights are synthesized at conversion time to absorb `qk_scale_factor`.
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd_head_k}, 0);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {n_embd_head_k}, 0);

        // Attention output gate: sigmoid(gate) * attn_out before o_proj (same as afmoe).
        layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", i), {n_embd, n_embd_head_k * n_head}, 0);

        // Pre/post-FFN norms (FFN_PRE_NORM is aliased to LLM_TENSOR_FFN_NORM).
        layer.ffn_norm      = create_tensor(tn(LLM_TENSOR_FFN_NORM,      "weight", i), {n_embd}, 0);
        layer.ffn_post_norm = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM, "weight", i), {n_embd}, 0);

        // Dense FFN (unlike afmoe, no MoE branches).
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd, n_ff}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff, n_embd}, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff}, 0);
    }
}

llama_model_muse_glimmer::graph::graph(const llm_graph_params & params)
    : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // Different to f_norm_rms_eps for post-attn / post-FFN norms
    const float post_norm_eps = 1e-8f;

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);
    inpL = build_norm(inpL, nullptr, nullptr, LLM_NORM_RMS, -1);
    cb(inpL, "embd_norm", -1);

    ggml_tensor * inp_pos = build_inp_pos();
    auto * inp_attn = build_attn_inp_kv_iswa();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // Optional Layer-1 Sparse Engram Graft sidecar adapter (alpha == 0.0 skips all graph nodes for bit-exact parity)
    llama_engram_graft * engram_graft = model.engram_graft.get();
    ggml_tensor * engram_rows  = nullptr;
    ggml_tensor * engram_valid = nullptr;
    bool use_clean_l0_gate = false;
    ggml_tensor * inpL_clean = nullptr;
    ggml_tensor * h_clean_l0 = nullptr;
    if (engram_graft != nullptr) {
        const auto * mctx_iswa = static_cast<const llama_kv_cache_iswa_context *>(mctx);
        const auto * kv_base   = mctx_iswa ? mctx_iswa->get_base() : nullptr;

        use_clean_l0_gate =
            engram_graft->alpha != 0.0f &&
            engram_graft->insertion_layer == 1 &&
            mctx_iswa != nullptr &&
            mctx_iswa->get_engram_l0() != nullptr &&
            has_engram_l0_lora(model, loras);

        auto inp_engram = std::make_unique<llm_graph_input_engram_graft>(
                engram_graft, kv_base, n_tokens, engram_graft->alpha, use_clean_l0_gate, engram_graft->debug_level);

        if (engram_graft->alpha != 0.0f) {
            engram_rows = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, engram_graft->d_engram, n_tokens);
            ggml_set_name(engram_rows, "engram_graft_rows");
            ggml_set_input(engram_rows);

            engram_valid = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n_tokens);
            ggml_set_name(engram_valid, "engram_graft_valid");
            ggml_set_input(engram_valid);

            inp_engram->t_engram = engram_rows;
            inp_engram->t_valid  = engram_valid;
        }
        res->add_input(std::move(inp_engram));

        if (use_clean_l0_gate) {
            if (!engram_graft->logged_clean_l0_gate.exchange(true, std::memory_order_relaxed)) {
                LLAMA_LOG_INFO("engram_graft: Layer-0 LoRA detected -> enabling dual-stream clean Layer-0 gate (100%% Layer-0 LoRA + exact base gate)\n");
            }
            res->engram_clean_l0_gate = true;

            if (has_active_lora_on(loras, model.tok_embd) && res->t_inp_tokens != nullptr && ubatch.token != nullptr) {
                ggml_tensor * embd_clean = build_inp_embd_base(model.tok_embd, res->t_inp_tokens);
                inpL_clean = build_norm(embd_clean, nullptr, nullptr, LLM_NORM_RMS, -1);
            } else {
                inpL_clean = inpL;
            }
        }
    }

    const float kq_scale = 1.0f / sqrtf(float(n_embd_head));

    for (int il = 0; il < n_layer; ++il) {
        // Dual-stream clean Layer-0 shadow pass (no LoRA) strictly to feed the Engram sparse gate at Layer 1,
        // so the main stream keeps 100% of Layer-0 LoRA while the gate sees the exact base Muse Layer-0 hidden state.
        if (il == 0 && use_clean_l0_gate && inpL_clean != nullptr) {
            const auto & l0 = model.layers[0];
            ggml_tensor * inpSA_c = inpL_clean;

            ggml_tensor * cur_c = build_norm(inpL_clean, l0.attn_norm, NULL, LLM_NORM_RMS, 0);
            ggml_tensor * attn_inp_c = cur_c;

            ggml_tensor * Qcur_c = nullptr;
            ggml_tensor * Kcur_c = nullptr;
            ggml_tensor * Vcur_c = nullptr;
            if (l0.wqkv) {
                ggml_tensor * qkv_c = build_base_mm(l0.wqkv, cur_c);
                const int64_t n_embd_q = n_embd_head * n_head;
                const int64_t n_embd_k = n_embd_head * n_head_kv;
                Qcur_c = ggml_view_3d(ctx0, qkv_c, n_embd_head, n_head,    n_tokens,
                        ggml_row_size(qkv_c->type, n_embd_head), qkv_c->nb[1], 0);
                Kcur_c = ggml_view_3d(ctx0, qkv_c, n_embd_head, n_head_kv, n_tokens,
                        ggml_row_size(qkv_c->type, n_embd_head), qkv_c->nb[1], ggml_row_size(qkv_c->type, n_embd_q));
                Vcur_c = ggml_view_3d(ctx0, qkv_c, n_embd_head, n_head_kv, n_tokens,
                        ggml_row_size(qkv_c->type, n_embd_head), qkv_c->nb[1], ggml_row_size(qkv_c->type, n_embd_q + n_embd_k));
            } else {
                Qcur_c = ggml_reshape_3d(ctx0, build_base_mm(l0.wq, cur_c), n_embd_head, n_head,    n_tokens);
                Kcur_c = ggml_reshape_3d(ctx0, build_base_mm(l0.wk, cur_c), n_embd_head, n_head_kv, n_tokens);
                Vcur_c = ggml_reshape_3d(ctx0, build_base_mm(l0.wv, cur_c), n_embd_head, n_head_kv, n_tokens);
            }

            Qcur_c = build_norm(Qcur_c, l0.attn_q_norm, NULL, LLM_NORM_RMS, 0);
            Kcur_c = build_norm(Kcur_c, l0.attn_k_norm, NULL, LLM_NORM_RMS, 0);

            Qcur_c = build_rope(Qcur_c, inp_pos, 0);
            Kcur_c = build_rope(Kcur_c, inp_pos, 0);

            cur_c = build_attn_engram_l0(inp_attn, Qcur_c, Kcur_c, Vcur_c, kq_scale);

            ggml_tensor * gate_c = build_base_mm(l0.wqkv_gate, attn_inp_c);
            gate_c = ggml_sigmoid(ctx0, gate_c);
            cur_c  = ggml_mul(ctx0, cur_c, gate_c);
            cur_c  = build_base_mm(l0.wo, cur_c);

            cur_c = ggml_rms_norm(ctx0, cur_c, post_norm_eps);
            cur_c = ggml_mul(ctx0, cur_c, l0.attn_post_norm);
            ggml_tensor * ffn_inp_c = ggml_add(ctx0, cur_c, inpSA_c);

            cur_c = build_norm(ffn_inp_c, l0.ffn_norm, NULL, LLM_NORM_RMS, 0);
            ggml_tensor * ffn_up_c   = build_base_mm(l0.ffn_up,   cur_c);
            ggml_tensor * ffn_gate_c = build_base_mm(l0.ffn_gate, cur_c);
            cur_c = ggml_swiglu_split(ctx0, ffn_gate_c, ffn_up_c);
            cur_c = build_base_mm(l0.ffn_down, cur_c);

            cur_c = ggml_rms_norm(ctx0, cur_c, post_norm_eps);
            cur_c = ggml_mul(ctx0, cur_c, l0.ffn_post_norm);
            h_clean_l0 = ggml_add(ctx0, cur_c, ffn_inp_c);
            cb(h_clean_l0, "l_out_engram_clean", 0);
        }

        if (engram_graft != nullptr && engram_rows != nullptr && il == (int) engram_graft->insertion_layer) {
            ggml_tensor * g_tilde_out = nullptr;
            inpL = engram_graft->build_graph(ctx0, inpL, h_clean_l0 ? h_clean_l0 : inpL, engram_rows, engram_valid, &g_tilde_out);
            if (engram_graft->debug_level > 0 && g_tilde_out != nullptr) {
                res->t_engram_gate = g_tilde_out;
            }
            cb(inpL, "engram_graft_out", il);
        }

        // expose per-layer residual for speculative drafts (see LLM_KV_TARGET_LAYERS).
        res->t_layer_inp[il] = inpL;

        ggml_tensor * inpSA = inpL;

        // pre-attention norm (weight+1 folded at conversion time)
        cur = build_norm(inpL, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // self-attention: attention output gate around SDPA (afmoe.cpp:147-191)
        {
            ggml_tensor * attn_inp = cur;  // save input for gate computation

            auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur,
                    n_embd_head, n_head, n_head_kv, il);

            // QK-norm. attn_q_norm weight was synthesized at conversion to broadcast
            // qk_scale_factor across head_dim; attn_k_norm is identity (ones).
            Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, NULL, LLM_NORM_RMS, il);
            Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, NULL, LLM_NORM_RMS, il);
            cb(Qcur, "Qcur_normed", il);
            cb(Kcur, "Kcur_normed", il);

            Qcur = build_rope(Qcur, inp_pos, il);
            cb(Qcur, "Qcur_rope", il);

            Kcur = build_rope(Kcur, inp_pos, il);
            cb(Kcur, "Kcur_rope", il);

            // SDPA. wo is deferred; the gate goes between attn_out and o_proj.
            cur = build_attn(inp_attn,
                    NULL, NULL,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
            cb(cur, "attn_out", il);

            if (il == n_layer - 1 && inp_out_ids) {
                cur      = ggml_get_rows(ctx0, cur,      inp_out_ids);
                attn_inp = ggml_get_rows(ctx0, attn_inp, inp_out_ids);
                inpSA    = ggml_get_rows(ctx0, inpSA,    inp_out_ids);
            }

            // gate = wqkv_gate @ attn_inp (from pre-attn hidden state)
            ggml_tensor * gate = build_lora_mm(model.layers[il].wqkv_gate, attn_inp);
            cb(gate, "attn_gate_proj", il);

            gate = ggml_sigmoid(ctx0, gate);
            cb(gate, "attn_gate_sig", il);
            cur = ggml_mul(ctx0, cur, gate);
            cb(cur, "attn_gated", il);

            cur = build_lora_mm(model.layers[il].wo, cur);
            cb(cur, "attn_o_proj", il);
        }

        cur = ggml_rms_norm(ctx0, cur, post_norm_eps);
        cur = ggml_mul(ctx0, cur, model.layers[il].attn_post_norm);
        cb(cur, "attn_post_norm", il);

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        // pre-FFN norm
        cur = build_norm(ffn_inp, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        // SwiGLU dense FFN
        cur = build_ffn(cur,
                model.layers[il].ffn_up,   NULL,
                model.layers[il].ffn_gate, NULL,
                model.layers[il].ffn_down, NULL,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);

        cur = ggml_rms_norm(ctx0, cur, post_norm_eps);
        cur = ggml_mul(ctx0, cur, model.layers[il].ffn_post_norm);
        cb(cur, "ffn_post_norm", il);

        cur = ggml_add(ctx0, cur, ffn_inp);
        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        inpL = cur;
    }

    cur = inpL;

    // final norm
    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head, followed by output multiplier
    cur = build_lora_mm(model.output, cur);
    cur = ggml_scale(ctx0, cur, hparams.f_logit_scale);

    // Final logit tanh softcap (from gemma3.cpp).
    if (hparams.f_final_logit_softcapping) {
        cur = ggml_scale(ctx0, cur, 1.0f / hparams.f_final_logit_softcapping);
        cur = ggml_tanh(ctx0, cur);
        cur = ggml_scale(ctx0, cur, hparams.f_final_logit_softcapping);
    }

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

std::unique_ptr<llm_graph_context> llama_model_muse_glimmer::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}
