#include "ggml.h"
#include "gguf.h"

#include "arg.h"
#include "build-info.h"
#include "common.h"
#include "llama.h"
#include "pca.hpp"
#include "mean.hpp"

#include <clocale>

#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif

#ifdef GGML_USE_METAL
#include "ggml-metal.h"
#endif

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <tuple>
#include <vector>


//////////////////////////////////////////////////
// utils

template <class Iter>
static std::string tokens_to_str(llama_context * ctx, Iter begin, Iter end) {
    std::string ret;
    for (; begin != end; ++begin) {
        ret += common_token_to_piece(ctx, *begin);
    }

    return ret;
}

static void print_usage(int, char ** argv) {
    printf("\nexample usage:\n");
    printf("\n    CPU only:   %s -m ./llama-3.Q4_K_M.gguf\n", argv[0]);
    printf("\n    with GPU:   %s -m ./llama-3.Q4_K_M.gguf -ngl 99\n", argv[0]);
    printf("\n    advanced:   %s -m ./llama-3.Q4_K_M.gguf -ngl 99 --pca-iter 2000 --pca-batch 100\n", argv[0]);
    printf("\n    using mean: %s -m ./llama-3.Q4_K_M.gguf --method mean\n", argv[0]);
    printf("\n");
}

//////////////////////////////////////////////////


// cb_eval is reused for each pair of positive - negative prompt
struct callback_data {
    ggml_context * ctx_ggml = nullptr;   // holds v_pos, v_neg, v_diff_filtered

    int n_layers = 0;
    int n_tokens = 0;
    bool is_eval_pos = true;

    // we capture n_layers-1 consecutive layers, l_out-il_lo ... l_out-(il_lo + n_layers - 2)
    // il_lo = 0: legacy window (drops the last layer); il_lo = 1: layers 1..n_layers-1, which is what a
    // control vector "direction.k" is applied to at inference (there is no tensor for layer 0)
    int il_lo = 0;

    // running sum of last-token hidden-state norms per captured layer (diagnostics for choosing a scale)
    std::vector<double> hnorm_sum;
    size_t hnorm_n = 0;

    // each element of the vector correspond to one layer
    std::vector<struct ggml_tensor *> v_pos; // vector of matrices of size [n_embd, n_tokens]
    std::vector<struct ggml_tensor *> v_neg; // vector of matrices of size [n_embd, n_tokens]
    std::vector<struct ggml_tensor *> v_diff_filtered;   // vector of matrices of size [n_embd, n_nonzero_rows]. NOTE: n_nonzero_rows maybe different for each layer

    // save a tensor into either v_pos or v_neg (decided by is_eval_pos)
    void save_tensor_for_layer(struct ggml_tensor * t) {
        GGML_ASSERT(t->type == GGML_TYPE_F32);

        if (ctx_ggml == nullptr) {
            // alloc a new ctx_ggml if needed
            struct ggml_init_params params_ggml = {
                /*.mem_size   =*/ ggml_tensor_overhead() * n_layers * 3u,
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ctx_ggml = ggml_init(params_ggml);
        }

        // copy tensor data
        auto n_bytes = ggml_nbytes(t);
        struct ggml_tensor * t_layer = ggml_new_tensor_2d(ctx_ggml, t->type, t->ne[0], t->ne[1]);
        t_layer->data = malloc(n_bytes); // TODO @ngxson : get rid of this malloc somehow
        ggml_backend_tensor_get(t, t_layer->data, 0, n_bytes);
        ggml_set_name(t_layer, ggml_get_name(t));
        //print_debug_tensor(t_layer);

        if (is_eval_pos) {
            v_pos.push_back(t_layer);
        } else {
            v_neg.push_back(t_layer);
        }
    }

    // calculate diff (v_pos - v_neg) and place the result back to v_pos
    // all zero rows in the diff tensor will also be removed
    // NOTE: final layer is ignored. we only have (n_layers - 1) to process
    std::vector<struct ggml_tensor *> calc_diff() {
        for (float il = 0; il < v_pos.size(); il++) {
            float * a = (float *) v_pos[il]->data;
            float * b = (float *) v_neg[il]->data;
            size_t n_elem = ggml_nelements(v_pos[il]);
            for (size_t j = 0; j < n_elem; j++) {
                a[j] -= b[j];
            }
            //print_debug_tensor(v_pos[i]);
            auto diff_filtered = filter_nonzero_rows(v_pos[il]);
            v_diff_filtered.push_back(diff_filtered);
        }
        return v_diff_filtered; // for convenient, we return the result std::vector
    }

    // ICV-style: one row per layer = h(pos)[last real token] - h(neg)[last real token]
    // i_pos / i_neg are the indices of the last non-padding token in each sequence
    std::vector<struct ggml_tensor *> calc_diff_last(size_t i_pos, size_t i_neg) {
        for (size_t il = 0; il < v_pos.size(); il++) {
            const int64_t n_embd = v_pos[il]->ne[0];
            GGML_ASSERT((int64_t) i_pos < v_pos[il]->ne[1] && (int64_t) i_neg < v_neg[il]->ne[1]);
            struct ggml_tensor * d = ggml_new_tensor_2d(ctx_ggml, GGML_TYPE_F32, n_embd, 1);
            ggml_format_name(d, "diff_last_%s", v_pos[il]->name);
            d->data = malloc(ggml_nbytes(d));
            const float * a = (const float *) v_pos[il]->data + i_pos * n_embd;
            const float * b = (const float *) v_neg[il]->data + i_neg * n_embd;
            float * out = (float *) d->data;
            double na = 0.0, nb = 0.0;
            for (int64_t j = 0; j < n_embd; j++) {
                out[j] = a[j] - b[j];
                na += (double) a[j] * a[j];
                nb += (double) b[j] * b[j];
            }
            if (hnorm_sum.size() != v_pos.size()) {
                hnorm_sum.assign(v_pos.size(), 0.0);
            }
            hnorm_sum[il] += std::sqrt(na) + std::sqrt(nb);
            v_diff_filtered.push_back(d);
        }
        hnorm_n += 2;
        return v_diff_filtered;
    }

    // delete zero rows from a given 2D tensor
    struct ggml_tensor * filter_nonzero_rows(struct ggml_tensor * a) {
        //printf("filter_nonzero_rows\n");
        auto is_row_all_zeros = [](struct ggml_tensor * t, int row, float eps) -> bool {
            // check if given row containing all zero elements
            int n_cols = t->ne[0]; // hint: should be equal to n_embd
            for (int col = 0; col < n_cols; ++col) {
                if (ggml_get_f32_nd(t, col, row, 0, 0) > eps) {
                    return false;
                }
            }
            return true;
        };
        std::vector<int> rows_to_copy; // the idx of non-zero cols (to be copied to row of diff_filtered)
        for (int i_row = 0; i_row < a->ne[1]; i_row++) {
            if (!is_row_all_zeros(a, i_row, 1e-6)) {
                rows_to_copy.push_back(i_row);
            }
        }

        // get "n_nonzero_rows" for the output "diff_filtered"
        int n_nonzero_rows = rows_to_copy.size();
        //printf("n_nonzero_rows: %d\n", n_nonzero_rows);
        int n_embd = a->ne[0];
        GGML_ASSERT(n_nonzero_rows > 0);

        // diff_filtered: [n_embd, n_nonzero_rows]
        struct ggml_tensor * diff_filtered = ggml_new_tensor_2d(
            ctx_ggml, GGML_TYPE_F32, n_embd, n_nonzero_rows);
        ggml_format_name(diff_filtered, "diff_filtered_%s", a->name);
        diff_filtered->data = malloc(ggml_nbytes(diff_filtered));

        // copy non-zero rows
        for (int dest_row = 0; dest_row < n_nonzero_rows; dest_row++) {
            int src_row = rows_to_copy[dest_row];
            for (int i = 0; i < n_embd; i++) {
                float src_elem = ggml_get_f32_nd(a, i, src_row, 0, 0);
                ggml_set_f32_nd(diff_filtered, i, dest_row, 0, 0, src_elem);
            }
        }

        //print_debug_tensor(diff_filtered);

        return diff_filtered;
    }

    // we don't implement destructor, because we want to reuse callback_data. we just want to free the tensors
    void reset() {
        for (auto ptr : v_pos) free(ptr->data);
        for (auto ptr : v_neg) free(ptr->data);
        for (auto ptr : v_diff_filtered) free(ptr->data);
        v_pos.clear();
        v_neg.clear();
        v_diff_filtered.clear();
        if (ctx_ggml) {
            ggml_free(ctx_ggml);
        }
        ctx_ggml = nullptr;
    }
};

/**
 * process_ctx is used to store the ggml context for pre-post processing the diff vectors
 * in short, input => v_diff and output => v_final
 */
struct train_context {
    ggml_context * ctx_ggml;
    int n_embd;
    int n_layers;

    /* pair of prompts to be used for generating final vector */
    std::vector<std::string> positive_entries;
    std::vector<std::string> negative_entries;

    // each element of the vector correspond to one layer
    // NOTE: the last layer is discard. therefore, we will have (n_layers - 1) elements here
    // NOTE (2): v_diff is transposed from v_diff_tmp
    std::vector<struct ggml_tensor *> v_diff;  // vector of matrices of size [m, n_embd] where m ~ n_tokens * n_completions (v_diff contains no zero-rows)
    std::vector<struct ggml_tensor *> v_final; // vector of vectors of size [n_embd] to be written to file

    // to easily re-alloc when concat v_diff, we temporary store v_diff in a vector instead of a tensor
    // v_diff_tmp will get converted unto v_diff later on
    std::vector<std::vector<uint8_t>> v_diff_tmp;

    train_context(int n_embd_, int n_layers_) {
        n_embd = n_embd_;
        n_layers = n_layers_;
        struct ggml_init_params params_ggml = {
            /*.mem_size   =*/ ggml_tensor_overhead() * (n_layers - 1) * 2u,
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
        };
        ctx_ggml = ggml_init(params_ggml);
        for (int il = 0; il < n_layers - 1; il++) {
            std::vector<uint8_t> empty;
            v_diff_tmp.push_back(empty);
            auto t = ggml_new_tensor_1d(ctx_ggml, GGML_TYPE_F32, n_embd);
            t->data = malloc(ggml_nbytes(t)); // TODO: get rid of malloc if possible
            v_final.push_back(t);
        }
    }

    // add new rows into existing tensor in v_diff_tmp
    void concat_diff_tmp(const std::vector<struct ggml_tensor *> & diff_filtered) {
        GGML_ASSERT((int) diff_filtered.size() == n_layers - 1);
        for (int il = 0; il < n_layers - 1; il++) {
            auto t = diff_filtered[il];
            auto & diff_tmp = v_diff_tmp[il];
            size_t curr_size = diff_tmp.size();
            diff_tmp.resize(curr_size + ggml_nbytes(t));
            memcpy(diff_tmp.data() + curr_size, t->data, ggml_nbytes(t));
        }
    }

    // build the v_diff tensors from v_diff_tmp (v_diff need to be transposed)
    // TODO @ngxson : maybe add option NOT to transpose v_diff; will be useful for "mean" method
    void build_v_diff(bool transpose) {
        printf("build_v_diff\n");
        for (int il = 0; il < n_layers - 1; il++) {
            auto & diff_tmp = v_diff_tmp[il];
            int n_elem = diff_tmp.size() / sizeof(float);
            GGML_ASSERT(n_elem % n_embd == 0);
            int n_rows = n_elem / n_embd;
            struct ggml_tensor * diff = transpose
                ? ggml_new_tensor_2d(ctx_ggml, GGML_TYPE_F32, n_rows, n_embd)
                : ggml_new_tensor_2d(ctx_ggml, GGML_TYPE_F32, n_embd, n_rows);
            ggml_set_name(diff, (std::string("diff_") + std::to_string(il)).c_str());
            diff->data = malloc(ggml_nbytes(diff)); // TODO: get rid of this malloc if possible
            if (transpose) {
                // copy data & transpose
                float * arr = (float *) diff_tmp.data();
                for (int ir = 0; ir < n_rows; ++ir) {
                    for (int ic = 0; ic < n_embd; ++ic) {
                        float f = arr[ir*n_embd + ic];
                        ggml_set_f32_nd(diff, ir, ic, 0, 0, f);
                    }
                }
            } else {
                // only copy
                memcpy(diff->data, diff_tmp.data(), ggml_nbytes(diff));
            }
            v_diff.push_back(diff);
            print_debug_tensor(diff);
            // free memory of diff_tmp
            diff_tmp.resize(0);
        }
    }

    ~train_context() {
        for (auto ptr : v_final) free(ptr->data);
        for (auto ptr : v_diff) free(ptr->data);
        // no need to free v_diff_tmp, since we didn't use malloc
        ggml_free(ctx_ggml);
    }
};

struct tokenized_prompt {
    std::vector<llama_token> tokens_pos;
    std::vector<llama_token> tokens_neg;
    size_t max_seq_len;
    size_t n_pos = 0; // real (unpadded) lengths
    size_t n_neg = 0;

    tokenized_prompt(llama_context * ctx, std::string pos, std::string neg) {
        const llama_model * model = llama_get_model(ctx);
        const llama_vocab * vocab = llama_model_get_vocab(model);
        const bool add_bos = llama_vocab_get_add_bos(vocab);
        tokens_pos = common_tokenize(ctx, pos, add_bos, true);
        tokens_neg = common_tokenize(ctx, neg, add_bos, true);
        n_pos = tokens_pos.size();
        n_neg = tokens_neg.size();
        max_seq_len = std::max(tokens_pos.size(), tokens_neg.size());
        padding_seq(ctx, tokens_pos, max_seq_len);
        padding_seq(ctx, tokens_neg, max_seq_len);
    }

    void padding_seq(llama_context * ctx, std::vector<llama_token> & tokens, size_t len) {
        // TODO: customize padding token
        std::vector<llama_token> pad_tokens = common_tokenize(ctx, " ", false);
        llama_token pad_tok = pad_tokens.back();
        while (tokens.size() < len) {
            tokens.push_back(pad_tok);
        }
    }
};

//////////////////////////////////////////////////

template <typename T>
static std::string to_string(const T & val) {
    std::stringstream ss;
    ss << val;
    return ss.str();
}

static std::vector<std::string> ctrlvec_load_prompt_file(std::string path, bool skip_empty_lines) {
    std::vector<std::string> output;
    std::ifstream file(path);
    if (!file.is_open()) {
        fprintf(stderr, "error: unable to open file: %s\n", path.c_str());
        exit(1);
    }
    std::string line;
    while (std::getline(file, line)) {
        bool is_skip = skip_empty_lines && line.empty();
        if (!is_skip) {
            string_process_escapes(line);
            output.push_back(line);
        }
    }
    file.close();
    return output;
}

//////////////////////////////////////////////////

static bool cb_eval(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * cb_data = (callback_data *) user_data;
    static const char * l_out_name = "l_out";
    const bool is_l_out = strncmp(t->name, l_out_name, strlen(l_out_name)) == 0;

    if (ask) {
        return is_l_out;
    }

    if (!is_l_out || t->ne[1] != cb_data->n_tokens) {
        return true;
    }

    // names are "l_out-<il>"; keep only the n_layers-1 layers of the capture window
    int il = -1;
    if (sscanf(t->name, "l_out-%d", &il) == 1 && (il < cb_data->il_lo || il >= cb_data->il_lo + cb_data->n_layers - 1)) {
        return true;
    }

    // save the tensor to current context
    cb_data->save_tensor_for_layer(t);
    return true;
}

// In-Context Vectors (Liu et al. 2023), paired case:
//   * d_i = h(y_i) - h(x_i), where h concatenates the last-token state of every layer (one row per pair)
//   * ICV = first principal direction of {d_i} over the *concatenated* (L x n_embd) space, unit norm overall
//     (maximiser of eq. 2 s.t. |h| = 1; uncentered, as in the proof of Lemma 1)
// The sign of a principal direction is arbitrary, so we orient it towards mean(d_i), i.e. towards y.
// Since m (number of pairs) is tiny compared to L*n_embd, we solve the m x m Gram problem instead.
static bool run_icv(train_context & ctx, const std::vector<double> & hnorm_sum, size_t hnorm_n) {
    const int L      = ctx.n_layers - 1;
    const int n_embd = ctx.n_embd;

    const size_t row_bytes = (size_t) n_embd * sizeof(float);
    const size_t m = ctx.v_diff_tmp[0].size() / row_bytes;
    if (m == 0) {
        fprintf(stderr, "%s: no differences collected\n", __func__);
        return false;
    }
    std::vector<const float *> d(L);
    for (int il = 0; il < L; il++) {
        if (ctx.v_diff_tmp[il].size() != m * row_bytes) {
            fprintf(stderr, "%s: inconsistent row count at layer %d\n", __func__, il);
            return false;
        }
        d[il] = (const float *) ctx.v_diff_tmp[il].data();
    }

    // Gram matrix G_ij = <d_i, d_j> over all layers (double accumulation)
    std::vector<double> G(m * m, 0.0);
    for (int il = 0; il < L; il++) {
        for (size_t i = 0; i < m; i++) {
            for (size_t j = 0; j <= i; j++) {
                const float * a = d[il] + i * n_embd;
                const float * b = d[il] + j * n_embd;
                double acc = 0.0;
                for (int c = 0; c < n_embd; c++) {
                    acc += (double) a[c] * b[c];
                }
                G[i * m + j] += acc;
                if (i != j) {
                    G[j * m + i] += acc;
                }
            }
        }
    }
    double trace = 0.0;
    for (size_t i = 0; i < m; i++) {
        trace += G[i * m + i];
    }
    if (!(trace > 0.0)) {
        fprintf(stderr, "%s: all differences are zero (are positive and negative prompts identical?)\n", __func__);
        return false;
    }

    // power iteration (deterministic, non-degenerate start)
    std::vector<double> u(m), w(m);
    for (size_t i = 0; i < m; i++) {
        u[i] = 1.0 + 0.01 * (double) ((i * 2654435761u) % 1000u) / 1000.0;
    }
    double eig = 0.0;
    for (int iter = 0; iter < 5000; iter++) {
        double nrm = 0.0;
        for (size_t i = 0; i < m; i++) {
            double s = 0.0;
            for (size_t j = 0; j < m; j++) {
                s += G[i * m + j] * u[j];
            }
            w[i] = s;
            nrm += s * s;
        }
        nrm = std::sqrt(nrm);
        if (nrm == 0.0) {
            break;
        }
        double delta = 0.0;
        for (size_t i = 0; i < m; i++) {
            const double ui = w[i] / nrm;
            delta += std::fabs(ui - u[i]);
            u[i] = ui;
        }
        const bool converged = std::fabs(nrm - eig) <= 1e-12 * nrm && delta < 1e-12;
        eig = nrm;
        if (converged) {
            break;
        }
    }

    // v = sum_i u_i d_i  (per layer segment), then global unit norm
    std::vector<std::vector<double>> v(L, std::vector<double>(n_embd, 0.0));
    double vnorm2 = 0.0, dot_mean = 0.0;
    for (int il = 0; il < L; il++) {
        for (int c = 0; c < n_embd; c++) {
            double s = 0.0, mean = 0.0;
            for (size_t i = 0; i < m; i++) {
                const double x = d[il][i * n_embd + c];
                s    += u[i] * x;
                mean += x;
            }
            mean /= (double) m;
            v[il][c] = s;
            vnorm2  += s * s;
            dot_mean += s * mean;
        }
    }
    const double vnorm = std::sqrt(vnorm2);
    if (!(vnorm > 0.0)) {
        fprintf(stderr, "%s: degenerate principal direction\n", __func__);
        return false;
    }
    const double sign = dot_mean < 0.0 ? -1.0 : 1.0;

    std::vector<double> ratios;
    printf("\n%s: %zu pair(s), top eigenvalue explains %.1f%% of the (uncentered) energy\n", __func__, m, 100.0 * eig / trace);
    if (m > 1 && eig / trace < 0.5) {
        printf("%s: warning: the pairs do not share one dominant direction, the vector may be weak\n", __func__);
    }
    printf("%s: layer   |segment|   mean|h|   |h|/|segment|\n", __func__);
    for (int il = 0; il < L; il++) {
        double s2 = 0.0;
        for (int c = 0; c < n_embd; c++) {
            const double x = sign * v[il][c] / vnorm;
            ggml_set_f32_1d(ctx.v_final[il], c, (float) x);
            s2 += x * x;
        }
        ggml_format_name(ctx.v_final[il], "direction.%zu", (size_t) il + 1);

        const double seg = std::sqrt(s2);
        if (hnorm_n > 0 && (int) hnorm_sum.size() == L) {
            const double hn = hnorm_sum[il] / (double) hnorm_n;
            printf("%s: %5d   %9.5f  %8.2f  %10.1f\n", __func__, il + 1, seg, hn, seg > 0 ? hn / seg : 0.0);
            if (seg > 0) {
                ratios.push_back(hn / seg);
            }
        }
    }
    if (!ratios.empty()) {
        std::sort(ratios.begin(), ratios.end());
        const double R = ratios[ratios.size() / 2];
        printf("%s: median |h|/|segment| = %.1f. With --control-vector-renorm, a scale of ~%.1f shifts the\n"
               "%s: median layer by ~10%% of its norm (rule of thumb: sweep %.1f .. %.1f)\n",
               __func__, R, 0.1 * R, __func__, 0.02 * R, 0.3 * R);
    }
    return true;
}

static bool get_hidden_layers(llama_context * ctx, std::vector<llama_token> & tokens) {
    llama_memory_clear(llama_get_memory(ctx), true);
    common_batch batch = common_batch_get_one(ctx, tokens);
    // ask for an output at every position: otherwise the graph is free to drop rows
    // before the last layer (and some models, e.g. gemma3n/gemma4 with shared-KV
    // layers, drop them partway through), so l_out would no longer have n_tokens rows
    for (size_t i = 0; i < tokens.size(); i++) {
        batch.set_output((int32_t) i, true);
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        fprintf(stderr, "%s : failed to eval\n", __func__);
        return false;
    }
    return true;
}

static void export_gguf(const std::vector<struct ggml_tensor *> & v_ctrl, const std::string fname, const std::string model_hint) {
    struct gguf_context * ctx = gguf_init_empty();

    const std::string arch = "controlvector";
    gguf_set_val_str(ctx, "general.architecture", arch.c_str());
    gguf_set_val_str(ctx, (arch + ".model_hint").c_str(), model_hint.c_str());
    gguf_set_val_i32(ctx, (arch + ".layer_count").c_str(), v_ctrl.size());

    for (size_t i = 0; i < v_ctrl.size(); ++i) {
        gguf_add_tensor(ctx, v_ctrl[i]);
        print_debug_tensor(v_ctrl[i]);
        printf("Added tensor: %s\n", v_ctrl[i]->name);
    }

    printf("%s: writing file...\n", __func__);
    gguf_write_to_file(ctx, fname.c_str(), false);
    printf("%s: wrote file '%s'\n", __func__, fname.c_str());
    gguf_free(ctx);
}

/**
 * Load prompt files and completion file.
 * Then format each pair of prompt + completion to make an entry.
 */
static int prepare_entries(common_params & params, train_context & ctx_train) {
    // load prompts
    std::vector<std::string> positive_prompts = ctrlvec_load_prompt_file(params.cvector_positive_file, true);
    std::vector<std::string> negative_prompts = ctrlvec_load_prompt_file(params.cvector_negative_file, true);
    if (!params.cvector_unpaired && positive_prompts.size() != negative_prompts.size()) {
        fprintf(stderr, "number of positive and negative prompts must be equal\n");
        return 1;
    }
    if (positive_prompts.empty() || negative_prompts.empty()) {
        fprintf(stderr, "must provide at least one prompt pair\n");
        return 1;
    }
    ctx_train.positive_entries = positive_prompts;
    ctx_train.negative_entries = negative_prompts;
    return 0;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;

    params.out_file = "control_vector.gguf";

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_CVECTOR_GENERATOR, print_usage)) {
        return 1;
    }

    if (params.n_pca_iterations % params.n_pca_batch != 0) {
        fprintf(stderr, "PCA iterations must by multiply of PCA batch size\n");
        return 1;
    }


    const bool use_icv = params.cvector_dimre_method == DIMRE_METHOD_ICV;

    if (params.cvector_unpaired && params.cvector_dimre_method != DIMRE_METHOD_MEAN) {
        // a single mean-difference row per layer: PCA is meaningless here
        fprintf(stderr, "--unpaired requires --method mean\n");
        return 1;
    }
    if (use_icv && !params.cvector_last_token) {
        fprintf(stderr, "--method icv requires --last-token (one last-token difference per pair)\n");
        return 1;
    }

    callback_data cb_data;
    cb_data.il_lo = use_icv ? 1 : 0;

    // pass the callback to the backend scheduler
    // it will be executed for each node during the graph computation
    params.cb_eval = cb_eval;
    params.cb_eval_user_data = &cb_data;
    params.warmup = false;

    llama_print_build_info(llama_version());
    llama_backend_init();
    llama_numa_init(params.numa);

    // load the model to get hparams
    auto llama_init = common_init_from_params(params);

    auto * model = llama_init->model();
    auto * ctx   = llama_init->context();

    // int n_ctx = llama_n_ctx(ctx);
    int n_layers = llama_model_n_layer(model);
    int n_embd = llama_model_n_embd(model);

    // get model hint param (a.k.a model arch name)
    char model_hint[128];
    llama_model_meta_val_str(model, "general.architecture", model_hint, 128);

    // init train_context
    train_context ctx_train(n_embd, n_layers);

    // load and prepare entries for training
    if (prepare_entries(params, ctx_train)) {
        return 1;
    }

    if (params.cvector_unpaired) {
        // direction[il] = mean_j h_il(y_j)[last] - mean_i h_il(x_i)[last]
        // (positive file = y / targets, negative file = x / sources)
        const llama_vocab * vocab = llama_model_get_vocab(model);
        const bool add_bos = llama_vocab_get_add_bos(vocab);
        std::vector<std::vector<float>> mean_pos(n_layers - 1, std::vector<float>(n_embd, 0.0f));
        std::vector<std::vector<float>> mean_neg(n_layers - 1, std::vector<float>(n_embd, 0.0f));

        auto accumulate = [&](const std::string & text, bool is_pos, std::vector<std::vector<float>> & acc, size_t count) -> bool {
            std::vector<llama_token> toks = common_tokenize(ctx, text, add_bos, true);
            cb_data.n_layers    = n_layers;
            cb_data.n_tokens    = toks.size();
            cb_data.is_eval_pos = is_pos;
            if (!get_hidden_layers(ctx, toks)) {
                return false;
            }
            const auto & v = is_pos ? cb_data.v_pos : cb_data.v_neg;
            GGML_ASSERT((int) v.size() == n_layers - 1);
            for (int il = 0; il < n_layers - 1; il++) {
                const float * row = (const float *) v[il]->data + (toks.size() - 1) * n_embd;
                for (int j = 0; j < n_embd; j++) {
                    acc[il][j] += row[j] / (float) count;
                }
            }
            cb_data.reset();
            return true;
        };

        for (const auto & s : ctx_train.positive_entries) {
            if (!accumulate(s, true,  mean_pos, ctx_train.positive_entries.size())) return 1;
        }
        for (const auto & s : ctx_train.negative_entries) {
            if (!accumulate(s, false, mean_neg, ctx_train.negative_entries.size())) return 1;
        }
        for (int il = 0; il < n_layers - 1; il++) {
            auto & d = ctx_train.v_diff_tmp[il];
            d.resize(n_embd * sizeof(float));
            float * p = (float *) d.data();
            for (int j = 0; j < n_embd; j++) {
                p[j] = mean_pos[il][j] - mean_neg[il][j];
            }
        }
    } else {

    // we have to pretokenize everything because otherwise we don't know how much overhead to allocate ctx_diffs_wrapped
    std::vector<tokenized_prompt> tokenized_prompts;
    size_t n_total_tokens = 0;
    for (size_t i = 0; i < ctx_train.positive_entries.size(); ++i) {
        tokenized_prompt t(ctx, ctx_train.positive_entries[i], ctx_train.negative_entries[i]);
        n_total_tokens += 2 * t.max_seq_len;
        tokenized_prompts.push_back(std::move(t));
    }

    std::cout << "n_total_tokens: " << n_total_tokens << std::endl;

    for(size_t i = 0; i < ctx_train.positive_entries.size(); ++i) {
        bool success = false;
        tokenized_prompt t = tokenized_prompts[i];
        cb_data.n_layers = n_layers;
        cb_data.n_tokens = t.max_seq_len;

        printf("Evaluating prompt[%d/%d]: \"%s\" - \"%s\" (%d tokens)\n",
            (int) i+1, (int) ctx_train.positive_entries.size(),
            tokens_to_str(ctx, t.tokens_pos.cbegin(), t.tokens_pos.cend()).c_str(),
            tokens_to_str(ctx, t.tokens_neg.cbegin(), t.tokens_neg.cend()).c_str(),
            (int) t.max_seq_len);

        cb_data.is_eval_pos = true;
        success = get_hidden_layers(ctx, t.tokens_pos);
        if (!success) break;

        cb_data.is_eval_pos = false;
        success = get_hidden_layers(ctx, t.tokens_neg);
        if (!success) break;

        // calculate diff: either all positions (zero rows removed) or last real token only
        auto v_diff_filtered = params.cvector_last_token
            ? cb_data.calc_diff_last(t.n_pos - 1, t.n_neg - 1)
            : cb_data.calc_diff();

        // save & concat the filtered v_diff to ctx_train
        ctx_train.concat_diff_tmp(v_diff_filtered);

        // reset for next iteration
        cb_data.reset();
    }

    } // !unpaired

    // done with the model, we can now free it to make gain some memory
    printf("Done evaluate prompts, unload model...\n");

    bool use_pca = params.cvector_dimre_method == DIMRE_METHOD_PCA;

    if (use_icv) {
        if (!run_icv(ctx_train, cb_data.hnorm_sum, cb_data.hnorm_n)) {
            return 1;
        }
    } else {
        // prepare ctx_train for PCA
        ctx_train.build_v_diff(use_pca);

        if (use_pca) {
            // run PCA
            PCA::pca_params pca_params;
            pca_params.n_threads    = params.cpuparams.n_threads;
            pca_params.n_batch      = params.n_pca_batch;
            pca_params.n_iterations = params.n_pca_iterations;
            PCA::run_pca(pca_params, ctx_train.v_diff, ctx_train.v_final);
        } else {
            // run mean
            mean::run(ctx_train.v_diff, ctx_train.v_final);
        }
    }

    // write output vectors to gguf
    export_gguf(ctx_train.v_final, params.out_file, model_hint);

    llama_backend_free();

    return 0;
}
