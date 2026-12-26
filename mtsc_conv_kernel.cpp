// Native C++20/OpenMP Multi-View Dilated Convolutional 4-Pooling + Competing-Kernel Hydra Dictionary
// Compiled with: g++ -O3 -march=native -fopenmp -shared -std=c++20 -Wall -Wextra -Werror mtsc_conv_kernel.cpp -o mtsc_conv_kernel.dll
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif

EXPORT void sample_conv_quantiles_cpp(
    const float* X, int32_t N, int32_t C, int32_t L,
    const float* kernels, int32_t K, int32_t klen,
    const int32_t* dilations, const int32_t* k_idx,
    const int32_t* ch_flat, const int32_t* ch_off,
    const int32_t* n_biases, const float* q_grid, const int32_t* b_off,
    int32_t M, float* biases_out
) {
    (void)K;
    #pragma omp parallel for schedule(dynamic, 16)
    for (int32_t m = 0; m < M; ++m) {
        const int32_t d = dilations[m];
        const int32_t ki = k_idx[m];
        const int32_t c0 = ch_off[m];
        const int32_t c1 = ch_off[m + 1];
        const int32_t b0 = b_off[m];
        const int32_t nb_m = n_biases[m];
        const int32_t span = (klen - 1) * d;
        const int32_t out_len = L - span;
        if (out_len <= 0) {
            for (int32_t bi = 0; bi < nb_m; ++bi) biases_out[b0 + bi] = 0.0f;
            continue;
        }
        const int32_t inst = m % N;
        const float* x_inst = X + static_cast<int64_t>(inst) * C * L;
        const float* ker = kernels + static_cast<int64_t>(ki) * klen;
        std::vector<float> buf(static_cast<size_t>(out_len), 0.0f);
        for (int32_t ci = c0; ci < c1; ++ci) {
            const float* xc = x_inst + static_cast<int64_t>(ch_flat[ci]) * L;
            for (int32_t p = 0; p < klen; ++p) {
                const float kp = ker[p];
                const int32_t off = p * d;
                for (int32_t t = 0; t < out_len; ++t) {
                    buf[static_cast<size_t>(t)] += kp * xc[t + off];
                }
            }
        }
        std::sort(buf.begin(), buf.end());
        for (int32_t bi = 0; bi < nb_m; ++bi) {
            const float qf = q_grid[b0 + bi];
            int32_t pos = static_cast<int32_t>(qf * static_cast<float>(out_len - 1));
            if (pos < 0) pos = 0;
            if (pos >= out_len) pos = out_len - 1;
            biases_out[b0 + bi] = buf[static_cast<size_t>(pos)];
        }
    }
}

EXPORT void transform_multirocket_cpp(
    const float* X, int32_t N, int32_t C, int32_t L,
    const float* kernels, int32_t K, int32_t klen,
    const int32_t* dilations, const int32_t* k_idx,
    const int32_t* ch_flat, const int32_t* ch_off,
    const float* biases, const int32_t* b_off,
    int32_t M, int32_t total_b, int32_t use_4pool,
    float* out
) {
    (void)K;
    const int64_t stride = use_4pool ? 4 : 1;
    const int64_t out_cols = static_cast<int64_t>(total_b) * stride;

    #pragma omp parallel
    {
        std::vector<float> conv;
        #pragma omp for schedule(dynamic, 1)
        for (int32_t i = 0; i < N; ++i) {
            const float* x_inst = X + static_cast<int64_t>(i) * C * L;
            float* out_row = out + static_cast<int64_t>(i) * out_cols;
            for (int32_t m = 0; m < M; ++m) {
                const int32_t d = dilations[m];
                const int32_t ki = k_idx[m];
                const int32_t c0 = ch_off[m];
                const int32_t c1 = ch_off[m + 1];
                const int32_t b0 = b_off[m];
                const int32_t b1 = b_off[m + 1];
                const int32_t span = (klen - 1) * d;
                const int32_t out_len = L - span;
                if (out_len <= 0) {
                    for (int32_t bi = b0; bi < b1; ++bi) {
                        const int64_t base = static_cast<int64_t>(bi) * stride;
                        out_row[base] = 0.0f;
                        if (use_4pool) {
                            out_row[base + 1] = 0.0f;
                            out_row[base + 2] = -1.0f;
                            out_row[base + 3] = 0.0f;
                        }
                    }
                    continue;
                }
                if (static_cast<int32_t>(conv.size()) < out_len) {
                    conv.resize(static_cast<size_t>(out_len));
                }
                std::fill(conv.begin(), conv.begin() + out_len, 0.0f);
                const float* ker = kernels + static_cast<int64_t>(ki) * klen;
                for (int32_t ci = c0; ci < c1; ++ci) {
                    const float* xc = x_inst + static_cast<int64_t>(ch_flat[ci]) * L;
                    for (int32_t p = 0; p < klen; ++p) {
                        const float kp = ker[p];
                        const int32_t off = p * d;
                        for (int32_t t = 0; t < out_len; ++t) {
                            conv[static_cast<size_t>(t)] += kp * xc[t + off];
                        }
                    }
                }
                const float inv_len = 1.0f / static_cast<float>(out_len);
                for (int32_t bi = b0; bi < b1; ++bi) {
                    const float thr = biases[bi];
                    int32_t cnt = 0;
                    float pos_sum = 0.0f;
                    float idx_sum = 0.0f;
                    int32_t cur_run = 0;
                    int32_t max_run = 0;
                    for (int32_t t = 0; t < out_len; ++t) {
                        const float v = conv[static_cast<size_t>(t)] - thr;
                        if (v > 0.0f) {
                            ++cnt;
                            if (use_4pool) {
                                pos_sum += v;
                                idx_sum += static_cast<float>(t);
                                ++cur_run;
                                if (cur_run > max_run) max_run = cur_run;
                            }
                        } else {
                            cur_run = 0;
                        }
                    }
                    const int64_t base = static_cast<int64_t>(bi) * stride;
                    out_row[base] = static_cast<float>(cnt) * inv_len;
                    if (use_4pool) {
                        if (cnt > 0) {
                            const float inv_c = 1.0f / static_cast<float>(cnt);
                            out_row[base + 1] = pos_sum * inv_c;
                            out_row[base + 2] = (idx_sum * inv_c) * inv_len;
                        } else {
                            out_row[base + 1] = 0.0f;
                            out_row[base + 2] = -1.0f;
                        }
                        out_row[base + 3] = static_cast<float>(max_run) * inv_len;
                    }
                }
            }
        }
    }
}

// Competing-Kernel Dictionary Transform (Hydra-style):
// For each group g in [0..G-1] with dilation d and K_g competing kernels (each length klen, channel subset),
// at every time step t find argmax_k and argmin_k, accumulating hard count + soft max-response!
EXPORT void transform_hydra_cpp(
    const float* X, int32_t N, int32_t C, int32_t L,
    const float* weights,    // (G * K_g * klen) zero-mean unit-norm random kernels
    const int32_t* dilations,// (G,)
    const int32_t* ch_flat,  // channel subsets per group
    const int32_t* ch_off,   // (G + 1,)
    int32_t G, int32_t K_g, int32_t klen,
    float* out               // (N, G * K_g * 2): [soft_max_sum, hard_min_count]
) {
    const int64_t out_cols = static_cast<int64_t>(G) * K_g * 2;
    #pragma omp parallel
    {
        std::vector<float> resp;
        std::vector<float> best_max_val;
        std::vector<int32_t> best_max_k;
        std::vector<float> best_min_val;
        std::vector<int32_t> best_min_k;

        #pragma omp for schedule(dynamic, 1)
        for (int32_t i = 0; i < N; ++i) {
            const float* x_inst = X + static_cast<int64_t>(i) * C * L;
            float* out_row = out + static_cast<int64_t>(i) * out_cols;
            for (int64_t j = 0; j < out_cols; ++j) out_row[j] = 0.0f;

            for (int32_t g = 0; g < G; ++g) {
                const int32_t d = dilations[g];
                const int32_t c0 = ch_off[g];
                const int32_t c1 = ch_off[g + 1];
                const int32_t span = (klen - 1) * d;
                const int32_t out_len = L - span;
                if (out_len <= 0) continue;

                if (static_cast<int32_t>(resp.size()) < out_len) {
                    resp.resize(static_cast<size_t>(out_len));
                    best_max_val.resize(static_cast<size_t>(out_len));
                    best_max_k.resize(static_cast<size_t>(out_len));
                    best_min_val.resize(static_cast<size_t>(out_len));
                    best_min_k.resize(static_cast<size_t>(out_len));
                }

                for (int32_t k = 0; k < K_g; ++k) {
                    std::fill(resp.begin(), resp.begin() + out_len, 0.0f);
                    const float* wk = weights + static_cast<int64_t>(g * K_g + k) * klen;
                    for (int32_t ci = c0; ci < c1; ++ci) {
                        const float* xc = x_inst + static_cast<int64_t>(ch_flat[ci]) * L;
                        for (int32_t p = 0; p < klen; ++p) {
                            const float wp = wk[p];
                            const int32_t off = p * d;
                            for (int32_t t = 0; t < out_len; ++t) {
                                resp[static_cast<size_t>(t)] += wp * xc[t + off];
                            }
                        }
                    }
                    if (k == 0) {
                        for (int32_t t = 0; t < out_len; ++t) {
                            const float v = resp[static_cast<size_t>(t)];
                            best_max_val[static_cast<size_t>(t)] = v;
                            best_max_k[static_cast<size_t>(t)] = 0;
                            best_min_val[static_cast<size_t>(t)] = v;
                            best_min_k[static_cast<size_t>(t)] = 0;
                        }
                    } else {
                        for (int32_t t = 0; t < out_len; ++t) {
                            const float v = resp[static_cast<size_t>(t)];
                            if (v > best_max_val[static_cast<size_t>(t)]) {
                                best_max_val[static_cast<size_t>(t)] = v;
                                best_max_k[static_cast<size_t>(t)] = k;
                            }
                            if (v < best_min_val[static_cast<size_t>(t)]) {
                                best_min_val[static_cast<size_t>(t)] = v;
                                best_min_k[static_cast<size_t>(t)] = k;
                            }
                        }
                    }
                }
                const float inv_len = 1.0f / static_cast<float>(out_len);
                float* g_out = out_row + static_cast<int64_t>(g) * K_g * 2;
                for (int32_t t = 0; t < out_len; ++t) {
                    const int32_t kmx = best_max_k[static_cast<size_t>(t)];
                    const int32_t kmn = best_min_k[static_cast<size_t>(t)];
                    const float vmx = best_max_val[static_cast<size_t>(t)];
                    g_out[kmx * 2] += (vmx > 0.0f ? vmx : 0.0f) * inv_len;
                    g_out[kmn * 2 + 1] += inv_len;
                }
                // Sqrt-stabilize dictionary counts (Hellinger / Bhattacharyya kernel geometry)
                for (int32_t j = 0; j < K_g * 2; ++j) {
                    g_out[j] = std::sqrt(g_out[j] > 0.0f ? g_out[j] : 0.0f);
                }
            }
        }
    }
}
