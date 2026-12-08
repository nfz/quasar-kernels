// =============================================================================
// r9700_pd_ple_l1.hip — R9700 (gfx1201, WGP-Mode) Full-40L PD Disaggregation
// Layer-0 Embedding Expansion + Layer-1 PLE Prep & Epilogue Kernels
//
// Audited strictly offline for gfx1201 (-mno-cumode WGP mode):
//   - scratch == 0 B
//   - vgpr    <= 128
//   - wgp_mode == 1
//   - global_inv == 0 (local-only sync_wg() fences!)
//
// Kernels:
//   1. pd_embd_expand_bf16_v24             : embd_bf16[M, 2048] -> R_bf16[M, 4, 2048]
//                                            (exact bit-for-bit match to pf_embd_init_hc)
//   2. pd_ple_i8_to_dualiu4_v24            : CPU PR23 ple_i8[M, 2048] + ple_s[M, 16] ->
//                                            x_hi[M, 1024] + x_lo[M, 1024] + x_s_T[16, M_pad]
//                                            for 112-TOPS W4A8 gemm_dense_w4a8_dualiu4_g128_sb_v22
//   3. pd_ple_gate_stats_v24               : Layer-1 PLE Gate + Conv-RMS Stats -> gate_rs[M, 4, 2]
//                                            (exact match to pf7_ple_gate_stats_prefill)
//   4. pd_ple_short_conv_add_v24           : Layer-1 PLE Dilated short_conv(k=4, d=3) + SiLU +
//                                            gate*v + R_in -> R_out + inline 9-slot ple_hist
//                                            (exact match to pf7_ple_short_conv_add_prefill)
//   5. pd_hc_down_act_g128_v24             : G128-Quantized HC Down + SiLU + Inject (BM=32, 640t)
//   6. pd_hc_up_fwht_quant_g128_v24        : G128-Quantized HC Up + Mix + FWHT-128 + Quant (+flags&32 FP8!)
//   7. pd_hc_norm_bf16_i8_v24              : Race-Free Vectorized HC Norm BF16 -> INT8
//   8. pd_hc_moe_combine_norm_bf16_v24     : Race-Free Fused MoE Combine + BF16 R Update + Next HC Norm
//   9. pd_ple_i8_to_fp8_v24                : CPU PR23 ple_i8[M, 2048] + ple_s[M, 16] ->
//                                            FP8 x_fp8[M, 2048] + x_s_T[16, M_pad]
//  10. dequant_w4_g128_to_fp8_row_v24      : On-GPU W4+sW_g128 -> Pre-Scaled FP8 W + sW_row
//  11. gemm_dense_fp8_g128a_128x256_k64db_v24 : Telescoping-Ratio G128-A x FP8-W Dense GEMM (128x256 k64db)
//  12. moe_gu_bm64_w4a8_v24                : 1-Barrier/k64 Temporal-MALL W4A8 MoE GU (BM=64, 512t)
//  13. moe_dn_bm64_v24                     : Temporal-MALL v4u W4A8 MoE Down (BM=64, 256t)
//  14. pd_hc_down_act_g128_fast_v24        : High-Occupancy 2x-WG/WGP G128 HC Down (BM=64, BN=128, 512t)
//  15. moe_gu_bm128_w4a8_v24               : 1-Barrier/k64 Double-Buf BM=128 W4A8 MoE GU (512t, 36.5 KiB LDS)
//  16. moe_dn_bm128_v24                    : 1-Barrier/k64 Double-Buf BM=128 W4A8 MoE Down (512t, 25.25 KiB LDS)
//  17. gemm_w8a8_g128_128x256_k64db_v24    : Double-Buf 128x256 k64db INT8 W8A8 G128 GEMM (512t, 49 KiB LDS)
//  18. gemm_f16_f32_128x64_v24             : Double-Buf 128x64 k32db FP16->FP32 GEMM (256t, 24 KiB LDS)
// =============================================================================
#ifndef R9700_V22_COMMON_HIPH
#include "common.hiph"
#endif

#define WG128 __attribute__((amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(12, 16)))

// =============================================================================
// 1) Compact Embedding Expansion: embd_bf16[M, 2048] -> R_bf16[M, 4, 2048]
//    Cuts TB5 H2D payload by 3x (6.03 KB/tok vs 18.03 KB/tok)!
//    Grid: (M, 1, 1), Local: (256, 1, 1) -> 128-bit v4u coalesced loads/stores
// =============================================================================
#ifdef KERN_pd_embd_expand_bf16_v24
GLOBAL WG256
void pd_embd_expand_bf16_v24(const u16* __restrict__ embd_bf16,
                             u16* __restrict__ R_bf16,
                             int M) {
  const int m = GX;
  const int tid = TID;
  if (m >= M) return;
  const int d0 = tid * 8;
  const v4u v = *(const v4u*)(embd_bf16 + (long)m * 2048 + d0);
  u16* r_base = R_bf16 + (long)m * 8192 + d0;
  *(v4u*)(r_base + 0 * 2048) = v;
  *(v4u*)(r_base + 1 * 2048) = v;
  *(v4u*)(r_base + 2 * 2048) = v;
  *(v4u*)(r_base + 3 * 2048) = v;
}
#endif

// =============================================================================
// 2) Layer-1 PLE INT8 -> Dual-IU4 (A_hi, A_lo, sA_T) Converter for W4A8 Dense GEMM
//    Exact identity for every signed i8 q in [-128..127]:
//      q == 16 * s4(q >> 4) + u4(q & 0xF)
//    Grid: (M, 1, 1), Local: (256, 1, 1) -> each thread packs 8 contiguous i8s
// =============================================================================
#ifdef KERN_pd_ple_i8_to_dualiu4_v24
GLOBAL WG256
void pd_ple_i8_to_dualiu4_v24(const i8* __restrict__ ple_i8,
                              const half* __restrict__ ple_s,
                              u8* __restrict__ x_hi,
                              u8* __restrict__ x_lo,
                              half* __restrict__ x_s_T,
                              int M, int M_pad) {
  const int m = GX;
  const int tid = TID;
  if (m >= M) return;

  const int d0 = tid * 8;
  const v2u raw = *(const v2u*)(ple_i8 + (long)m * 2048 + d0);
  i8 q[8];
  q[0] = (i8)(raw[0] & 0xFFu);
  q[1] = (i8)((raw[0] >> 8) & 0xFFu);
  q[2] = (i8)((raw[0] >> 16) & 0xFFu);
  q[3] = (i8)((raw[0] >> 24) & 0xFFu);
  q[4] = (i8)(raw[1] & 0xFFu);
  q[5] = (i8)((raw[1] >> 8) & 0xFFu);
  q[6] = (i8)((raw[1] >> 16) & 0xFFu);
  q[7] = (i8)((raw[1] >> 24) & 0xFFu);

  u32 hi_pk = 0u, lo_pk = 0u;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    u32 hb = (u32)(((q[2 * i] >> 4) & 0xF) | (((q[2 * i + 1] >> 4) & 0xF) << 4));
    u32 lb = (u32)((q[2 * i] & 0xF) | ((q[2 * i + 1] & 0xF) << 4));
    hi_pk |= (hb << (i * 8));
    lo_pk |= (lb << (i * 8));
  }
  *(u32*)(x_hi + (long)m * 1024 + tid * 4) = hi_pk;
  *(u32*)(x_lo + (long)m * 1024 + tid * 4) = lo_pk;

  if (tid < 16) {
    x_s_T[(long)tid * M_pad + m] = ple_s[(long)m * 16 + tid];
  }
}
#endif

// =============================================================================
// 3) Layer-1 PLE Pass 1: Parallel Gate + Conv-RMS Stats -> gate_rs[M, 4, 2]
//    Exact mirror of Metal pf7_ple_gate_stats_prefill (ple_hc_head_prefill.metal)
//    Grid: (M, 4, 1), Local: (256, 1, 1)
// =============================================================================
#ifdef KERN_pd_ple_gate_stats_v24
GLOBAL WG256
void pd_ple_gate_stats_v24(const half* __restrict__ ple_kv,
                           const u16* __restrict__ R_in,
                           const float* __restrict__ nk,
                           const float* __restrict__ nq,
                           float* __restrict__ gate_rs,
                           int M) {
  LDS float s_red[4][8];
  const int t = GX;
  const int c = GY;
  const int tid = TID;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  if (t >= M || c >= 4) return;

  const int d0 = tid * 8;
  const int ch0 = c * 2048 + d0;
  const half* k_row = ple_kv + (long)t * 10240 + (long)c * 2048 + d0;
  const half* v_row = ple_kv + (long)t * 10240 + 8192 + d0;
  const u16*  q_row = R_in + ((long)t * 4 + c) * 2048 + d0;

  const v8h kv8 = *(const v8h*)k_row;
  const v8h vv8 = *(const v8h*)v_row;
  const v4u qv4 = *(const v4u*)q_row;
  const v4f nk0 = *(const v4f*)(nk + ch0 + 0);
  const v4f nk1 = *(const v4f*)(nk + ch0 + 4);
  const v4f nq0 = *(const v4f*)(nq + ch0 + 0);
  const v4f nq1 = *(const v4f*)(nq + ch0 + 4);

  float sk = 0.0f, sq = 0.0f, kq = 0.0f, sv = 0.0f;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float k0 = (float)kv8[2 * j + 0];
    const float k1 = (float)kv8[2 * j + 1];
    const float v0 = (float)vv8[2 * j + 0];
    const float v1 = (float)vv8[2 * j + 1];
    const float q0 = bf16_to_f32((u16)(qv4[j] & 0xFFFFu));
    const float q1 = bf16_to_f32((u16)(qv4[j] >> 16));
    const float wnk0 = (j < 2) ? nk0[2 * j + 0] : nk1[2 * (j - 2) + 0];
    const float wnk1 = (j < 2) ? nk0[2 * j + 1] : nk1[2 * (j - 2) + 1];
    const float wnq0 = (j < 2) ? nq0[2 * j + 0] : nq1[2 * (j - 2) + 0];
    const float wnq1 = (j < 2) ? nq0[2 * j + 1] : nq1[2 * (j - 2) + 1];
    sk = __builtin_fmaf(k0, k0, __builtin_fmaf(k1, k1, sk));
    sq = __builtin_fmaf(q0, q0, __builtin_fmaf(q1, q1, sq));
    kq = __builtin_fmaf(k0 * wnk0, q0 * wnq0, __builtin_fmaf(k1 * wnk1, q1 * wnq1, kq));
    sv = __builtin_fmaf(v0, v0, __builtin_fmaf(v1, v1, sv));
  }

  sk = wave_sum(sk, lane);
  sq = wave_sum(sq, lane);
  kq = wave_sum(kq, lane);
  sv = wave_sum(sv, lane);
  if (lane == 0) {
    s_red[0][wave] = sk;
    s_red[1][wave] = sq;
    s_red[2][wave] = kq;
    s_red[3][wave] = sv;
  }
  sync_wg();

  if (wave == 0) {
    float t_sk = wave_sum((lane < 8) ? s_red[0][lane] : 0.0f, lane);
    float t_sq = wave_sum((lane < 8) ? s_red[1][lane] : 0.0f, lane);
    float t_kq = wave_sum((lane < 8) ? s_red[2][lane] : 0.0f, lane);
    float t_sv = wave_sum((lane < 8) ? s_red[3][lane] : 0.0f, lane);
    if (lane == 0) {
      // 0.02209708691207961f == 1.0f / sqrt(2048.0f)
      const float score = t_kq * __builtin_amdgcn_rsqf(t_sk * (1.0f / 2048.0f) + 1.0e-6f)
                               * __builtin_amdgcn_rsqf(t_sq * (1.0f / 2048.0f) + 1.0e-6f)
                               * 0.02209708691207961f;
      const float sgn = (score > 0.0f) ? 1.0f : ((score < 0.0f) ? -1.0f : 0.0f);
      const float mag = __builtin_fmaxf(__builtin_fabsf(score), 1.0e-6f);
      const float sqrt_mag = mag * __builtin_amdgcn_rsqf(mag);
      const float gate = fast_sig(sgn * sqrt_mag);
      const float rs_cnv = __builtin_amdgcn_rsqf(t_sv * (gate * gate * (1.0f / 2048.0f)) + 1.0e-6f);
      const long out_ix = ((long)t * 4 + c) * 2;
      gate_rs[out_ix + 0] = gate;
      gate_rs[out_ix + 1] = rs_cnv;
    }
  }
}
#endif

// =============================================================================
// 4) Layer-1 PLE Pass 2: LDS-Tiled Dilated short_conv(k=4, d=3) + SiLU +
//    gate*v + R_in -> R_out (in-place) + inline 9-slot ple_hist_out commit!
//    Exact mirror of Metal pf7_ple_short_conv_add_prefill (ple_hc_head_prefill.metal)
//    Grid: (16, (M + 31) / 32, 1), Local: (128, 1, 1)
//      4 waves = 4 HC streams (c=0..3), 32 lanes = 128 dims (4 dims/lane)!
//      LDS = 41 * 128 * 2 B = 10,496 B (10.25 KiB -> full occupancy!)
// =============================================================================
#ifdef KERN_pd_ple_short_conv_add_v24
GLOBAL WG128
void pd_ple_short_conv_add_v24(const half* __restrict__ ple_kv,
                               u16* __restrict__ R,
                               const float* __restrict__ nc,
                               const float* __restrict__ cw,
                               const float* __restrict__ gate_rs,
                               const float* __restrict__ ple_hist_in,
                               float* __restrict__ ple_hist_out,
                               int M, int reset) {
  LDS half v_sh[41 * 128];
  const int blk = GX;
  const int t0 = GY * 32;
  const int tid = TID;
  const int c = tid >> 5;     // wave 0..3 == stream 0..3
  const int lane = tid & 31;
  if (blk >= 16 || t0 >= M) return;

  const int d = blk * 128 + lane * 4;
  const int ch = c * 2048 + d;
  const int lane4 = lane * 4;

  // Cooperative load of 41 rows x 32 v4h (= 1312 v4h / 128t = 10..11 loads/thread)
  #pragma nounroll
  for (int idx = tid; idx < 41 * 32; idx += 128) {
    const int r = idx >> 5;
    const int q4 = idx & 31;
    const int tok = t0 - 9 + r;
    v4h vh = {};
    if (tok >= 0 && tok < M) {
      const half* vp = ple_kv + (long)tok * 10240 + 8192;
      vh = *(const v4h*)(vp + blk * 128 + q4 * 4);
    }
    *(v4h*)(v_sh + r * 128 + q4 * 4) = vh;
  }
  sync_wg();

  // Load nc4 and 4 dilated conv tap weights ONCE per 32-token tile!
  const v4f nc4 = *(const v4f*)(nc + ch);
  const v4f cw0 = *(const v4f*)(cw + (ch + 0) * 4);
  const v4f cw1 = *(const v4f*)(cw + (ch + 1) * 4);
  const v4f cw2 = *(const v4f*)(cw + (ch + 2) * 4);
  const v4f cw3 = *(const v4f*)(cw + (ch + 3) * 4);
  const v4f w0 = {cw0[0], cw1[0], cw2[0], cw3[0]};
  const v4f w1 = {cw0[1], cw1[1], cw2[1], cw3[1]};
  const v4f w2 = {cw0[2], cw1[2], cw2[2], cw3[2]};
  const v4f w3 = {cw0[3], cw1[3], cw2[3], cw3[3]};

  const int t_lim = (M - t0 < 32) ? (M - t0) : 32;

  #pragma nounroll
  for (int lt = 0; lt < t_lim; ++lt) {
    const int t = t0 + lt;
    const long gr_ix0 = ((long)t * 4 + c) * 2;
    const float g0 = gate_rs[gr_ix0 + 0];
    const float rs0 = gate_rs[gr_ix0 + 1];
    const v4h vh0 = *(const v4h*)(v_sh + (lt + 9) * 128 + lane4);
    const v4f v0 = {(float)vh0[0], (float)vh0[1], (float)vh0[2], (float)vh0[3]};
    const v4f gated = v0 * g0;
    const v4f n0 = gated * (rs0 * nc4);

    v4f n3, n6, n9;
    if (t >= 3) {
      const long ix = ((long)(t - 3) * 4 + c) * 2;
      const float s = gate_rs[ix + 0] * gate_rs[ix + 1];
      const v4h vh = *(const v4h*)(v_sh + (lt + 6) * 128 + lane4);
      const v4f vf = {(float)vh[0], (float)vh[1], (float)vh[2], (float)vh[3]};
      n3 = vf * (s * nc4);
    } else if (reset) {
      n3 = (v4f){0.0f, 0.0f, 0.0f, 0.0f};
    } else {
      n3 = *(const v4f*)(ple_hist_in + (long)(t + 6) * 8192 + ch);
    }

    if (t >= 6) {
      const long ix = ((long)(t - 6) * 4 + c) * 2;
      const float s = gate_rs[ix + 0] * gate_rs[ix + 1];
      const v4h vh = *(const v4h*)(v_sh + (lt + 3) * 128 + lane4);
      const v4f vf = {(float)vh[0], (float)vh[1], (float)vh[2], (float)vh[3]};
      n6 = vf * (s * nc4);
    } else if (reset) {
      n6 = (v4f){0.0f, 0.0f, 0.0f, 0.0f};
    } else {
      n6 = *(const v4f*)(ple_hist_in + (long)(t + 3) * 8192 + ch);
    }

    if (t >= 9) {
      const long ix = ((long)(t - 9) * 4 + c) * 2;
      const float s = gate_rs[ix + 0] * gate_rs[ix + 1];
      const v4h vh = *(const v4h*)(v_sh + lt * 128 + lane4);
      const v4f vf = {(float)vh[0], (float)vh[1], (float)vh[2], (float)vh[3]};
      n9 = vf * (s * nc4);
    } else if (reset) {
      n9 = (v4f){0.0f, 0.0f, 0.0f, 0.0f};
    } else {
      n9 = *(const v4f*)(ple_hist_in + (long)t * 8192 + ch);
    }

    v4f acc;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc[i] = __builtin_fmaf(w0[i], n9[i],
               __builtin_fmaf(w1[i], n6[i],
               __builtin_fmaf(w2[i], n3[i], w3[i] * n0[i])));
    }

    const long r_off = ((long)t * 4 + c) * 2048 + d;
    const v2u r_in = *(const v2u*)(R + r_off);
    float r_f[4];
    r_f[0] = bf16_to_f32((u16)(r_in[0] & 0xFFFFu)) + gated[0] + fast_silu(acc[0]);
    r_f[1] = bf16_to_f32((u16)(r_in[0] >> 16))     + gated[1] + fast_silu(acc[1]);
    r_f[2] = bf16_to_f32((u16)(r_in[1] & 0xFFFFu)) + gated[2] + fast_silu(acc[2]);
    r_f[3] = bf16_to_f32((u16)(r_in[1] >> 16))     + gated[3] + fast_silu(acc[3]);

    v2u r_out;
    r_out[0] = (u32)f32_to_bf16_rne(r_f[0]) | ((u32)f32_to_bf16_rne(r_f[1]) << 16);
    r_out[1] = (u32)f32_to_bf16_rne(r_f[2]) | ((u32)f32_to_bf16_rne(r_f[3]) << 16);
    *(v2u*)(R + r_off) = r_out;

    // Inline 9-slot ple_hist_out commit for final tail tokens (t >= M - 9)
    const int slot = t - M + 9;
    if (slot >= 0 && slot < 9) {
      *(v4f*)(ple_hist_out + (long)slot * 8192 + ch) = n0;
    }
  }

  // If M < 9, shift surviving old history slots (or zero on reset) in TG (t0 == 0)
  if (t0 == 0 && M < 9) {
    const int keep = 9 - M;
    for (int s = 0; s < keep; ++s) {
      v4f hv = reset ? (v4f){0.0f, 0.0f, 0.0f, 0.0f}
                     : *(const v4f*)(ple_hist_in + (long)(s + M) * 8192 + ch);
      *(v4f*)(ple_hist_out + (long)s * 8192 + ch) = hv;
    }
  }
}
#endif

// =============================================================================
// 5) G128-Quantized HC Down + SiLU + Inject (Exact Parity to M5 pf_hc_down_fused_silu!)
//    Quantizes lo_i8[M, 256] in TWO independent G128 groups -> ls2[M, 2],
//    eliminating cross-half outlier crushing across all 80 HC sites (L0..L39)!
//    Grid: ((M + 31) / 32, 1, 1), Local: (640, 1, 1) -> 45.75 KiB LDS, 0 global_inv!
// =============================================================================
#ifdef KERN_pd_hc_down_act_g128_v24
GLOBAL __attribute__((amdgpu_flat_work_group_size(640, 640), amdgpu_waves_per_eu(12, 16)))
void pd_hc_down_act_g128_v24(const i8* __restrict__ xn_i8, const float* __restrict__ xs,
                             const i8* __restrict__ w_di, const float* __restrict__ s_di,
                             i8* __restrict__ lo_i8, float* __restrict__ ls2, float* __restrict__ inj,
                             int M, int write_inj) {
  union HcDownLds {
    struct {
      v4u sa[2][32 * 4];
      v4u sb[2][320 * 4];
    } gemm;
    float s_lo[32 * 256];
  };
  LDS HcDownLds lds;
  LDS float s_xs[32 * 4];
  LDS float s_sw[320];

  const int tid = TID, wave = tid >> 5, lane = tid & 31, col = lane & 15, hi = lane >> 4;
  const int m0 = GX * 32;
  const int wm = (wave >= 10) ? 16 : 0;
  const int wn = (wave >= 10 ? (wave - 10) : wave) * 32;

  if (tid < 128) {
    int r = tid >> 2, c = tid & 3;
    s_xs[tid] = (m0 + r < M) ? xs[(m0 + r) * 4 + c] : 0.0f;
  }
  if (tid < 320) s_sw[tid] = s_di[tid] * 0.25f;

  const int ra = tid >> 2, ca = tid & 3;
  const int a_swz = ra * 4 + (ca ^ ((ra >> 1) & 3));
  const bool a_valid = (tid < 128) && (m0 + ra < M);
  const u64 a_row_off = (u64)(m0 + ra) * 8192ull + (u64)(ca * 16);

  const int rb0 = tid >> 2, cb0 = tid & 3;
  const int rb1 = (tid + 640) >> 2, cb1 = (tid + 640) & 3;
  const int b_swz0 = rb0 * 4 + (cb0 ^ ((rb0 >> 1) & 3));
  const int b_swz1 = rb1 * 4 + (cb1 ^ ((rb1 >> 1) & 3));
  const u32 b_off0 = (u32)(rb0 * 8192 + cb0 * 16);
  const u32 b_off1 = (u32)(rb1 * 8192 + cb1 * 16);

  const int rm = wm + col, rn0 = wn + col, rn1 = wn + 16 + col;
  const int a_rm_sw = (rm >> 1) & 3, b_rn0_sw = (rn0 >> 1) & 3, b_rn1_sw = (rn1 >> 1) & 3;

  v8f acc_f[2] = {};

  #pragma nounroll
  for (int c = 0; c < 4; ++c) {
    const u32 k_base = (u32)(c * 2048);
    if (tid < 128) lds.gemm.sa[0][a_swz] = a_valid ? *(const v4u*)(xn_i8 + a_row_off + (u64)k_base) : (v4u){0u,0u,0u,0u};
    lds.gemm.sb[0][b_swz0] = *(const v4u*)(w_di + (u64)(b_off0 + k_base));
    lds.gemm.sb[0][b_swz1] = *(const v4u*)(w_di + (u64)(b_off1 + k_base));
    lds_sync_wg();

    v8i acc_i[2] = {};
    #pragma nounroll
    for (int k64 = 0; k64 < 32; ++k64) {
      const int slot = k64 & 1, nxt = slot ^ 1;
      if (k64 + 1 < 32) {
        const u32 ko = k_base + (u32)((k64 + 1) * 64);
        if (tid < 128) lds.gemm.sa[nxt][a_swz] = a_valid ? *(const v4u*)(xn_i8 + a_row_off + (u64)ko) : (v4u){0u,0u,0u,0u};
        lds.gemm.sb[nxt][b_swz0] = *(const v4u*)(w_di + (u64)(b_off0 + ko));
        lds.gemm.sb[nxt][b_swz1] = *(const v4u*)(w_di + (u64)(b_off1 + ko));
      }
      const v2i* sa_v2 = (const v2i*)lds.gemm.sa[slot];
      const v2i* sb_v2 = (const v2i*)lds.gemm.sb[slot];
      #pragma unroll
      for (int s = 0; s < 4; ++s) {
        const v2i a  = sa_v2[(rm  * 4 + (s ^ a_rm_sw))  * 2 + hi];
        const v2i b0 = sb_v2[(rn0 * 4 + (s ^ b_rn0_sw)) * 2 + hi];
        const v2i b1 = sb_v2[(rn1 * 4 + (s ^ b_rn1_sw)) * 2 + hi];
        acc_i[0] = wmma_iu8(a, b0, acc_i[0]);
        acc_i[1] = wmma_iu8(a, b1, acc_i[1]);
      }
      lds_sync_wg();
    }
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
      const float sx = s_xs[(wm + hi * 8 + g) * 4 + c];
      acc_f[0][g] = __builtin_fmaf((float)acc_i[0][g], sx, acc_f[0][g]);
      acc_f[1][g] = __builtin_fmaf((float)acc_i[1][g], sx, acc_f[1][g]);
    }
  }

  if (write_inj && wn == 256 && col < 4) {
    const float sw = s_sw[256 + col];
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
      int m = m0 + wm + hi * 8 + g;
      if (m < M) inj[m * 4 + col] = acc_f[0][g] * sw;
    }
  }

  if (wn < 256) {
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int n = wn + j * 16 + col;
      const float sw = s_sw[n];
      #pragma unroll
      for (int g = 0; g < 8; ++g) {
        int r_sub = wm + hi * 8 + g;
        lds.s_lo[r_sub * 256 + n] = fast_silu(acc_f[j][g] * sw);
      }
    }
  }
  lds_sync_wg();

  // G128 Quant: lanes 0..15 own cols 0..127 (grp 0), lanes 16..31 own cols 128..255 (grp 1)!
  const int grp2 = lane >> 4;
  #pragma nounroll
  for (int r_sub = wave; r_sub < 32; r_sub += 20) {
    const int m = m0 + r_sub;
    if (m < M) {
      const float* rp = lds.s_lo + r_sub * 256 + lane * 8;
      v4f v0 = *(const v4f*)(rp + 0);
      v4f v1 = *(const v4f*)(rp + 4);
      float mx = __builtin_fmaxf(
          __builtin_fmaxf(__builtin_fmaxf(__builtin_fabsf(v0[0]), __builtin_fabsf(v0[1])),
                          __builtin_fmaxf(__builtin_fabsf(v0[2]), __builtin_fabsf(v0[3]))),
          __builtin_fmaxf(__builtin_fmaxf(__builtin_fabsf(v1[0]), __builtin_fabsf(v1[1])),
                          __builtin_fmaxf(__builtin_fabsf(v1[2]), __builtin_fabsf(v1[3]))));
      #pragma unroll
      for (int s = 8; s > 0; s >>= 1) mx = __builtin_fmaxf(mx, bperm_f32(mx, lane ^ s));
      if ((lane & 15) == 0) ls2[(long)m * 2 + grp2] = mx > 0.0f ? (mx * (1.0f / 127.0f)) : 1.0f;
      float inv = mx > 0.0f ? (127.0f / mx) : 0.0f;
      u32 p0 = ((u32)(u8)quant_s8(v0[0]*inv))       | ((u32)(u8)quant_s8(v0[1]*inv) << 8) |
               ((u32)(u8)quant_s8(v0[2]*inv) << 16) | ((u32)(u8)quant_s8(v0[3]*inv) << 24);
      u32 p1 = ((u32)(u8)quant_s8(v1[0]*inv))       | ((u32)(u8)quant_s8(v1[1]*inv) << 8) |
               ((u32)(u8)quant_s8(v1[2]*inv) << 16) | ((u32)(u8)quant_s8(v1[3]*inv) << 24);
      *(v2u*)(lo_i8 + (long)m * 256 + lane * 8) = (v2u){p0, p1};
    }
  }
}
#endif

// =============================================================================
// 6) G128-Quantized Coalesced BM=64 HC Up + 4-Stream Mix + FWHT-128 + Quant (+ flags&32 EMIT_FP8!)
//    Exact G128 scale match to M5 pf_hc_up_fused_impl (ls2[M, 2]) at ZERO speed loss!
//    Grid: (16, (M + 63) / 64, 1), Local: (512, 1, 1) -> 41.5 KiB LDS, 0 global_inv!
// =============================================================================
#ifdef KERN_pd_hc_up_fwht_quant_g128_v24
GLOBAL WG512
void pd_hc_up_fwht_quant_g128_v24(const i8* __restrict__ lo_i8, const float* __restrict__ ls2,
                                  const i8* __restrict__ w_up, const float* __restrict__ s_up,
                                  const i8* __restrict__ xn_i8, const float* __restrict__ xs,
                                  half* __restrict__ x_rot_f16, i8* __restrict__ x_rot_i8,
                                  u8* __restrict__ x_hi, u8* __restrict__ x_lo,
                                  half* __restrict__ x_s, half* __restrict__ x_s_T,
                                  u8* __restrict__ a4_q, half* __restrict__ a4_s,
                                  half* __restrict__ a4_s_T, half* __restrict__ a4_z_T,
                                  half* __restrict__ a4_z,
                                  half* __restrict__ df2_tap,
                                  int M, int M_pad, int fwht_tag, int flags, int save_tap_row) {
  union SbOrXn {
    v4u sb[2][128 * 2];
    i8  s_xn[64 * 4 * 32];
  };
  LDS v4u    sa_all[64 * 16];
  LDS SbOrXn u_lds;
  LDS half   mix_lds[64 * 128];
  LDS float  s_ls2[64 * 2];
  LDS float  s_xs[64 * 4];

  const int tid = TID, wave = tid >> 5, lane = tid & 31, col = lane & 15, hi = lane >> 4;
  const int grp = GX, m0 = GY * 64;
  const int wm = (wave >> 2) * 16, wn = (wave & 3) * 32;

  #pragma unroll
  for (int u = 0; u < 2; ++u) {
    int idx = tid + u * 512;
    int r = idx >> 4, c16 = idx & 15;
    v4u va = (m0 + r < M) ? *(const v4u*)(lo_i8 + (long)(m0 + r) * 256 + c16 * 16) : (v4u){0u,0u,0u,0u};
    sa_all[r * 16 + (c16 ^ ((r >> 1) & 3))] = va;
  }
  if (tid < 128) {
    int r = tid >> 1, g = tid & 1;
    s_ls2[tid] = (m0 + r < M) ? ls2[(long)(m0 + r) * 2 + g] : 0.0f;
  }
  if (tid < 256) {
    int r = tid >> 2, c = tid & 3;
    s_xs[tid] = (m0 + r < M) ? xs[(m0 + r) * 4 + c] : 0.0f;
  }
  lds_sync_wg();

  const int c_lane = col & 3;
  const int rm = wm + col;
  const int a_rm_sw = (rm >> 1) & 3;
  const v2i* sa_v2 = (const v2i*)sa_all;

  const int xr = tid >> 3;
  const int xc = (tid >> 1) & 3;
  const int xh = tid & 1;
  const bool x_valid = (m0 + xr < M);
  const i8* xn_base = xn_i8 + ((long)(m0 + xr) * 4 + xc) * 2048 + grp * 128 + xh * 16;

  #pragma nounroll
  for (int sub4 = 0; sub4 < 4; ++sub4) {
    const int n0 = grp * 512 + sub4 * 128;
    if (tid < 256) {
      int r = tid >> 1, c2 = tid & 1;
      u_lds.sb[0][r * 2 + (c2 ^ ((r >> 2) & 1))] = *(const v4u*)(w_up + (long)(n0 + r) * 256 + c2 * 16);
    }
    lds_sync_wg();

    v8f acc_f[2] = {};
    v8i acc_i[2] = {};
    #pragma nounroll
    for (int k32 = 0; k32 < 8; ++k32) {
      const int slot = k32 & 1, nxt = slot ^ 1;
      if (k32 + 1 < 8 && tid < 256) {
        int r = tid >> 1, c2 = tid & 1;
        u_lds.sb[nxt][r * 2 + (c2 ^ ((r >> 2) & 1))] = *(const v4u*)(w_up + (long)(n0 + r) * 256 + (k32 + 1) * 32 + c2 * 16);
      }
      const v2i* sb_v2 = (const v2i*)u_lds.sb[slot];
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int c16 = k32 * 2 + h;
        const v2i a  = sa_v2[(rm * 16 + (c16 ^ a_rm_sw)) * 2 + hi];
        const int rn0 = wn + 0  + col, rn1 = wn + 16 + col;
        const v2i b0 = sb_v2[(rn0 * 2 + (h ^ ((rn0 >> 2) & 1))) * 2 + hi];
        const v2i b1 = sb_v2[(rn1 * 2 + (h ^ ((rn1 >> 2) & 1))) * 2 + hi];
        acc_i[0] = wmma_iu8(a, b0, acc_i[0]);
        acc_i[1] = wmma_iu8(a, b1, acc_i[1]);
      }
      if (k32 == 3 || k32 == 7) {
        const int g2 = k32 >> 2;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
          const float lsc = s_ls2[(wm + hi * 8 + g) * 2 + g2];
          acc_f[0][g] = __builtin_fmaf((float)acc_i[0][g], lsc, acc_f[0][g]);
          acc_f[1][g] = __builtin_fmaf((float)acc_i[1][g], lsc, acc_f[1][g]);
        }
        acc_i[0] = (v8i){};
        acc_i[1] = (v8i){};
      }
      lds_sync_wg();
    }

    *(v4u*)(u_lds.s_xn + ((xr * 4 + xc) * 32 + xh * 16)) =
        x_valid ? *(const v4u*)(xn_base + sub4 * 32) : (v4u){0u,0u,0u,0u};
    lds_sync_wg();

    #pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int n = n0 + wn + j * 16 + col;
      const int d_sub = (wn + j * 16 + col) >> 2;
      const int d_loc = sub4 * 32 + d_sub;
      const float sw = s_up[n];
      #pragma nounroll
      for (int g = 0; g < 8; ++g) {
        const int r_loc = wm + hi * 8 + g;
        float term = 0.0f;
        if (m0 + r_loc < M) {
          float gate = fast_sig(acc_f[j][g] * sw);
          float xval = (float)u_lds.s_xn[(r_loc * 4 + c_lane) * 32 + d_sub] * s_xs[r_loc * 4 + c_lane];
          term = gate * xval * 0.25f;
        }
        term += bperm_f32(term, lane ^ 1);
        term += bperm_f32(term, lane ^ 2);
        if (c_lane == 0) mix_lds[r_loc * 128 + d_loc] = clamp_h(term);
      }
    }
    lds_sync_wg();
  }

  #pragma nounroll
  for (int rr = 0; rr < 4; ++rr) {
    const int r_loc = wave * 4 + rr;
    const int m = m0 + r_loc;
    if (m < M) {
      const int col_base = grp * 128 + lane * 4;
      v4h vh = *(const v4h*)(mix_lds + r_loc * 128 + lane * 4);
      v4f v = {(float)vh[0], (float)vh[1], (float)vh[2], (float)vh[3]};
      if (save_tap_row >= 0 && m == save_tap_row) {
        *(v4h*)(df2_tap + col_base) = vh;
      }
      u32 col_e = (u32)col_base;
      __asm__ volatile("" : "+v"(col_e));
      fwht128_lane(v, lane, (u32)fwht_tag, col_e);
      if (flags & 1) {
        *(v4h*)(x_rot_f16 + (long)m * 2048 + col_base) = (v4h){ clamp_h(v[0]), clamp_h(v[1]), clamp_h(v[2]), clamp_h(v[3]) };
      }
      float amax = __builtin_fmaxf(__builtin_fmaxf(__builtin_fabsf(v[0]), __builtin_fabsf(v[1])),
                                   __builtin_fmaxf(__builtin_fabsf(v[2]), __builtin_fabsf(v[3])));
      amax = wave_max(amax, lane);
      if (flags & 32) {
        half sh = amax > 0.0f ? (half)(amax * (1.0f / 240.0f)) : (half)1.0f;
        if (lane == 0) {
          x_s[(long)m * 16 + grp] = sh;
          x_s_T[(long)grp * M_pad + m] = sh;
        }
        float inv = (amax > 0.0f && (float)sh > 0.0f) ? (1.0f / (float)sh) : 0.0f;
        *(u32*)(x_rot_i8 + (long)m * 2048 + col_base) = pack_fp8x4(v[0]*inv, v[1]*inv, v[2]*inv, v[3]*inv);
      } else {
        half sh = amax > 0.0f ? (half)(amax * (1.0f / 127.0f)) : (half)1.0f;
        if (lane == 0) {
          x_s[(long)m * 16 + grp] = sh;
          x_s_T[(long)grp * M_pad + m] = sh;
        }
        float inv = (amax > 0.0f && (float)sh > 0.0f) ? (1.0f / (float)sh) : 0.0f;
        i8 q[4] = { quant_s8(v[0]*inv), quant_s8(v[1]*inv), quant_s8(v[2]*inv), quant_s8(v[3]*inv) };
        if (flags & 2) {
          *(u32*)(x_rot_i8 + (long)m * 2048 + col_base) =
              ((u32)(u8)q[0]) | ((u32)(u8)q[1] << 8) | ((u32)(u8)q[2] << 16) | ((u32)(u8)q[3] << 24);
        }
        if (flags & 4) {
          u8* hp = x_hi + (long)m * 1024 + grp * 64 + lane * 2;
          u8* lp = x_lo + (long)m * 1024 + grp * 64 + lane * 2;
          hp[0] = (u8)(((q[0] >> 4) & 0xF) | (((q[1] >> 4) & 0xF) << 4));
          hp[1] = (u8)(((q[2] >> 4) & 0xF) | (((q[3] >> 4) & 0xF) << 4));
          lp[0] = (u8)((q[0] & 0xF) | ((q[1] & 0xF) << 4));
          lp[1] = (u8)((q[2] & 0xF) | ((q[3] & 0xF) << 4));
        }
      }
      if (flags & 8) {
        half sh4 = amax > 0.0f ? (half)(amax * (0.86f / 7.0f)) : (half)1.0f;
        if (lane == 0) {
          a4_s[(long)m * 16 + grp] = sh4;
          a4_s_T[(long)grp * M_pad + m] = sh4;
        }
        float inv4 = (amax > 0.0f && (float)sh4 > 0.0f) ? (1.0f / (float)sh4) : 0.0f;
        i8 q4[4] = { quant_s4(v[0]*inv4), quant_s4(v[1]*inv4), quant_s4(v[2]*inv4), quant_s4(v[3]*inv4) };
        u8* ap = a4_q + (long)m * 1024 + grp * 64 + lane * 2;
        ap[0] = (u8)((q4[0] & 0xF) | ((q4[1] & 0xF) << 4));
        ap[1] = (u8)((q4[2] & 0xF) | ((q4[3] & 0xF) << 4));
      } else if (flags & 16) {
        float vmin = wave_min(__builtin_fminf(__builtin_fminf(v[0], v[1]), __builtin_fminf(v[2], v[3])), lane);
        float vmax = wave_max(__builtin_fmaxf(__builtin_fmaxf(v[0], v[1]), __builtin_fmaxf(v[2], v[3])), lane);
        float span = vmax - vmin;
        half sh4 = span > 1e-8f ? (half)(span * (1.0f / 15.0f)) : (half)1.0f;
        half zp  = (half)vmin;
        if (lane == 0) {
          a4_s[(long)m * 16 + grp] = sh4;
          a4_z[(long)m * 16 + grp] = zp;
          a4_s_T[(long)grp * M_pad + m] = sh4;
          a4_z_T[(long)grp * M_pad + m] = zp;
        }
        float inv4 = (span > 1e-8f && (float)sh4 > 0.0f) ? (1.0f / (float)sh4) : 0.0f;
        float zf = (float)zp;
        u8 q4[4] = { quant_u4((v[0]-zf)*inv4), quant_u4((v[1]-zf)*inv4), quant_u4((v[2]-zf)*inv4), quant_u4((v[3]-zf)*inv4) };
        u8* ap = a4_q + (long)m * 1024 + grp * 64 + lane * 2;
        ap[0] = (u8)((q4[0] & 0xF) | ((q4[1] & 0xF) << 4));
        ap[1] = (u8)((q4[2] & 0xF) | ((q4[3] & 0xF) << 4));
      }
    }
  }
}
#endif

// =============================================================================
// 7) Race-Free Vectorized HC Norm BF16 -> INT8 V2.4
//    Fixes WAR LDS race where Wave 0 overwrote s_part[0] with amax before Waves 1..7
//    finished reading inv_rms from s_part[0] by using disjoint LDS slots (72 B total)!
//    Grid: (4 * M, 1, 1), Local: (256, 1, 1), 0 global_inv!
// =============================================================================
#ifdef KERN_pd_hc_norm_bf16_i8_v24
GLOBAL WG256
void pd_hc_norm_bf16_i8_v24(u16* __restrict__ R, const half* __restrict__ block_out,
                            const float* __restrict__ inj, const float* __restrict__ w_norm,
                            i8* __restrict__ xn_i8, float* __restrict__ xs, int M, int apply) {
  LDS float s_ss[8];
  LDS float s_amax[8];
  LDS float s_inv_rms;
  LDS float s_inv_q;
  const int row = GX, m = row >> 2, c = row & 3;
  const int tid = TID, wave = tid >> 5, lane = tid & 31;
  if (m >= M) return;
  const int d0 = tid * 8;

  const float gate = apply ? (2.0f * fast_sig(inj[row])) : 0.0f;
  u16* r_ptr = R + (long)row * 2048 + d0;
  v4u rv_p = *(const v4u*)r_ptr;
  v8h bv_h = apply ? *(const v8h*)(block_out + (long)m * 2048 + d0) : (v8h){};

  float vals[8];
  float ss = 0.0f;
  v4u rv_out;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    float r0 = bf16_to_f32((u16)(rv_p[j] & 0xFFFFu));
    float r1 = bf16_to_f32((u16)(rv_p[j] >> 16));
    if (apply) {
      u16 b0 = f32_to_bf16_rne(__builtin_fmaf((float)bv_h[j*2+0], gate, r0));
      u16 b1 = f32_to_bf16_rne(__builtin_fmaf((float)bv_h[j*2+1], gate, r1));
      rv_out[j] = (u32)b0 | ((u32)b1 << 16);
      r0 = bf16_to_f32(b0);
      r1 = bf16_to_f32(b1);
    }
    vals[j*2+0] = r0; vals[j*2+1] = r1;
    ss = __builtin_fmaf(r0, r0, ss);
    ss = __builtin_fmaf(r1, r1, ss);
  }
  if (apply) *(v4u*)r_ptr = rv_out;

  ss = wave_sum(ss, lane);
  if (lane == 0) s_ss[wave] = ss;
  sync_wg();
  if (wave == 0) {
    float tot = lane < 8 ? s_ss[lane] : 0.0f;
    tot = wave_sum(tot, lane);
    if (lane == 0) s_inv_rms = __builtin_amdgcn_rsqf(tot * (1.0f / 2048.0f) + 1e-6f);
  }
  sync_wg();
  const float inv_rms = s_inv_rms;

  const float* gp = w_norm + c * 2048 + d0;
  v4f g0 = *(const v4f*)(gp + 0), g1 = *(const v4f*)(gp + 4);
  float amax = 0.0f;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    vals[j]     *= inv_rms * g0[j]; amax = __builtin_fmaxf(amax, __builtin_fabsf(vals[j]));
    vals[j + 4] *= inv_rms * g1[j]; amax = __builtin_fmaxf(amax, __builtin_fabsf(vals[j + 4]));
  }
  amax = wave_max(amax, lane);
  if (lane == 0) s_amax[wave] = amax;
  sync_wg();
  if (wave == 0) {
    float mx = lane < 8 ? s_amax[lane] : 0.0f;
    mx = wave_max(mx, lane);
    if (lane == 0) {
      xs[row] = mx > 0.0f ? (mx * (1.0f / 127.0f)) : 1.0f;
      s_inv_q = mx > 0.0f ? (127.0f / mx) : 0.0f;
    }
  }
  sync_wg();
  const float inv_q = s_inv_q;
  u32 p0 = ((u32)(u8)quant_s8(vals[0]*inv_q))       | ((u32)(u8)quant_s8(vals[1]*inv_q) << 8) |
           ((u32)(u8)quant_s8(vals[2]*inv_q) << 16) | ((u32)(u8)quant_s8(vals[3]*inv_q) << 24);
  u32 p1 = ((u32)(u8)quant_s8(vals[4]*inv_q))       | ((u32)(u8)quant_s8(vals[5]*inv_q) << 8) |
           ((u32)(u8)quant_s8(vals[6]*inv_q) << 16) | ((u32)(u8)quant_s8(vals[7]*inv_q) << 24);
  *(v2u*)(xn_i8 + (long)row * 2048 + d0) = (v2u){p0, p1};
}
#endif

// =============================================================================
// 8) Race-Free Fused MoE Combine + BF16 R Update + Next 4-Stream HC Norm V2.4
//    Disjoint LDS slots (s_ss/s_amax/s_inv_rms/s_inv_q) + full barrier across streams!
//    Grid: (M, 1, 1), Local: (256, 1, 1), 0 global_inv!
// =============================================================================
#ifdef KERN_pd_hc_moe_combine_norm_bf16_v24
GLOBAL WG256
void pd_hc_moe_combine_norm_bf16_v24(const half* __restrict__ ye_srt, const int* __restrict__ pair_pos,
                                     const half* __restrict__ y_sh, const float* __restrict__ sh_gate,
                                     u16* __restrict__ R, const float* __restrict__ inj,
                                     const float* __restrict__ next_wnorm,
                                     i8* __restrict__ next_xn_i8, float* __restrict__ next_xs, int M) {
  LDS float s_ss[8];
  LDS float s_amax[8];
  LDS float s_inv_rms;
  LDS float s_inv_q;
  const int m = GX, tid = TID, wave = tid >> 5, lane = tid & 31;
  if (m >= M) return;
  const int d0 = tid * 8;

  int prs[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) prs[k] = pair_pos[m * 8 + k];
  const float gs = fast_sig(sh_gate[m]);
  v8h shv = *(const v8h*)(y_sh + (long)m * 2048 + d0);

  float bo[8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) bo[j] = (float)shv[j] * gs;
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    v8h yv = *(const v8h*)(ye_srt + (long)prs[k] * 2048 + d0);
    #pragma unroll
    for (int j = 0; j < 8; ++j) bo[j] += (float)yv[j];
  }

  #pragma nounroll
  for (int c = 0; c < 4; ++c) {
    const int row = m * 4 + c;
    const float gate = 2.0f * fast_sig(inj[row]);
    u16* r_ptr = R + (long)row * 2048 + d0;
    v4u rv_p = *(const v4u*)r_ptr;
    v4u rv_out;
    float vals[8], ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      u16 b0 = f32_to_bf16_rne(__builtin_fmaf(bo[j*2+0], gate, bf16_to_f32((u16)(rv_p[j] & 0xFFFFu))));
      u16 b1 = f32_to_bf16_rne(__builtin_fmaf(bo[j*2+1], gate, bf16_to_f32((u16)(rv_p[j] >> 16))));
      rv_out[j] = (u32)b0 | ((u32)b1 << 16);
      float r0 = bf16_to_f32(b0), r1 = bf16_to_f32(b1);
      vals[j*2+0] = r0; vals[j*2+1] = r1;
      ss = __builtin_fmaf(r0, r0, ss);
      ss = __builtin_fmaf(r1, r1, ss);
    }
    *(v4u*)r_ptr = rv_out;

    ss = wave_sum(ss, lane);
    if (lane == 0) s_ss[wave] = ss;
    sync_wg();
    if (wave == 0) {
      float tot = lane < 8 ? s_ss[lane] : 0.0f;
      tot = wave_sum(tot, lane);
      if (lane == 0) s_inv_rms = __builtin_amdgcn_rsqf(tot * (1.0f / 2048.0f) + 1e-6f);
    }
    sync_wg();
    const float inv_rms = s_inv_rms;

    const float* gp = next_wnorm + c * 2048 + d0;
    v4f g0 = *(const v4f*)(gp + 0), g1 = *(const v4f*)(gp + 4);
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      vals[j]     *= inv_rms * g0[j]; amax = __builtin_fmaxf(amax, __builtin_fabsf(vals[j]));
      vals[j + 4] *= inv_rms * g1[j]; amax = __builtin_fmaxf(amax, __builtin_fabsf(vals[j + 4]));
    }
    amax = wave_max(amax, lane);
    if (lane == 0) s_amax[wave] = amax;
    sync_wg();
    if (wave == 0) {
      float mx = lane < 8 ? s_amax[lane] : 0.0f;
      mx = wave_max(mx, lane);
      if (lane == 0) {
        next_xs[row] = mx > 0.0f ? (mx * (1.0f / 127.0f)) : 1.0f;
        s_inv_q = mx > 0.0f ? (127.0f / mx) : 0.0f;
      }
    }
    sync_wg();
    const float inv_q = s_inv_q;
    u32 p0 = ((u32)(u8)quant_s8(vals[0]*inv_q))       | ((u32)(u8)quant_s8(vals[1]*inv_q) << 8) |
             ((u32)(u8)quant_s8(vals[2]*inv_q) << 16) | ((u32)(u8)quant_s8(vals[3]*inv_q) << 24);
    u32 p1 = ((u32)(u8)quant_s8(vals[4]*inv_q))       | ((u32)(u8)quant_s8(vals[5]*inv_q) << 8) |
             ((u32)(u8)quant_s8(vals[6]*inv_q) << 16) | ((u32)(u8)quant_s8(vals[7]*inv_q) << 24);
    *(v2u*)(next_xn_i8 + (long)row * 2048 + d0) = (v2u){p0, p1};
    if (c < 3) sync_wg();
  }
}
#endif

// =============================================================================
// 9) Layer-1 PLE INT8 -> OCP E4M3 FP8 (x_fp8, x_s_T) Converter for FP8 Dense GEMM
//    Exact scale mapping: ple_val = ple_i8 * ple_s
//      s_fp8 = (half)(ple_s * (127.0f / 240.0f)), fac = ple_s / (float)s_fp8
//      -> ple_i8 * fac in [-240, 240] (exact OCP E4M3 range, zero FP16 scale bias!)
//    Grid: (M, 1, 1), Local: (256, 1, 1) -> 0 LDS, 0 barriers, 0 global_inv!
// =============================================================================
#ifdef KERN_pd_ple_i8_to_fp8_v24
GLOBAL WG256
void pd_ple_i8_to_fp8_v24(const i8* __restrict__ ple_i8,
                          const half* __restrict__ ple_s,
                          u8* __restrict__ x_fp8,
                          half* __restrict__ x_s_T,
                          int M, int M_pad) {
  const int m = GX;
  const int tid = TID;
  if (m >= M) return;

  const int d0 = tid * 8;
  const int grp = tid >> 4; // 16 threads per G128 group (16 * 8 = 128)
  const float s_orig = (float)ple_s[(long)m * 16 + grp];
  half sh = (half)(s_orig * (127.0f / 240.0f));
  float fac;
  if (s_orig <= 0.0f) {
    sh = (half)1.0f;
    fac = 0.0f;
  } else if ((float)sh > 0.0f) {
    fac = s_orig / (float)sh;
  } else {
    sh = (half)s_orig;
    fac = 1.0f;
  }
  if ((tid & 15) == 0) {
    x_s_T[(long)grp * M_pad + m] = sh;
  }

  const v2u raw = *(const v2u*)(ple_i8 + (long)m * 2048 + d0);
  const float q0 = (float)(i8)(raw[0] & 0xFFu) * fac;
  const float q1 = (float)(i8)((raw[0] >> 8) & 0xFFu) * fac;
  const float q2 = (float)(i8)((raw[0] >> 16) & 0xFFu) * fac;
  const float q3 = (float)(i8)((raw[0] >> 24) & 0xFFu) * fac;
  const float q4 = (float)(i8)(raw[1] & 0xFFu) * fac;
  const float q5 = (float)(i8)((raw[1] >> 8) & 0xFFu) * fac;
  const float q6 = (float)(i8)((raw[1] >> 16) & 0xFFu) * fac;
  const float q7 = (float)(i8)((raw[1] >> 24) & 0xFFu) * fac;

  const u32 p0 = pack_fp8x4(q0, q1, q2, q3);
  const u32 p1 = pack_fp8x4(q4, q5, q6, q7);
  *(v2u*)(x_fp8 + (long)m * 2048 + d0) = (v2u){p0, p1};
}
#endif

// =============================================================================
// 10) On-GPU W4+sW_g128 -> Pre-Scaled Row-Wise OCP E4M3 FP8 Weight Converter
//     Grid: ((N + 7) / 8, 1, 1), Local: (256, 1, 1) -> 1 wave per row n!
// =============================================================================
#ifdef KERN_dequant_w4_g128_to_fp8_row_v24
GLOBAL WG256
void dequant_w4_g128_to_fp8_row_v24(const u8* __restrict__ W_q4, const half* __restrict__ sW_h,
                                    u8* __restrict__ W_fp8, float* __restrict__ sW_row,
                                    int N, int K) {
  // 1 wave (32 lanes) per row n -> grid ((N + 7) / 8, 1, 1), local (256, 1, 1)
  const int wave = TID >> 5, lane = TID & 31;
  const int n = GX * 8 + wave;
  if (n >= N) return;
  const int ng128 = K >> 7;
  const half* swp = sW_h + (u64)n * (u64)ng128;
  // Pass 1: find row amax across all G128 groups (max |w| <= 8 * sW[g], exact max over nibbles!)
  const u8* wp = W_q4 + (u64)n * (u64)(K >> 1);
  float amax = 0.0f;
  for (int g = 0; g < ng128; ++g) {
    float sg = (float)swp[g];
    u16 pk = *(const u16*)(wp + g * 64 + lane * 2);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      int q = (int)((pk >> (i * 4)) & 0xFu);
      if (q >= 8) q -= 16;
      amax = __builtin_fmaxf(amax, __builtin_fabsf((float)q * sg));
    }
  }
  amax = wave_max(amax, lane);
  float srow = (amax > 0.0f) ? (amax * (1.0f / 240.0f)) : 1.0f;
  if (lane == 0) sW_row[n] = srow;
  float inv_srow = (amax > 0.0f) ? (240.0f / amax) : 0.0f;
  u8* op = W_fp8 + (u64)n * (u64)K;
  for (int g = 0; g < ng128; ++g) {
    float fac = (float)swp[g] * inv_srow;
    u16 pk = *(const u16*)(wp + g * 64 + lane * 2);
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      int q = (int)((pk >> (i * 4)) & 0xFu);
      if (q >= 8) q -= 16;
      v[i] = (float)q * fac;
    }
    *(u32*)(op + g * 128 + lane * 4) = pack_fp8x4(v[0], v[1], v[2], v[3]);
  }
}
#endif

// =============================================================================
// 11) Telescoping-Ratio Per-G128-A x Pre-Scaled FP8-W Dense GEMM (128x256 k64db)
//     - Preserves 100% per-G128 activation scale sA_T[K/128, M_pad] with 0 extra c VGPRs!
//     - Scales acc *= (sA[g-1] / sA[g]) once every 128 K-elements; epilogue * sA[G-1] * sW_row[n]!
//     - Handles any M >= 1 (including M=1 L39 crop_last), N >= 1, K divisible by 128!
//     Grid: (((M + 127) / 128) * ((N + 255) / 256), 1, 1), Local: (512, 1, 1), 49.5 KiB LDS!
// =============================================================================
#ifdef KERN_gemm_dense_fp8_g128a_128x256_k64db_v24
GLOBAL WG512
void gemm_dense_fp8_g128a_128x256_k64db_v24(const u8* __restrict__ A_fp8, const u8* __restrict__ W_fp8,
                                            const half* __restrict__ sA_T, const float* __restrict__ sW_row,
                                            half* __restrict__ out, int M, int M_pad, int N, int K) {
  LDS v4u sa[2][512];     // 16 KiB
  LDS v4u sb[2][1024];    // 32 KiB
  LDS float l_sa[2][128]; //  1 KiB
  LDS float l_rat[128];   // 512 B -> TOTAL 49.5 KiB (1 WG/WGP, 16 waves!)

  if (M <= 0 || N <= 0 || K <= 0) return;
  const int tid = TID;
  const int nm = (M + 127) >> 7, nn = (N + 255) >> 8;
  const int gx = GX, grp_n = 8;
  if (gx >= nm * nn) return;
  const int blk_t = nm * grp_n;
  const int b_id = gx / blk_t, b_rem = gx % blk_t;
  const int n_base = b_id * grp_n;
  const int n_w = (n_base + grp_n <= nn) ? grp_n : (nn - n_base);
  const int m0 = (b_rem / n_w) * 128;
  const int n0 = (n_base + (b_rem % n_w)) * 256;

  const u8* A_tile = A_fp8 + (u64)m0 * (u64)K;
  const u8* W_tile = W_fp8 + (u64)n0 * (u64)K;
  const int ra = tid >> 2, ca = tid & 3;
  const int rb0 = tid >> 2, rb1 = (tid + 512) >> 2, cb = tid & 3;
  const u32 a_off  = (u32)ra  * (u32)K + (u32)(ca * 16);
  const u32 b_off0 = (u32)rb0 * (u32)K + (u32)(cb * 16);
  const u32 b_off1 = (u32)rb1 * (u32)K + (u32)(cb * 16);
  const bool a_ok  = (m0 + ra < M);
  const bool b_ok0 = (n0 + rb0 < N), b_ok1 = (n0 + rb1 < N);
  const int ng128 = K >> 7;

  auto stage = [&](int sl, u32 ko) {
    {
      v4u v = a_ok ? load_t_v4u(A_tile + (a_off + ko)) : (v4u){0u,0u,0u,0u};
      const u32 r0 = dpp_swap_even_odd(((ca & 1) == 0) ? v[2] : v[0]);
      const u32 r1 = dpp_swap_even_odd(((ca & 1) == 0) ? v[3] : v[1]);
      sa[sl][ra * 4 + (ca ^ ((ra >> 1) & 3))] = ((ca & 1) == 0) ? (v4u){v[0], v[1], r0, r1} : (v4u){r0, r1, v[2], v[3]};
    }
    {
      v4u v = b_ok0 ? load_t_v4u(W_tile + (b_off0 + ko)) : (v4u){0u,0u,0u,0u};
      const u32 r0 = dpp_swap_even_odd(((cb & 1) == 0) ? v[2] : v[0]);
      const u32 r1 = dpp_swap_even_odd(((cb & 1) == 0) ? v[3] : v[1]);
      sb[sl][rb0 * 4 + (cb ^ ((rb0 >> 1) & 3))] = ((cb & 1) == 0) ? (v4u){v[0], v[1], r0, r1} : (v4u){r0, r1, v[2], v[3]};
    }
    {
      v4u v = b_ok1 ? load_t_v4u(W_tile + (b_off1 + ko)) : (v4u){0u,0u,0u,0u};
      const u32 r0 = dpp_swap_even_odd(((cb & 1) == 0) ? v[2] : v[0]);
      const u32 r1 = dpp_swap_even_odd(((cb & 1) == 0) ? v[3] : v[1]);
      sb[sl][rb1 * 4 + (cb ^ ((rb1 >> 1) & 3))] = ((cb & 1) == 0) ? (v4u){v[0], v[1], r0, r1} : (v4u){r0, r1, v[2], v[3]};
    }
  };

  stage(0, 0u);
  if (tid < 128) {
    float s0 = (m0 + tid < M) ? (float)sA_T[m0 + tid] : 1.0f;
    l_sa[0][tid] = (s0 > 0.0f) ? s0 : 1.0f;
  }
  lds_sync_wg();

  v8f acc[2][4] = {};
  const int wave = tid >> 5, lane = tid & 31, col = lane & 15, hi = lane >> 4;
  const int wm = (wave >> 2) * 32, wn = (wave & 3) * 64;
  const int rm0 = wm + col, rn0 = wn + col;
  const int swm = (rm0 >> 1) & 3, swn = (rn0 >> 1) & 3;
  const int a0_q0 = rm0 * 4 + (hi ^ swm),        a0_q1 = rm0 * 4 + ((2 + hi) ^ swm);
  const int a1_q0 = (rm0 + 16) * 4 + (hi ^ swm), a1_q1 = (rm0 + 16) * 4 + ((2 + hi) ^ swm);
  const int b0_q0 = rn0 * 4 + (hi ^ swn),        b0_q1 = rn0 * 4 + ((2 + hi) ^ swn);

  const int nk64 = K >> 6;
  #pragma nounroll
  for (int k64 = 0; k64 < nk64; ++k64) {
    const int slot = k64 & 1, nxt = slot ^ 1;
    const int g = k64 >> 1, g_slot = g & 1, g_nxt = g_slot ^ 1;
    if (k64 + 1 < nk64) stage(nxt, (u32)((k64 + 1) * 64));
    if (slot == 0 && (g + 1 < ng128) && tid < 128) {
      float sn = (m0 + tid < M) ? (float)sA_T[(u64)(g + 1) * (u64)M_pad + (u64)(m0 + tid)] : 1.0f;
      sn = (sn > 0.0f) ? sn : 1.0f;
      l_sa[g_nxt][tid] = sn;
      l_rat[tid] = l_sa[g_slot][tid] * __builtin_amdgcn_rcpf(sn);
    }

    #pragma unroll
    for (int q = 0; q < 2; ++q) {
      const v4u a0 = sa[slot][q == 0 ? a0_q0 : a0_q1];
      const v4u a1 = sa[slot][q == 0 ? a1_q0 : a1_q1];
      const int bq = (q == 0) ? b0_q0 : b0_q1;
      const v4u b0 = sb[slot][bq + 0], b1 = sb[slot][bq + 64], b2 = sb[slot][bq + 128], b3 = sb[slot][bq + 192];
      acc[0][0] = wmma_fp8((v2i){(int)a0[0], (int)a0[1]}, (v2i){(int)b0[0], (int)b0[1]}, acc[0][0]);
      acc[1][0] = wmma_fp8((v2i){(int)a1[0], (int)a1[1]}, (v2i){(int)b0[0], (int)b0[1]}, acc[1][0]);
      acc[0][1] = wmma_fp8((v2i){(int)a0[0], (int)a0[1]}, (v2i){(int)b1[0], (int)b1[1]}, acc[0][1]);
      acc[1][1] = wmma_fp8((v2i){(int)a1[0], (int)a1[1]}, (v2i){(int)b1[0], (int)b1[1]}, acc[1][1]);
      acc[0][2] = wmma_fp8((v2i){(int)a0[0], (int)a0[1]}, (v2i){(int)b2[0], (int)b2[1]}, acc[0][2]);
      acc[1][2] = wmma_fp8((v2i){(int)a1[0], (int)a1[1]}, (v2i){(int)b2[0], (int)b2[1]}, acc[1][2]);
      acc[0][3] = wmma_fp8((v2i){(int)a0[0], (int)a0[1]}, (v2i){(int)b3[0], (int)b3[1]}, acc[0][3]);
      acc[1][3] = wmma_fp8((v2i){(int)a1[0], (int)a1[1]}, (v2i){(int)b3[0], (int)b3[1]}, acc[1][3]);
      acc[0][0] = wmma_fp8((v2i){(int)a0[2], (int)a0[3]}, (v2i){(int)b0[2], (int)b0[3]}, acc[0][0]);
      acc[1][0] = wmma_fp8((v2i){(int)a1[2], (int)a1[3]}, (v2i){(int)b0[2], (int)b0[3]}, acc[1][0]);
      acc[0][1] = wmma_fp8((v2i){(int)a0[2], (int)a0[3]}, (v2i){(int)b1[2], (int)b1[3]}, acc[0][1]);
      acc[1][1] = wmma_fp8((v2i){(int)a1[2], (int)a1[3]}, (v2i){(int)b1[2], (int)b1[3]}, acc[1][1]);
      acc[0][2] = wmma_fp8((v2i){(int)a0[2], (int)a0[3]}, (v2i){(int)b2[2], (int)b2[3]}, acc[0][2]);
      acc[1][2] = wmma_fp8((v2i){(int)a1[2], (int)a1[3]}, (v2i){(int)b2[2], (int)b2[3]}, acc[1][2]);
      acc[0][3] = wmma_fp8((v2i){(int)a0[2], (int)a0[3]}, (v2i){(int)b3[2], (int)b3[3]}, acc[0][3]);
      acc[1][3] = wmma_fp8((v2i){(int)a1[2], (int)a1[3]}, (v2i){(int)b3[2], (int)b3[3]}, acc[1][3]);
      __builtin_amdgcn_sched_barrier(0);
    }
    if (slot == 1 && (g + 1 < ng128)) {
      #pragma unroll
      for (int r = 0; r < 8; ++r) {
        float r0 = l_rat[wm + hi * 8 + r];
        float r1 = l_rat[wm + 16 + hi * 8 + r];
        acc[0][0][r] *= r0; acc[0][1][r] *= r0; acc[0][2][r] *= r0; acc[0][3][r] *= r0;
        acc[1][0][r] *= r1; acc[1][1][r] *= r1; acc[1][2][r] *= r1; acc[1][3][r] *= r1;
      }
    }
    lds_sync_wg();
  }

  const int last_slot = (ng128 - 1) & 1;
  float sa0[8], sa1[8];
  #pragma unroll
  for (int r = 0; r < 8; ++r) {
    sa0[r] = l_sa[last_slot][wm + hi * 8 + r];
    sa1[r] = l_sa[last_slot][wm + 16 + hi * 8 + r];
  }
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    int n = n0 + wn + j * 16 + col;
    if (n < N) {
      float sw = sW_row[n];
      #pragma unroll
      for (int r = 0; r < 8; ++r) {
        int m_0 = m0 + wm + hi * 8 + r, m_1 = m_0 + 16;
        if (m_0 < M) out[(u64)m_0 * (u64)N + (u64)n] = clamp_h(acc[0][j][r] * sa0[r] * sw);
        if (m_1 < M) out[(u64)m_1 * (u64)N + (u64)n] = clamp_h(acc[1][j][r] * sa1[r] * sw);
      }
    }
  }
}
#endif

// =============================================================================
// 12) MoE GU BM=64 W4A8 V2.4 (Double-Buffered sb_g/sb_u + 1 barrier/k64 + Temporal MALL v4u)
//     Exact same signature & outputs as moe_gu_bm64_w4a8!
//     Grid: (4, max_tiles, 1), Local: (512, 1, 1) -> 26 KiB LDS (2 WGs/WGP!)
// =============================================================================
#ifdef KERN_moe_gu_bm64_w4a8_v24
GLOBAL WG512
void moe_gu_bm64_w4a8_v24(const u8* __restrict__ W_layer,
                          const u8* __restrict__ X_hi, const u8* __restrict__ X_lo,
                          const half* __restrict__ sX,
                          const int* __restrict__ sorted_pairs,
                          const int* __restrict__ tiles, const int* __restrict__ ntiles,
                          u8* __restrict__ inter_hi, u8* __restrict__ inter_lo,
                          half* __restrict__ inter_s,
                          int fwht_tag) {
  const int ti = GY;
  if (ti >= *ntiles) return;

  union MoeGuA8Lds {
    struct {
      v4u sa_hi[2][128]; // 4 KiB
      v4u sa_lo[2][128]; // 4 KiB
      v4u sb_g[2][256];  // 8 KiB
      v4u sb_u[2][256];  // 8 KiB -> 24 KiB!
    } kbuf;
    float h_lds[32 * 128]; // 16 KiB reused in epilogue!
  };
  LDS MoeGuA8Lds lds;
  LDS int  s_tok[64];
  LDS half s_xs[64 * 16];

  const int tid = TID, wave = tid >> 5, lane = tid & 31, col = lane & 15, hi = lane >> 4;
  const int gf = GX;
  const int ex = tiles[ti * 3 + 0], base = tiles[ti * 3 + 1], count = tiles[ti * 3 + 2];

  if (tid < 64) {
    int pr = (tid < count) ? sorted_pairs[base + tid] : -1;
    s_tok[tid] = (pr >= 0) ? (pr >> 3) : -1;
  }
  lds_sync_wg();
  #pragma unroll
  for (int i = tid; i < 64 * 16; i += 512) {
    int r = i >> 4, g = i & 15;
    int tk = s_tok[r];
    s_xs[i] = (tk >= 0) ? sX[(long)tk * 16 + g] : (half)0.0f;
  }

  // tid < 128 loads X_hi, tid 128..255 loads X_lo (coalesced v4u = 16B = 32 nibbles!)
  const int a_loc = tid & 127;
  const int my_a_r = a_loc >> 1, my_a_c = a_loc & 1;
  const int my_tok = (tid < 256) ? s_tok[my_a_r] : -1;

  const u8*  exp_p = W_layer + (u64)ex * Q4_EXP_STRIDE;
  const u8*  gf_q  = exp_p + Q4_GU_Q_OFF + (u64)gf * (32ull * 8192ull);
  const u16* gf_s  = (const u16*)(exp_p + Q4_GU_S_OFF) + (u64)gf * (16ull * 256ull);

  // Prologue k64 = 0
  {
    const v4u wv = load_t_v4u(gf_q + (u64)tid * 16ull);
    if (tid < 256) commit_128x32B_256t(wv, lds.kbuf.sb_g[0], tid);
    else           commit_128x32B_256t(wv, lds.kbuf.sb_u[0], tid - 256);
    if (tid < 128) {
      v4u av = (my_tok >= 0) ? load_t_v4u(X_hi + (u64)my_tok * 1024ull + (u64)(my_a_c * 16)) : (v4u){0u,0u,0u,0u};
      commit_128x32B_256t(av, lds.kbuf.sa_hi[0], a_loc);
    } else if (tid < 256) {
      v4u av = (my_tok >= 0) ? load_t_v4u(X_lo + (u64)my_tok * 1024ull + (u64)(my_a_c * 16)) : (v4u){0u,0u,0u,0u};
      commit_128x32B_256t(av, lds.kbuf.sa_lo[0], a_loc);
    }
  }
  lds_sync_wg();

  const int wm = (wave >> 2) * 16, wn = (wave & 3) * 32;
  const int rm = wm + col, rn0 = wn + col, rn1 = wn + 16 + col;
  const int idx_m  = rm  * 2 + (hi ^ ((rm  >> 2) & 1));
  const int idx_n0 = rn0 * 2 + (hi ^ ((rn0 >> 2) & 1));
  const int idx_n1 = rn1 * 2 + (hi ^ ((rn1 >> 2) & 1));

  v8f acc_g[2] = {}, acc_u[2] = {};
  const bool wave_active = (wm < count);

  #pragma nounroll
  for (int k64 = 0; k64 < 32; ++k64) {
    const int slot = k64 & 1, nxt = slot ^ 1, g128 = k64 >> 1, is_hi64 = k64 & 1;
    if (k64 + 1 < 32) {
      const v4u wv = load_t_v4u(gf_q + (u64)(k64 + 1) * 8192ull + (u64)tid * 16ull);
      if (tid < 256) commit_128x32B_256t(wv, lds.kbuf.sb_g[nxt], tid);
      else           commit_128x32B_256t(wv, lds.kbuf.sb_u[nxt], tid - 256);
      if (tid < 128) {
        v4u av = (my_tok >= 0) ? load_t_v4u(X_hi + (u64)my_tok * 1024ull + (u64)((k64 + 1) * 32 + my_a_c * 16)) : (v4u){0u,0u,0u,0u};
        commit_128x32B_256t(av, lds.kbuf.sa_hi[nxt], a_loc);
      } else if (tid < 256) {
        v4u av = (my_tok >= 0) ? load_t_v4u(X_lo + (u64)my_tok * 1024ull + (u64)((k64 + 1) * 32 + my_a_c * 16)) : (v4u){0u,0u,0u,0u};
        commit_128x32B_256t(av, lds.kbuf.sa_lo[nxt], a_loc);
      }
    }
    if (wave_active) {
      const v4u ah  = lds.kbuf.sa_hi[slot][idx_m];
      const v4u al  = lds.kbuf.sa_lo[slot][idx_m];
      const u16* sg_p = gf_s + g128 * 256;
      const u16* su_p = sg_p + 128;
      // Gate 0 & 1 (reuse 1 pair of v8i to keep VGPR <= 108!)
      {
        const v4u bg0 = lds.kbuf.sb_g[slot][idx_n0], bg1 = lds.kbuf.sb_g[slot][idx_n1];
        v8i cg0 = {}, cg1 = {};
        cg0 = wmma_iu4_ss((v2i){(int)ah[0], (int)ah[1]}, (v2i){(int)bg0[0], (int)bg0[1]}, cg0);
        cg1 = wmma_iu4_ss((v2i){(int)ah[0], (int)ah[1]}, (v2i){(int)bg1[0], (int)bg1[1]}, cg1);
        cg0 = wmma_iu4_ss((v2i){(int)ah[2], (int)ah[3]}, (v2i){(int)bg0[2], (int)bg0[3]}, cg0);
        cg1 = wmma_iu4_ss((v2i){(int)ah[2], (int)ah[3]}, (v2i){(int)bg1[2], (int)bg1[3]}, cg1);
        #pragma unroll
        for (int r = 0; r < 8; ++r) { cg0[r] <<= 4; cg1[r] <<= 4; }
        cg0 = wmma_iu4_us((v2i){(int)al[0], (int)al[1]}, (v2i){(int)bg0[0], (int)bg0[1]}, cg0);
        cg1 = wmma_iu4_us((v2i){(int)al[0], (int)al[1]}, (v2i){(int)bg1[0], (int)bg1[1]}, cg1);
        cg0 = wmma_iu4_us((v2i){(int)al[2], (int)al[3]}, (v2i){(int)bg0[2], (int)bg0[3]}, cg0);
        cg1 = wmma_iu4_us((v2i){(int)al[2], (int)al[3]}, (v2i){(int)bg1[2], (int)bg1[3]}, cg1);
        const float swg0 = is_hi64 ? ue4m3_hi_f32(sg_p[rn0]) : ue4m3_lo_f32(sg_p[rn0]);
        const float swg1 = is_hi64 ? ue4m3_hi_f32(sg_p[rn1]) : ue4m3_lo_f32(sg_p[rn1]);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
          float sx = (float)s_xs[(wm + hi * 8 + r) * 16 + g128];
          acc_g[0][r] = __builtin_fmaf((float)cg0[r], sx * swg0, acc_g[0][r]);
          acc_g[1][r] = __builtin_fmaf((float)cg1[r], sx * swg1, acc_g[1][r]);
        }
      }
      // Up 0 & 1
      {
        const v4u bu0 = lds.kbuf.sb_u[slot][idx_n0], bu1 = lds.kbuf.sb_u[slot][idx_n1];
        v8i cu0 = {}, cu1 = {};
        cu0 = wmma_iu4_ss((v2i){(int)ah[0], (int)ah[1]}, (v2i){(int)bu0[0], (int)bu0[1]}, cu0);
        cu1 = wmma_iu4_ss((v2i){(int)ah[0], (int)ah[1]}, (v2i){(int)bu1[0], (int)bu1[1]}, cu1);
        cu0 = wmma_iu4_ss((v2i){(int)ah[2], (int)ah[3]}, (v2i){(int)bu0[2], (int)bu0[3]}, cu0);
        cu1 = wmma_iu4_ss((v2i){(int)ah[2], (int)ah[3]}, (v2i){(int)bu1[2], (int)bu1[3]}, cu1);
        #pragma unroll
        for (int r = 0; r < 8; ++r) { cu0[r] <<= 4; cu1[r] <<= 4; }
        cu0 = wmma_iu4_us((v2i){(int)al[0], (int)al[1]}, (v2i){(int)bu0[0], (int)bu0[1]}, cu0);
        cu1 = wmma_iu4_us((v2i){(int)al[0], (int)al[1]}, (v2i){(int)bu1[0], (int)bu1[1]}, cu1);
        cu0 = wmma_iu4_us((v2i){(int)al[2], (int)al[3]}, (v2i){(int)bu0[2], (int)bu0[3]}, cu0);
        cu1 = wmma_iu4_us((v2i){(int)al[2], (int)al[3]}, (v2i){(int)bu1[2], (int)bu1[3]}, cu1);
        const float swu0 = is_hi64 ? ue4m3_hi_f32(su_p[rn0]) : ue4m3_lo_f32(su_p[rn0]);
        const float swu1 = is_hi64 ? ue4m3_hi_f32(su_p[rn1]) : ue4m3_lo_f32(su_p[rn1]);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
          float sx = (float)s_xs[(wm + hi * 8 + r) * 16 + g128];
          acc_u[0][r] = __builtin_fmaf((float)cu0[r], sx * swu0, acc_u[0][r]);
          acc_u[1][r] = __builtin_fmaf((float)cu1[r], sx * swu1, acc_u[1][r]);
        }
      }
    }
    lds_sync_wg();
  }

  const int n_passes = (count > 32) ? 2 : 1;
  #pragma nounroll
  for (int pass = 0; pass < n_passes; ++pass) {
    const int p_off = pass * 32;
    if (wm >= p_off && wm < p_off + 32) {
      #pragma unroll
      for (int j = 0; j < 2; ++j) {
        int c_loc = wn + j * 16 + col;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
          int r_sub = (wm - p_off) + hi * 8 + r;
          int r_tot = p_off + r_sub;
          lds.h_lds[r_sub * 128 + c_loc] = (r_tot < count) ? (fast_silu(acc_g[j][r]) * acc_u[j][r]) : 0.0f;
        }
      }
    }
    lds_sync_wg();
    #pragma nounroll
    for (int rr = 0; rr < 2; ++rr) {
      int r_sub = wave * 2 + rr, r_tot = p_off + r_sub;
      if (r_tot < count) {
        int pos = base + r_tot;
        v4f v = *(const v4f*)(lds.h_lds + r_sub * 128 + lane * 4);
        u32 col_e = (u32)(gf * 128 + lane * 4);
        __asm__ volatile("" : "+v"(col_e));
        fwht128_lane(v, lane, (u32)fwht_tag, col_e);
        float amax = __builtin_fmaxf(__builtin_fmaxf(__builtin_fabsf(v[0]), __builtin_fabsf(v[1])),
                                     __builtin_fmaxf(__builtin_fabsf(v[2]), __builtin_fabsf(v[3])));
        amax = wave_max(amax, lane);
        half sh = amax > 0.0f ? (half)(amax * (1.0f / 127.0f)) : (half)1.0f;
        if (lane == 0) inter_s[(long)pos * 4 + gf] = sh;
        float inv = (amax > 0.0f && (float)sh > 0.0f) ? (1.0f / (float)sh) : 0.0f;
        i8 q[4] = { quant_s8(v[0]*inv), quant_s8(v[1]*inv), quant_s8(v[2]*inv), quant_s8(v[3]*inv) };
        u8* hp = inter_hi + (long)pos * 256 + gf * 64 + lane * 2;
        u8* lp = inter_lo + (long)pos * 256 + gf * 64 + lane * 2;
        hp[0] = (u8)(((q[0] >> 4) & 0xF) | (((q[1] >> 4) & 0xF) << 4));
        hp[1] = (u8)(((q[2] >> 4) & 0xF) | (((q[3] >> 4) & 0xF) << 4));
        lp[0] = (u8)((q[0] & 0xF) | ((q[1] & 0xF) << 4));
        lp[1] = (u8)((q[2] & 0xF) | ((q[3] & 0xF) << 4));
      }
    }
    if (pass + 1 < n_passes) lds_sync_wg();
  }
}
#endif

// =============================================================================
// 13) MoE Down BM=64 W4A8 V2.4 (Temporal-MALL v4u, lds_sync_wg, 16.6 KiB LDS -> 3 WGs/WGP!)
//     Exact same signature & outputs as moe_dn_bm64!
//     Grid: (16, max_tiles, 1), Local: (256, 1, 1)
// =============================================================================
#ifdef KERN_moe_dn_bm64_v24
GLOBAL WG256
void moe_dn_bm64_v24(const u8* __restrict__ W_layer,
                     const u8* __restrict__ inter_hi, const u8* __restrict__ inter_lo,
                     const half* __restrict__ inter_s, const half* __restrict__ pair_wt,
                     const int* __restrict__ tiles, const int* __restrict__ ntiles,
                     half* __restrict__ ye_out) {
  const int ti = GY;
  if (ti >= *ntiles) return;

  LDS v4u  sa_hi[2][128]; // 4 KiB
  LDS v4u  sa_lo[2][128]; // 4 KiB
  LDS v4u  sb[2][256];    // 8 KiB -> 16.6 KiB total (3 WGs/WGP!)
  LDS half s_is[64 * 4];
  LDS half s_wt[64];

  const int tid = TID, wave = tid >> 5, lane = tid & 31, col = lane & 15, hi = lane >> 4;
  const int n128 = GX;
  const int ex = tiles[ti * 3 + 0], base = tiles[ti * 3 + 1], count = tiles[ti * 3 + 2];

  s_is[tid] = ((tid >> 2) < count) ? inter_s[(long)(base + (tid >> 2)) * 4 + (tid & 3)] : (half)0.0f;
  if (tid < 64) s_wt[tid] = (tid < count) ? pair_wt[base + tid] : (half)0.0f;

  const u8*  exp_p = W_layer + (u64)ex * Q4_EXP_STRIDE;
  const u8*  dn_q  = exp_p + Q4_DN_Q_OFF + (u64)n128 * (8ull * 4096ull);
  const u16* dn_s  = (const u16*)(exp_p + Q4_DN_S_OFF) + (u64)n128 * (4ull * 128ull);

  const int a_loc = tid & 127, ra = a_loc >> 1, ca = a_loc & 1;
  const bool valid_a = (ra < count);
  const u64 a_off = (u64)(base + ra) * 256ull + (u64)(ca * 16);

  auto stage_k64 = [&](int slot, int k64) {
    commit_128x32B_256t(load_t_v4u(dn_q + (u64)k64 * 4096ull + (u64)tid * 16ull), sb[slot], tid);
    if (tid < 128) {
      v4u av = valid_a ? load_t_v4u(inter_hi + a_off + (u64)(k64 * 32)) : (v4u){0u,0u,0u,0u};
      commit_128x32B_256t(av, sa_hi[slot], a_loc);
    } else {
      v4u av = valid_a ? load_t_v4u(inter_lo + a_off + (u64)(k64 * 32)) : (v4u){0u,0u,0u,0u};
      commit_128x32B_256t(av, sa_lo[slot], a_loc);
    }
  };

  v8f acc_f[2][2] = {};
  stage_k64(0, 0);
  lds_sync_wg();

  const int wm = (wave >> 2) * 32, wn = (wave & 3) * 32;
  const int rm0 = wm + col, rm1 = wm + 16 + col, rn0 = wn + col, rn1 = wn + 16 + col;
  const int idx_m0 = rm0 * 2 + (hi ^ ((rm0 >> 2) & 1));
  const int idx_m1 = rm1 * 2 + (hi ^ ((rm1 >> 2) & 1));
  const int idx_n0 = rn0 * 2 + (hi ^ ((rn0 >> 2) & 1));
  const int idx_n1 = rn1 * 2 + (hi ^ ((rn1 >> 2) & 1));

  #pragma nounroll
  for (int k64 = 0; k64 < 8; ++k64) {
    const int slot = k64 & 1, nxt = slot ^ 1, g128 = k64 >> 1, is_hi64 = k64 & 1;
    if (k64 + 1 < 8) stage_k64(nxt, k64 + 1);
    const v4u b0 = sb[slot][idx_n0], b1 = sb[slot][idx_n1];
    const u16* sd_p = dn_s + g128 * 128;
    const float sw0 = is_hi64 ? ue4m3_hi_f32(sd_p[rn0]) : ue4m3_lo_f32(sd_p[rn0]);
    const float sw1 = is_hi64 ? ue4m3_hi_f32(sd_p[rn1]) : ue4m3_lo_f32(sd_p[rn1]);

    if (wm < count) {
      const v4u ah = sa_hi[slot][idx_m0], al = sa_lo[slot][idx_m0];
      v8i c0 = {}, c1 = {};
      c0 = wmma_iu4_ss((v2i){(int)ah[0], (int)ah[1]}, (v2i){(int)b0[0], (int)b0[1]}, c0);
      c1 = wmma_iu4_ss((v2i){(int)ah[0], (int)ah[1]}, (v2i){(int)b1[0], (int)b1[1]}, c1);
      c0 = wmma_iu4_ss((v2i){(int)ah[2], (int)ah[3]}, (v2i){(int)b0[2], (int)b0[3]}, c0);
      c1 = wmma_iu4_ss((v2i){(int)ah[2], (int)ah[3]}, (v2i){(int)b1[2], (int)b1[3]}, c1);
      #pragma unroll
      for (int r = 0; r < 8; ++r) { c0[r] <<= 4; c1[r] <<= 4; }
      c0 = wmma_iu4_us((v2i){(int)al[0], (int)al[1]}, (v2i){(int)b0[0], (int)b0[1]}, c0);
      c1 = wmma_iu4_us((v2i){(int)al[0], (int)al[1]}, (v2i){(int)b1[0], (int)b1[1]}, c1);
      c0 = wmma_iu4_us((v2i){(int)al[2], (int)al[3]}, (v2i){(int)b0[2], (int)b0[3]}, c0);
      c1 = wmma_iu4_us((v2i){(int)al[2], (int)al[3]}, (v2i){(int)b1[2], (int)b1[3]}, c1);
      #pragma unroll
      for (int r = 0; r < 8; ++r) {
        float sh = (float)s_is[(wm + hi * 8 + r) * 4 + g128];
        acc_f[0][0][r] = __builtin_fmaf((float)c0[r], sh * sw0, acc_f[0][0][r]);
        acc_f[0][1][r] = __builtin_fmaf((float)c1[r], sh * sw1, acc_f[0][1][r]);
      }
    }
    if (wm + 16 < count) {
      const v4u ah = sa_hi[slot][idx_m1], al = sa_lo[slot][idx_m1];
      v8i c0 = {}, c1 = {};
      c0 = wmma_iu4_ss((v2i){(int)ah[0], (int)ah[1]}, (v2i){(int)b0[0], (int)b0[1]}, c0);
      c1 = wmma_iu4_ss((v2i){(int)ah[0], (int)ah[1]}, (v2i){(int)b1[0], (int)b1[1]}, c1);
      c0 = wmma_iu4_ss((v2i){(int)ah[2], (int)ah[3]}, (v2i){(int)b0[2], (int)b0[3]}, c0);
      c1 = wmma_iu4_ss((v2i){(int)ah[2], (int)ah[3]}, (v2i){(int)b1[2], (int)b1[3]}, c1);
      #pragma unroll
      for (int r = 0; r < 8; ++r) { c0[r] <<= 4; c1[r] <<= 4; }
      c0 = wmma_iu4_us((v2i){(int)al[0], (int)al[1]}, (v2i){(int)b0[0], (int)b0[1]}, c0);
      c1 = wmma_iu4_us((v2i){(int)al[0], (int)al[1]}, (v2i){(int)b1[0], (int)b1[1]}, c1);
      c0 = wmma_iu4_us((v2i){(int)al[2], (int)al[3]}, (v2i){(int)b0[2], (int)b0[3]}, c0);
      c1 = wmma_iu4_us((v2i){(int)al[2], (int)al[3]}, (v2i){(int)b1[2], (int)b1[3]}, c1);
      #pragma unroll
      for (int r = 0; r < 8; ++r) {
        float sh = (float)s_is[(wm + 16 + hi * 8 + r) * 4 + g128];
        acc_f[1][0][r] = __builtin_fmaf((float)c0[r], sh * sw0, acc_f[1][0][r]);
        acc_f[1][1][r] = __builtin_fmaf((float)c1[r], sh * sw1, acc_f[1][1][r]);
      }
    }
    lds_sync_wg();
  }

  #pragma unroll
  for (int i = 0; i < 2; ++i)
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
      int d_col = n128 * 128 + wn + j * 16 + col;
      #pragma unroll
      for (int r = 0; r < 8; ++r) {
        int r_loc = wm + i * 16 + hi * 8 + r;
        if (r_loc < count) ye_out[(long)(base + r_loc) * 2048 + d_col] = clamp_h(acc_f[i][j][r] * (float)s_wt[r_loc]);
      }
    }
}
#endif

// =============================================================================
// 14) High-Occupancy HC Down G128 (BM=64, BN=128, GX in {0,1}, 512t, 26.1 KiB LDS -> 2 WGs/WGP!)
//     Exact same signature & FP32 bit-exact G128 outputs as pd_hc_down_act_g128_v24!
//     Grid: (2, (M + 63) / 64, 1), Local: (512, 1, 1)
// =============================================================================
#ifdef KERN_pd_hc_down_act_g128_fast_v24
GLOBAL WG512
void pd_hc_down_act_g128_fast_v24(const i8* __restrict__ xn_i8, const float* __restrict__ xs,
                                  const i8* __restrict__ w_di, const float* __restrict__ s_di,
                                  i8* __restrict__ lo_i8, float* __restrict__ ls2, float* __restrict__ inj,
                                  int M, int write_inj) {
  union HcDownFastLds {
    struct {
      v4u sa[2][64 * 4];  // 8 KiB
      v4u sb[2][128 * 4]; // 16 KiB -> 24 KiB!
    } gemm;
    float s_lo[32 * 128]; // 16 KiB reused in 2 passes (FP32 bit-exact!)
  };
  LDS HcDownFastLds lds;
  LDS v4u   sb_inj[2][4 * 4]; // 512 B for 4 inj cols (256..259)
  LDS float s_xs[64 * 4];     // 1 KiB
  LDS float s_sw[128];        // 512 B
  LDS float s_sw_inj[4];      // 16 B -> TOTAL ~26.1 KiB (2 WGs/WGP, 32 waves/WGP!)

  const int tid = TID, wave = tid >> 5, lane = tid & 31, col = lane & 15, hi = lane >> 4;
  const int grp2 = GX, m0 = GY * 64;
  const int n_base = grp2 * 128;
  const int wm = (wave >> 2) * 16, wn = (wave & 3) * 32;

  if (tid < 256) {
    int r = tid >> 2, c = tid & 3;
    s_xs[tid] = (m0 + r < M) ? xs[(m0 + r) * 4 + c] : 0.0f;
  }
  if (tid < 128) s_sw[tid] = s_di[n_base + tid] * 0.25f;
  if (tid < 4 && grp2 == 1 && write_inj) s_sw_inj[tid] = s_di[256 + tid] * 0.25f;

  const int ra = tid >> 2, ca = tid & 3;
  const int a_swz = ra * 4 + (ca ^ ((ra >> 1) & 3));
  const bool a_valid = (tid < 256) && (m0 + ra < M);
  const u64 a_row_off = (u64)(m0 + ra) * 8192ull + (u64)(ca * 16);

  const int rb = tid >> 2, cb = tid & 3;
  const int b_swz = rb * 4 + (cb ^ ((rb >> 1) & 3));
  const u64 b_off = (u64)(n_base + rb) * 8192ull + (u64)(cb * 16);

  const bool do_inj_load = (grp2 == 1 && write_inj && tid < 16);
  const int ri = tid >> 2, ci = tid & 3;
  const int i_swz = ri * 4 + (ci ^ ((ri >> 1) & 3));
  const u64 i_off = (u64)(256 + ri) * 8192ull + (u64)(ci * 16);

  const int rm = wm + col, rn0 = wn + col, rn1 = wn + 16 + col;
  const int a_sw = (rm >> 1) & 3, b_sw0 = (rn0 >> 1) & 3, b_sw1 = (rn1 >> 1) & 3;
  const bool do_inj_wave = (grp2 == 1 && write_inj && wn == 0);

  v8f acc_f[2] = {};
  v8f inj_f = {};

  #pragma nounroll
  for (int c = 0; c < 4; ++c) {
    const u64 k_base = (u64)(c * 2048);
    if (tid < 256) lds.gemm.sa[0][a_swz] = a_valid ? load_t_v4u(xn_i8 + a_row_off + k_base) : (v4u){0u,0u,0u,0u};
    lds.gemm.sb[0][b_swz] = load_t_v4u(w_di + b_off + k_base);
    if (do_inj_load) sb_inj[0][i_swz] = load_t_v4u(w_di + i_off + k_base);
    lds_sync_wg();

    v8i acc_i[2] = {};
    v8i inj_i = {};
    #pragma nounroll
    for (int k64 = 0; k64 < 32; ++k64) {
      const int slot = k64 & 1, nxt = slot ^ 1;
      if (k64 + 1 < 32) {
        const u64 ko = k_base + (u64)((k64 + 1) * 64);
        if (tid < 256) lds.gemm.sa[nxt][a_swz] = a_valid ? load_t_v4u(xn_i8 + a_row_off + ko) : (v4u){0u,0u,0u,0u};
        lds.gemm.sb[nxt][b_swz] = load_t_v4u(w_di + b_off + ko);
        if (do_inj_load) sb_inj[nxt][i_swz] = load_t_v4u(w_di + i_off + ko);
      }
      const v2i* sa_v2 = (const v2i*)lds.gemm.sa[slot];
      const v2i* sb_v2 = (const v2i*)lds.gemm.sb[slot];
      const v2i* si_v2 = (const v2i*)sb_inj[slot];
      #pragma unroll
      for (int s = 0; s < 4; ++s) {
        const v2i a  = sa_v2[(rm  * 4 + (s ^ a_sw))  * 2 + hi];
        const v2i b0 = sb_v2[(rn0 * 4 + (s ^ b_sw0)) * 2 + hi];
        const v2i b1 = sb_v2[(rn1 * 4 + (s ^ b_sw1)) * 2 + hi];
        acc_i[0] = wmma_iu8(a, b0, acc_i[0]);
        acc_i[1] = wmma_iu8(a, b1, acc_i[1]);
        if (do_inj_wave) {
          const v2i bi = (col < 4) ? si_v2[(col * 4 + (s ^ ((col >> 1) & 3))) * 2 + hi] : (v2i){0, 0};
          inj_i = wmma_iu8(a, bi, inj_i);
        }
      }
      lds_sync_wg();
    }
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
      const float sx = s_xs[(wm + hi * 8 + g) * 4 + c];
      acc_f[0][g] = __builtin_fmaf((float)acc_i[0][g], sx, acc_f[0][g]);
      acc_f[1][g] = __builtin_fmaf((float)acc_i[1][g], sx, acc_f[1][g]);
      if (do_inj_wave) inj_f[g] = __builtin_fmaf((float)inj_i[g], sx, inj_f[g]);
    }
  }

  if (do_inj_wave && col < 4) {
    const float sw = s_sw_inj[col];
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
      int m = m0 + wm + hi * 8 + g;
      if (m < M) inj[m * 4 + col] = inj_f[g] * sw;
    }
  }

  // 2-pass FP32 bit-exact G128 quantize (pass 0 = rows 0..31, pass 1 = rows 32..63)!
  #pragma nounroll
  for (int pass = 0; pass < 2; ++pass) {
    const int p_off = pass * 32;
    if (wm >= p_off && wm < p_off + 32) {
      #pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int n = wn + j * 16 + col;
        const float sw = s_sw[n];
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
          int r_sub = (wm - p_off) + hi * 8 + g;
          lds.s_lo[r_sub * 128 + n] = fast_silu(acc_f[j][g] * sw);
        }
      }
    }
    lds_sync_wg();
    #pragma nounroll
    for (int rr = 0; rr < 2; ++rr) {
      const int r_sub = wave * 2 + rr;
      const int m = m0 + p_off + r_sub;
      if (m < M) {
        const v4f v = *(const v4f*)(lds.s_lo + r_sub * 128 + lane * 4);
        float mx = __builtin_fmaxf(__builtin_fmaxf(__builtin_fabsf(v[0]), __builtin_fabsf(v[1])),
                                   __builtin_fmaxf(__builtin_fabsf(v[2]), __builtin_fabsf(v[3])));
        mx = wave_max(mx, lane);
        if (lane == 0) ls2[(long)m * 2 + grp2] = mx > 0.0f ? (mx * (1.0f / 127.0f)) : 1.0f;
        float inv = mx > 0.0f ? (127.0f / mx) : 0.0f;
        u32 pk = ((u32)(u8)quant_s8(v[0]*inv))       | ((u32)(u8)quant_s8(v[1]*inv) << 8) |
                 ((u32)(u8)quant_s8(v[2]*inv) << 16) | ((u32)(u8)quant_s8(v[3]*inv) << 24);
        *(u32*)(lo_i8 + (long)m * 256 + n_base + lane * 4) = pk;
      }
    }
    if (pass == 0) lds_sync_wg();
  }
}
#endif

// =============================================================================
// 15) MoE GU BM=128 W4A8 V2.4 (Double-Buf sa_hi/sa_lo/sb_g/sb_u + 1 barrier/k64)
//     512t = 16 waves = 4M (32 rows/wave) x 4N (32 cols/wave) -> 128 rows/tile!
//     Cuts M=4096 MoE ntiles ~656 -> ~380 (-42% MoE DRAM weight reads!), bit-exact!
//     Exact same signature & outputs as moe_gu_bm64_w4a8_v24!
//     Grid: (4, max_tiles, 1), Local: (512, 1, 1) -> 36.5 KiB LDS (2 WGs/WGP!)
// =============================================================================
#ifdef KERN_moe_gu_bm128_w4a8_v24
GLOBAL WG512
void moe_gu_bm128_w4a8_v24(const u8* __restrict__ W_layer,
                           const u8* __restrict__ X_hi, const u8* __restrict__ X_lo,
                           const half* __restrict__ sX,
                           const int* __restrict__ sorted_pairs,
                           const int* __restrict__ tiles, const int* __restrict__ ntiles,
                           u8* __restrict__ inter_hi, u8* __restrict__ inter_lo,
                           half* __restrict__ inter_s,
                           int fwht_tag) {
  const int ti = GY;
  if (ti >= *ntiles) return;

  union MoeGuA8Bm128Lds {
    struct {
      v4u sa_hi[2][256]; // 8 KiB
      v4u sa_lo[2][256]; // 8 KiB
      v4u sb_g[2][256];  // 8 KiB
      v4u sb_u[2][256];  // 8 KiB -> 32 KiB!
    } kbuf;
    float h_lds[32 * 128]; // 16 KiB reused in epilogue (up to 4 passes of 32 rows)!
  };
  LDS MoeGuA8Bm128Lds lds;
  LDS int  s_tok[128];        // 512 B
  LDS half s_xs_T[16 * 128];  // 4 KiB transposed [g128, row] for 1-op ds_load_b128 + dequant_tile_mix_vopd!

  const int tid = TID, wave = tid >> 5, lane = tid & 31, col = lane & 15, hi = lane >> 4;
  const int gf = GX;
  const int ex = tiles[ti * 3 + 0], base = tiles[ti * 3 + 1], count = tiles[ti * 3 + 2];

  if (tid < 128) {
    int pr = (tid < count) ? sorted_pairs[base + tid] : -1;
    s_tok[tid] = (pr >= 0) ? (pr >> 3) : -1;
  }
  lds_sync_wg();
  #pragma unroll
  for (int i = tid; i < 128 * 16; i += 512) {
    int r = i >> 4, g = i & 15;
    int tk = s_tok[r];
    s_xs_T[g * 128 + r] = (tk >= 0) ? sX[(long)tk * 16 + g] : (half)0.0f;
  }

  // tid < 256 loads X_hi[128, 32B] & sb_g[128, 32B]; tid >= 256 loads X_lo[128, 32B] & sb_u[128, 32B]!
  const int a_loc = tid & 255;
  const int my_a_r = a_loc >> 1, my_a_c = a_loc & 1;
  const int my_tok = s_tok[my_a_r];

  const u8*  exp_p = W_layer + (u64)ex * Q4_EXP_STRIDE;
  const u8*  gf_q  = exp_p + Q4_GU_Q_OFF + (u64)gf * (32ull * 8192ull);
  const u16* gf_s  = (const u16*)(exp_p + Q4_GU_S_OFF) + (u64)gf * (16ull * 256ull);

  auto stage_k64 = [&](int slot, int k64) {
    const v4u wv = load_t_v4u(gf_q + (u64)k64 * 8192ull + (u64)tid * 16ull);
    const u64 a_off = (u64)my_tok * 1024ull + (u64)(k64 * 32 + my_a_c * 16);
    if (tid < 256) {
      commit_128x32B_256t(wv, lds.kbuf.sb_g[slot], tid);
      v4u av = (my_tok >= 0) ? load_t_v4u(X_hi + a_off) : (v4u){0u,0u,0u,0u};
      commit_128x32B_256t(av, lds.kbuf.sa_hi[slot], a_loc);
    } else {
      commit_128x32B_256t(wv, lds.kbuf.sb_u[slot], tid - 256);
      v4u av = (my_tok >= 0) ? load_t_v4u(X_lo + a_off) : (v4u){0u,0u,0u,0u};
      commit_128x32B_256t(av, lds.kbuf.sa_lo[slot], a_loc);
    }
  };

  stage_k64(0, 0);
  lds_sync_wg();

  const int wm = (wave >> 2) * 32, wn = (wave & 3) * 32;
  const int rm0 = wm + col, rn0 = wn + col;
  const int idx_m0 = rm0 * 2 + (hi ^ ((rm0 >> 2) & 1));
  const int idx_n0 = rn0 * 2 + (hi ^ ((rn0 >> 2) & 1));

  v8f acc_g[2][2] = {}, acc_u[2][2] = {};
  const bool act0 = (wm < count), act1 = (wm + 16 < count);

  auto run_tile = [&](const v4u& ah, const v4u& al, const v4u& b, u16 pg, int is_hi64, v4u sx_pk, v8f& acc) {
    v8i c = {};
    c = wmma_iu4_ss((v2i){(int)ah[0], (int)ah[1]}, (v2i){(int)b[0], (int)b[1]}, c);
    c = wmma_iu4_ss((v2i){(int)ah[2], (int)ah[3]}, (v2i){(int)b[2], (int)b[3]}, c);
    #pragma unroll
    for (int r = 0; r < 8; ++r) c[r] <<= 4;
    c = wmma_iu4_us((v2i){(int)al[0], (int)al[1]}, (v2i){(int)b[0], (int)b[1]}, c);
    c = wmma_iu4_us((v2i){(int)al[2], (int)al[3]}, (v2i){(int)b[2], (int)b[3]}, c);
    u32 sw_h = is_hi64 ? ((u32)(pg & 0xFF00u) >> 1) : ((u32)(pg & 0x00FFu) << 7);
    dequant_tile_mix_vopd(acc, c, sx_pk, sw_h);
  };

  #pragma nounroll
  for (int k64 = 0; k64 < 32; ++k64) {
    const int slot = k64 & 1, nxt = slot ^ 1, g128 = k64 >> 1, is_hi64 = k64 & 1;
    if (k64 + 1 < 32) stage_k64(nxt, k64 + 1);
    if (act0) {
      const u16* sg_p = gf_s + g128 * 256;
      const u16* su_p = sg_p + 128;
      {
        const v4u ah = lds.kbuf.sa_hi[slot][idx_m0], al = lds.kbuf.sa_lo[slot][idx_m0];
        const v4u sx0 = *(const v4u*)(s_xs_T + g128 * 128 + wm + hi * 8);
        run_tile(ah, al, lds.kbuf.sb_g[slot][idx_n0],      sg_p[rn0],      is_hi64, sx0, acc_g[0][0]);
        run_tile(ah, al, lds.kbuf.sb_g[slot][idx_n0 + 32], sg_p[rn0 + 16], is_hi64, sx0, acc_g[0][1]);
        run_tile(ah, al, lds.kbuf.sb_u[slot][idx_n0],      su_p[rn0],      is_hi64, sx0, acc_u[0][0]);
        run_tile(ah, al, lds.kbuf.sb_u[slot][idx_n0 + 32], su_p[rn0 + 16], is_hi64, sx0, acc_u[0][1]);
      }
      if (act1) {
        const v4u ah = lds.kbuf.sa_hi[slot][idx_m0 + 32], al = lds.kbuf.sa_lo[slot][idx_m0 + 32];
        const v4u sx1 = *(const v4u*)(s_xs_T + g128 * 128 + wm + 16 + hi * 8);
        run_tile(ah, al, lds.kbuf.sb_g[slot][idx_n0],      sg_p[rn0],      is_hi64, sx1, acc_g[1][0]);
        run_tile(ah, al, lds.kbuf.sb_g[slot][idx_n0 + 32], sg_p[rn0 + 16], is_hi64, sx1, acc_g[1][1]);
        run_tile(ah, al, lds.kbuf.sb_u[slot][idx_n0],      su_p[rn0],      is_hi64, sx1, acc_u[1][0]);
        run_tile(ah, al, lds.kbuf.sb_u[slot][idx_n0 + 32], su_p[rn0 + 16], is_hi64, sx1, acc_u[1][1]);
      }
    }
    lds_sync_wg();
  }

  // Collapse SwiGLU in-place into acc_g[2][2] BEFORE pass loop -> frees 32 VGPRs (acc_u) before FWHT!
  if (act0) {
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
      #pragma unroll
      for (int j = 0; j < 2; ++j)
        #pragma unroll
        for (int r = 0; r < 8; ++r)
          acc_g[mi][j][r] = fast_silu(acc_g[mi][j][r]) * acc_u[mi][j][r];
  }
  __builtin_amdgcn_sched_barrier(0);

  // Up to 4 passes of 32 rows reusing h_lds[32*128]!
  const int n_passes = (count + 31) >> 5;
  #pragma nounroll
  for (int pass = 0; pass < n_passes; ++pass) {
    const int p_off = pass * 32;
    if (wm == p_off) {
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
          int c_loc = wn + j * 16 + col;
          #pragma unroll
          for (int r = 0; r < 8; ++r) {
            int r_sub = mi * 16 + hi * 8 + r;
            int r_tot = p_off + r_sub;
            lds.h_lds[r_sub * 128 + c_loc] = (r_tot < count) ? acc_g[mi][j][r] : 0.0f;
          }
        }
      }
    }
    lds_sync_wg();
    #pragma nounroll
    for (int rr = 0; rr < 2; ++rr) {
      int r_sub = wave * 2 + rr, r_tot = p_off + r_sub;
      if (r_tot < count) {
        int pos = base + r_tot;
        v4f v = *(const v4f*)(lds.h_lds + r_sub * 128 + lane * 4);
        u32 col_e = (u32)(gf * 128 + lane * 4);
        __asm__ volatile("" : "+v"(col_e));
        fwht128_lane(v, lane, (u32)fwht_tag, col_e);
        float amax = __builtin_fmaxf(__builtin_fmaxf(__builtin_fabsf(v[0]), __builtin_fabsf(v[1])),
                                     __builtin_fmaxf(__builtin_fabsf(v[2]), __builtin_fabsf(v[3])));
        amax = wave_max(amax, lane);
        half sh = amax > 0.0f ? (half)(amax * (1.0f / 127.0f)) : (half)1.0f;
        if (lane == 0) inter_s[(long)pos * 4 + gf] = sh;
        float inv = (amax > 0.0f && (float)sh > 0.0f) ? (1.0f / (float)sh) : 0.0f;
        i8 q[4] = { quant_s8(v[0]*inv), quant_s8(v[1]*inv), quant_s8(v[2]*inv), quant_s8(v[3]*inv) };
        u8* hp = inter_hi + (long)pos * 256 + gf * 64 + lane * 2;
        u8* lp = inter_lo + (long)pos * 256 + gf * 64 + lane * 2;
        hp[0] = (u8)(((q[0] >> 4) & 0xF) | (((q[1] >> 4) & 0xF) << 4));
        hp[1] = (u8)(((q[2] >> 4) & 0xF) | (((q[3] >> 4) & 0xF) << 4));
        lp[0] = (u8)((q[0] & 0xF) | ((q[1] & 0xF) << 4));
        lp[1] = (u8)((q[2] & 0xF) | ((q[3] & 0xF) << 4));
      }
    }
    if (pass + 1 < n_passes) lds_sync_wg();
  }
}
#endif

// =============================================================================
// 16) MoE Down BM=128 W4A8 V2.4 (Double-Buf sa_hi/sa_lo/sb + 1 barrier/k64, 512t)
//     16 waves = 4M (32 rows/wave) x 4N (32 cols/wave), 25.25 KiB LDS -> 2 WGs/WGP!
//     Exact same signature & bit-exact outputs as moe_dn_bm64_v24!
//     Grid: (16, max_tiles, 1), Local: (512, 1, 1)
// =============================================================================
#ifdef KERN_moe_dn_bm128_v24
GLOBAL WG512
void moe_dn_bm128_v24(const u8* __restrict__ W_layer,
                      const u8* __restrict__ inter_hi, const u8* __restrict__ inter_lo,
                      const half* __restrict__ inter_s, const half* __restrict__ pair_wt,
                      const int* __restrict__ tiles, const int* __restrict__ ntiles,
                      half* __restrict__ ye_out) {
  const int ti = GY;
  if (ti >= *ntiles) return;

  LDS v4u  sa_hi[2][256]; // 8 KiB
  LDS v4u  sa_lo[2][256]; // 8 KiB
  LDS v4u  sb[2][256];    // 8 KiB
  LDS half s_is[128 * 4]; // 1 KiB
  LDS half s_wt[128];     // 256 B -> 25.25 KiB total (2 WGs/WGP!)

  const int tid = TID, wave = tid >> 5, lane = tid & 31, col = lane & 15, hi = lane >> 4;
  const int n128 = GX;
  const int ex = tiles[ti * 3 + 0], base = tiles[ti * 3 + 1], count = tiles[ti * 3 + 2];

  s_is[tid] = ((tid >> 2) < count) ? inter_s[(long)(base + (tid >> 2)) * 4 + (tid & 3)] : (half)0.0f;
  if (tid < 128) s_wt[tid] = (tid < count) ? pair_wt[base + tid] : (half)0.0f;

  const u8*  exp_p = W_layer + (u64)ex * Q4_EXP_STRIDE;
  const u8*  dn_q  = exp_p + Q4_DN_Q_OFF + (u64)n128 * (8ull * 4096ull);
  const u16* dn_s  = (const u16*)(exp_p + Q4_DN_S_OFF) + (u64)n128 * (4ull * 128ull);

  const int a_loc = tid & 255, ra = a_loc >> 1, ca = a_loc & 1;
  const bool valid_a = (ra < count);
  const u64 a_off = (u64)(base + ra) * 256ull + (u64)(ca * 16);

  auto stage_k64 = [&](int slot, int k64) {
    if (tid < 256) {
      commit_128x32B_256t(load_t_v4u(dn_q + (u64)k64 * 4096ull + (u64)tid * 16ull), sb[slot], tid);
      v4u av = valid_a ? load_t_v4u(inter_hi + a_off + (u64)(k64 * 32)) : (v4u){0u,0u,0u,0u};
      commit_128x32B_256t(av, sa_hi[slot], a_loc);
    } else {
      v4u av = valid_a ? load_t_v4u(inter_lo + a_off + (u64)(k64 * 32)) : (v4u){0u,0u,0u,0u};
      commit_128x32B_256t(av, sa_lo[slot], a_loc);
    }
  };

  v8f acc_f[2][2] = {};
  stage_k64(0, 0);
  lds_sync_wg();

  const int wm = (wave >> 2) * 32, wn = (wave & 3) * 32;
  const int rm0 = wm + col, rm1 = wm + 16 + col, rn0 = wn + col, rn1 = wn + 16 + col;
  const int idx_m0 = rm0 * 2 + (hi ^ ((rm0 >> 2) & 1));
  const int idx_m1 = rm1 * 2 + (hi ^ ((rm1 >> 2) & 1));
  const int idx_n0 = rn0 * 2 + (hi ^ ((rn0 >> 2) & 1));
  const int idx_n1 = rn1 * 2 + (hi ^ ((rn1 >> 2) & 1));

  #pragma nounroll
  for (int k64 = 0; k64 < 8; ++k64) {
    const int slot = k64 & 1, nxt = slot ^ 1, g128 = k64 >> 1, is_hi64 = k64 & 1;
    if (k64 + 1 < 8) stage_k64(nxt, k64 + 1);
    const v4u b0 = sb[slot][idx_n0], b1 = sb[slot][idx_n1];
    const u16* sd_p = dn_s + g128 * 128;
    const float sw0 = is_hi64 ? ue4m3_hi_f32(sd_p[rn0]) : ue4m3_lo_f32(sd_p[rn0]);
    const float sw1 = is_hi64 ? ue4m3_hi_f32(sd_p[rn1]) : ue4m3_lo_f32(sd_p[rn1]);

    if (wm < count) {
      const v4u ah = sa_hi[slot][idx_m0], al = sa_lo[slot][idx_m0];
      v8i c0 = {}, c1 = {};
      c0 = wmma_iu4_ss((v2i){(int)ah[0], (int)ah[1]}, (v2i){(int)b0[0], (int)b0[1]}, c0);
      c1 = wmma_iu4_ss((v2i){(int)ah[0], (int)ah[1]}, (v2i){(int)b1[0], (int)b1[1]}, c1);
      c0 = wmma_iu4_ss((v2i){(int)ah[2], (int)ah[3]}, (v2i){(int)b0[2], (int)b0[3]}, c0);
      c1 = wmma_iu4_ss((v2i){(int)ah[2], (int)ah[3]}, (v2i){(int)b1[2], (int)b1[3]}, c1);
      #pragma unroll
      for (int r = 0; r < 8; ++r) { c0[r] <<= 4; c1[r] <<= 4; }
      c0 = wmma_iu4_us((v2i){(int)al[0], (int)al[1]}, (v2i){(int)b0[0], (int)b0[1]}, c0);
      c1 = wmma_iu4_us((v2i){(int)al[0], (int)al[1]}, (v2i){(int)b1[0], (int)b1[1]}, c1);
      c0 = wmma_iu4_us((v2i){(int)al[2], (int)al[3]}, (v2i){(int)b0[2], (int)b0[3]}, c0);
      c1 = wmma_iu4_us((v2i){(int)al[2], (int)al[3]}, (v2i){(int)b1[2], (int)b1[3]}, c1);
      #pragma unroll
      for (int r = 0; r < 8; ++r) {
        float sh = (float)s_is[(wm + hi * 8 + r) * 4 + g128];
        acc_f[0][0][r] = __builtin_fmaf((float)c0[r], sh * sw0, acc_f[0][0][r]);
        acc_f[0][1][r] = __builtin_fmaf((float)c1[r], sh * sw1, acc_f[0][1][r]);
      }
    }
    if (wm + 16 < count) {
      const v4u ah = sa_hi[slot][idx_m1], al = sa_lo[slot][idx_m1];
      v8i c0 = {}, c1 = {};
      c0 = wmma_iu4_ss((v2i){(int)ah[0], (int)ah[1]}, (v2i){(int)b0[0], (int)b0[1]}, c0);
      c1 = wmma_iu4_ss((v2i){(int)ah[0], (int)ah[1]}, (v2i){(int)b1[0], (int)b1[1]}, c1);
      c0 = wmma_iu4_ss((v2i){(int)ah[2], (int)ah[3]}, (v2i){(int)b0[2], (int)b0[3]}, c0);
      c1 = wmma_iu4_ss((v2i){(int)ah[2], (int)ah[3]}, (v2i){(int)b1[2], (int)b1[3]}, c1);
      #pragma unroll
      for (int r = 0; r < 8; ++r) { c0[r] <<= 4; c1[r] <<= 4; }
      c0 = wmma_iu4_us((v2i){(int)al[0], (int)al[1]}, (v2i){(int)b0[0], (int)b0[1]}, c0);
      c1 = wmma_iu4_us((v2i){(int)al[0], (int)al[1]}, (v2i){(int)b1[0], (int)b1[1]}, c1);
      c0 = wmma_iu4_us((v2i){(int)al[2], (int)al[3]}, (v2i){(int)b0[2], (int)b0[3]}, c0);
      c1 = wmma_iu4_us((v2i){(int)al[2], (int)al[3]}, (v2i){(int)b1[2], (int)b1[3]}, c1);
      #pragma unroll
      for (int r = 0; r < 8; ++r) {
        float sh = (float)s_is[(wm + 16 + hi * 8 + r) * 4 + g128];
        acc_f[1][0][r] = __builtin_fmaf((float)c0[r], sh * sw0, acc_f[1][0][r]);
        acc_f[1][1][r] = __builtin_fmaf((float)c1[r], sh * sw1, acc_f[1][1][r]);
      }
    }
    lds_sync_wg();
  }

  #pragma unroll
  for (int i = 0; i < 2; ++i)
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
      int d_col = n128 * 128 + wn + j * 16 + col;
      #pragma unroll
      for (int r = 0; r < 8; ++r) {
        int r_loc = wm + i * 16 + hi * 8 + r;
        if (r_loc < count) ye_out[(long)(base + r_loc) * 2048 + d_col] = clamp_h(acc_f[i][j][r] * (float)s_wt[r_loc]);
      }
    }
}
#endif

// =============================================================================
// 17) High-Throughput Double-Buf 128x256 k64db INT8 W8A8 G128 GEMM (Shared Expert!)
//     Exact same 5-buffer + 3-scalar (M, N, K) signature as gemm_w8a8_g128_f16!
//     Uses 128-bit v4u loads + DPP swizzle + ds_read_b128 + wmma_iu8 (383 TOPS peak)
//     + exact per-G128 row-major sA[m, g] scaling (~1.0000 bit-exact INT8 parity, 0 extra VRAM!).
//     Grid: (((M + 127) / 128) * ((N + 255) / 256), 1, 1), Local: (512, 1, 1) -> 49 KiB LDS!
// =============================================================================
#ifdef KERN_gemm_w8a8_g128_128x256_k64db_v24
GLOBAL WG512
void gemm_w8a8_g128_128x256_k64db_v24(const i8* __restrict__ A, const half* __restrict__ sA,
                                      const i8* __restrict__ W, const float* __restrict__ sW,
                                      half* __restrict__ out, int M, int N, int K) {
  LDS v4u   sa[2][512];   // 16 KiB
  LDS v4u   sb[2][1024];  // 32 KiB
  LDS float l_sa[2][128]; //  1 KiB -> TOTAL 49 KiB!

  if (M <= 0 || N <= 0 || K <= 0) return;
  const int tid = TID;
  const int nm = (M + 127) >> 7, nn = (N + 255) >> 8;
  const int gx = GX, grp_n = 8;
  if (gx >= nm * nn) return;
  const int blk_t = nm * grp_n;
  const int b_id = gx / blk_t, b_rem = gx % blk_t;
  const int n_base = b_id * grp_n;
  const int n_w = (n_base + grp_n <= nn) ? grp_n : (nn - n_base);
  const int m0 = (b_rem / n_w) * 128;
  const int n0 = (n_base + (b_rem % n_w)) * 256;

  const i8* A_tile = A + (u64)m0 * (u64)K;
  const i8* W_tile = W + (u64)n0 * (u64)K;
  const int ra = tid >> 2, ca = tid & 3;
  const int rb0 = tid >> 2, rb1 = (tid + 512) >> 2, cb = tid & 3;
  const u32 a_off  = (u32)ra  * (u32)K + (u32)(ca * 16);
  const u32 b_off0 = (u32)rb0 * (u32)K + (u32)(cb * 16);
  const u32 b_off1 = (u32)rb1 * (u32)K + (u32)(cb * 16);
  const bool a_ok  = (m0 + ra < M);
  const bool b_ok0 = (n0 + rb0 < N), b_ok1 = (n0 + rb1 < N);
  const int ng128 = K >> 7;

  auto stage = [&](int sl, u32 ko) {
    {
      v4u v = a_ok ? load_t_v4u(A_tile + (a_off + ko)) : (v4u){0u,0u,0u,0u};
      const u32 r0 = dpp_swap_even_odd(((ca & 1) == 0) ? v[2] : v[0]);
      const u32 r1 = dpp_swap_even_odd(((ca & 1) == 0) ? v[3] : v[1]);
      sa[sl][ra * 4 + (ca ^ ((ra >> 1) & 3))] = ((ca & 1) == 0) ? (v4u){v[0], v[1], r0, r1} : (v4u){r0, r1, v[2], v[3]};
    }
    {
      v4u v = b_ok0 ? load_t_v4u(W_tile + (b_off0 + ko)) : (v4u){0u,0u,0u,0u};
      const u32 r0 = dpp_swap_even_odd(((cb & 1) == 0) ? v[2] : v[0]);
      const u32 r1 = dpp_swap_even_odd(((cb & 1) == 0) ? v[3] : v[1]);
      sb[sl][rb0 * 4 + (cb ^ ((rb0 >> 1) & 3))] = ((cb & 1) == 0) ? (v4u){v[0], v[1], r0, r1} : (v4u){r0, r1, v[2], v[3]};
    }
    {
      v4u v = b_ok1 ? load_t_v4u(W_tile + (b_off1 + ko)) : (v4u){0u,0u,0u,0u};
      const u32 r0 = dpp_swap_even_odd(((cb & 1) == 0) ? v[2] : v[0]);
      const u32 r1 = dpp_swap_even_odd(((cb & 1) == 0) ? v[3] : v[1]);
      sb[sl][rb1 * 4 + (cb ^ ((rb1 >> 1) & 3))] = ((cb & 1) == 0) ? (v4u){v[0], v[1], r0, r1} : (v4u){r0, r1, v[2], v[3]};
    }
  };

  stage(0, 0u);
  if (tid < 128) {
    l_sa[0][tid] = (m0 + tid < M) ? (float)sA[(u64)(m0 + tid) * (u64)ng128] : 0.0f;
  }
  lds_sync_wg();

  v8f acc_f[2][4] = {};
  const int wave = tid >> 5, lane = tid & 31, col = lane & 15, hi = lane >> 4;
  const int wm = (wave >> 2) * 32, wn = (wave & 3) * 64;
  const int rm0 = wm + col, rn0 = wn + col;
  const int swm = (rm0 >> 1) & 3, swn = (rn0 >> 1) & 3;
  const int a0_q0 = rm0 * 4 + (hi ^ swm),        a0_q1 = rm0 * 4 + ((2 + hi) ^ swm);
  const int a1_q0 = (rm0 + 16) * 4 + (hi ^ swm), a1_q1 = (rm0 + 16) * 4 + ((2 + hi) ^ swm);
  const int b0_q0 = rn0 * 4 + (hi ^ swn),        b0_q1 = rn0 * 4 + ((2 + hi) ^ swn);

  const int nk64 = K >> 6;
  #pragma nounroll
  for (int k64 = 0; k64 < nk64; ++k64) {
    const int slot = k64 & 1, nxt = slot ^ 1;
    const int g = k64 >> 1, g_slot = g & 1, g_nxt = g_slot ^ 1;
    if (k64 + 1 < nk64) stage(nxt, (u32)((k64 + 1) * 64));
    if (slot == 0 && (g + 1 < ng128) && tid < 128) {
      l_sa[g_nxt][tid] = (m0 + tid < M) ? (float)sA[(u64)(m0 + tid) * (u64)ng128 + (u64)(g + 1)] : 0.0f;
    }
    __builtin_amdgcn_sched_barrier(0);

    // 4 N-columns (j=0..3), 2 M-tiles (c0, c1 = 16 VGPRs) per column -> peak <= 116 VGPRs, 0 scratch!
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      v8i c0 = {}, c1 = {};
      #pragma unroll
      for (int q = 0; q < 2; ++q) {
        const v4u a0 = sa[slot][q == 0 ? a0_q0 : a0_q1];
        const v4u a1 = sa[slot][q == 0 ? a1_q0 : a1_q1];
        const v4u bj = sb[slot][(q == 0 ? b0_q0 : b0_q1) + j * 64];
        c0 = wmma_iu8((v2i){(int)a0[0], (int)a0[1]}, (v2i){(int)bj[0], (int)bj[1]}, c0);
        c1 = wmma_iu8((v2i){(int)a1[0], (int)a1[1]}, (v2i){(int)bj[0], (int)bj[1]}, c1);
        c0 = wmma_iu8((v2i){(int)a0[2], (int)a0[3]}, (v2i){(int)bj[2], (int)bj[3]}, c0);
        c1 = wmma_iu8((v2i){(int)a1[2], (int)a1[3]}, (v2i){(int)bj[2], (int)bj[3]}, c1);
        __builtin_amdgcn_sched_barrier(0);
      }
      #pragma unroll
      for (int r = 0; r < 8; ++r) {
        const float sx0 = l_sa[g_slot][wm + hi * 8 + r];
        const float sx1 = l_sa[g_slot][wm + 16 + hi * 8 + r];
        acc_f[0][j][r] = __builtin_fmaf((float)c0[r], sx0, acc_f[0][j][r]);
        acc_f[1][j][r] = __builtin_fmaf((float)c1[r], sx1, acc_f[1][j][r]);
      }
      __builtin_amdgcn_sched_barrier(0);
    }
    lds_sync_wg();
  }

  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    int n = n0 + wn + j * 16 + col;
    if (n < N) {
      float sw = sW[n];
      #pragma unroll
      for (int r = 0; r < 8; ++r) {
        int m_0 = m0 + wm + hi * 8 + r, m_1 = m_0 + 16;
        if (m_0 < M) out[(u64)m_0 * (u64)N + (u64)n] = clamp_h(acc_f[0][j][r] * sw);
        if (m_1 < M) out[(u64)m_1 * (u64)N + (u64)n] = clamp_h(acc_f[1][j][r] * sw);
      }
    }
  }
}
#endif

// =============================================================================
// 18) Double-Buffered 128x64 k32db FP16->FP32 GEMM for Router [288, 2048] & GDN BA [64, 2048]
//     Exact same 3-buffer + 3-scalar (M, N, K) signature as gemm_f16_f32!
//     4 WGs/WGP (24 KiB LDS, 256t), 1 barrier/k32, zero-bank-conflict v8h XOR swizzle!
//     Grid: ((N + 63) / 64, (M + 127) / 128, 1), Local: (256, 1, 1)
// =============================================================================
#ifdef KERN_gemm_f16_f32_128x64_v24
GLOBAL WG256
void gemm_f16_f32_128x64_v24(const half* __restrict__ A, const half* __restrict__ W,
                             float* __restrict__ out, int M, int N, int K) {
  LDS v8h sa[2][128 * 4]; // 16 KiB
  LDS v8h sb[2][64 * 4];  //  8 KiB -> 24 KiB (4 WGs/WGP = 32 waves/WGP!)

  if (M <= 0 || N <= 0 || K <= 0) return;
  const int tid = TID, wave = tid >> 5, lane = tid & 31, col = lane & 15, hi = lane >> 4;
  const int n0 = GX * 64, m0 = GY * 128;
  const int wm = (wave >> 1) * 32, wn = (wave & 1) * 32;

  const int ra0 = tid >> 2, ra1 = ra0 + 64, ca = tid & 3;
  const int rb = tid >> 2, cb = tid & 3;
  const int sa_swz0 = ra0 * 4 + (ca ^ ((ra0 >> 1) & 3));
  const int sa_swz1 = ra1 * 4 + (ca ^ ((ra1 >> 1) & 3));
  const int sb_swz  = rb  * 4 + (cb ^ ((rb  >> 1) & 3));
  const bool a_ok0 = (m0 + ra0 < M), a_ok1 = (m0 + ra1 < M), b_ok = (n0 + rb < N);
  const half* Ap0 = A + (u64)(m0 + ra0) * (u64)K + (u64)(ca * 8);
  const half* Ap1 = A + (u64)(m0 + ra1) * (u64)K + (u64)(ca * 8);
  const half* Wp  = W + (u64)(n0 + rb)  * (u64)K + (u64)(cb * 8);

  auto stage = [&](int sl, int k0) {
    sa[sl][sa_swz0] = a_ok0 ? *(const v8h*)(Ap0 + k0) : (v8h){};
    sa[sl][sa_swz1] = a_ok1 ? *(const v8h*)(Ap1 + k0) : (v8h){};
    sb[sl][sb_swz]  = b_ok  ? *(const v8h*)(Wp  + k0) : (v8h){};
  };

  v8f acc[2][2] = {};
  stage(0, 0);
  lds_sync_wg();

  const int rm0 = wm + col, rm1 = wm + 16 + col;
  const int rn0 = wn + col, rn1 = wn + 16 + col;
  const int swm = (rm0 >> 1) & 3, swn = (rn0 >> 1) & 3;
  const int nk32 = K >> 5;

  #pragma nounroll
  for (int k32 = 0; k32 < nk32; ++k32) {
    const int slot = k32 & 1, nxt = slot ^ 1;
    if (k32 + 1 < nk32) stage(nxt, (k32 + 1) * 32);
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int sub = h * 2 + hi;
      const v8h a0 = sa[slot][rm0 * 4 + (sub ^ swm)];
      const v8h a1 = sa[slot][rm1 * 4 + (sub ^ swm)];
      const v8h b0 = sb[slot][rn0 * 4 + (sub ^ swn)];
      const v8h b1 = sb[slot][rn1 * 4 + (sub ^ swn)];
      acc[0][0] = wmma_f16(a0, b0, acc[0][0]);
      acc[1][0] = wmma_f16(a1, b0, acc[1][0]);
      acc[0][1] = wmma_f16(a0, b1, acc[0][1]);
      acc[1][1] = wmma_f16(a1, b1, acc[1][1]);
    }
    lds_sync_wg();
  }

  #pragma unroll
  for (int j = 0; j < 2; ++j) {
    int n = n0 + wn + j * 16 + col;
    if (n < N) {
      #pragma unroll
      for (int g = 0; g < 8; ++g) {
        int m_0 = m0 + wm + hi * 8 + g, m_1 = m_0 + 16;
        if (m_0 < M) out[(u64)m_0 * (u64)N + (u64)n] = acc[0][j][g];
        if (m_1 < M) out[(u64)m_1 * (u64)N + (u64)n] = acc[1][j][g];
      }
    }
  }
}
#endif
