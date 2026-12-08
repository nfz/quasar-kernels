// =============================================================================
// gdn.hip — GDN V2.2 Linear Attention Kernels (5 kernels)
// =============================================================================
#ifndef R9700_V22_COMMON_HIPH
#include "common.hiph"
#endif
//     Grid: (64, (M + 63) / 64, 1), Local: (256, 1, 1) -> 4x fewer qkvz reads!
// =============================================================================
#ifdef KERN_gdn_conv_qk_v_v22
GLOBAL WG256
void gdn_conv_qk_v_v22(const half* __restrict__ qkvz, const float* __restrict__ conv_w,
                       const half* __restrict__ hist_in, half* __restrict__ hist_out,
                       half* __restrict__ Q_out, half* __restrict__ K_out, half* __restrict__ V_out,
                       int M, int reset) {
  LDS half  s_x[67 * 128]; // 16.75 KiB: 3 halo + 64 tokens x 128 channels!
  LDS float s_w[128 * 4];  //  2.00 KiB: 4-tap conv weights for this head!
  const int tid = TID, wave = tid >> 5, lane = tid & 31;
  const int grp = GX, t0 = GY * 64;
  const int ch_base = grp * 128;

  // Load conv weights (512 floats / 256t = 2)
  s_w[tid]       = conv_w[ch_base * 4 + tid];
  s_w[tid + 256] = conv_w[ch_base * 4 + tid + 256];

  // Coalesced v8h load of 67 rows x 128 halfs (= 67*16 = 1072 v8h -> 256t x 4..5)
  #pragma nounroll
  for (int idx = tid; idx < 67 * 16; idx += 256) {
    int r = idx >> 4, c8 = idx & 15;
    int t = t0 + r - 3;
    v8h xv = {};
    if (t >= 0 && t < M) {
      xv = *(const v8h*)(qkvz + (long)t * 12288 + ch_base + c8 * 8);
    } else if (t < 0 && !reset) {
      xv = *(const v8h*)(hist_in + (long)(3 + t) * 8192 + ch_base + c8 * 8);
    }
    *(v8h*)(s_x + r * 128 + c8 * 8) = xv;
  }
  sync_wg();

  // 8 waves process 8 tokens each = 64 tokens! Each lane owns 4 channels (32*4 = 128)
  const int cl = lane * 4;
  float w0[4], w1[4], w2[4], w3[4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    w0[i] = s_w[(cl + i) * 4 + 0];
    w1[i] = s_w[(cl + i) * 4 + 1];
    w2[i] = s_w[(cl + i) * 4 + 2];
    w3[i] = s_w[(cl + i) * 4 + 3];
  }

  #pragma nounroll
  for (int rr = 0; rr < 8; ++rr) {
    int r = wave * 8 + rr;
    int t = t0 + r;
    if (t < M) {
      v4h x0 = *(const v4h*)(s_x + (r + 0) * 128 + cl);
      v4h x1 = *(const v4h*)(s_x + (r + 1) * 128 + cl);
      v4h x2 = *(const v4h*)(s_x + (r + 2) * 128 + cl);
      v4h x3 = *(const v4h*)(s_x + (r + 3) * 128 + cl);
      float cv[4], sq = 0.0f;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        float u = (float)x0[i] * w0[i] + (float)x1[i] * w1[i] + (float)x2[i] * w2[i] + (float)x3[i] * w3[i];
        cv[i] = fast_silu(u);
        sq = __builtin_fmaf(cv[i], cv[i], sq);
      }
      if (grp < 32) {
        sq = wave_sum(sq, lane);
        float inv = __builtin_amdgcn_rsqf(sq + 1e-6f);
        if (grp < 16) inv *= Q4_INV_SQRT128;
        half* dst = (grp < 16 ? Q_out + ((long)grp * M + t) * 128
                              : K_out + ((long)(grp - 16) * M + t) * 128) + cl;
        v4h oh = { clamp_h(cv[0]*inv), clamp_h(cv[1]*inv), clamp_h(cv[2]*inv), clamp_h(cv[3]*inv) };
        *(v4h*)dst = oh;
      } else {
        half* dst = V_out + ((long)(grp - 32) * M + t) * 128 + cl;
        v4h oh = { clamp_h(cv[0]), clamp_h(cv[1]), clamp_h(cv[2]), clamp_h(cv[3]) };
        *(v4h*)dst = oh;
      }
      if (t == M - 1) {
        // Save last 3 raw tokens into hist_out[0..2, 8192] directly from s_x[r+1..r+3]!
        *(v4h*)(hist_out + 0L * 8192 + ch_base + cl) = x1;
        *(v4h*)(hist_out + 1L * 8192 + ch_base + cl) = x2;
        *(v4h*)(hist_out + 2L * 8192 + ch_base + cl) = x3;
      }
    }
  }
}
#endif

// =============================================================================
// 2B) GDN BA Chunk Prefix V2.2: Exact FP32 G_cum[32, NC, 64] & beta[32, NC, 64]
//     Grid: (32, NC, 1), Local: (64, 1, 1)
// =============================================================================
#ifdef KERN_gdn_ba_chunk_prefix_v22
GLOBAL WG64
void gdn_ba_chunk_prefix_v22(const float* __restrict__ ba, const float* __restrict__ dt_bias,
                             const float* __restrict__ ssm_a,
                             float* __restrict__ G_cum, float* __restrict__ beta_out,
                             int M, int NC) {
  LDS float s_g[64];
  const int hv = GX, nc = GY, tid = TID, lane = tid & 31, w = tid >> 5;
  const int t = nc * 64 + tid;
  float lg = 0.0f, bt = 0.0f;
  if (t < M) {
    const float* row = ba + (long)t * 64;
    bt = fast_sig(row[hv]);
    lg = fast_softplus(row[32 + hv] + dt_bias[hv]) * ssm_a[hv];
  }
  float ps = lg;
  #pragma unroll
  for (int st = 1; st < 32; st <<= 1) {
    float o = bperm_f32(ps, (lane - st) & 31);
    if (lane >= st) ps += o;
  }
  s_g[tid] = ps;
  sync_wg();
  if (w == 1) ps += s_g[31];
  const long out_ix = ((long)hv * NC + nc) * 64 + tid;
  G_cum[out_ix]    = ps;
  beta_out[out_ix] = bt;
}
#endif

// =============================================================================
// 2C) GDN Paired In-Place WY Factorizer V2.2 (fw-pf3 #1, #2, #3!)
//     - Grid: (NC, 16, 1), Local: (256, 1, 1) -> PAIRED hk = 0..15 handles hv=hk & hv=hk+16!
//     - Computes K@K^T ONCE (2x less work!), stores strictly lower tri in s_KKT[2048] (8 KiB FP32!)
//     - Single-Matrix IN-PLACE (I+L)^-1 in s_LT[64*64] (16 KiB -> total LDS = 40.5 KiB -> 3 WGs/WGP!)
//     - 8x8 Register Transpose for K_scaled^T & V_scaled^T (0 LDS bank conflicts!)
//     - Triangular K-skip on T@K and T@V (k0 <= wm -> -37.5% WMMAs!)
//     - DROPS M_out completely (-16 MiB/L global write+read!)
// =============================================================================
#ifdef KERN_gdn_chunk64_wy_paired_v22
GLOBAL WG256
void gdn_chunk64_wy_paired_v22(const half* __restrict__ K_in, const half* __restrict__ V_in,
                               const float* __restrict__ G_cum, const float* __restrict__ beta_in,
                               half* __restrict__ W_out, half* __restrict__ U_out,
                               int M, int NC) {
  LDS float s_LT[64 * 64];     // 16 KiB: in-place L -> T = (I+L)^-1, then half s_Th[64*64]!
  LDS float s_KKT[2048];       //  8 KiB: strictly lower-triangular K@K^T (r*(r-1)/2 + c, max 2016)!
  LDS v8h   s_KV[64 * 16];     // 16 KiB: K[64, 128] (swz16), reused for transposed Bmat[128, 64] (swz8)!
  LDS float s_G[64];
  LDS float s_B[64];
  // Total LDS = 40.5 KiB -> 3 WGs/WGP in WGP mode!

  const int tid = TID, wave = tid >> 5, lane = tid & 31;
  const int col = lane & 15, hi = lane >> 4;
  const int nc = GX, hk = GY;
  const int t0 = nc * 64;
  const int clen = (M - t0 < 64) ? (M - t0) : 64;
  const int wm = (wave >> 1) * 16, wn = (wave & 1) * 32;

  // 1. Load K[64, 128] ONCE for both paired heads!
  const half* Kp = K_in + ((long)hk * M + t0) * 128;
  #pragma unroll
  for (int u = 0; u < 4; ++u) {
    int idx = tid + u * 256;
    int r = idx >> 4, c8 = idx & 15;
    v8h kv = (r < clen) ? *(const v8h*)(Kp + r * 128 + c8 * 8) : (v8h){};
    s_KV[swz16(r, c8)] = kv;
  }
  sync_wg();

  // 2. Compute K @ K^T [64, 64] ONCE (skip strictly upper blocks wn >= wm + 16 -> -37.5% WMMAs!)
  {
    v8f acc[2] = {};
    const bool do_j0 = (wn <= wm);
    const bool do_j1 = (wn + 16 <= wm);
    if (do_j0 || do_j1) {
      #pragma nounroll
      for (int c16 = 0; c16 < 8; ++c16) {
        int c8 = c16 * 2 + hi;
        v8h a = s_KV[swz16(wm + col, c8)];
        if (do_j0) acc[0] = wmma_f16(a, s_KV[swz16(wn + col,      c8)], acc[0]);
        if (do_j1) acc[1] = wmma_f16(a, s_KV[swz16(wn + 16 + col, c8)], acc[1]);
      }
    }
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
      int jc = wn + j * 16 + col;
      #pragma unroll
      for (int g = 0; g < 8; ++g) {
        int ir = wm + hi * 8 + g;
        if (jc < ir) {
          s_KKT[(ir * (ir - 1)) / 2 + jc] = acc[j][g];
        }
      }
    }
  }
  sync_wg();

  // 3. Process paired heads p = 0 (hv = hk) and p = 1 (hv = hk + 16)!
  #pragma nounroll
  for (int pair = 0; pair < 2; ++pair) {
    const int hv = hk + pair * 16;
    const long gb_off = ((long)hv * NC + nc) * 64;
    if (tid < 64) {
      s_G[tid] = G_cum[gb_off + tid];
      s_B[tid] = beta_in[gb_off + tid];
    }
    sync_wg();

    // Populate s_LT: strictly lower = beta[i]*exp(G[i]-G[j])*KKT[i,j], diag = 1, upper = 0
    #pragma nounroll
    for (int u = 0; u < 16; ++u) {
      int idx = tid + u * 256;
      int ir = idx >> 6, jc = idx & 63;
      float v = 0.0f;
      if (ir == jc) {
        v = 1.0f;
      } else if (jc < ir && ir < clen) {
        v = s_B[ir] * fast_exp(s_G[ir] - s_G[jc]) * s_KKT[(ir * (ir - 1)) / 2 + jc];
      }
      s_LT[idx] = v;
    }
    sync_wg();

    // 3a. SINGLE-MATRIX IN-PLACE (I + L)^-1 in s_LT[64*64]:
    // Level 0: 4 diagonal 16x16 blocks solved IN-PLACE (row i reads L[i, 0..i-1] and T[m<i, j], writes T[i, j]!)
    if (wave < 4) {
      const int b0 = wave * 16;
      if (lane < 16) {
        for (int i = 1; i < 16; ++i) {
          float neg_s = 0.0f;
          if (lane < i) {
            float s = s_LT[(b0 + i) * 64 + (b0 + lane)];
            for (int m = lane + 1; m < i; ++m) {
              s = __builtin_fmaf(s_LT[(b0 + i) * 64 + (b0 + m)], s_LT[(b0 + m) * 64 + (b0 + lane)], s);
            }
            neg_s = -s;
          }
          __builtin_amdgcn_wave_barrier();
          if (lane < i) s_LT[(b0 + i) * 64 + (b0 + lane)] = neg_s;
          __builtin_amdgcn_wave_barrier();
        }
      }
    }
    sync_wg();

    // Level 1: T10 = -T11 * (L10 * T00) & T32 = -T33 * (L32 * T22); tmp in upper-right s_LT[0..31, 32..47]!
    {
      int i = tid >> 4, j = tid & 15;
      #pragma unroll
      for (int p = 0; p < 2; ++p) {
        int a0 = p * 32, b0 = a0 + 16;
        float s = 0.0f;
        for (int m = j; m < 16; ++m) {
          s = __builtin_fmaf(s_LT[(b0 + i) * 64 + (a0 + m)], s_LT[(a0 + m) * 64 + (a0 + j)], s);
        }
        s_LT[(p * 16 + i) * 64 + 32 + j] = s;
      }
    }
    sync_wg();
    {
      int i = tid >> 4, j = tid & 15;
      #pragma unroll
      for (int p = 0; p < 2; ++p) {
        int a0 = p * 32, b0 = a0 + 16;
        float s = 0.0f;
        for (int m = 0; m <= i; ++m) {
          s = __builtin_fmaf(s_LT[(b0 + i) * 64 + (b0 + m)], s_LT[(p * 16 + m) * 64 + 32 + j], s);
        }
        s_LT[(b0 + i) * 64 + (a0 + j)] = -s;
      }
    }
    sync_wg();

    // Level 2: T_bot_top[32, 32] = -T_bot * (L_bot_top * T_top); tmp in upper-right s_LT[0..31, 32..63]!
    #pragma nounroll
    for (int u = 0; u < 4; ++u) {
      int idx = tid + u * 256;
      int i = idx >> 5, j = idx & 31;
      float s = 0.0f;
      for (int m = j; m < 32; ++m) s = __builtin_fmaf(s_LT[(32 + i) * 64 + m], s_LT[m * 64 + j], s);
      s_LT[i * 64 + 32 + j] = s;
    }
    sync_wg();
    #pragma nounroll
    for (int u = 0; u < 4; ++u) {
      int idx = tid + u * 256;
      int i = idx >> 5, j = idx & 31;
      float s = 0.0f;
      for (int m = 0; m <= i; ++m) s = __builtin_fmaf(s_LT[(32 + i) * 64 + (32 + m)], s_LT[m * 64 + 32 + j], s);
      s_LT[(32 + i) * 64 + j] = -s;
    }
    sync_wg();

    // Convert s_LT[64*64] float -> half s_Th[64*64] in-place (first 8 KiB of s_LT!), zeroing strictly upper!
    half* s_Th = (half*)s_LT;
    {
      // Read 16 floats into regs first so half writes don't alias unread floats!
      float fv[16];
      #pragma unroll
      for (int u = 0; u < 16; ++u) {
        int idx = tid + u * 256;
        int ir = idx >> 6, jc = idx & 63;
        fv[u] = (jc <= ir) ? s_LT[idx] : 0.0f;
      }
      sync_wg();
      #pragma unroll
      for (int u = 0; u < 16; ++u) {
        int idx = tid + u * 256;
        s_Th[idx] = clamp_h(fv[u]);
      }
    }
    sync_wg();

    // 3b. Transpose-scale K -> s_KV as Bmat[128, 64] via 8x8 register transpose (0 bank conflicts!)
    //     Reload K from global (L2/MALL hot!) so we don't need a second 16 KiB K copy!
    {
      const int k_grp = wave, t = lane & 7, d_sub = lane >> 3;
      const int r = k_grp * 8 + t;
      const float sc = (r < clen) ? (s_B[r] * fast_exp(s_G[r])) : 0.0f;
      #pragma nounroll
      for (int rep = 0; rep < 4; ++rep) {
        int d_grp = rep * 4 + d_sub; // 0..15 -> 128 cols
        v8h kv = (r < clen) ? *(const v8h*)(Kp + r * 128 + d_grp * 8) : (v8h){};
        v8h sv;
        #pragma unroll
        for (int i = 0; i < 8; ++i) sv[i] = clamp_h((float)kv[i] * sc);
        s_KV[swz8(d_grp * 8 + t, k_grp)] = transpose_8x8_half(sv, lane);
      }
    }
    sync_wg();

    // W_out[hv, nc, 64, 128] = s_Th @ Bmat^T with TRIANGULAR K-SKIP (k0 <= wm -> -37.5% WMMAs!)
    {
      half* Wp = W_out + ((long)hv * NC + nc) * (64 * 128);
      const int w_n0 = (wave & 1) * 64;
      const int k_steps = (wm >> 4) + 1; // 1, 2, 3, 4!
      #pragma nounroll
      for (int half_n = 0; half_n < 2; ++half_n) {
        int cn = w_n0 + half_n * 32;
        v8f acc[2] = {};
        #pragma nounroll
        for (int k16 = 0; k16 < k_steps; ++k16) {
          int k8 = k16 * 2 + hi;
          v8h a  = *(const v8h*)(s_Th + (wm + col) * 64 + k8 * 8);
          v8h b0 = s_KV[swz8(cn + col,      k8)];
          v8h b1 = s_KV[swz8(cn + 16 + col, k8)];
          acc[0] = wmma_f16(a, b0, acc[0]);
          acc[1] = wmma_f16(a, b1, acc[1]);
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
          int d = cn + j * 16 + col;
          #pragma unroll
          for (int g = 0; g < 8; ++g) Wp[(wm + hi * 8 + g) * 128 + d] = clamp_h(acc[j][g]);
        }
      }
    }
    sync_wg();

    // 3c. Transpose-scale V[hv] -> s_KV as Bmat[128, 64] via 8x8 register transpose -> U_out!
    const half* Vp = V_in + ((long)hv * M + t0) * 128;
    {
      const int k_grp = wave, t = lane & 7, d_sub = lane >> 3;
      const int r = k_grp * 8 + t;
      const float sc = (r < clen) ? s_B[r] : 0.0f;
      #pragma nounroll
      for (int rep = 0; rep < 4; ++rep) {
        int d_grp = rep * 4 + d_sub;
        v8h vv = (r < clen) ? *(const v8h*)(Vp + r * 128 + d_grp * 8) : (v8h){};
        v8h sv;
        #pragma unroll
        for (int i = 0; i < 8; ++i) sv[i] = clamp_h((float)vv[i] * sc);
        s_KV[swz8(d_grp * 8 + t, k_grp)] = transpose_8x8_half(sv, lane);
      }
    }
    sync_wg();

    {
      half* Up = U_out + ((long)hv * NC + nc) * (64 * 128);
      const int w_n0 = (wave & 1) * 64;
      const int k_steps = (wm >> 4) + 1; // triangular K-skip!
      #pragma nounroll
      for (int half_n = 0; half_n < 2; ++half_n) {
        int cn = w_n0 + half_n * 32;
        v8f acc[2] = {};
        #pragma nounroll
        for (int k16 = 0; k16 < k_steps; ++k16) {
          int k8 = k16 * 2 + hi;
          v8h a  = *(const v8h*)(s_Th + (wm + col) * 64 + k8 * 8);
          v8h b0 = s_KV[swz8(cn + col,      k8)];
          v8h b1 = s_KV[swz8(cn + 16 + col, k8)];
          acc[0] = wmma_f16(a, b0, acc[0]);
          acc[1] = wmma_f16(a, b1, acc[1]);
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
          int d = cn + j * 16 + col;
          #pragma unroll
          for (int g = 0; g < 8; ++g) Up[(wm + hi * 8 + g) * 128 + d] = clamp_h(acc[j][g]);
        }
      }
    }
    sync_wg();
  }
}
#endif

// =============================================================================
// 2D) GDN Decoupled Inter-Chunk State Scan V2.2 (128 WGs = 2 WGs/CU, BV=32!)
//     Grid: (32, 4, 1), Local: (256, 1, 1) -> GX=hv (0..31), GY=dv_blk (0..3 -> 32 V-cols!)
//     ONLY runs the minimal sequential recurrence:
//       1) Store H_buf[hv, nc, dv0..dv0+31, k=0..127]
//       2) Delta[64, 32] = U - W @ S -> store D_buf[hv, nc, dv0..dv0+31, t=0..63]
//       3) S = exp(G_end) * S + K_hat^T @ Delta
//     At end: writes final Q8 state s_q8, s_sc!
//     Total LDS = 28.25 KiB -> 4 WGs/WGP!
// =============================================================================
#ifdef KERN_gdn_scan_h_v22
GLOBAL WG256
void gdn_scan_h_v22(const half* __restrict__ K_in, const half* __restrict__ W_in,
                    const half* __restrict__ U_in, const float* __restrict__ G_cum,
                    i8* __restrict__ s_q8, half* __restrict__ s_sc,
                    half* __restrict__ H_buf, half* __restrict__ D_buf,
                    int M, int NC, int reset) {
  LDS v8h   s_S_T[32 * 16];   //  8 KiB: S[dv=0..31, k=0..127] (swz16)
  LDS v8h   s_A[64 * 16];     // 16 KiB: W[64, 128] (swz16) -> reused as K_hat^T[128, 64] (swz8)!
  LDS v8h   s_D_T[32 * 8];    //  4 KiB: Delta[dv=0..31, t=0..63] (swz8)
  LDS float s_G[64];
  // Total LDS = 28.25 KiB -> 4 WGs/WGP!

  const int tid = TID, wave = tid >> 5, lane = tid & 31;
  const int col = lane & 15, hi = lane >> 4;
  const int hv = GX, hk = hv & 15, dv0 = GY * 32;
  // 8 waves = 4 in M(k/t) x 2 in V(dv) -> wm16 in {0,16,32,48}, wk32 in {0,32,64,96}, wv16 in {0,16}!
  const int wm16 = (wave >> 1) * 16;
  const int wk32 = (wave >> 1) * 32;
  const int wv16 = (wave & 1) * 16;

  v8f S_reg[2] = {}; // 32 K-rows x 16 V-cols per wave (16 VGPRs!)
  if (!reset) {
    // Load initial Q8 state [hv, dv0..dv0+31, 0..127] -> s_S_T -> S_reg
    #pragma nounroll
    for (int u = 0; u < 2; ++u) {
      int idx = tid + u * 256; // 0..511 -> 32 dv x 16 v8h
      int dv = idx >> 4, c8 = idx & 15;
      float sc = (float)s_sc[(long)hv * 128 + dv0 + dv];
      const i8* qp = s_q8 + ((long)hv * 128 + dv0 + dv) * 128 + c8 * 8;
      v8h sh;
      #pragma unroll
      for (int i = 0; i < 8; ++i) sh[i] = clamp_h((float)qp[i] * sc);
      s_S_T[swz16(dv, c8)] = sh;
    }
    sync_wg();
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      #pragma unroll
      for (int g = 0; g < 8; ++g) {
        int k = wk32 + i * 16 + hi * 8 + g;
        half* sp = (half*)&s_S_T[swz16(wv16 + col, k >> 3)];
        S_reg[i][g] = (float)sp[k & 7];
      }
    }
    sync_wg();
  }

  #pragma nounroll
  for (int nc = 0; nc < NC; ++nc) {
    const int t0 = nc * 64;
    const int clen = (M - t0 < 64) ? (M - t0) : 64;
    const long gb_off = ((long)hv * NC + nc) * 64;
    if (tid < 64) s_G[tid] = G_cum[gb_off + tid];

    // 1. Write S_reg -> s_S_T[32, 128] (for WMMA) AND H_buf[hv, nc, dv0..dv0+31, 0..127] (coalesced!)
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      int dv = wv16 + col;
      int k8 = (wk32 + i * 16 + hi * 8) >> 3;
      v8h sv;
      #pragma unroll
      for (int g = 0; g < 8; ++g) sv[g] = clamp_h(S_reg[i][g]);
      s_S_T[swz16(dv, k8)] = sv;
    }

    // Load W[64, 128] -> s_A[swz16] (1024 v8h / 256t = 4)
    const half* Wp = W_in + ((long)hv * NC + nc) * (64 * 128);
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      int idx = tid + u * 256;
      int r = idx >> 4, c8 = idx & 15;
      s_A[swz16(r, c8)] = *(const v8h*)(Wp + r * 128 + c8 * 8);
    }
    sync_wg();

    // Flush s_S_T -> H_buf[hv, nc, dv0+dv, 0..127] via coalesced v8h stores (512 v8h / 256t = 2!)
    half* Hp = H_buf + (((long)hv * NC + nc) * 128 + dv0) * 128;
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
      int idx = tid + u * 256;
      int dv = idx >> 4, c8 = idx & 15;
      *(v8h*)(Hp + dv * 128 + c8 * 8) = s_S_T[swz16(dv, c8)];
    }

    // 2. Delta[64, 32] = U - W @ S -> store into s_D_T[dv, t] & D_buf[hv, nc, dv0+dv, 0..63]!
    {
      v8f acc = {};
      #pragma nounroll
      for (int k16 = 0; k16 < 8; ++k16) {
        int k8 = k16 * 2 + hi;
        v8h a = s_A[swz16(wm16 + col, k8)];
        v8h b = s_S_T[swz16(wv16 + col, k8)];
        acc = wmma_f16(a, b, acc);
      }
      const half* Up = U_in + ((long)hv * NC + nc) * (64 * 128);
      int dv = wv16 + col;
      int t8 = (wm16 + hi * 8) >> 3;
      v8h d8;
      #pragma unroll
      for (int g = 0; g < 8; ++g) {
        int ir = wm16 + hi * 8 + g;
        d8[g] = (ir < clen) ? clamp_h((float)Up[ir * 128 + dv0 + dv] - acc[g]) : (half)0.0f;
      }
      s_D_T[swz8(dv, t8)] = d8;
      half* Dp = D_buf + (((long)hv * NC + nc) * 128 + dv0) * 64;
      *(v8h*)(Dp + dv * 64 + t8 * 8) = d8;
    }
    sync_wg();

    // 3. Stage K_hat^T[128, 64] into s_A[swz8] via 8x8 register transpose!
    const float g_end = s_G[clen - 1];
    const float eg_end = fast_exp(g_end);
    const half* Kp = K_in + ((long)hk * M + t0) * 128;
    {
      const int k_grp = wave, t = lane & 7, d_sub = lane >> 3;
      const int r = k_grp * 8 + t;
      const float sc = (r < clen) ? fast_exp(g_end - s_G[r]) : 0.0f;
      #pragma nounroll
      for (int rep = 0; rep < 4; ++rep) {
        int d_grp = rep * 4 + d_sub;
        v8h kv = (r < clen) ? *(const v8h*)(Kp + r * 128 + d_grp * 8) : (v8h){};
        v8h sv;
        #pragma unroll
        for (int i = 0; i < 8; ++i) sv[i] = clamp_h((float)kv[i] * sc);
        s_A[swz8(d_grp * 8 + t, k_grp)] = transpose_8x8_half(sv, lane);
      }
    }
    sync_wg();

    #pragma unroll
    for (int i = 0; i < 2; ++i)
      #pragma unroll
      for (int g = 0; g < 8; ++g) S_reg[i][g] *= eg_end;

    #pragma nounroll
    for (int t16 = 0; t16 < 4; ++t16) {
      int t8 = t16 * 2 + hi;
      v8h b = s_D_T[swz8(wv16 + col, t8)];
      #pragma unroll
      for (int i = 0; i < 2; ++i) {
        v8h a = s_A[swz8(wk32 + i * 16 + col, t8)];
        S_reg[i] = wmma_f16(a, b, S_reg[i]);
      }
    }
    sync_wg();
  }

  // Final Q8 state quantize (32 dv rows -> 8 waves x 4 rows each!)
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    int dv = wv16 + col;
    int k8 = (wk32 + i * 16 + hi * 8) >> 3;
    v8h sv;
    #pragma unroll
    for (int g = 0; g < 8; ++g) sv[g] = clamp_h(S_reg[i][g]);
    s_S_T[swz16(dv, k8)] = sv;
  }
  sync_wg();
  #pragma nounroll
  for (int rr = 0; rr < 4; ++rr) {
    int dv = wave * 4 + rr;
    int c8 = lane >> 1, sub4 = (lane & 1) * 4;
    const half* sp = (const half*)&s_S_T[swz16(dv, c8)];
    float v[4], amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[i] = (float)sp[sub4 + i];
      amax = __builtin_fmaxf(amax, __builtin_fabsf(v[i]));
    }
    amax = wave_max(amax, lane);
    half sh = amax > 0.0f ? (half)(amax * (1.0f / 127.0f)) : (half)1.0f;
    if (lane == 0) s_sc[(long)hv * 128 + dv0 + dv] = sh;
    float inv = (amax > 0.0f && (float)sh > 0.0f) ? (1.0f / (float)sh) : 0.0f;
    *(u32*)(s_q8 + ((long)hv * 128 + dv0 + dv) * 128 + lane * 4) =
        ((u32)(u8)quant_s8(v[0]*inv))       | ((u32)(u8)quant_s8(v[1]*inv) << 8) |
        ((u32)(u8)quant_s8(v[2]*inv) << 16) | ((u32)(u8)quant_s8(v[3]*inv) << 24);
  }
}
#endif

// =============================================================================
// 2E) GDN Massively-Parallel Paired Chunk-O + Fused RMSNorm*Sig(z) + FWHT-128 + Quant!
//     Grid: (NC, 16, 1), Local: (512, 1, 1) -> 16 waves = 4M (16 rows) x 4N (32 V-cols)!
//     - Computes causal Q@K^T ONCE per hk pair (skips strictly upper tiles -> -37.5% WMMAs!)
//     - For pair=0,1 (hv=hk, hk+16):
//         1) o_acc = exp(G) * (Q @ H_buf^T)  (2x64_dv tiles -> keeps o_acc[2] in 16 VGPRs!)
//         2) o_acc += lower_tri(exp(G_i - G_j) * QKT) @ D_buf^T (triangular K-skip!)
//         3) Stage O[64, 128] in s_work -> Fused RMSNorm * sigmoid(z) + FWHT-128 + split-nibble + sA_T (+ a4)!
//     Total LDS = 56.25 KiB <= 64 KiB -> 2 WGs/WGP!
// =============================================================================
#ifdef KERN_gdn_chunk_o_fwht_v22
GLOBAL WG512
void gdn_chunk_o_fwht_v22(const half* __restrict__ Q_in, const half* __restrict__ K_in,
                          const half* __restrict__ H_buf, const half* __restrict__ D_buf,
                          const float* __restrict__ G_cum, const half* __restrict__ qkvz,
                          u8* __restrict__ out_hi, u8* __restrict__ out_lo, half* __restrict__ out_s_T,
                          u8* __restrict__ out_a4, half* __restrict__ out_a4_s_T, half* __restrict__ out_a4_z_T,
                          int M, int M_pad, int NC, int fwht_tag, int flags) {
  LDS v8h   s_Q[64 * 16];      // 16 KiB: Q[64, 128] (swz16, resident across pair=0,1!)
  LDS v8h   s_work[64 * 16];   // 16 KiB: K -> H_lo -> H_hi -> D_all[128,64] -> O[64,128]!
  LDS float s_QKT[64 * 64];    // 16 KiB: Q@K^T exact FP32 (shared across pair=0,1!)
  LDS half  s_M[64 * 64];      //  8 KiB: causal exp(G_i - G_j) * QKT
  LDS float s_G[64];
  // Total LDS = 56.25 KiB <= 64 KiB!

  const int tid = TID, wave = tid >> 5, lane = tid & 31;
  const int col = lane & 15, hi = lane >> 4;
  const int nc = GX, hk = GY;
  const int t0 = nc * 64;
  const int clen = (M - t0 < 64) ? (M - t0) : 64;
  // 16 waves = 4 M-waves (wm=0,16,32,48) x 4 N-waves (wn=0,32,64,96 for V=128; wk=0,16,32,48 for QK^T=64!)
  const int wm = (wave >> 2) * 16;
  const int w4 = wave & 3;
  const int wn = w4 * 32;

  // 1. Load Q[64, 128] & K[64, 128] ONCE (1024 v8h / 512t = 2 each)
  const half* Qp = Q_in + ((long)hk * M + t0) * 128;
  const half* Kp = K_in + ((long)hk * M + t0) * 128;
  #pragma unroll
  for (int u = 0; u < 2; ++u) {
    int idx = tid + u * 512;
    int r = idx >> 4, c8 = idx & 15;
    s_Q[swz16(r, c8)]    = (r < clen) ? *(const v8h*)(Qp + r * 128 + c8 * 8) : (v8h){};
    s_work[swz16(r, c8)] = (r < clen) ? *(const v8h*)(Kp + r * 128 + c8 * 8) : (v8h){};
  }
  sync_wg();

  // 2. Causal Q @ K^T [64, 64] ONCE (16 waves = 4x4 16x16 tiles, skip wn16 > wm -> -37.5% WMMAs!)
  {
    const int wk16 = w4 * 16;
    if (wk16 <= wm) {
      v8f qk = {};
      #pragma nounroll
      for (int c16 = 0; c16 < 8; ++c16) {
        int c8 = c16 * 2 + hi;
        qk = wmma_f16(s_Q[swz16(wm + col, c8)], s_work[swz16(wk16 + col, c8)], qk);
      }
      #pragma unroll
      for (int g = 0; g < 8; ++g) s_QKT[(wm + hi * 8 + g) * 64 + wk16 + col] = qk[g];
    }
  }
  sync_wg();

  // 3. Process paired heads p = 0, 1 (hv = hk, hk + 16)
  #pragma nounroll
  for (int pair = 0; pair < 2; ++pair) {
    const int hv = hk + pair * 16;
    const long gb_off = ((long)hv * NC + nc) * 64;
    if (tid < 64) s_G[tid] = G_cum[gb_off + tid];
    sync_wg();

    // Build causal M_mat[64, 64] half in s_M (4096 elems / 512t = 8)
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
      int idx = tid + u * 512;
      int ir = idx >> 6, jc = idx & 63;
      float mv = (ir < clen && jc <= ir) ? (fast_exp(s_G[ir] - s_G[jc]) * s_QKT[idx]) : 0.0f;
      s_M[idx] = clamp_h(mv);
    }

    v8f o_acc[2] = {}; // 16 M-rows x 32 V-cols (wn..wn+31) = 16 VGPRs!

    // 3a. O_inter = exp(G) * (Q @ H_buf^T): 2 passes of 64 V-cols (s_work holds 64x128 = 16 KiB!)
    const half* Hp = H_buf + ((long)hv * NC + nc) * (128 * 128);
    #pragma nounroll
    for (int vh = 0; vh < 2; ++vh) {
      // Load H_buf[vh*64 .. vh*64+63, 0..127] -> s_work[swz16] (1024 v8h / 512t = 2)
      #pragma unroll
      for (int u = 0; u < 2; ++u) {
        int idx = tid + u * 512;
        int dv = idx >> 4, c8 = idx & 15;
        s_work[swz16(dv, c8)] = *(const v8h*)(Hp + (vh * 64 + dv) * 128 + c8 * 8);
      }
      sync_wg();
      if ((w4 >> 1) == vh) {
        int dv_loc = (w4 & 1) * 32;
        #pragma nounroll
        for (int c16 = 0; c16 < 8; ++c16) {
          int c8 = c16 * 2 + hi;
          v8h a  = s_Q[swz16(wm + col, c8)];
          v8h b0 = s_work[swz16(dv_loc + col,      c8)];
          v8h b1 = s_work[swz16(dv_loc + 16 + col, c8)];
          o_acc[0] = wmma_f16(a, b0, o_acc[0]);
          o_acc[1] = wmma_f16(a, b1, o_acc[1]);
        }
      }
      sync_wg();
    }
    // Scale O_inter by exp(G[ir]) (exact linearity!)
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
      int ir = wm + hi * 8 + g;
      float eg = (ir < clen) ? fast_exp(s_G[ir]) : 0.0f;
      o_acc[0][g] *= eg;
      o_acc[1][g] *= eg;
    }

    // 3b. Load D_buf[hv, nc, 0..127, 0..63] -> s_work[swz8] (128x64 = 16 KiB exact! 1024 v8h / 512t = 2!)
    const half* Dp = D_buf + ((long)hv * NC + nc) * (128 * 64);
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
      int idx = tid + u * 512;
      int dv = idx >> 3, t8 = idx & 7;
      s_work[swz8(dv, t8)] = *(const v8h*)(Dp + dv * 64 + t8 * 8);
    }
    sync_wg();

    // O_intra += s_M @ D_buf^T with TRIANGULAR K-SKIP (t16 <= wm/16 -> -37.5% WMMAs!)
    {
      const int k_steps = (wm >> 4) + 1;
      #pragma nounroll
      for (int t16 = 0; t16 < k_steps; ++t16) {
        int t8 = t16 * 2 + hi;
        v8h a  = *(const v8h*)(s_M + (wm + col) * 64 + t8 * 8);
        v8h b0 = s_work[swz8(wn + col,      t8)];
        v8h b1 = s_work[swz8(wn + 16 + col, t8)];
        o_acc[0] = wmma_f16(a, b0, o_acc[0]);
        o_acc[1] = wmma_f16(a, b1, o_acc[1]);
      }
    }
    sync_wg();

    // 3c. Write O[64, 128] half into s_work -> Fused RMSNorm * sigmoid(z) + FWHT-128 + Quant!
    half* s_O = (half*)s_work;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
      int d = wn + j * 16 + col;
      #pragma unroll
      for (int g = 0; g < 8; ++g) {
        int ir = wm + hi * 8 + g;
        s_O[ir * 128 + d] = clamp_h(o_acc[j][g]);
      }
    }
    sync_wg();

    // 16 waves x 4 rows each = 64 rows!
    const int col_l = lane * 4;
    #pragma nounroll
    for (int rr = 0; rr < 4; ++rr) {
      int ir = wave * 4 + rr;
      int tok = t0 + ir;
      if (tok < M) {
        v4h oh = *(const v4h*)(s_O + ir * 128 + col_l);
        v4h zh = *(const v4h*)(qkvz + (long)tok * 12288 + 8192 + hv * 128 + col_l);
        float ss = 0.0f;
        v4f o;
        #pragma unroll
        for (int i = 0; i < 4; ++i) { o[i] = (float)oh[i]; ss = __builtin_fmaf(o[i], o[i], ss); }
        ss = wave_sum(ss, lane);
        float inv_rms = __builtin_amdgcn_rsqf(ss * (1.0f / 128.0f) + 1e-6f);
        v4f y;
        #pragma unroll
        for (int i = 0; i < 4; ++i) y[i] = o[i] * inv_rms * fast_sig((float)zh[i]);

        u32 col_e = (u32)(hv * 128 + col_l);
        __asm__ volatile("" : "+v"(col_e));
        fwht128_lane(y, lane, (u32)fwht_tag, col_e);

        float amax = __builtin_fmaxf(__builtin_fmaxf(__builtin_fabsf(y[0]), __builtin_fabsf(y[1])),
                                     __builtin_fmaxf(__builtin_fabsf(y[2]), __builtin_fabsf(y[3])));
        amax = wave_max(amax, lane);
        if (flags & 1) {
          half sh = amax > 0.0f ? (half)(amax * (1.0f / 127.0f)) : (half)1.0f;
          if (lane == 0) out_s_T[(long)hv * M_pad + tok] = sh;
          float inv = (amax > 0.0f && (float)sh > 0.0f) ? (1.0f / (float)sh) : 0.0f;
          i8 q[4] = { quant_s8(y[0]*inv), quant_s8(y[1]*inv), quant_s8(y[2]*inv), quant_s8(y[3]*inv) };
          u8* hp = out_hi + (long)tok * 2048 + hv * 64 + lane * 2;
          u8* lp = out_lo + (long)tok * 2048 + hv * 64 + lane * 2;
          hp[0] = (u8)(((q[0] >> 4) & 0xF) | (((q[1] >> 4) & 0xF) << 4));
          hp[1] = (u8)(((q[2] >> 4) & 0xF) | (((q[3] >> 4) & 0xF) << 4));
          lp[0] = (u8)((q[0] & 0xF) | ((q[1] & 0xF) << 4));
          lp[1] = (u8)((q[2] & 0xF) | ((q[3] & 0xF) << 4));
        }
        if (flags & 2) {
          half sh4 = amax > 0.0f ? (half)(amax * (0.86f / 7.0f)) : (half)1.0f;
          if (lane == 0) out_a4_s_T[(long)hv * M_pad + tok] = sh4;
          float inv4 = (amax > 0.0f && (float)sh4 > 0.0f) ? (1.0f / (float)sh4) : 0.0f;
          i8 q4[4] = { quant_s4(y[0]*inv4), quant_s4(y[1]*inv4), quant_s4(y[2]*inv4), quant_s4(y[3]*inv4) };
          u8* ap = out_a4 + (long)tok * 2048 + hv * 64 + lane * 2;
          ap[0] = (u8)((q4[0] & 0xF) | ((q4[1] & 0xF) << 4));
          ap[1] = (u8)((q4[2] & 0xF) | ((q4[3] & 0xF) << 4));
        } else if (flags & 4) {
          float vmin = wave_min(__builtin_fminf(__builtin_fminf(y[0], y[1]), __builtin_fminf(y[2], y[3])), lane);
          float vmax = wave_max(__builtin_fmaxf(__builtin_fmaxf(y[0], y[1]), __builtin_fmaxf(y[2], y[3])), lane);
          float span = vmax - vmin;
          half sh4 = span > 1e-8f ? (half)(span * (1.0f / 15.0f)) : (half)1.0f;
          half zp  = (half)vmin;
          if (lane == 0) {
            out_a4_s_T[(long)hv * M_pad + tok] = sh4;
            out_a4_z_T[(long)hv * M_pad + tok] = zp;
          }
          float inv4 = (span > 1e-8f && (float)sh4 > 0.0f) ? (1.0f / (float)sh4) : 0.0f;
          float zf = (float)zp;
          u8 q4[4] = { quant_u4((y[0]-zf)*inv4), quant_u4((y[1]-zf)*inv4), quant_u4((y[2]-zf)*inv4), quant_u4((y[3]-zf)*inv4) };
          u8* ap = out_a4 + (long)tok * 2048 + hv * 64 + lane * 2;
          ap[0] = (u8)((q4[0] & 0xF) | ((q4[1] & 0xF) << 4));
          ap[1] = (u8)((q4[2] & 0xF) | ((q4[3] & 0xF) << 4));
        }
        if (flags & 8) {
          half sh = amax > 0.0f ? (half)(amax * (1.0f / 240.0f)) : (half)1.0f;
          if (lane == 0) out_s_T[(long)hv * M_pad + tok] = sh;
          float inv = (amax > 0.0f && (float)sh > 0.0f) ? (1.0f / (float)sh) : 0.0f;
          *(u32*)(out_hi + (long)tok * 4096 + hv * 128 + col_l) =
              pack_fp8x4(y[0]*inv, y[1]*inv, y[2]*inv, y[3]*inv);
        }
      }
    }
    sync_wg();
  }
}
#endif
