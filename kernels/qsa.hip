// =============================================================================
// qsa.hip — QSA V2.2 Attention Kernels (4 kernels: FP16 + FP8 prep & flash GQA8)
// =============================================================================
#ifndef R9700_V22_COMMON_HIPH
#include "common.hiph"
#endif
// =============================================================================
// 1A) QSA Prep V2.2: Emits GQA-Grouped Q_gqa[2, M, 8, 256] + K/V FP16 & Q8!
//     Grid: (20, M, 1), Local: (64, 1, 1) -> GX=0..15 Q, 16..17 K, 18..19 V
// =============================================================================
#ifdef KERN_qsa_prep_prefill_v22
GLOBAL WG64
void qsa_prep_prefill_v22(const half* __restrict__ proj, const float* __restrict__ q_norm,
                          const float* __restrict__ k_norm,
                          half* __restrict__ Q_gqa, half* __restrict__ K_f16, half* __restrict__ V_f16,
                          i8* __restrict__ k_q8, i8* __restrict__ v_q8,
                          half* __restrict__ k_sc, half* __restrict__ v_sc,
                          int M, int pos_offset, int kv_cap) {
  LDS float s_buf[256];
  LDS float s_red[2];
  const int h = GX, m = GY, tid = TID, wave = tid >> 5, lane = tid & 31;
  if (m >= M) return;
  const int pos = pos_offset + m;
  const int col0 = (h < 16) ? (h * 256) : ((h < 18) ? (8192 + (h - 16) * 256) : (8704 + (h - 18) * 256));
  const half* src = proj + (long)m * 9216 + col0;

  float v[4], ss = 0.0f;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = (float)src[tid + i * 64];
    ss = __builtin_fmaf(v[i], v[i], ss);
  }
  if (h < 18) {
    ss = wave_sum(ss, lane);
    if (lane == 0) s_red[wave] = ss;
    sync_wg();
    float inv = __builtin_amdgcn_rsqf((s_red[0] + s_red[1]) * (1.0f / 256.0f) + 1e-6f);
    const float* nw = (h < 16) ? q_norm : k_norm;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      int d = tid + i * 64;
      s_buf[d] = v[i] * inv * nw[d];
    }
    sync_wg();
    if (tid < 32) {
      float inv_freq = __builtin_exp2f((-((float)tid / 32.0f)) * 23.253496664211536f);
      float ang = (float)pos * inv_freq;
      float cs = __builtin_cosf(ang), sn = __builtin_sinf(ang);
      float x0 = s_buf[tid], x1 = s_buf[tid + 32];
      s_buf[tid]      = cs * x0 - sn * x1;
      s_buf[tid + 32] = sn * x0 + cs * x1;
    }
    sync_wg();
    if (h < 16) {
      // GQA-8 contiguous layout: [kvh=2, M, gq=8, 256]!
      const int kvh = h >> 3, gq = h & 7;
      half* dst = Q_gqa + (((long)kvh * M + m) * 8 + gq) * 256;
      v4h oh = { clamp_h(s_buf[tid * 4 + 0]), clamp_h(s_buf[tid * 4 + 1]),
                 clamp_h(s_buf[tid * 4 + 2]), clamp_h(s_buf[tid * 4 + 3]) };
      *(v4h*)(dst + tid * 4) = oh;
      return;
    }
  } else {
    #pragma unroll
    for (int i = 0; i < 4; ++i) s_buf[tid + i * 64] = v[i];
    sync_wg();
  }

  const int kvh = h & 1;
  const long kv_idx = (long)kvh * kv_cap + pos;
  half* dst_f16 = (h < 18 ? K_f16 : V_f16) + kv_idx * 256;
  v4h oh = { clamp_h(s_buf[tid * 4 + 0]), clamp_h(s_buf[tid * 4 + 1]),
             clamp_h(s_buf[tid * 4 + 2]), clamp_h(s_buf[tid * 4 + 3]) };
  *(v4h*)(dst_f16 + tid * 4) = oh;

  i8*   dst_q = (h < 18 ? k_q8 : v_q8) + kv_idx * 256;
  half* dst_s = (h < 18 ? k_sc : v_sc) + kv_idx * 4;
  const int blk = tid >> 4, sub16 = tid & 15;
  float bv[4], mx = 0.0f;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    bv[i] = s_buf[blk * 64 + sub16 * 4 + i];
    mx = __builtin_fmaxf(mx, __builtin_fabsf(bv[i]));
  }
  #pragma unroll
  for (int s = 8; s > 0; s >>= 1) mx = __builtin_fmaxf(mx, bperm_f32(mx, lane ^ s));
  half sc = mx > 0.0f ? (half)(mx * (1.0f / 127.0f)) : (half)1.0f;
  if (sub16 == 0) dst_s[blk] = sc;
  float inv_s = (mx > 0.0f && (float)sc > 0.0f) ? (1.0f / (float)sc) : 0.0f;
  *(u32*)(dst_q + blk * 64 + sub16 * 4) =
      ((u32)(u8)quant_s8(bv[0]*inv_s))       | ((u32)(u8)quant_s8(bv[1]*inv_s) << 8) |
      ((u32)(u8)quant_s8(bv[2]*inv_s) << 16) | ((u32)(u8)quant_s8(bv[3]*inv_s) << 24);
}
#endif

// =============================================================================
// 1B) QSA FlashAttention-2 V2.2: 8:1 GQA Packing + BKV=64 + 0 Split-D + 8x8 Reg V-Transpose
//     + XOR-Swizzled LDS + Reverse Causal Scheduling + Fused Gate + FWHT-128 + Split-Nibble + sA_T!
//     Grid: ((M + 3) / 4, 2, 1), Local: (256, 1, 1) -> 8 waves = 2 Q-waves x 4 KV/D-waves!
//     BQ = 32 (4 tokens x 8 Q-heads), BKV = 64, HD = 256!
//     flags: bit0 = write y_out[M, 4096] (for debug/parity), bit1 = write fused FWHT (hi/lo/s_T),
//            bit2 = also emit a4_q/a4_s_T (clipped int4), bit3 = also emit u4_q/u4_s_T/u4_z_T (asym u4)
//     Note: s_T layout is [32, M_pad] transposed for 200 TOPS W4A8/W4A4 dense wo!
// =============================================================================
#ifdef KERN_qsa_flash_gqa8_v22
GLOBAL WG256
void qsa_flash_gqa8_v22(const half* __restrict__ Q_gqa,
                        const half* __restrict__ K_f16, const half* __restrict__ V_f16,
                        const half* __restrict__ proj,
                        half* __restrict__ y_out,
                        u8* __restrict__ out_hi, u8* __restrict__ out_lo, half* __restrict__ out_s_T,
                        u8* __restrict__ out_a4, half* __restrict__ out_a4_s_T,
                        half* __restrict__ out_a4_z_T,
                        int M, int M_pad, int pos_offset, int kv_cap, int fwht_tag, int flags, int q_start) {
  LDS v8h   s_Q[32 * 32];     // 16 KiB: XOR-swizzled Q[32, 256] (stays resident!)
  LDS v8h   s_KV[64 * 32];    // 32 KiB: XOR-swizzled K[64, 256], reused as VT[256, 64] & epilogue float[32*256]!
  LDS float s_S[32 * 64];     //  8 KiB: Q@K^T exact FP32 (0 Split-D!)
  LDS half  s_P[32 * 64];     //  4 KiB: softmax weights
  LDS float s_m[32];
  LDS float s_l[32];
  LDS float s_alpha[32];
  // Total LDS = 60.4 KiB <= 64 KiB -> 2 WGs/WGP in WGP mode!

  const int tid = TID, wave = tid >> 5, lane = tid & 31;
  const int col = lane & 15, hi = lane >> 4;
  const int M_eff = M - q_start;
  const int n_qblk = (M_eff + 3) >> 2;
  // Reverse causal launch order: longest causal blocks start first -> 0 tail imbalance!
  const int q_blk = n_qblk - 1 - GX;
  const int m0 = q_start + q_blk * 4;
  const int kvh = GY;
  const int wq = (wave >> 2) * 16; // 0, 16 (2 Q-waves)
  const int w4 = wave & 3;         // 0..3 (4 KV-waves for QK^T, 4 D-waves for PV!)
  const int wd = w4 * 64;          // 0, 64, 128, 192
  const int kv_tot = pos_offset + M;

  // Load 4 tokens x 8 Q-heads = 32 contiguous Q rows -> s_Q[swz32(r, c8)]
  const half* Qp = Q_gqa + ((long)kvh * M + m0) * (8 * 256);
  const int valid_qrows = ((M - m0) < 4 ? (M - m0) : 4) * 8;
  #pragma unroll
  for (int u = 0; u < 4; ++u) {
    int idx = tid + u * 256; // 0..1023 -> 32 rows x 32 v8h
    int r = idx >> 5, c8 = idx & 31;
    v8h qv = (r < valid_qrows) ? *(const v8h*)(Qp + (long)idx * 8) : (v8h){};
    s_Q[swz32(r, c8)] = qv;
  }
  if (tid < 32) { s_m[tid] = -__builtin_inff(); s_l[tid] = 0.0f; }
  sync_wg();

  v8f o_acc[4] = {}; // 16 Q-rows x 64 D-cols = 32 VGPRs! (scaled by 1 / cur_pv_scale -> 0 pv[] temp!)
  float cur_pv_scale = 1.0f;
  const half* Kp = K_f16 + ((long)kvh * kv_cap) * 256;
  const half* Vp = V_f16 + ((long)kvh * kv_cap) * 256;

  // Causal limit: max query token position in this block is pos_offset + min(M-1, m0+3)
  const int q_max_pos = pos_offset + ((m0 + 3 < M) ? (m0 + 3) : (M - 1));
  const int kv_limit = (q_max_pos + 1 < kv_tot) ? (q_max_pos + 1) : kv_tot;
  const float scale_log2e = 0.0625f * LOG2E_F32; // 1/sqrt(256) * log2(e)

  #pragma nounroll
  for (int kv0 = 0; kv0 < kv_limit; kv0 += 64) {
    // 1. Load K[kv0..kv0+63, 0..255] -> s_KV[swz32(r, c8)] (2048 v8h / 256t = 8)
    #pragma nounroll
    for (int u = 0; u < 8; ++u) {
      int idx = tid + u * 256;
      int r = idx >> 5, c8 = idx & 31;
      v8h kv = (kv0 + r < kv_tot) ? *(const v8h*)(Kp + (long)(kv0 + r) * 256 + c8 * 8) : (v8h){};
      s_KV[swz32(r, c8)] = kv;
    }
    sync_wg();

    // 2. Q @ K^T [32, 64] — NO SPLIT-D! Each w4 owns 16 K-cols across FULL HD=256!
    {
      const int k_sub = w4 * 16;
      v8f s_acc = {};
      #pragma nounroll
      for (int c16 = 0; c16 < 16; ++c16) {
        int c8 = c16 * 2 + hi;
        v8h a = s_Q[swz32(wq + col, c8)];
        v8h b = s_KV[swz32(k_sub + col, c8)];
        s_acc = wmma_f16(a, b, s_acc);
      }
      #pragma unroll
      for (int g = 0; g < 8; ++g) {
        int r = wq + hi * 8 + g;
        s_S[r * 64 + k_sub + col] = s_acc[g];
      }
    }
    sync_wg();

    // 3. Online Softmax across 64 keys (8 waves x 4 Q-rows each, 2 keys/lane = lane & lane+32!)
    //    Fast path: if kv0 + 63 <= pos_offset + m0, ALL 64 keys are strictly causal (no mask branch!)
    const bool full_causal = (kv0 + 63 <= pos_offset + m0) && (kv0 + 63 < kv_tot) && (m0 + 3 < M);
    #pragma nounroll
    for (int rr = 0; rr < 4; ++rr) {
      const int r = wave * 4 + rr;
      const int tok = m0 + (r >> 3);
      const int q_pos = pos_offset + tok;
      const int k0 = kv0 + lane, k1 = kv0 + lane + 32;
      float sc0, sc1;
      bool v0, v1;
      if (full_causal) {
        v0 = true; v1 = true;
        sc0 = s_S[r * 64 + lane]      * scale_log2e;
        sc1 = s_S[r * 64 + lane + 32] * scale_log2e;
      } else {
        v0 = (tok < M && k0 < kv_tot && k0 <= q_pos);
        v1 = (tok < M && k1 < kv_tot && k1 <= q_pos);
        sc0 = v0 ? (s_S[r * 64 + lane]      * scale_log2e) : -__builtin_inff();
        sc1 = v1 ? (s_S[r * 64 + lane + 32] * scale_log2e) : -__builtin_inff();
      }
      float m_blk = wave_max(__builtin_fmaxf(sc0, sc1), lane);
      float m_old = s_m[r];
      float m_new = __builtin_fmaxf(m_old, m_blk);
      float alpha = (m_old == -__builtin_inff()) ? 0.0f : __builtin_exp2f(m_old - m_new);
      float p0 = (v0 && m_new > -__builtin_inff()) ? __builtin_exp2f(sc0 - m_new) : 0.0f;
      float p1 = (v1 && m_new > -__builtin_inff()) ? __builtin_exp2f(sc1 - m_new) : 0.0f;
      s_P[r * 64 + lane]      = clamp_h(p0);
      s_P[r * 64 + lane + 32] = clamp_h(p1);
      float l_blk = wave_sum(p0 + p1, lane);
      if (lane == 0) {
        s_m[r] = m_new;
        s_l[r] = s_l[r] * alpha + l_blk;
        s_alpha[r] = alpha;
      }
    }
    sync_wg();

    // 4. Load V[kv0..kv0+63, 0..255] + 8x8 Register Transpose -> XOR-swizzled s_KV as VT[256, 64]!
    //    8 waves = 8 k_grps (8 rows each), 32 lanes = 4 d_grps x 8 lanes -> 8 reps = all 32 d_grps!
    {
      const int k_grp = wave;
      const int t = lane & 7, d_sub = lane >> 3; // 0..3
      const int kv_r = kv0 + k_grp * 8 + t;
      const bool v_ok = (kv_r < kv_tot);
      const half* vp_row = Vp + (long)kv_r * 256;
      #pragma nounroll
      for (int rep = 0; rep < 8; ++rep) {
        int d_grp = rep * 4 + d_sub; // 0..31 -> d = d_grp*8 .. d_grp*8+7
        v8h vv = v_ok ? *(const v8h*)(vp_row + d_grp * 8) : (v8h){};
        v8h vt = transpose_8x8_half(vv, lane);
        s_KV[swz8(d_grp * 8 + t, k_grp)] = vt;
      }
    }
    sync_wg();

    // 5. Rescale o_acc *= alpha, then o_acc += s_P[16, 64] @ VT[64, 64]^T!
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
      float al = s_alpha[wq + hi * 8 + g];
      #pragma unroll
      for (int j = 0; j < 4; ++j) o_acc[j][g] *= al;
    }
    #pragma nounroll
    for (int k16 = 0; k16 < 4; ++k16) {
      int k8 = k16 * 2 + hi;
      v8h a = *(const v8h*)(s_P + (wq + col) * 64 + k8 * 8);
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        v8h b = s_KV[swz8(wd + j * 16 + col, k8)];
        o_acc[j] = wmma_f16(a, b, o_acc[j]);
      }
    }
    sync_wg();
  }

  // Epilogue: normalize by 1/l * sigmoid(Gate) -> write optional y_out AND/OR stage in (float*)s_KV for fused FWHT!
  float* s_Y = (float*)s_KV; // 32 KiB = exact 32 rows x 256 floats!
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    int d = wd + j * 16 + col;
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
      int r = wq + hi * 8 + g;
      int tok = m0 + (r >> 3);
      int gq  = r & 7;
      int qh  = kvh * 8 + gq;
      float val = 0.0f;
      if (tok < M) {
        float inv_l = (s_l[r] > 0.0f) ? (1.0f / s_l[r]) : 0.0f;
        float gv = (float)proj[(long)tok * 9216 + 4096 + qh * 256 + d];
        val = o_acc[j][g] * inv_l * fast_sig(gv);
        if (flags & 1) y_out[((long)tok * 16 + qh) * 256 + d] = clamp_h(val);
      }
      if (flags & 14) s_Y[r * 256 + d] = val;
    }
  }

  if (flags & 14) {
    sync_wg();
    // 32 rows x 2 g128 halves = 64 FWHT-128 groups -> 8 waves x 8 groups/wave!
    #pragma nounroll
    for (int it = 0; it < 8; ++it) {
      int grp64 = wave * 8 + it; // 0..63
      int r = grp64 >> 1, h128 = grp64 & 1;
      int tok = m0 + (r >> 3);
      if (tok < M) {
        int tok_o = tok - q_start;
        int qh = kvh * 8 + (r & 7);
        int g128 = qh * 2 + h128; // 0..31
        u32 col_e = (u32)(g128 * 128 + lane * 4);
        __asm__ volatile("" : "+v"(col_e));
        v4f v = *(const v4f*)(s_Y + r * 256 + h128 * 128 + lane * 4);
        fwht128_lane(v, lane, (u32)fwht_tag, col_e);

        float amax = __builtin_fmaxf(__builtin_fmaxf(__builtin_fabsf(v[0]), __builtin_fabsf(v[1])),
                                     __builtin_fmaxf(__builtin_fabsf(v[2]), __builtin_fabsf(v[3])));
        amax = wave_max(amax, lane);
        if (flags & 2) {
          half sh = amax > 0.0f ? (half)(amax * (1.0f / 127.0f)) : (half)1.0f;
          if (lane == 0) out_s_T[(long)g128 * M_pad + tok_o] = sh;
          float inv = (amax > 0.0f && (float)sh > 0.0f) ? (1.0f / (float)sh) : 0.0f;
          i8 q[4] = { quant_s8(v[0]*inv), quant_s8(v[1]*inv), quant_s8(v[2]*inv), quant_s8(v[3]*inv) };
          u8* hp = out_hi + (long)tok_o * 2048 + g128 * 64 + lane * 2;
          u8* lp = out_lo + (long)tok_o * 2048 + g128 * 64 + lane * 2;
          hp[0] = (u8)(((q[0] >> 4) & 0xF) | (((q[1] >> 4) & 0xF) << 4));
          hp[1] = (u8)(((q[2] >> 4) & 0xF) | (((q[3] >> 4) & 0xF) << 4));
          lp[0] = (u8)((q[0] & 0xF) | ((q[1] & 0xF) << 4));
          lp[1] = (u8)((q[2] & 0xF) | ((q[3] & 0xF) << 4));
        }
        if (flags & 4) {
          half sh4 = amax > 0.0f ? (half)(amax * (0.86f / 7.0f)) : (half)1.0f;
          if (lane == 0) out_a4_s_T[(long)g128 * M_pad + tok_o] = sh4;
          float inv4 = (amax > 0.0f && (float)sh4 > 0.0f) ? (1.0f / (float)sh4) : 0.0f;
          i8 q4[4] = { quant_s4(v[0]*inv4), quant_s4(v[1]*inv4), quant_s4(v[2]*inv4), quant_s4(v[3]*inv4) };
          u8* ap = out_a4 + (long)tok_o * 2048 + g128 * 64 + lane * 2;
          ap[0] = (u8)((q4[0] & 0xF) | ((q4[1] & 0xF) << 4));
          ap[1] = (u8)((q4[2] & 0xF) | ((q4[3] & 0xF) << 4));
        } else if (flags & 8) {
          float vmin = wave_min(__builtin_fminf(__builtin_fminf(v[0], v[1]), __builtin_fminf(v[2], v[3])), lane);
          float vmax = wave_max(__builtin_fmaxf(__builtin_fmaxf(v[0], v[1]), __builtin_fmaxf(v[2], v[3])), lane);
          float span = vmax - vmin;
          half sh4 = span > 1e-8f ? (half)(span * (1.0f / 15.0f)) : (half)1.0f;
          half zp  = (half)vmin;
          if (lane == 0) {
            out_a4_s_T[(long)g128 * M_pad + tok_o] = sh4;
            out_a4_z_T[(long)g128 * M_pad + tok_o] = zp;
          }
          float inv4 = (span > 1e-8f && (float)sh4 > 0.0f) ? (1.0f / (float)sh4) : 0.0f;
          float zf = (float)zp;
          u8 q4[4] = { quant_u4((v[0]-zf)*inv4), quant_u4((v[1]-zf)*inv4), quant_u4((v[2]-zf)*inv4), quant_u4((v[3]-zf)*inv4) };
          u8* ap = out_a4 + (long)tok_o * 2048 + g128 * 64 + lane * 2;
          ap[0] = (u8)((q4[0] & 0xF) | ((q4[1] & 0xF) << 4));
          ap[1] = (u8)((q4[2] & 0xF) | ((q4[3] & 0xF) << 4));
        }
      }
    }
  }
}
#endif

// =============================================================================
// 1C) QSA Prep FP8 V2.2: Emits Q_fp8[2, M, 8, 256] + q_sc[2, M, 8],
//     K_fp8[2, kv_cap, 256] + k_sc[2, kv_cap], V_fp8[2, kv_cap, 256] + v_sc[2, kv_cap]
//     PLUS compact Q8 KV cache for decode handoff! (HALF global KV bandwidth!)
//     Grid: (20, M, 1), Local: (64, 1, 1)
// =============================================================================
#ifdef KERN_qsa_prep_fp8_v22
GLOBAL WG64
void qsa_prep_fp8_v22(const half* __restrict__ proj, const float* __restrict__ q_norm,
                      const float* __restrict__ k_norm,
                      u8* __restrict__ Q_fp8, float* __restrict__ q_sc,
                      u8* __restrict__ K_fp8, float* __restrict__ k_sc_fp8,
                      u8* __restrict__ V_fp8, float* __restrict__ v_sc_fp8,
                      i8* __restrict__ k_q8, i8* __restrict__ v_q8,
                      half* __restrict__ k_sc_q8, half* __restrict__ v_sc_q8,
                      int M, int pos_offset, int kv_cap) {
  LDS float s_buf[256];
  LDS float s_red[2];
  const int h = GX, m = GY, tid = TID, wave = tid >> 5, lane = tid & 31;
  if (m >= M) return;
  const int pos = pos_offset + m;
  const int col0 = (h < 16) ? (h * 256) : ((h < 18) ? (8192 + (h - 16) * 256) : (8704 + (h - 18) * 256));
  const half* src = proj + (long)m * 9216 + col0;

  float v[4], ss = 0.0f;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = (float)src[tid + i * 64];
    ss = __builtin_fmaf(v[i], v[i], ss);
  }
  if (h < 18) {
    ss = wave_sum(ss, lane);
    if (lane == 0) s_red[wave] = ss;
    sync_wg();
    float inv = __builtin_amdgcn_rsqf((s_red[0] + s_red[1]) * (1.0f / 256.0f) + 1e-6f);
    const float* nw = (h < 16) ? q_norm : k_norm;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      int d = tid + i * 64;
      s_buf[d] = v[i] * inv * nw[d];
    }
    sync_wg();
    if (tid < 32) {
      float inv_freq = __builtin_exp2f((-((float)tid / 32.0f)) * 23.253496664211536f);
      float ang = (float)pos * inv_freq;
      float cs = __builtin_cosf(ang), sn = __builtin_sinf(ang);
      float x0 = s_buf[tid], x1 = s_buf[tid + 32];
      s_buf[tid]      = cs * x0 - sn * x1;
      s_buf[tid + 32] = sn * x0 + cs * x1;
    }
    sync_wg();
  } else {
    #pragma unroll
    for (int i = 0; i < 4; ++i) s_buf[tid + i * 64] = v[i];
    sync_wg();
  }

  // Row amax -> OCP E4M3 FP8 quant (scale = amax / 240.0f -> 0 overflow, full 7-bit dynamic range!)
  float x[4], amax = 0.0f;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    x[i] = s_buf[tid * 4 + i];
    amax = __builtin_fmaxf(amax, __builtin_fabsf(x[i]));
  }
  amax = wave_max(amax, lane);
  if (lane == 0) s_red[wave] = amax;
  sync_wg();
  float row_max = __builtin_fmaxf(s_red[0], s_red[1]);
  float sc_f = (row_max > 1e-8f) ? (row_max * (1.0f / 240.0f)) : 1.0f;
  float inv_f = (row_max > 1e-8f) ? (240.0f / row_max) : 0.0f;
  u32 pk = pack_fp8x4(x[0] * inv_f, x[1] * inv_f, x[2] * inv_f, x[3] * inv_f);

  if (h < 16) {
    const int kvh = h >> 3, gq = h & 7;
    const long q_row = ((long)kvh * M + m) * 8 + gq;
    *(u32*)(Q_fp8 + q_row * 256 + tid * 4) = pk;
    if (tid == 0) q_sc[q_row] = sc_f;
    return;
  }

  const int kvh = h & 1;
  const long kv_idx = (long)kvh * kv_cap + pos;
  if (h < 18) {
    *(u32*)(K_fp8 + kv_idx * 256 + tid * 4) = pk;
    if (tid == 0) k_sc_fp8[kv_idx] = sc_f;
  } else {
    *(u32*)(V_fp8 + kv_idx * 256 + tid * 4) = pk;
    if (tid == 0) v_sc_fp8[kv_idx] = sc_f;
  }

  // Also emit compact Q8 (block-64) KV cache for <3ms TB5 decode handoff!
  i8*   dst_q = (h < 18 ? k_q8 : v_q8) + kv_idx * 256;
  half* dst_s = (h < 18 ? k_sc_q8 : v_sc_q8) + kv_idx * 4;
  const int blk = tid >> 4, sub16 = tid & 15;
  float mx = __builtin_fmaxf(__builtin_fmaxf(__builtin_fabsf(x[0]), __builtin_fabsf(x[1])),
                             __builtin_fmaxf(__builtin_fabsf(x[2]), __builtin_fabsf(x[3])));
  #pragma unroll
  for (int s = 8; s > 0; s >>= 1) mx = __builtin_fmaxf(mx, bperm_f32(mx, lane ^ s));
  half sc = mx > 0.0f ? (half)(mx * (1.0f / 127.0f)) : (half)1.0f;
  if (sub16 == 0) dst_s[blk] = sc;
  float inv_s = (mx > 0.0f && (float)sc > 0.0f) ? (1.0f / (float)sc) : 0.0f;
  *(u32*)(dst_q + blk * 64 + sub16 * 4) =
      ((u32)(u8)quant_s8(x[0]*inv_s))       | ((u32)(u8)quant_s8(x[1]*inv_s) << 8) |
      ((u32)(u8)quant_s8(x[2]*inv_s) << 16) | ((u32)(u8)quant_s8(x[3]*inv_s) << 24);
}
#endif

// =============================================================================
// 1D) QSA FlashAttention-2 FP8 E4M3 V2.2 (383 TFLOPS = 2x FP16!!):
//     - BQ = 64 (8 tokens x 8 Q-heads), BKV = 64, HD = 256, 512 threads (16 waves = 4Q x 4KV/D!)
//     - 53.5 KiB LDS -> 2 WGs/WGP = 32 waves/WGP (2x occupancy + 2x WMMA TFLOPS + 2x less KV BW!)
//     - Exact per-row Q/K/V FP32 scaling (V-scale absorbed into P_fp8 -> 0 extra PV ops!)
//     - 5-bperm 8x8 FP8 register transpose + XOR-swizzled LDS (0 bank conflicts!)
//     - Fused sigmoid(Gate) + FWHT-128 + split-nibble + transposed sA_T (+ optional a4)!
//     Grid: ((M + 7) / 8, 2, 1), Local: (512, 1, 1)
// =============================================================================
#ifdef KERN_qsa_flash_gqa8_fp8_v22
GLOBAL WG512
void qsa_flash_gqa8_fp8_v22(const u8* __restrict__ Q_fp8, const float* __restrict__ q_sc,
                            const u8* __restrict__ K_fp8, const float* __restrict__ k_sc,
                            const u8* __restrict__ V_fp8, const float* __restrict__ v_sc,
                            const half* __restrict__ proj,
                            half* __restrict__ y_out,
                            u8* __restrict__ out_hi, u8* __restrict__ out_lo, half* __restrict__ out_s_T,
                            u8* __restrict__ out_a4, half* __restrict__ out_a4_s_T, half* __restrict__ out_a4_z_T,
                            int M, int M_pad, int pos_offset, int kv_cap, int fwht_tag, int flags, int q_start) {
  LDS v4u   s_Q[64 * 16];     // 16 KiB: XOR-swizzled FP8 Q[64, 256] (16B = 16 FP8s per v4u)
  LDS v4u   s_KV[64 * 16];    // 16 KiB: XOR-swizzled FP8 K[64, 256], reused as VT[256, 64] (v2u swz8)!
  LDS float s_S[64 * 64];     // 16 KiB: Q@K^T FP32 (reused as epilogue s_Y[32*256] with s_KV in 2 passes!)
  LDS u8    s_P[64 * 64];     //  4 KiB: FP8 P[64, 64]
  LDS float s_qsc[64];
  LDS float s_ksc[64];
  LDS float s_vsc[64];
  LDS float s_m[64];
  LDS float s_l[64];
  LDS float s_alpha[64];
  LDS float s_vmax;
  // Total LDS = 53.5 KiB <= 64 KiB -> 2 WGs/WGP = 32 waves/WGP!

  const int tid = TID, wave = tid >> 5, lane = tid & 31;
  const int col = lane & 15, hi = lane >> 4;
  const int M_eff = M - q_start;
  const int n_qblk = (M_eff + 7) >> 3;
  const int q_blk = n_qblk - 1 - GX; // reverse causal order!
  const int m0 = q_start + q_blk * 8;
  const int kvh = GY;
  const int wq = (wave >> 2) * 16;   // 0, 16, 32, 48 (4 Q-waves!)
  const int w4 = wave & 3;           // 0..3 (4 KV/D-waves!)
  const int wd = w4 * 64;            // 0, 64, 128, 192
  const int kv_tot = pos_offset + M;

  // Load 8 tokens x 8 Q-heads = 64 contiguous FP8 Q rows -> s_Q[swz16(r, c16)] (1024 v4u / 512t = 2!)
  const long q_row0 = ((long)kvh * M + m0) * 8;
  const u8* Qp = Q_fp8 + q_row0 * 256;
  const int valid_qrows = ((M - m0) < 8 ? (M - m0) : 8) * 8;
  #pragma unroll
  for (int u = 0; u < 2; ++u) {
    int idx = tid + u * 512; // 0..1023 -> 64 rows x 16 v4u
    int r = idx >> 4, c16 = idx & 15;
    s_Q[swz16(r, c16)] = (r < valid_qrows) ? *(const v4u*)(Qp + (long)idx * 16) : (v4u){};
  }
  if (tid < 64) {
    s_qsc[tid] = (tid < valid_qrows) ? (q_sc[q_row0 + tid] * (0.0625f * LOG2E_F32)) : 0.0f;
    s_m[tid] = -__builtin_inff();
    s_l[tid] = 0.0f;
  }
  sync_wg();

  v8f o_acc[4] = {}; // 16 Q-rows x 64 D-cols = 32 VGPRs! (scaled by 1 / cur_pv_scale -> 0 pv[] temp!)
  float cur_pv_scale = 1.0f;
  const u8* Kp = K_fp8 + ((long)kvh * kv_cap) * 256;
  const u8* Vp = V_fp8 + ((long)kvh * kv_cap) * 256;
  const float* ksp = k_sc + (long)kvh * kv_cap;
  const float* vsp = v_sc + (long)kvh * kv_cap;

  const int q_max_pos = pos_offset + ((m0 + 7 < M) ? (m0 + 7) : (M - 1));
  const int kv_limit = (q_max_pos + 1 < kv_tot) ? (q_max_pos + 1) : kv_tot;

  #pragma nounroll
  for (int kv0 = 0; kv0 < kv_limit; kv0 += 64) {
    // 1. Load K_fp8[kv0..kv0+63, 0..255] -> s_KV[swz16] (ONLY 2 v4u/thread!) + k_sc, v_sc!
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
      int idx = tid + u * 512;
      int r = idx >> 4, c16 = idx & 15;
      s_KV[swz16(r, c16)] = (kv0 + r < kv_tot) ? *(const v4u*)(Kp + (long)(kv0 + r) * 256 + c16 * 16) : (v4u){};
    }
    if (tid < 64) {
      s_ksc[tid] = (kv0 + tid < kv_tot) ? ksp[kv0 + tid] : 0.0f;
      s_vsc[tid] = (kv0 + tid < kv_tot) ? vsp[kv0 + tid] : 0.0f;
    }
    sync_wg();

    // Compute max(s_vsc[0..63]) in wave 0 (32 lanes x 2 elems -> 1 wave_max!)
    if (wave == 0) {
      float vm = wave_max(__builtin_fmaxf(s_vsc[lane], s_vsc[lane + 32]), lane);
      if (lane == 0) s_vmax = (vm > 1e-8f) ? vm : 1.0f;
    }

    // 2. Q @ K^T [64, 64] at 383 TFLOPS FP8 WMMA! (Each v4u holds 16 FP8s = 2x k8 for hi=0,1!)
    {
      const int k_sub = w4 * 16;
      v8f s_acc = {};
      #pragma nounroll
      for (int c16 = 0; c16 < 16; ++c16) {
        const u32* ap = (const u32*)&s_Q[swz16(wq + col, c16)] + hi * 2;
        const u32* bp = (const u32*)&s_KV[swz16(k_sub + col, c16)] + hi * 2;
        v2i a2 = *(const v2i*)ap;
        v2i b2 = *(const v2i*)bp;
        s_acc = wmma_fp8(a2, b2, s_acc);
      }
      float ks = s_ksc[k_sub + col];
      #pragma unroll
      for (int g = 0; g < 8; ++g) {
        int r = wq + hi * 8 + g;
        s_S[r * 64 + k_sub + col] = s_acc[g] * (s_qsc[r] * ks);
      }
    }
    sync_wg();

    // 3. Online Softmax across 64 rows x 64 keys (16 waves x 4 rows each, 2 keys/lane!)
    //    Absorbs per-token v_sc[k] / s_vmax * 240.0f directly into FP8 s_P!
    const float v_max = s_vmax;
    const float inv_vmax_240 = 240.0f / v_max;
    const float pv_scale = v_max * (1.0f / 240.0f);
    const bool full_causal = (kv0 + 63 <= pos_offset + m0) && (kv0 + 63 < kv_tot) && (m0 + 7 < M);
    const float vs0 = s_vsc[lane] * inv_vmax_240;
    const float vs1 = s_vsc[lane + 32] * inv_vmax_240;

    #pragma nounroll
    for (int rr = 0; rr < 4; ++rr) {
      const int r = wave * 4 + rr;
      const int tok = m0 + (r >> 3);
      const int q_pos = pos_offset + tok;
      const int k0 = kv0 + lane, k1 = kv0 + lane + 32;
      float sc0, sc1;
      bool v0, v1;
      if (full_causal) {
        v0 = true; v1 = true;
        sc0 = s_S[r * 64 + lane];
        sc1 = s_S[r * 64 + lane + 32];
      } else {
        v0 = (tok < M && k0 < kv_tot && k0 <= q_pos);
        v1 = (tok < M && k1 < kv_tot && k1 <= q_pos);
        sc0 = v0 ? s_S[r * 64 + lane]      : -__builtin_inff();
        sc1 = v1 ? s_S[r * 64 + lane + 32] : -__builtin_inff();
      }
      float m_blk = wave_max(__builtin_fmaxf(sc0, sc1), lane);
      float m_old = s_m[r];
      float m_new = __builtin_fmaxf(m_old, m_blk);
      float alpha = (m_old == -__builtin_inff()) ? 0.0f : __builtin_exp2f(m_old - m_new);
      float p0 = (v0 && m_new > -__builtin_inff()) ? __builtin_exp2f(sc0 - m_new) : 0.0f;
      float p1 = (v1 && m_new > -__builtin_inff()) ? __builtin_exp2f(sc1 - m_new) : 0.0f;
      // Convert p0*vs0 and p1*vs1 to FP8 (1 byte each)!
      u32 pk01 = __builtin_amdgcn_cvt_pk_fp8_f32(p0 * vs0, p1 * vs1, 0, false);
      s_P[r * 64 + lane]      = (u8)(pk01 & 0xFFu);
      s_P[r * 64 + lane + 32] = (u8)((pk01 >> 8) & 0xFFu);
      float l_blk = wave_sum(p0 + p1, lane);
      if (lane == 0) {
        s_m[r] = m_new;
        s_l[r] = s_l[r] * alpha + l_blk;
        s_alpha[r] = alpha;
      }
    }
    sync_wg();

    // 4. Load V_fp8[kv0..kv0+63, 0..255] + 8x8 FP8 Register Transpose -> s_KV as VT[256, 64] (v2u swz8!)
    //    16 waves x 4 groups of 8 lanes = 64 groups -> 4 reps cover all 8 k_grps x 32 d_grps = 256 8x8 tiles!
    {
      v2u* s_VT = (v2u*)s_KV;
      const int k_grp = wave & 7;      // 0..7 (8 k-rows per grp)
      const int d_hi  = (wave >> 3) * 16; // 0 or 16
      const int t = lane & 7, d_sub = lane >> 3; // 0..3
      const int kv_r = kv0 + k_grp * 8 + t;
      const bool v_ok = (kv_r < kv_tot);
      const u8* vp_row = Vp + (long)kv_r * 256;
      #pragma nounroll
      for (int rep = 0; rep < 4; ++rep) {
        int d_grp = d_hi + rep * 4 + d_sub; // 0..31 -> d = d_grp*8 .. d_grp*8+7
        v2u vv = v_ok ? *(const v2u*)(vp_row + d_grp * 8) : (v2u){0u, 0u};
        v2u vt = transpose_8x8_u8(vv, lane);
        s_VT[swz8(d_grp * 8 + t, k_grp)] = vt;
      }
    }
    sync_wg();

    // 5. Rescale o_acc *= alpha * (cur_pv_scale / pv_scale), then accumulate DIRECTLY into o_acc! (saves 32 VGPRs!)
    const float sc_ratio = cur_pv_scale / pv_scale;
    cur_pv_scale = pv_scale;
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
      float al = s_alpha[wq + hi * 8 + g] * sc_ratio;
      #pragma unroll
      for (int j = 0; j < 4; ++j) o_acc[j][g] *= al;
    }
    {
      const v2u* s_VT = (const v2u*)s_KV;
      #pragma nounroll
      for (int k16 = 0; k16 < 4; ++k16) {
        int k8 = k16 * 2 + hi;
        v2i a = *(const v2i*)(s_P + (wq + col) * 64 + k8 * 8);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          v2u b_u = s_VT[swz8(wd + j * 16 + col, k8)];
          o_acc[j] = wmma_fp8(a, (v2i){(int)b_u[0], (int)b_u[1]}, o_acc[j]);
        }
      }
    }
    sync_wg();
  }

  // Epilogue: normalize by cur_pv_scale / l * sigmoid(Gate); optional y_out + fused FWHT-128 in 4 passes of 16 rows!
  #pragma nounroll
  for (int pass = 0; pass < 4; ++pass) {
    const int r_base = pass * 16;
    if (wq == r_base) {
      #pragma nounroll
      for (int j = 0; j < 4; ++j) {
        int d = wd + j * 16 + col;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
          int r_sub = hi * 8 + g;
          int r = r_base + r_sub;
          int tok = m0 + (r >> 3);
          int qh  = kvh * 8 + (r & 7);
          float val = 0.0f;
          if (tok < M) {
            float inv_l = (s_l[r] > 0.0f) ? (cur_pv_scale / s_l[r]) : 0.0f;
            float gv = (float)proj[(long)tok * 9216 + 4096 + qh * 256 + d];
            val = o_acc[j][g] * inv_l * fast_sig(gv);
            if (flags & 1) y_out[((long)tok * 16 + qh) * 256 + d] = clamp_h(val);
          }
          if (flags & 14) s_S[r_sub * 256 + d] = val;
        }
      }
    }
    if (flags & 14) {
      sync_wg();
      // 16 rows x 2 g128 halves = 32 groups -> 16 waves x 2 groups/wave!
      #pragma nounroll
      for (int it = 0; it < 2; ++it) {
        int grp32 = wave * 2 + it;
        int r_sub = grp32 >> 1, h128 = grp32 & 1;
        int r = r_base + r_sub;
        int tok = m0 + (r >> 3);
        if (tok < M) {
          int tok_o = tok - q_start;
          int qh = kvh * 8 + (r & 7);
          int g128 = qh * 2 + h128;
          u32 col_e = (u32)(g128 * 128 + lane * 4);
          __asm__ volatile("" : "+v"(col_e));
          v4f v = *(const v4f*)(s_S + r_sub * 256 + h128 * 128 + lane * 4);
          fwht128_lane(v, lane, (u32)fwht_tag, col_e);

          float amax = __builtin_fmaxf(__builtin_fmaxf(__builtin_fabsf(v[0]), __builtin_fabsf(v[1])),
                                       __builtin_fmaxf(__builtin_fabsf(v[2]), __builtin_fabsf(v[3])));
          amax = wave_max(amax, lane);
          if (flags & 2) {
            half sh = amax > 0.0f ? (half)(amax * (1.0f / 127.0f)) : (half)1.0f;
            if (lane == 0) out_s_T[(long)g128 * M_pad + tok_o] = sh;
            float inv = (amax > 0.0f && (float)sh > 0.0f) ? (1.0f / (float)sh) : 0.0f;
            i8 q[4] = { quant_s8(v[0]*inv), quant_s8(v[1]*inv), quant_s8(v[2]*inv), quant_s8(v[3]*inv) };
            u8* hp = out_hi + (long)tok_o * 2048 + g128 * 64 + lane * 2;
            u8* lp = out_lo + (long)tok_o * 2048 + g128 * 64 + lane * 2;
            hp[0] = (u8)(((q[0] >> 4) & 0xF) | (((q[1] >> 4) & 0xF) << 4));
            hp[1] = (u8)(((q[2] >> 4) & 0xF) | (((q[3] >> 4) & 0xF) << 4));
            lp[0] = (u8)((q[0] & 0xF) | ((q[1] & 0xF) << 4));
            lp[1] = (u8)((q[2] & 0xF) | ((q[3] & 0xF) << 4));
          }
          if (flags & 4) {
            half sh4 = amax > 0.0f ? (half)(amax * (0.86f / 7.0f)) : (half)1.0f;
            if (lane == 0) out_a4_s_T[(long)g128 * M_pad + tok_o] = sh4;
            float inv4 = (amax > 0.0f && (float)sh4 > 0.0f) ? (1.0f / (float)sh4) : 0.0f;
            i8 q4[4] = { quant_s4(v[0]*inv4), quant_s4(v[1]*inv4), quant_s4(v[2]*inv4), quant_s4(v[3]*inv4) };
            u8* ap = out_a4 + (long)tok_o * 2048 + g128 * 64 + lane * 2;
            ap[0] = (u8)((q4[0] & 0xF) | ((q4[1] & 0xF) << 4));
            ap[1] = (u8)((q4[2] & 0xF) | ((q4[3] & 0xF) << 4));
          } else if (flags & 8) {
            float vmin = wave_min(__builtin_fminf(__builtin_fminf(v[0], v[1]), __builtin_fminf(v[2], v[3])), lane);
            float vmax = wave_max(__builtin_fmaxf(__builtin_fmaxf(v[0], v[1]), __builtin_fmaxf(v[2], v[3])), lane);
            float span = vmax - vmin;
            half sh4 = span > 1e-8f ? (half)(span * (1.0f / 15.0f)) : (half)1.0f;
            half zp  = (half)vmin;
            if (lane == 0) {
              out_a4_s_T[(long)g128 * M_pad + tok_o] = sh4;
              out_a4_z_T[(long)g128 * M_pad + tok_o] = zp;
            }
            float inv4 = (span > 1e-8f && (float)sh4 > 0.0f) ? (1.0f / (float)sh4) : 0.0f;
            float zf = (float)zp;
            u8 q4[4] = { quant_u4((v[0]-zf)*inv4), quant_u4((v[1]-zf)*inv4), quant_u4((v[2]-zf)*inv4), quant_u4((v[3]-zf)*inv4) };
            u8* ap = out_a4 + (long)tok_o * 2048 + g128 * 64 + lane * 2;
            ap[0] = (u8)((q4[0] & 0xF) | ((q4[1] & 0xF) << 4));
            ap[1] = (u8)((q4[2] & 0xF) | ((q4[3] & 0xF) << 4));
          }
        }
      }
      sync_wg();
    }
  }
}
#endif

// =============================================================================
// V2.3 LONG-CONTEXT (256K) SPARSE QSA + NATIVE LIGHTNING INDEXER KERNELS
// Dynamic pos_offset / sparse_thresh read from per-slot dyn_meta[4] so ZERO
// cold PM4 IB rebuilds occur across all 128 chunks of 256K or warm continuations!
// =============================================================================

// =============================================================================
// 2A) QSA Prep FP8 V2.3 Dynamic: Compact FP8 E4M3 KV (1.02 GiB for 4L @ 256K!)
//     Optional Q8 dual-write gated by write_q8 (0 at 256K to save 2+ GiB VRAM).
//     Grid: (20, M, 1), Local: (64, 1, 1)
// =============================================================================
#ifdef KERN_qsa_prep_fp8_v23_dyn
GLOBAL WG64
void qsa_prep_fp8_v23_dyn(const half* __restrict__ proj,
                          const float* __restrict__ q_norm,
                          const float* __restrict__ k_norm,
                          const int* __restrict__ dyn_meta,
                          u8* __restrict__ Q_fp8, float* __restrict__ q_sc,
                          u8* __restrict__ K_fp8, float* __restrict__ k_sc_fp8,
                          u8* __restrict__ V_fp8, float* __restrict__ v_sc_fp8,
                          i8* __restrict__ k_q8, i8* __restrict__ v_q8,
                          half* __restrict__ k_sc_q8, half* __restrict__ v_sc_q8,
                          int M, int kv_cap, int write_q8) {
  LDS float s_buf[256];
  LDS float s_red[2];
  const int h = GX, m = GY, tid = TID, wave = tid >> 5, lane = tid & 31;
  if (m >= M) return;
  const int pos_offset = dyn_meta[0];
  const int pos = pos_offset + m;
  if (pos >= kv_cap) return;
  const int col0 = (h < 16) ? (h * 256) : ((h < 18) ? (8192 + (h - 16) * 256) : (8704 + (h - 18) * 256));
  const half* src = proj + (long)m * 9216 + col0;

  float v[4], ss = 0.0f;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = (float)src[tid + i * 64];
    ss = __builtin_fmaf(v[i], v[i], ss);
  }
  if (h < 18) {
    ss = wave_sum(ss, lane);
    if (lane == 0) s_red[wave] = ss;
    sync_wg();
    float inv = __builtin_amdgcn_rsqf((s_red[0] + s_red[1]) * (1.0f / 256.0f) + 1e-6f);
    const float* nw = (h < 16) ? q_norm : k_norm;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      int d = tid + i * 64;
      s_buf[d] = v[i] * inv * nw[d];
    }
    sync_wg();
    if (tid < 32) {
      float inv_freq = __builtin_exp2f((-((float)tid / 32.0f)) * 23.253496664211536f);
      float ang = (float)pos * inv_freq;
      float cs = __builtin_cosf(ang), sn = __builtin_sinf(ang);
      float x0 = s_buf[tid], x1 = s_buf[tid + 32];
      s_buf[tid]      = cs * x0 - sn * x1;
      s_buf[tid + 32] = sn * x0 + cs * x1;
    }
    sync_wg();
  } else {
    #pragma unroll
    for (int i = 0; i < 4; ++i) s_buf[tid + i * 64] = v[i];
    sync_wg();
  }

  float x[4], amax = 0.0f;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    x[i] = s_buf[tid * 4 + i];
    amax = __builtin_fmaxf(amax, __builtin_fabsf(x[i]));
  }
  amax = wave_max(amax, lane);
  if (lane == 0) s_red[wave] = amax;
  sync_wg();
  float row_max = __builtin_fmaxf(s_red[0], s_red[1]);
  float sc_f = (row_max > 1e-8f) ? (row_max * (1.0f / 240.0f)) : 1.0f;
  float inv_f = (row_max > 1e-8f) ? (240.0f / row_max) : 0.0f;
  u32 pk = pack_fp8x4(x[0] * inv_f, x[1] * inv_f, x[2] * inv_f, x[3] * inv_f);

  if (h < 16) {
    const int kvh = h >> 3, gq = h & 7;
    const long q_row = ((long)kvh * M + m) * 8 + gq;
    *(u32*)(Q_fp8 + q_row * 256 + tid * 4) = pk;
    if (tid == 0) q_sc[q_row] = sc_f;
    return;
  }

  const int kvh = h & 1;
  const long kv_idx = (long)kvh * kv_cap + pos;
  if (h < 18) {
    *(u32*)(K_fp8 + kv_idx * 256 + tid * 4) = pk;
    if (tid == 0) k_sc_fp8[kv_idx] = sc_f;
  } else {
    *(u32*)(V_fp8 + kv_idx * 256 + tid * 4) = pk;
    if (tid == 0) v_sc_fp8[kv_idx] = sc_f;
  }

  if (write_q8) {
    i8*   dst_q = (h < 18 ? k_q8 : v_q8) + kv_idx * 256;
    half* dst_s = (h < 18 ? k_sc_q8 : v_sc_q8) + kv_idx * 4;
    const int blk = tid >> 4, sub16 = tid & 15;
    float mx = __builtin_fmaxf(__builtin_fmaxf(__builtin_fabsf(x[0]), __builtin_fabsf(x[1])),
                               __builtin_fmaxf(__builtin_fabsf(x[2]), __builtin_fabsf(x[3])));
    #pragma unroll
    for (int s = 8; s > 0; s >>= 1) mx = __builtin_fmaxf(mx, bperm_f32(mx, lane ^ s));
    half sc = mx > 0.0f ? (half)(mx * (1.0f / 127.0f)) : (half)1.0f;
    if (sub16 == 0) dst_s[blk] = sc;
    float inv_s = (mx > 0.0f && (float)sc > 0.0f) ? (1.0f / (float)sc) : 0.0f;
    *(u32*)(dst_q + blk * 64 + sub16 * 4) =
        ((u32)(u8)quant_s8(x[0]*inv_s))       | ((u32)(u8)quant_s8(x[1]*inv_s) << 8) |
        ((u32)(u8)quant_s8(x[2]*inv_s) << 16) | ((u32)(u8)quant_s8(x[3]*inv_s) << 24);
  }
}
#endif

// =============================================================================
// 2B) Qwen4 Native Lightning Indexer Prep (4-head 128D Q + Pool-4 128D K -> FP8)
//     Exact reference match to ext_pr03_256k_sublinear/src/q4_qsa.cpp:
//       - idx_qk[M, 640] = [iq_4h (512) | ik_raw (128)] from qsa_idx_qk_i4
//       - IQ[m, h]: RMSNorm(128, idx_qnorm) + NEOX RoPE-64(pos) -> FP8 (scale bakes 1/sqrt(128))
//       - KP[j]:    sum_{u=0..3} ik_raw[4j+u] -> RMSNorm(128, idx_knorm) + NEOX RoPE-64(4j) -> FP8
//     Grid: ((M + 3) / 4, 5, 1), Local: (64, 1, 1) -> GY=0..3 Q-head h, GY=4 Pool-4 K
// =============================================================================
#ifdef KERN_qsa_idx_prep_fp8_v23
GLOBAL WG64
void qsa_idx_prep_fp8_v23(const half* __restrict__ idx_qk,
                          const float* __restrict__ idx_qnorm,
                          const float* __restrict__ idx_knorm,
                          const int* __restrict__ dyn_meta,
                          u8* __restrict__ IQ_fp8, float* __restrict__ iq_sc,
                          u8* __restrict__ KP_fp8, float* __restrict__ kp_sc,
                          int M, int max_pools) {
  LDS float s_buf[128];
  LDS float s_red[2];
  const int p_loc = GX, task = GY, tid = TID, wave = tid >> 5, lane = tid & 31;
  const int m0 = p_loc * 4;
  if (m0 >= M) return;
  const int pos_offset = dyn_meta[0];

  if (task < 4) {
    const int h = task;
    const float nw0 = idx_qnorm[tid];
    const float nw1 = idx_qnorm[tid + 64];
    #pragma nounroll
    for (int u = 0; u < 4; ++u) {
      const int m = m0 + u;
      if (m >= M) break;
      const int pos = pos_offset + m;
      const half* row = idx_qk + (long)m * 640 + h * 128;
      float v0 = (float)row[tid];
      float v1 = (float)row[tid + 64];
      float ss = wave_sum(__builtin_fmaf(v0, v0, v1 * v1), lane);
      if (lane == 0) s_red[wave] = ss;
      sync_wg();
      float inv = __builtin_amdgcn_rsqf((s_red[0] + s_red[1]) * (1.0f / 128.0f) + 1e-6f);
      float x0 = v0 * inv * nw0;
      float x1 = v1 * inv * nw1;
      s_buf[tid] = x0;
      sync_wg();
      if (tid < 32) {
        float inv_freq = __builtin_exp2f((-((float)tid / 32.0f)) * 23.253496664211536f);
        float ang = (float)pos * inv_freq;
        float cs = __builtin_cosf(ang), sn = __builtin_sinf(ang);
        float a = s_buf[tid], b = s_buf[tid + 32];
        s_buf[tid]      = cs * a - sn * b;
        s_buf[tid + 32] = sn * a + cs * b;
      }
      sync_wg();
      x0 = s_buf[tid];
      float amax = wave_max(__builtin_fmaxf(__builtin_fabsf(x0), __builtin_fabsf(x1)), lane);
      if (lane == 0) s_red[wave] = amax;
      sync_wg();
      float row_max = __builtin_fmaxf(s_red[0], s_red[1]);
      float sc_f  = (row_max > 1e-8f) ? (row_max * (1.0f / 240.0f) * Q4_INV_SQRT128) : 0.0f;
      float inv_f = (row_max > 1e-8f) ? (240.0f / row_max) : 0.0f;
      s_buf[tid]      = x0 * inv_f;
      s_buf[tid + 64] = x1 * inv_f;
      sync_wg();
      if (tid < 32) {
        u32 pk = pack_fp8x4(s_buf[tid * 4 + 0], s_buf[tid * 4 + 1],
                            s_buf[tid * 4 + 2], s_buf[tid * 4 + 3]);
        const long q_row = (long)m * 4 + h;
        *(u32*)(IQ_fp8 + q_row * 128 + tid * 4) = pk;
        if (tid == 0) iq_sc[q_row] = sc_f;
      }
      sync_wg();
    }
    return;
  }

  // task == 4: Pool-4 key j = (pos_offset >> 2) + p_loc
  const int pool_id = (pos_offset >> 2) + p_loc;
  if (pool_id >= max_pools) return;
  float v0 = 0.0f, v1 = 0.0f;
  #pragma unroll
  for (int u = 0; u < 4; ++u) {
    const int m = m0 + u;
    if (m < M) {
      const half* row = idx_qk + (long)m * 640 + 512;
      v0 += (float)row[tid];
      v1 += (float)row[tid + 64];
    }
  }
  float ss = wave_sum(__builtin_fmaf(v0, v0, v1 * v1), lane);
  if (lane == 0) s_red[wave] = ss;
  sync_wg();
  float inv = __builtin_amdgcn_rsqf((s_red[0] + s_red[1]) * (1.0f / 128.0f) + 1e-6f);
  float x0 = v0 * inv * idx_knorm[tid];
  float x1 = v1 * inv * idx_knorm[tid + 64];
  s_buf[tid] = x0;
  sync_wg();
  if (tid < 32) {
    float inv_freq = __builtin_exp2f((-((float)tid / 32.0f)) * 23.253496664211536f);
    float ang = (float)(pool_id * 4) * inv_freq;
    float cs = __builtin_cosf(ang), sn = __builtin_sinf(ang);
    float a = s_buf[tid], b = s_buf[tid + 32];
    s_buf[tid]      = cs * a - sn * b;
    s_buf[tid + 32] = sn * a + cs * b;
  }
  sync_wg();
  x0 = s_buf[tid];
  float amax = wave_max(__builtin_fmaxf(__builtin_fabsf(x0), __builtin_fabsf(x1)), lane);
  if (lane == 0) s_red[wave] = amax;
  sync_wg();
  float row_max = __builtin_fmaxf(s_red[0], s_red[1]);
  float sc_f  = (row_max > 1e-8f) ? (row_max * (1.0f / 240.0f)) : 0.0f;
  float inv_f = (row_max > 1e-8f) ? (240.0f / row_max) : 0.0f;
  s_buf[tid]      = x0 * inv_f;
  s_buf[tid + 64] = x1 * inv_f;
  sync_wg();
  if (tid < 32) {
    u32 pk = pack_fp8x4(s_buf[tid * 4 + 0], s_buf[tid * 4 + 1],
                        s_buf[tid * 4 + 2], s_buf[tid * 4 + 3]);
    *(u32*)(KP_fp8 + (long)pool_id * 128 + tid * 4) = pk;
    if (tid == 0) kp_sc[pool_id] = sc_f;
  }
}
#endif

// =============================================================================
// 2C) Qwen4 Native Lightning Indexer Block-64 Scorer (383 TFLOPS FP8 WMMA!)
//     Each 16x16 FP8 WMMA tile scores 4 query tokens x 4 heads against 16 Pool-4
//     keys (= 1 exact 64-token KV block!). All 4 heads of each token reside in
//     acc[0..3] / acc[4..7] of the SAME lane -> zero-LDS ReLU sum + wave_max!
//     Emits blk_scores[n_qblk, max_blks] (FP16, 1 row per 8-tok Flash QSA WG).
//     Grid: ((M_eff + 63) / 64, 2, 1), Local: (512, 1, 1) -> 41.5 KiB LDS (2 WGs/WGP!)
// =============================================================================
#ifdef KERN_qsa_idx_score_blk64_v23
GLOBAL WG512
void qsa_idx_score_blk64_v23(const u8* __restrict__ IQ_fp8, const float* __restrict__ iq_sc,
                             const u8* __restrict__ KP_fp8, const float* __restrict__ kp_sc,
                             const int* __restrict__ dyn_meta,
                             half* __restrict__ blk_scores,
                             int M, int max_blks, int q_start) {
  LDS v4u   s_Q[256 * 8];    // 32 KiB: 64 tok x 4 heads x 128B FP8 (swz8)
  LDS v4u   s_K[64 * 8];     //  8 KiB: 64 Pool-4 keys (= 4 KV blocks) x 128B FP8 (swz8)
  LDS float s_qsc[256];      //  1 KiB
  LDS float s_ksc[64];       // 256 B
  LDS float s_wmax[16 * 4];  // 256 B: 16 waves x 4 KV blocks
  // Total LDS = 41.5 KiB <= 64 KiB -> 2 WGs/WGP!

  const int pos_offset    = dyn_meta[0];
  const int sparse_thresh = dyn_meta[1];
  const int kv_tot        = pos_offset + M;
  if (kv_tot <= sparse_thresh) return;

  const int tid = TID, wave = tid >> 5, lane = tid & 31;
  const int col = lane & 15, hi = lane >> 4;
  const int M_eff = M - q_start;
  const int n_qblk = (M_eff + 7) >> 3;
  const int m0 = q_start + GX * 64;
  if (m0 >= M) return;

  const int q_max_pos = pos_offset + ((m0 + 63 < M) ? (m0 + 63) : (M - 1));
  const int n_vis_blk = (q_max_pos >> 6) + 1;
  const int n_pool_tot = (kv_tot + 3) >> 2;
  const int half_b = (((n_vis_blk + 1) >> 1) + 3) & ~3;
  const int blk_beg = (GY == 0) ? 0 : half_b;
  const int blk_end = (GY == 0) ? ((half_b < n_vis_blk) ? half_b : n_vis_blk) : n_vis_blk;
  if (blk_beg >= blk_end) return;

  // 1. Load 64 query tokens x 4 heads -> s_Q[swz8] (2048 v4u / 512t = 4)
  #pragma unroll
  for (int u = 0; u < 4; ++u) {
    int idx = tid + u * 512;
    int r = idx >> 3, c16 = idx & 7;
    int tok = m0 + (r >> 2);
    s_Q[swz8(r, c16)] = (tok < M) ? *(const v4u*)(IQ_fp8 + ((long)m0 * 4 + r) * 128 + c16 * 16) : (v4u){};
  }
  if (tid < 256) {
    int tok = m0 + (tid >> 2);
    s_qsc[tid] = (tok < M) ? iq_sc[(long)m0 * 4 + tid] : 0.0f;
  }
  sync_wg();

  // Cache this wave's 8 Q scales in registers (wave w owns 4 tokens = 16 Q-rows!)
  const int wq = wave * 16;
  float qs[8];
  #pragma unroll
  for (int g = 0; g < 8; ++g) qs[g] = s_qsc[wq + hi * 8 + g];
  const int tokA = m0 + wave * 4 + hi * 2;
  const int tokB = tokA + 1;
  const int posA = pos_offset + tokA;
  const int posB = pos_offset + tokB;
  const bool validA = (tokA < M);
  const bool validB = (tokB < M);

  // 2. Sweep KV blocks in steps of 4 (= 64 Pool-4 keys)
  #pragma nounroll
  for (int b0 = blk_beg; b0 < blk_end; b0 += 4) {
    const int p_base = b0 * 16;
    {
      int r = tid >> 3, c16 = tid & 7;
      int pid = p_base + r;
      s_K[swz8(r, c16)] = (pid < n_pool_tot) ? *(const v4u*)(KP_fp8 + (long)pid * 128 + c16 * 16) : (v4u){};
    }
    if (tid < 64) {
      int pid = p_base + tid;
      s_ksc[tid] = (pid < n_pool_tot) ? kp_sc[pid] : 0.0f;
    }
    sync_wg();

    #pragma nounroll
    for (int bi = 0; bi < 4; ++bi) {
      const int blk = b0 + bi;
      float bm = -__builtin_inff();
      if (blk < blk_end) {
        const int k_sub = bi * 16;
        v8f acc = {};
        #pragma unroll
        for (int c16 = 0; c16 < 8; ++c16) {
          const u32* ap = (const u32*)&s_Q[swz8(wq + col, c16)] + hi * 2;
          const u32* bp = (const u32*)&s_K[swz8(k_sub + col, c16)] + hi * 2;
          acc = wmma_fp8(*(const v2i*)ap, *(const v2i*)bp, acc);
        }
        const int pid = p_base + k_sub + col;
        const int p_end = pid * 4 + 3;
        const float ks = s_ksc[k_sub + col];
        float sA = -__builtin_inff();
        if (validA && pid < n_pool_tot && p_end <= posA) {
          sA = (__builtin_fmaxf(acc[0], 0.0f) * qs[0] + __builtin_fmaxf(acc[1], 0.0f) * qs[1] +
                __builtin_fmaxf(acc[2], 0.0f) * qs[2] + __builtin_fmaxf(acc[3], 0.0f) * qs[3]) * ks;
        }
        float sB = -__builtin_inff();
        if (validB && pid < n_pool_tot && p_end <= posB) {
          sB = (__builtin_fmaxf(acc[4], 0.0f) * qs[4] + __builtin_fmaxf(acc[5], 0.0f) * qs[5] +
                __builtin_fmaxf(acc[6], 0.0f) * qs[6] + __builtin_fmaxf(acc[7], 0.0f) * qs[7]) * ks;
        }
        bm = wave_max(__builtin_fmaxf(sA, sB), lane);
      }
      if (lane == 0) s_wmax[wave * 4 + bi] = bm;
    }
    sync_wg();

    if (tid < 32) {
      const int qg_loc = tid >> 2;
      const int bi = tid & 3;
      const int q_blk = GX * 8 + qg_loc;
      const int blk = b0 + bi;
      if (q_blk < n_qblk && blk < blk_end) {
        float sc8 = __builtin_fmaxf(s_wmax[(qg_loc * 2) * 4 + bi], s_wmax[(qg_loc * 2 + 1) * 4 + bi]);
        blk_scores[(long)q_blk * max_blks + blk] = (sc8 > -65504.0f) ? clamp_h(sc8) : (half)(-65504.0f);
      }
    }
    sync_wg();
  }
}
#endif

// =============================================================================
// 2D) Exact Top-32 Block-64 Selection (Sink-1 + Local-4 + Top-27 = 2,048 tok!)
//     100% exact selection over up to 8,192 KV blocks (524,288 tokens / 512K!) in < 35 us!
//     Outputs ascending-sorted sel_blks[n_qblk, 32] (u16) and sel_cnt[n_qblk] (u16).
//     Grid: ((M_eff + 7) / 8, 1, 1), Local: (256, 1, 1) -> 34.2 KiB LDS (<= 64 KiB, WGP-safe!)
// =============================================================================
#ifdef KERN_qsa_idx_topk32_v23
GLOBAL WG256
void qsa_idx_topk32_v23(const half* __restrict__ blk_scores,
                        const int* __restrict__ dyn_meta,
                        u16* __restrict__ sel_blks,
                        u16* __restrict__ sel_cnt,
                        int M, int max_blks, int q_start) {
  LDS float s_sc[8192];   // 32 KiB: all blocks up to 512K (524,288 tokens)!
  LDS float s_tval[256];  //  1 KiB: per-thread local max over 32 blocks
  LDS int   s_tidx[256];  //  1 KiB: per-thread argmax
  LDS float s_wval[8];
  LDS int   s_widx[8];
  LDS u16   s_out[32];
  LDS int   s_win_idx;

  const int pos_offset    = dyn_meta[0];
  const int sparse_thresh = dyn_meta[1];
  const int kv_tot        = pos_offset + M;
  if (kv_tot <= sparse_thresh) return;

  const int tid = TID, wave = tid >> 5, lane = tid & 31;
  const int q_blk = GX;
  const int m0 = q_start + q_blk * 8;
  if (m0 >= M) return;

  const int q_max_pos = pos_offset + ((m0 + 7 < M) ? (m0 + 7) : (M - 1));
  int n_valid = (q_max_pos >> 6) + 1;
  if (n_valid > max_blks) n_valid = max_blks;
  if (n_valid > 8192) n_valid = 8192;

  if (n_valid <= 32) {
    if (tid < n_valid) sel_blks[(long)q_blk * 32 + tid] = (u16)tid;
    if (tid == 0) sel_cnt[q_blk] = (u16)n_valid;
    return;
  }

  // Always include Sink block 0 + 4 Local causal blocks [n_valid-4 .. n_valid-1]
  const int loc_start = n_valid - 4;
  if (tid == 0) {
    s_out[0] = (u16)0;
    s_out[1] = (u16)(loc_start + 0);
    s_out[2] = (u16)(loc_start + 1);
    s_out[3] = (u16)(loc_start + 2);
    s_out[4] = (u16)(loc_start + 3);
  }

  // Each thread loads its 32 contiguous blocks into LDS and computes initial local max
  const half* row = blk_scores + (long)q_blk * max_blks;
  float best_v = -__builtin_inff();
  int   best_i = 0x7fffffff;
  const int b_base = tid * 32;
  #pragma nounroll
  for (int j = 0; j < 32; ++j) {
    int b = b_base + j;
    float sc = (b >= 1 && b < loc_start) ? (float)row[b] : -__builtin_inff();
    s_sc[b] = sc;
    if (sc > best_v || (sc == best_v && b < best_i)) {
      best_v = sc;
      best_i = b;
    }
  }
  s_tval[tid] = best_v;
  s_tidx[tid] = best_i;
  sync_wg();

  // Exact iterative Top-27 extraction (only winning thread refreshes its 32-elem slice!)
  #pragma nounroll
  for (int k = 0; k < 27; ++k) {
    float v = s_tval[tid];
    int   ix = s_tidx[tid];
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
      float ov = bperm_f32(v, lane ^ s);
      int   oi = bperm_i32(ix, lane ^ s);
      if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
    }
    if (lane == 0) { s_wval[wave] = v; s_widx[wave] = ix; }
    sync_wg();
    if (wave == 0) {
      float wv = (lane < 8) ? s_wval[lane] : -__builtin_inff();
      int   wi = (lane < 8) ? s_widx[lane] : 0x7fffffff;
      #pragma unroll
      for (int s = 4; s > 0; s >>= 1) {
        float ov = bperm_f32(wv, lane ^ s);
        int   oi = bperm_i32(wi, lane ^ s);
        if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
      }
      if (lane == 0) {
        s_win_idx = wi;
        s_out[5 + k] = (u16)((wi >= 0 && wi < n_valid) ? wi : 0);
        if (wi >= 0 && wi < 8192) s_sc[wi] = -__builtin_inff();
      }
    }
    sync_wg();
    int widx = s_win_idx;
    if (widx >= 0 && widx < 8192 && tid == (widx >> 5)) {
      float nbv = -__builtin_inff();
      int   nbi = 0x7fffffff;
      #pragma nounroll
      for (int j = 0; j < 32; ++j) {
        int b = b_base + j;
        float sc = s_sc[b];
        if (sc > nbv || (sc == nbv && b < nbi)) { nbv = sc; nbi = b; }
      }
      s_tval[tid] = nbv;
      s_tidx[tid] = nbi;
    }
    sync_wg();
  }

  // Sort the 32 selected block indices ascending via 1-wave bitonic sort!
  if (wave == 0) {
    int val = (int)s_out[lane];
    #pragma unroll
    for (int sz = 2; sz <= 32; sz <<= 1) {
      const bool dir = ((lane & sz) == 0);
      #pragma unroll
      for (int st = sz >> 1; st > 0; st >>= 1) {
        int other = bperm_i32(val, lane ^ st);
        bool swap = ((lane & st) == 0) ? (dir ? (val > other) : (val < other))
                                       : (dir ? (val < other) : (val > other));
        if (swap) val = other;
      }
    }
    sel_blks[(long)q_blk * 32 + lane] = (u16)val;
    if (lane == 0) sel_cnt[q_blk] = (u16)32;
  }
}
#endif

// =============================================================================
// 2E) QSA FlashAttention-2 FP8 V2.3 Unified Dense (<=8K) + Sparse Top-2048 (256K!)
//     Reads dynamic pos_offset / sparse_thresh from dyn_meta[4]:
//       - kv_tot <= sparse_thresh: 100% exact dense causal FlashAttention-2 FP8
//       - kv_tot >  sparse_thresh: O(1) Sparse Top-32 blocks (2,048 tokens) via
//         sel_blks[q_blk, 0..31] from Qwen4's native Lightning Indexer!
//     Grid: ((M_eff + 7) / 8, 2, 1), Local: (512, 1, 1) -> 53.5 KiB LDS (2 WGs/WGP!)
// =============================================================================
#ifdef KERN_qsa_flash_gqa8_fp8_v23
GLOBAL WG512
void qsa_flash_gqa8_fp8_v23(const u8* __restrict__ Q_fp8, const float* __restrict__ q_sc,
                            const u8* __restrict__ K_fp8, const float* __restrict__ k_sc,
                            const u8* __restrict__ V_fp8, const float* __restrict__ v_sc,
                            const half* __restrict__ proj,
                            const int* __restrict__ dyn_meta,
                            const u16* __restrict__ sel_blks,
                            const u16* __restrict__ sel_cnt,
                            half* __restrict__ y_out,
                            u8* __restrict__ out_hi, u8* __restrict__ out_lo, half* __restrict__ out_s_T,
                            u8* __restrict__ out_a4, half* __restrict__ out_a4_s_T, half* __restrict__ out_a4_z_T,
                            int M, int M_pad, int kv_cap, int fwht_tag, int flags, int q_start) {
  LDS v4u   s_Q[64 * 16];     // 16 KiB: XOR-swizzled FP8 Q[64, 256]
  LDS v4u   s_KV[64 * 16];    // 16 KiB: XOR-swizzled FP8 K[64, 256] / VT[256, 64]
  LDS float s_S[64 * 64];     // 16 KiB: Q@K^T FP32 / epilogue staging
  LDS u8    s_P[64 * 64];     //  4 KiB: FP8 P[64, 64]
  LDS float s_qsc[64];
  LDS float s_ksc[64];
  LDS float s_vsc[64];
  LDS float s_m[64];
  LDS float s_l[64];
  LDS float s_alpha[64];
  LDS float s_vmax;

  const int tid = TID, wave = tid >> 5, lane = tid & 31;
  const int col = lane & 15, hi = lane >> 4;
  const int pos_offset    = dyn_meta[0];
  const int sparse_thresh = dyn_meta[1];
  const int M_eff = M - q_start;
  const int n_qblk = (M_eff + 7) >> 3;
  const int q_blk = n_qblk - 1 - GX; // reverse causal order!
  const int m0 = q_start + q_blk * 8;
  const int kvh = GY;
  const int wq = (wave >> 2) * 16;
  const int w4 = wave & 3;
  const int wd = w4 * 64;
  const int kv_tot = pos_offset + M;

  const long q_row0 = ((long)kvh * M + m0) * 8;
  const u8* Qp = Q_fp8 + q_row0 * 256;
  const int valid_qrows = ((M - m0) < 8 ? (M - m0) : 8) * 8;
  #pragma unroll
  for (int u = 0; u < 2; ++u) {
    int idx = tid + u * 512;
    int r = idx >> 4, c16 = idx & 15;
    s_Q[swz16(r, c16)] = (r < valid_qrows) ? *(const v4u*)(Qp + (long)idx * 16) : (v4u){};
  }
  if (tid < 64) {
    s_qsc[tid] = (tid < valid_qrows) ? (q_sc[q_row0 + tid] * (0.0625f * LOG2E_F32)) : 0.0f;
    s_m[tid] = -__builtin_inff();
    s_l[tid] = 0.0f;
  }
  sync_wg();

  v8f o_acc[4] = {};
  float cur_pv_scale = 1.0f;
  const u8* Kp = K_fp8 + ((long)kvh * kv_cap) * 256;
  const u8* Vp = V_fp8 + ((long)kvh * kv_cap) * 256;
  const float* ksp = k_sc + (long)kvh * kv_cap;
  const float* vsp = v_sc + (long)kvh * kv_cap;

  const int q_max_pos = pos_offset + ((m0 + 7 < M) ? (m0 + 7) : (M - 1));
  const int kv_limit = (q_max_pos + 1 < kv_tot) ? (q_max_pos + 1) : kv_tot;
  const bool use_sparse = (kv_tot > sparse_thresh);
  const int n_steps = use_sparse ? (int)sel_cnt[q_blk] : ((kv_limit + 63) >> 6);
  const u16* my_sel = sel_blks + (long)q_blk * 32;

  #pragma nounroll
  for (int step = 0; step < n_steps; ++step) {
    const int kv0 = use_sparse ? ((int)my_sel[step] * 64) : (step * 64);

    // 1. Load K_fp8[kv0..kv0+63, 0..255] -> s_KV[swz16] + k_sc, v_sc
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
      int idx = tid + u * 512;
      int r = idx >> 4, c16 = idx & 15;
      s_KV[swz16(r, c16)] = (kv0 + r < kv_tot) ? *(const v4u*)(Kp + (long)(kv0 + r) * 256 + c16 * 16) : (v4u){};
    }
    if (tid < 64) {
      s_ksc[tid] = (kv0 + tid < kv_tot) ? ksp[kv0 + tid] : 0.0f;
      s_vsc[tid] = (kv0 + tid < kv_tot) ? vsp[kv0 + tid] : 0.0f;
    }
    sync_wg();

    if (wave == 0) {
      float vm = wave_max(__builtin_fmaxf(s_vsc[lane], s_vsc[lane + 32]), lane);
      if (lane == 0) s_vmax = (vm > 1e-8f) ? vm : 1.0f;
    }

    // 2. Q @ K^T [64, 64] at 383 TFLOPS FP8 WMMA
    {
      const int k_sub = w4 * 16;
      v8f s_acc = {};
      #pragma nounroll
      for (int c16 = 0; c16 < 16; ++c16) {
        const u32* ap = (const u32*)&s_Q[swz16(wq + col, c16)] + hi * 2;
        const u32* bp = (const u32*)&s_KV[swz16(k_sub + col, c16)] + hi * 2;
        s_acc = wmma_fp8(*(const v2i*)ap, *(const v2i*)bp, s_acc);
      }
      float ks = s_ksc[k_sub + col];
      #pragma unroll
      for (int g = 0; g < 8; ++g) {
        int r = wq + hi * 8 + g;
        s_S[r * 64 + k_sub + col] = s_acc[g] * (s_qsc[r] * ks);
      }
    }
    sync_wg();

    // 3. Online Softmax across 64 rows x 64 keys
    const float v_max = s_vmax;
    const float inv_vmax_240 = 240.0f / v_max;
    const float pv_scale = v_max * (1.0f / 240.0f);
    const bool full_causal = (kv0 + 63 <= pos_offset + m0) && (kv0 + 63 < kv_tot) && (m0 + 7 < M);
    const float vs0 = s_vsc[lane] * inv_vmax_240;
    const float vs1 = s_vsc[lane + 32] * inv_vmax_240;

    #pragma nounroll
    for (int rr = 0; rr < 4; ++rr) {
      const int r = wave * 4 + rr;
      const int tok = m0 + (r >> 3);
      const int q_pos = pos_offset + tok;
      const int k0 = kv0 + lane, k1 = kv0 + lane + 32;
      float sc0, sc1;
      bool v0, v1;
      if (full_causal) {
        v0 = true; v1 = true;
        sc0 = s_S[r * 64 + lane];
        sc1 = s_S[r * 64 + lane + 32];
      } else {
        v0 = (tok < M && k0 < kv_tot && k0 <= q_pos);
        v1 = (tok < M && k1 < kv_tot && k1 <= q_pos);
        sc0 = v0 ? s_S[r * 64 + lane]      : -__builtin_inff();
        sc1 = v1 ? s_S[r * 64 + lane + 32] : -__builtin_inff();
      }
      float m_blk = wave_max(__builtin_fmaxf(sc0, sc1), lane);
      float m_old = s_m[r];
      float m_new = __builtin_fmaxf(m_old, m_blk);
      float alpha = (m_old == -__builtin_inff()) ? 0.0f : __builtin_exp2f(m_old - m_new);
      float p0 = (v0 && m_new > -__builtin_inff()) ? __builtin_exp2f(sc0 - m_new) : 0.0f;
      float p1 = (v1 && m_new > -__builtin_inff()) ? __builtin_exp2f(sc1 - m_new) : 0.0f;
      u32 pk01 = __builtin_amdgcn_cvt_pk_fp8_f32(p0 * vs0, p1 * vs1, 0, false);
      s_P[r * 64 + lane]      = (u8)(pk01 & 0xFFu);
      s_P[r * 64 + lane + 32] = (u8)((pk01 >> 8) & 0xFFu);
      float l_blk = wave_sum(p0 + p1, lane);
      if (lane == 0) {
        s_m[r] = m_new;
        s_l[r] = s_l[r] * alpha + l_blk;
        s_alpha[r] = alpha;
      }
    }
    sync_wg();

    // 4. Load V_fp8[kv0..kv0+63, 0..255] + 8x8 FP8 Register Transpose -> s_KV as VT[256, 64]
    {
      v2u* s_VT = (v2u*)s_KV;
      const int k_grp = wave & 7;
      const int d_hi  = (wave >> 3) * 16;
      const int t = lane & 7, d_sub = lane >> 3;
      const int kv_r = kv0 + k_grp * 8 + t;
      const bool v_ok = (kv_r < kv_tot);
      const u8* vp_row = Vp + (long)kv_r * 256;
      #pragma nounroll
      for (int rep = 0; rep < 4; ++rep) {
        int d_grp = d_hi + rep * 4 + d_sub;
        v2u vv = v_ok ? *(const v2u*)(vp_row + d_grp * 8) : (v2u){0u, 0u};
        v2u vt = transpose_8x8_u8(vv, lane);
        s_VT[swz8(d_grp * 8 + t, k_grp)] = vt;
      }
    }
    sync_wg();

    // 5. Rescale o_acc + accumulate P @ V^T via FP8 WMMA
    const float sc_ratio = cur_pv_scale / pv_scale;
    cur_pv_scale = pv_scale;
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
      float al = s_alpha[wq + hi * 8 + g] * sc_ratio;
      #pragma unroll
      for (int j = 0; j < 4; ++j) o_acc[j][g] *= al;
    }
    {
      const v2u* s_VT = (const v2u*)s_KV;
      #pragma nounroll
      for (int k16 = 0; k16 < 4; ++k16) {
        int k8 = k16 * 2 + hi;
        v2i a = *(const v2i*)(s_P + (wq + col) * 64 + k8 * 8);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          v2u b_u = s_VT[swz8(wd + j * 16 + col, k8)];
          o_acc[j] = wmma_fp8(a, (v2i){(int)b_u[0], (int)b_u[1]}, o_acc[j]);
        }
      }
    }
    sync_wg();
  }

  // Epilogue: normalize by cur_pv_scale / l * sigmoid(Gate) + fused FWHT-128 + quant
  #pragma nounroll
  for (int pass = 0; pass < 4; ++pass) {
    const int r_base = pass * 16;
    if (wq == r_base) {
      #pragma nounroll
      for (int j = 0; j < 4; ++j) {
        int d = wd + j * 16 + col;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
          int r_sub = hi * 8 + g;
          int r = r_base + r_sub;
          int tok = m0 + (r >> 3);
          int qh  = kvh * 8 + (r & 7);
          float val = 0.0f;
          if (tok < M) {
            float inv_l = (s_l[r] > 0.0f) ? (cur_pv_scale / s_l[r]) : 0.0f;
            float gv = (float)proj[(long)tok * 9216 + 4096 + qh * 256 + d];
            val = o_acc[j][g] * inv_l * fast_sig(gv);
            if (flags & 1) y_out[((long)tok * 16 + qh) * 256 + d] = clamp_h(val);
          }
          if (flags & 30) s_S[r_sub * 256 + d] = val;
        }
      }
    }
    if (flags & 30) {
      sync_wg();
      #pragma nounroll
      for (int it = 0; it < 2; ++it) {
        int grp32 = wave * 2 + it;
        int r_sub = grp32 >> 1, h128 = grp32 & 1;
        int r = r_base + r_sub;
        int tok = m0 + (r >> 3);
        if (tok < M) {
          int tok_o = tok - q_start;
          int qh = kvh * 8 + (r & 7);
          int g128 = qh * 2 + h128;
          u32 col_e = (u32)(g128 * 128 + lane * 4);
          __asm__ volatile("" : "+v"(col_e));
          v4f v = *(const v4f*)(s_S + r_sub * 256 + h128 * 128 + lane * 4);
          fwht128_lane(v, lane, (u32)fwht_tag, col_e);

          float amax = __builtin_fmaxf(__builtin_fmaxf(__builtin_fabsf(v[0]), __builtin_fabsf(v[1])),
                                       __builtin_fmaxf(__builtin_fabsf(v[2]), __builtin_fabsf(v[3])));
          amax = wave_max(amax, lane);
          const long off2048 = (long)tok_o * 2048 + g128 * 64 + lane * 2;
          if (flags & 18) {
            const float inv_denom = (flags & 16) ? (1.0f / 240.0f) : (1.0f / 127.0f);
            half sh = amax > 0.0f ? (half)(amax * inv_denom) : (half)1.0f;
            if (lane == 0) out_s_T[(long)g128 * M_pad + tok_o] = sh;
            float inv = (amax > 0.0f && (float)sh > 0.0f) ? (1.0f / (float)sh) : 0.0f;
            if (flags & 16) {
              *(u32*)(out_hi + (off2048 << 1)) =
                  pack_fp8x4(v[0]*inv, v[1]*inv, v[2]*inv, v[3]*inv);
            } else {
              i8 q[4] = { quant_s8(v[0]*inv), quant_s8(v[1]*inv), quant_s8(v[2]*inv), quant_s8(v[3]*inv) };
              u8* hp = out_hi + off2048;
              u8* lp = out_lo + off2048;
              hp[0] = (u8)(((q[0] >> 4) & 0xF) | (((q[1] >> 4) & 0xF) << 4));
              hp[1] = (u8)(((q[2] >> 4) & 0xF) | (((q[3] >> 4) & 0xF) << 4));
              lp[0] = (u8)((q[0] & 0xF) | ((q[1] & 0xF) << 4));
              lp[1] = (u8)((q[2] & 0xF) | ((q[3] & 0xF) << 4));
            }
          }
          if (flags & 4) {
            half sh4 = amax > 0.0f ? (half)(amax * (0.86f / 7.0f)) : (half)1.0f;
            if (lane == 0) out_a4_s_T[(long)g128 * M_pad + tok_o] = sh4;
            float inv4 = (amax > 0.0f && (float)sh4 > 0.0f) ? (1.0f / (float)sh4) : 0.0f;
            i8 q4[4] = { quant_s4(v[0]*inv4), quant_s4(v[1]*inv4), quant_s4(v[2]*inv4), quant_s4(v[3]*inv4) };
            u8* ap = out_a4 + off2048;
            ap[0] = (u8)((q4[0] & 0xF) | ((q4[1] & 0xF) << 4));
            ap[1] = (u8)((q4[2] & 0xF) | ((q4[3] & 0xF) << 4));
          } else if (flags & 8) {
            float vmin = wave_min(__builtin_fminf(__builtin_fminf(v[0], v[1]), __builtin_fminf(v[2], v[3])), lane);
            float vmax = wave_max(__builtin_fmaxf(__builtin_fmaxf(v[0], v[1]), __builtin_fmaxf(v[2], v[3])), lane);
            float span = vmax - vmin;
            half sh4 = span > 1e-8f ? (half)(span * (1.0f / 15.0f)) : (half)1.0f;
            half zp  = (half)vmin;
            if (lane == 0) {
              out_a4_s_T[(long)g128 * M_pad + tok_o] = sh4;
              out_a4_z_T[(long)g128 * M_pad + tok_o] = zp;
            }
            float inv4 = (span > 1e-8f && (float)sh4 > 0.0f) ? (1.0f / (float)sh4) : 0.0f;
            float zf = (float)zp;
            u8 q4[4] = { quant_u4((v[0]-zf)*inv4), quant_u4((v[1]-zf)*inv4), quant_u4((v[2]-zf)*inv4), quant_u4((v[3]-zf)*inv4) };
            u8* ap = out_a4 + off2048;
            ap[0] = (u8)((q4[0] & 0xF) | ((q4[1] & 0xF) << 4));
            ap[1] = (u8)((q4[2] & 0xF) | ((q4[3] & 0xF) << 4));
          }
        }
      }
      sync_wg();
    }
  }
}
#endif
