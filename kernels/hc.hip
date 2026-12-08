// =============================================================================
// hc.hip — Hyper-Connection (HC) V2.2 Kernels (7 kernels)
// =============================================================================
#ifndef R9700_V22_COMMON_HIPH
#include "common.hiph"
#endif
// =============================================================================
// 3A) Vectorized HC Norm BF16 -> INT8 V2.2 (128-bit v4u/v8h/v4f coalesced loads/stores!)
//     Grid: (4 * M, 1, 1), Local: (256, 1, 1) -> each thread owns 8 CONTIGUOUS dims d0=tid*8!
// =============================================================================
#ifdef KERN_hc_norm_bf16_i8_v22
GLOBAL WG256
void hc_norm_bf16_i8_v22(u16* __restrict__ R, const half* __restrict__ block_out,
                         const float* __restrict__ inj, const float* __restrict__ w_norm,
                         i8* __restrict__ xn_i8, float* __restrict__ xs, int M, int apply) {
  LDS float s_part[8];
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
  if (lane == 0) s_part[wave] = ss;
  sync_wg();
  if (wave == 0) {
    float tot = lane < 8 ? s_part[lane] : 0.0f;
    tot = wave_sum(tot, lane);
    if (lane == 0) s_part[0] = __builtin_amdgcn_rsqf(tot * (1.0f / 2048.0f) + 1e-6f);
  }
  sync_wg();
  const float inv_rms = s_part[0];

  const float* gp = w_norm + c * 2048 + d0;
  v4f g0 = *(const v4f*)(gp + 0), g1 = *(const v4f*)(gp + 4);
  float amax = 0.0f;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    vals[j]     *= inv_rms * g0[j]; amax = __builtin_fmaxf(amax, __builtin_fabsf(vals[j]));
    vals[j + 4] *= inv_rms * g1[j]; amax = __builtin_fmaxf(amax, __builtin_fabsf(vals[j + 4]));
  }
  amax = wave_max(amax, lane);
  if (lane == 0) s_part[wave] = amax;
  sync_wg();
  if (wave == 0) {
    float mx = lane < 8 ? s_part[lane] : 0.0f;
    mx = wave_max(mx, lane);
    if (lane == 0) {
      xs[row] = mx > 0.0f ? (mx * (1.0f / 127.0f)) : 1.0f;
      s_part[0] = mx > 0.0f ? (127.0f / mx) : 0.0f;
    }
  }
  sync_wg();
  const float inv_q = s_part[0];
  u32 p0 = ((u32)(u8)quant_s8(vals[0]*inv_q))       | ((u32)(u8)quant_s8(vals[1]*inv_q) << 8) |
           ((u32)(u8)quant_s8(vals[2]*inv_q) << 16) | ((u32)(u8)quant_s8(vals[3]*inv_q) << 24);
  u32 p1 = ((u32)(u8)quant_s8(vals[4]*inv_q))       | ((u32)(u8)quant_s8(vals[5]*inv_q) << 8) |
           ((u32)(u8)quant_s8(vals[6]*inv_q) << 16) | ((u32)(u8)quant_s8(vals[7]*inv_q) << 24);
  *(v2u*)(xn_i8 + (long)row * 2048 + d0) = (v2u){p0, p1};
}
#endif

// =============================================================================
// 3B) Vectorized Fused MoE Combine + BF16 R Update + Next 4-Stream HC Norm V2.2!
//     Grid: (M, 1, 1), Local: (256, 1, 1) -> 128-bit v8h reads on ye_srt (8x fewer mem ops!)
// =============================================================================
#ifdef KERN_hc_moe_combine_norm_bf16_v22
GLOBAL WG256
void hc_moe_combine_norm_bf16_v22(const half* __restrict__ ye_srt, const int* __restrict__ pair_pos,
                                  const half* __restrict__ y_sh, const float* __restrict__ sh_gate,
                                  u16* __restrict__ R, const float* __restrict__ inj,
                                  const float* __restrict__ next_wnorm,
                                  i8* __restrict__ next_xn_i8, float* __restrict__ next_xs, int M) {
  LDS float s_part[8];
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
    if (lane == 0) s_part[wave] = ss;
    sync_wg();
    if (wave == 0) {
      float tot = lane < 8 ? s_part[lane] : 0.0f;
      tot = wave_sum(tot, lane);
      if (lane == 0) s_part[0] = __builtin_amdgcn_rsqf(tot * (1.0f / 2048.0f) + 1e-6f);
    }
    sync_wg();
    const float inv_rms = s_part[0];

    const float* gp = next_wnorm + c * 2048 + d0;
    v4f g0 = *(const v4f*)(gp + 0), g1 = *(const v4f*)(gp + 4);
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      vals[j]     *= inv_rms * g0[j]; amax = __builtin_fmaxf(amax, __builtin_fabsf(vals[j]));
      vals[j + 4] *= inv_rms * g1[j]; amax = __builtin_fmaxf(amax, __builtin_fabsf(vals[j + 4]));
    }
    amax = wave_max(amax, lane);
    if (lane == 0) s_part[wave] = amax;
    sync_wg();
    if (wave == 0) {
      float mx = lane < 8 ? s_part[lane] : 0.0f;
      mx = wave_max(mx, lane);
      if (lane == 0) {
        next_xs[row] = mx > 0.0f ? (mx * (1.0f / 127.0f)) : 1.0f;
        s_part[0] = mx > 0.0f ? (127.0f / mx) : 0.0f;
      }
    }
    sync_wg();
    const float inv_q = s_part[0];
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
// 3C) HC Up + 4-Stream Mix + FWHT-128 + Transposed sA_T + Clipped S4 / Asym U4 Quant V2.2!
//     Grid: (16, (M + 31) / 32, 1), Local: (256, 1, 1)
//     flags: bit0=x_rot_f16, bit1=x_rot_i8, bit2=x_hi/x_lo + x_s[M,16] + x_s_T[16,M_pad],
//            bit3=a4_q + a4_s[M,16] + a4_s_T[16,M_pad] (clipped S4),
//            bit4=u4_q (written to a4_q) + a4_s_T[16,M_pad] + a4_z_T[16,M_pad] (Asym-U4 for Dense!)
// =============================================================================
#ifdef KERN_hc_up_fwht_quant_v22
GLOBAL WG256
void hc_up_fwht_quant_v22(const i8* __restrict__ lo_i8, const float* __restrict__ ls,
                          const i8* __restrict__ w_up, const float* __restrict__ s_up,
                          const i8* __restrict__ xn_i8, const float* __restrict__ xs,
                          half* __restrict__ x_rot_f16, i8* __restrict__ x_rot_i8,
                          u8* __restrict__ x_hi, u8* __restrict__ x_lo,
                          half* __restrict__ x_s, half* __restrict__ x_s_T,
                          u8* __restrict__ a4_q, half* __restrict__ a4_s,
                          half* __restrict__ a4_s_T, half* __restrict__ a4_z_T,
                          half* __restrict__ df2_tap,
                          int M, int M_pad, int fwht_tag, int flags, int save_tap_row) {
  LDS v2i   sa_all[32 * 32];
  LDS v2i   sb[128 * 4];
  LDS float mix_lds[32 * 128];
  const int tid = TID, wave = tid >> 5, lane = tid & 31, col = lane & 15, hi = (lane >> 4) & 1;
  const int grp = GX, m0 = GY * 32;
  const int wm = (wave >> 2) * 16, wn = (wave & 3) * 32;

  #pragma unroll
  for (int u = 0; u < 4; ++u) {
    int idx = tid + u * 256;
    int r = idx >> 5, k_v2 = idx & 31;
    v2i va = (m0 + r < M) ? *(const v2i*)(lo_i8 + (long)(m0 + r) * 256 + k_v2 * 8) : (v2i){};
    sa_all[r * 32 + (k_v2 ^ ((r >> 2) & 3))] = va;
  }
  sync_wg();

  const int c = col & 3;
  #pragma nounroll
  for (int sub4 = 0; sub4 < 4; ++sub4) {
    const int n0 = grp * 512 + sub4 * 128;
    v8i acc[2] = {};
    #pragma nounroll
    for (int k0 = 0; k0 < 256; k0 += 32) {
      #pragma unroll
      for (int u = 0; u < 2; ++u) {
        int idx = tid + u * 256, r = idx >> 2, sub = idx & 3;
        sb[swz4(r, sub)] = *(const v2i*)(w_up + (long)(n0 + r) * 256 + k0 + sub * 8);
      }
      sync_wg();
      int k_base = k0 >> 3;
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        int sub = h * 2 + hi;
        int rm = wm + col;
        v2i a  = sa_all[rm * 32 + ((k_base + sub) ^ ((rm >> 2) & 3))];
        v2i b0 = sb[swz4(wn + 0  + col, sub)];
        v2i b1 = sb[swz4(wn + 16 + col, sub)];
        acc[0] = wmma_iu8(a, b0, acc[0]);
        acc[1] = wmma_iu8(a, b1, acc[1]);
      }
      sync_wg();
    }
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int n = n0 + wn + j * 16 + col;
      const int d_loc = sub4 * 32 + ((wn + j * 16 + col) >> 2);
      const int d_glob = grp * 128 + d_loc;
      const float sw = s_up[n];
      #pragma nounroll
      for (int g = 0; g < 8; ++g) {
        const int r_loc = wm + hi * 8 + g;
        const int m = m0 + r_loc;
        float term = 0.0f;
        if (m < M) {
          float gate = fast_sig((float)acc[j][g] * (ls[m] * sw));
          float xval = (float)xn_i8[((long)m * 4 + c) * 2048 + d_glob] * xs[m * 4 + c];
          term = gate * xval * 0.25f;
        }
        term += bperm_f32(term, lane ^ 1);
        term += bperm_f32(term, lane ^ 2);
        if (c == 0) mix_lds[r_loc * 128 + d_loc] = term;
      }
    }
  }
  sync_wg();

  #pragma nounroll
  for (int rr = 0; rr < 4; ++rr) {
    const int r_loc = wave * 4 + rr;
    const int m = m0 + r_loc;
    if (m < M) {
      const int col_base = grp * 128 + lane * 4;
      v4f v = *(const v4f*)(mix_lds + r_loc * 128 + lane * 4);
      if (save_tap_row >= 0 && m == save_tap_row) {
        *(v4h*)(df2_tap + col_base) = (v4h){ clamp_h(v[0]), clamp_h(v[1]), clamp_h(v[2]), clamp_h(v[3]) };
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
      if (flags & 8) {
        // Clipped INT4 (0.86 clip) for W4A4 MoE GU and/or Sym-S4 Dense!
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
        // Asym-U4 [0..15] for 181 TOPS zero-repack Dense (qkvz/qsa_qkvf)!
        float vmin = wave_min(__builtin_fminf(__builtin_fminf(v[0], v[1]), __builtin_fminf(v[2], v[3])), lane);
        float vmax = wave_max(__builtin_fmaxf(__builtin_fmaxf(v[0], v[1]), __builtin_fmaxf(v[2], v[3])), lane);
        float span = vmax - vmin;
        half sh4 = span > 1e-8f ? (half)(span * (1.0f / 15.0f)) : (half)1.0f;
        half zp  = (half)vmin;
        if (lane == 0) {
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

#ifdef KERN_hc_down_act_fused_v22
GLOBAL __attribute__((amdgpu_flat_work_group_size(640, 640), amdgpu_waves_per_eu(12, 16)))
void hc_down_act_fused_v22(const i8* __restrict__ xn_i8, const float* __restrict__ xs,
                           const i8* __restrict__ w_di, const float* __restrict__ s_di,
                           i8* __restrict__ lo_i8, float* __restrict__ ls, float* __restrict__ inj,
                           int M, int write_inj) {
  union HcDownLds {
    struct {
      v4u sa[2][32 * 4];   //  4 KiB: 32 rows x 64 B (4 x v4u, XOR swizzled!)
      v4u sb[2][320 * 4];  // 40 KiB: 320 rows x 64 B -> 44 KiB total!
    } gemm;
    float s_lo[32 * 256];  // 32 KiB: single-pass epilogue for SiLU + INT8!
  };
  LDS HcDownLds lds;
  LDS float s_xs[32 * 4];  // 0.5 KiB
  LDS float s_sw[320];     // 1.25 KiB -> 45.75 KiB total!

  const int tid = TID, wave = tid >> 5, lane = tid & 31, col = lane & 15, hi = lane >> 4;
  const int m0 = GX * 32;
  const int wm = (wave >= 10) ? 16 : 0;                    // 2 M-waves: 0, 16
  const int wn = (wave >= 10 ? (wave - 10) : wave) * 32;   // 10 N-waves: 0, 32, ..., 288!

  if (tid < 128) {
    int r = tid >> 2, c = tid & 3;
    s_xs[tid] = (m0 + r < M) ? xs[(m0 + r) * 4 + c] : 0.0f;
  }
  if (tid < 320) s_sw[tid] = s_di[tid] * 0.25f;

  // Stage A: 32 x 4 v4u = 128 loads (tid < 128)
  const int ra = tid >> 2, ca = tid & 3;
  const int a_swz = ra * 4 + (ca ^ ((ra >> 1) & 3));
  const bool a_valid = (tid < 128) && (m0 + ra < M);
  const u64 a_row_off = (u64)(m0 + ra) * 8192ull + (u64)(ca * 16);

  // Stage B: 320 x 4 v4u = 1280 loads = 640 threads x 2 coalesced loads!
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

  // Write inj[m, 0..3] directly from N-wave wn=256 (j=0, col=0..3 -> n=256..259)!
  if (write_inj && wn == 256 && col < 4) {
    const float sw = s_sw[256 + col];
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
      int m = m0 + wm + hi * 8 + g;
      if (m < M) inj[m * 4 + col] = acc_f[0][g] * sw;
    }
  }

  // Single-pass fused SiLU + Row-INT8 quant on cols 0..255!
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

  // 32 rows across 20 waves (1-2 rows/wave), 8 contiguous cols/lane!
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
      mx = wave_max(mx, lane);
      if (lane == 0) ls[m] = mx > 0.0f ? (mx * (1.0f / 127.0f)) : 1.0f;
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
// 2) Ultra-Fast Coalesced BM=64 HC Up + 4-Stream Mix + FWHT-128 + Quant V2.2!
//    Grid: (16, (M + 63) / 64, 1), Local: (512, 1, 1) -> 16 waves = 4 M-waves x 4 N-waves!
//    ELIMINATES 1-byte stride-2048 uncoalesced xn_i8 loads via 128-bit coalesced LDS staging!
//    2x fewer w_up reloads! Also writes row-major a4_s & a4_z for Asym-U4 MoE GU!
// =============================================================================
#ifdef KERN_hc_up_fwht_quant_fast_v22
GLOBAL WG512
void hc_up_fwht_quant_fast_v22(const i8* __restrict__ lo_i8, const float* __restrict__ ls,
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
    v4u sb[2][128 * 2];      // 8 KiB: double-buffered w_up[128, 32] (2 x v4u per row)
    i8  s_xn[64 * 4 * 32];   // 8 KiB: COALESCED staged xn_i8[64, 4, 32] per sub4!
  };
  LDS v4u    sa_all[64 * 16]; // 16 KiB: lo_i8[64, 256] resident across all 4 sub4s!
  LDS SbOrXn u_lds;           //  8 KiB
  LDS float  mix_lds[64 * 128]; // 32 KiB
  LDS float  s_ls[64];        // 0.25 KiB
  LDS float  s_xs[64 * 4];    // 1.00 KiB -> 57.25 KiB total (2 WGs/WGP!)

  const int tid = TID, wave = tid >> 5, lane = tid & 31, col = lane & 15, hi = lane >> 4;
  const int grp = GX, m0 = GY * 64;
  const int wm = (wave >> 2) * 16, wn = (wave & 3) * 32; // 4 M-waves x 4 N-waves = 64 x 128!

  // 1. Load lo_i8[64, 256] (1024 v4u / 512t = 2 v4u/thread) + s_ls + s_xs!
  #pragma unroll
  for (int u = 0; u < 2; ++u) {
    int idx = tid + u * 512;
    int r = idx >> 4, c16 = idx & 15;
    v4u va = (m0 + r < M) ? *(const v4u*)(lo_i8 + (long)(m0 + r) * 256 + c16 * 16) : (v4u){0u,0u,0u,0u};
    sa_all[r * 16 + (c16 ^ ((r >> 1) & 3))] = va;
  }
  if (tid < 64)  s_ls[tid] = (m0 + tid < M) ? ls[m0 + tid] : 0.0f;
  if (tid < 256) {
    int r = tid >> 2, c = tid & 3;
    s_xs[tid] = (m0 + r < M) ? xs[(m0 + r) * 4 + c] : 0.0f;
  }
  lds_sync_wg();

  const int c_lane = col & 3;
  const int rm = wm + col;
  const int a_rm_sw = (rm >> 1) & 3;
  const v2i* sa_v2 = (const v2i*)sa_all;

  // Coalesced xn_i8 staging indices (512t x 1 v4u = 8192 B = 64 rows x 4 streams x 32 B!)
  const int xr = tid >> 3;        // 0..63 (row)
  const int xc = (tid >> 1) & 3;  // 0..3 (stream)
  const int xh = tid & 1;         // 0..1 (16B half of 32B sub4)
  const bool x_valid = (m0 + xr < M);
  const i8* xn_base = xn_i8 + ((long)(m0 + xr) * 4 + xc) * 2048 + grp * 128 + xh * 16;

  #pragma nounroll
  for (int sub4 = 0; sub4 < 4; ++sub4) {
    const int n0 = grp * 512 + sub4 * 128;
    // Prologue k0 = 0 (256 v4u = 128 rows x 2 v4u)
    if (tid < 256) {
      int r = tid >> 1, c2 = tid & 1;
      u_lds.sb[0][r * 2 + (c2 ^ ((r >> 2) & 1))] = *(const v4u*)(w_up + (long)(n0 + r) * 256 + c2 * 16);
    }
    lds_sync_wg();

    v8i acc[2] = {};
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
        acc[0] = wmma_iu8(a, b0, acc[0]);
        acc[1] = wmma_iu8(a, b1, acc[1]);
      }
      lds_sync_wg();
    }

    // Coalesced 128-bit stage of xn_i8[m0..m0+63, 0..3, sub4*32 .. sub4*32+31] -> u_lds.s_xn!
    *(v4u*)(u_lds.s_xn + ((xr * 4 + xc) * 32 + xh * 16)) =
        x_valid ? *(const v4u*)(xn_base + sub4 * 32) : (v4u){0u,0u,0u,0u};
    lds_sync_wg();

    #pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int n = n0 + wn + j * 16 + col;
      const int d_sub = (wn + j * 16 + col) >> 2; // 0..31
      const int d_loc = sub4 * 32 + d_sub;
      const float sw = s_up[n];
      #pragma nounroll
      for (int g = 0; g < 8; ++g) {
        const int r_loc = wm + hi * 8 + g;
        float term = 0.0f;
        if (m0 + r_loc < M) {
          float gate = fast_sig((float)acc[j][g] * (s_ls[r_loc] * sw));
          float xval = (float)u_lds.s_xn[(r_loc * 4 + c_lane) * 32 + d_sub] * s_xs[r_loc * 4 + c_lane];
          term = gate * xval * 0.25f;
        }
        term += bperm_f32(term, lane ^ 1);
        term += bperm_f32(term, lane ^ 2);
        if (c_lane == 0) mix_lds[r_loc * 128 + d_loc] = term;
      }
    }
    lds_sync_wg();
  }

  // FWHT-128 + multi-format quant: 64 rows / 16 waves = 4 rows/wave!
  #pragma nounroll
  for (int rr = 0; rr < 4; ++rr) {
    const int r_loc = wave * 4 + rr;
    const int m = m0 + r_loc;
    if (m < M) {
      const int col_base = grp * 128 + lane * 4;
      v4f v = *(const v4f*)(mix_lds + r_loc * 128 + lane * 4);
      if (save_tap_row >= 0 && m == save_tap_row) {
        *(v4h*)(df2_tap + col_base) = (v4h){ clamp_h(v[0]), clamp_h(v[1]), clamp_h(v[2]), clamp_h(v[3]) };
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

#ifdef KERN_hc_down_i8
// Double-Buffered BM=64, BN=64, K=8192 (4 streams x 2048) W8A8 HC Down+Inject
// Grid: (5, (M + 63) / 64, 1), Local: (256, 1, 1)
GLOBAL __attribute__((amdgpu_flat_work_group_size(256, 256)))
void hc_down_i8(const i8* xn_i8, const float* xs, const i8* w_di, const float* s_di,
                float* di_out, int M) {
  LDS v2i sa[2][64 * 4];
  LDS v2i sb[2][64 * 4];
  const int tid = TID, wave = tid >> 5, lane = tid & 31, col = lane & 15, hi = (lane >> 4) & 1;
  const int n0 = GX * 64, m0 = GY * 64;
  const int wm = (wave >> 1) * 16, wn = (wave & 1) * 32;

  v8f acc_f[2] = {};
  for (int c = 0; c < 4; ++c) {
    v8i acc_i[2] = {};
    const int k_base = c * 2048;
    {
      int r = tid >> 2, sub = tid & 3;
      v2i va = (m0 + r < M)   ? *(const v2i*)(xn_i8 + (long)(m0 + r) * 8192 + k_base + sub * 8) : (v2i){};
      v2i vb = (n0 + r < 320) ? *(const v2i*)(w_di  + (long)(n0 + r) * 8192 + k_base + sub * 8) : (v2i){};
      sa[0][swz4(r, sub)] = va;
      sb[0][swz4(r, sub)] = vb;
    }
    sync_wg();
    for (int k0 = 0; k0 < 2048; k0 += 32) {
      int slot = (k0 >> 5) & 1;
      if (k0 + 32 < 2048) {
        int r = tid >> 2, sub = tid & 3;
        v2i va = (m0 + r < M)   ? *(const v2i*)(xn_i8 + (long)(m0 + r) * 8192 + k_base + k0 + 32 + sub * 8) : (v2i){};
        v2i vb = (n0 + r < 320) ? *(const v2i*)(w_di  + (long)(n0 + r) * 8192 + k_base + k0 + 32 + sub * 8) : (v2i){};
        sa[slot ^ 1][swz4(r, sub)] = va;
        sb[slot ^ 1][swz4(r, sub)] = vb;
      }
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        int sub = h * 2 + hi;
        v2i a  = sa[slot][swz4(wm + col, sub)];
        v2i b0 = sb[slot][swz4(wn + 0  + col, sub)];
        v2i b1 = sb[slot][swz4(wn + 16 + col, sub)];
        acc_i[0] = wmma_iu8(a, b0, acc_i[0]);
        acc_i[1] = wmma_iu8(a, b1, acc_i[1]);
      }
      sync_wg();
    }
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
      int m = m0 + wm + hi * 8 + g;
      float sx = (m < M) ? xs[m * 4 + c] : 0.0f;
      acc_f[0][g] = __builtin_fmaf((float)acc_i[0][g], sx, acc_f[0][g]);
      acc_f[1][g] = __builtin_fmaf((float)acc_i[1][g], sx, acc_f[1][g]);
    }
  }

  #pragma unroll
  for (int j = 0; j < 2; ++j) {
    int n = n0 + wn + j * 16 + col;
    if (n < 320) {
      float sw = s_di[n] * 0.25f;
      #pragma unroll
      for (int g = 0; g < 8; ++g) {
        int m = m0 + wm + hi * 8 + g;
        if (m < M) di_out[(long)m * 320 + n] = acc_f[j][g] * sw;
      }
    }
  }
}
#endif

#ifdef KERN_hc_down_act
// Grid: (M, 1, 1), Local: (256, 1, 1). SiLU + row-i8 on [0..255] + save inj [256..259]
GLOBAL __attribute__((amdgpu_flat_work_group_size(256, 256)))
void hc_down_act(const float* di_out, i8* lo_i8, float* ls, float* inj_out, int M, int has_inj) {
  LDS float s_part[8];
  const int m = GX, tid = TID, wave = tid >> 5, lane = tid & 31;
  if (m >= M) return;
  const float* row = di_out + (long)m * 320;
  if (has_inj && tid < 4) inj_out[m * 4 + tid] = row[256 + tid];
  float z = fast_silu(row[tid]);
  float amax = wave_max(__builtin_fabsf(z), lane);
  if (lane == 0) s_part[wave] = amax;
  sync_wg();
  if (wave == 0) {
    float mx = lane < 8 ? s_part[lane] : 0.0f;
    mx = wave_max(mx, lane);
    if (lane == 0) {
      ls[m] = mx > 0.0f ? (mx * (1.0f / 127.0f)) : 1.0f;
      s_part[0] = mx > 0.0f ? (127.0f / mx) : 0.0f;
    }
  }
  sync_wg();
  lo_i8[(long)m * 256 + tid] = quant_s8(z * s_part[0]);
}
#endif
