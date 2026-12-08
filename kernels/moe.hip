// =============================================================================
// moe.hip — Grouped MoE & Router V2.2 Kernels (13 kernels)
// =============================================================================
#ifndef R9700_V22_COMMON_HIPH
#include "common.hiph"
#endif
// -----------------------------------------------------------------------------
// 4D) V2.2 MoE GU BM=64 W4A4 (Temporal MALL, 1 barrier/k64, supports dn_a4=0 W4A8 or dn_a4=1 W4A4 inter!)
//     Grid: (4, max_tiles, 1), Local: (512, 1, 1)
// -----------------------------------------------------------------------------
#ifdef KERN_moe_gu_bm64_w4a4_v22
GLOBAL WG512
void moe_gu_bm64_w4a4_v22(const u8* __restrict__ W_layer,
                          const u8* __restrict__ X_a4, const u8* __restrict__ X_unused,
                          const half* __restrict__ sX,
                          const int* __restrict__ sorted_pairs,
                          const int* __restrict__ tiles, const int* __restrict__ ntiles,
                          u8* __restrict__ inter_hi, u8* __restrict__ inter_lo,
                          half* __restrict__ inter_s,
                          int fwht_tag, int dn_a4) {
  const int ti = GY;
  if (ti >= *ntiles) return;

  union MoeGuLds {
    struct {
      v4u sa_hi[2][128];
      v4u sb_g[2][256];
      v4u sb_u[2][256];
    } kbuf;
    float h_lds[32 * 128];
  };
  LDS MoeGuLds lds;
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
  const int my_a_r = (tid < 128) ? (tid >> 1) : 0;
  const int my_a_c = tid & 1;
  const int my_tok = (tid < 128) ? s_tok[my_a_r] : -1;

  const u8*  exp_p = W_layer + (u64)ex * Q4_EXP_STRIDE;
  const u8*  gf_q  = exp_p + Q4_GU_Q_OFF + (u64)gf * (32ull * 8192ull);
  const u16* gf_s  = (const u16*)(exp_p + Q4_GU_S_OFF) + (u64)gf * (16ull * 256ull);

  {
    const v4u wv = load_t_v4u(gf_q + (u64)tid * 16ull);
    if (tid < 256) commit_128x32B_256t(wv, lds.kbuf.sb_g[0], tid);
    else           commit_128x32B_256t(wv, lds.kbuf.sb_u[0], tid - 256);
    if (tid < 128) {
      v4u av = (my_tok >= 0) ? load_t_v4u(X_a4 + (u64)my_tok * 1024ull + (u64)(my_a_c * 16)) : (v4u){0u,0u,0u,0u};
      commit_128x32B_256t(av, lds.kbuf.sa_hi[0], tid);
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
        v4u av = (my_tok >= 0) ? load_t_v4u(X_a4 + (u64)my_tok * 1024ull + (u64)((k64 + 1) * 32 + my_a_c * 16)) : (v4u){0u,0u,0u,0u};
        commit_128x32B_256t(av, lds.kbuf.sa_hi[nxt], tid);
      }
    }
    if (wave_active) {
      const v4u ah  = lds.kbuf.sa_hi[slot][idx_m];
      const v4u bg0 = lds.kbuf.sb_g[slot][idx_n0], bg1 = lds.kbuf.sb_g[slot][idx_n1];
      const v4u bu0 = lds.kbuf.sb_u[slot][idx_n0], bu1 = lds.kbuf.sb_u[slot][idx_n1];
      v8i cg0 = {}, cg1 = {}, cu0 = {}, cu1 = {};
      cg0 = wmma_iu4_ss((v2i){(int)ah[0], (int)ah[1]}, (v2i){(int)bg0[0], (int)bg0[1]}, cg0);
      cg1 = wmma_iu4_ss((v2i){(int)ah[0], (int)ah[1]}, (v2i){(int)bg1[0], (int)bg1[1]}, cg1);
      cu0 = wmma_iu4_ss((v2i){(int)ah[0], (int)ah[1]}, (v2i){(int)bu0[0], (int)bu0[1]}, cu0);
      cu1 = wmma_iu4_ss((v2i){(int)ah[0], (int)ah[1]}, (v2i){(int)bu1[0], (int)bu1[1]}, cu1);
      cg0 = wmma_iu4_ss((v2i){(int)ah[2], (int)ah[3]}, (v2i){(int)bg0[2], (int)bg0[3]}, cg0);
      cg1 = wmma_iu4_ss((v2i){(int)ah[2], (int)ah[3]}, (v2i){(int)bg1[2], (int)bg1[3]}, cg1);
      cu0 = wmma_iu4_ss((v2i){(int)ah[2], (int)ah[3]}, (v2i){(int)bu0[2], (int)bu0[3]}, cu0);
      cu1 = wmma_iu4_ss((v2i){(int)ah[2], (int)ah[3]}, (v2i){(int)bu1[2], (int)bu1[3]}, cu1);

      const u16* sg_p = gf_s + g128 * 256;
      const u16* su_p = sg_p + 128;
      const u16 pg0 = sg_p[rn0], pg1 = sg_p[rn1], pu0 = su_p[rn0], pu1 = su_p[rn1];
#if PREFILL_DUAL_UE4M3
      const float swg0 = is_hi64 ? ue4m3_hi_f32(pg0) : ue4m3_lo_f32(pg0);
      const float swg1 = is_hi64 ? ue4m3_hi_f32(pg1) : ue4m3_lo_f32(pg1);
      const float swu0 = is_hi64 ? ue4m3_hi_f32(pu0) : ue4m3_lo_f32(pu0);
      const float swu1 = is_hi64 ? ue4m3_hi_f32(pu1) : ue4m3_lo_f32(pu1);
#else
      const float swg0 = (float)__builtin_bit_cast(half, pg0);
      const float swg1 = (float)__builtin_bit_cast(half, pg1);
      const float swu0 = (float)__builtin_bit_cast(half, pu0);
      const float swu1 = (float)__builtin_bit_cast(half, pu1);
#endif
      #pragma unroll
      for (int r = 0; r < 8; ++r) {
        float sx = (float)s_xs[(wm + hi * 8 + r) * 16 + g128];
        acc_g[0][r] += (float)cg0[r] * (sx * swg0);
        acc_g[1][r] += (float)cg1[r] * (sx * swg1);
        acc_u[0][r] += (float)cu0[r] * (sx * swu0);
        acc_u[1][r] += (float)cu1[r] * (sx * swu1);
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
        if (dn_a4) {
          half sh4 = amax > 0.0f ? (half)(amax * (0.86f / 7.0f)) : (half)1.0f;
          if (lane == 0) inter_s[(long)pos * 4 + gf] = sh4;
          float inv4 = (amax > 0.0f && (float)sh4 > 0.0f) ? (1.0f / (float)sh4) : 0.0f;
          i8 q4[4] = { quant_s4(v[0]*inv4), quant_s4(v[1]*inv4), quant_s4(v[2]*inv4), quant_s4(v[3]*inv4) };
          u8* hp = inter_hi + (long)pos * 256 + gf * 64 + lane * 2;
          hp[0] = (u8)((q4[0] & 0xF) | ((q4[1] & 0xF) << 4));
          hp[1] = (u8)((q4[2] & 0xF) | ((q4[3] & 0xF) << 4));
        } else {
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
    }
    lds_sync_wg();
  }
}
#endif

// -----------------------------------------------------------------------------
// 4E) V2.2 MoE Down BM=64 W4A4 (Single-Pass iu4_ss! 12.6 KiB LDS -> ~0.48 ms/L @ M=4096!)
//     Grid: (16, max_tiles, 1), Local: (256, 1, 1)
// -----------------------------------------------------------------------------
#ifdef KERN_moe_dn_bm64_w4a4_v22
GLOBAL WG256
void moe_dn_bm64_w4a4_v22(const u8* __restrict__ W_layer,
                          const u8* __restrict__ inter_a4, const u8* __restrict__ inter_unused,
                          const half* __restrict__ inter_s, const half* __restrict__ pair_wt,
                          const int* __restrict__ tiles, const int* __restrict__ ntiles,
                          half* __restrict__ ye_out) {
  const int ti = GY;
  if (ti >= *ntiles) return;

  LDS v4u  sa[2][128]; // 4 KiB
  LDS v4u  sb[2][256]; // 8 KiB -> 12.6 KiB total! (8 WGs/WGP!)
  LDS half s_is[64 * 4];
  LDS half s_wt[64];

  const int tid = TID, wave = tid >> 5, lane = tid & 31, col = lane & 15, hi = lane >> 4;
  const int n128 = GX;
  const int ex = tiles[ti * 3 + 0], base = tiles[ti * 3 + 1], count = tiles[ti * 3 + 2];

  {
    int r = tid >> 2, g = tid & 3;
    s_is[tid] = (r < count) ? inter_s[(long)(base + r) * 4 + g] : (half)0.0f;
  }
  if (tid < 64) s_wt[tid] = (tid < count) ? pair_wt[base + tid] : (half)0.0f;

  const u8*  exp_p = W_layer + (u64)ex * Q4_EXP_STRIDE;
  const u8*  dn_q  = exp_p + Q4_DN_Q_OFF + (u64)n128 * (8ull * 4096ull);
  const u16* dn_s  = (const u16*)(exp_p + Q4_DN_S_OFF) + (u64)n128 * (4ull * 128ull);

  const int ra = tid >> 1, ca = tid & 1;
  const bool valid_a = (tid < 128) && (ra < count);
  const u64 a_off = (u64)(base + ra) * 256ull + (u64)(ca * 16);

  {
    commit_128x32B_256t(load_t_v4u(dn_q + (u64)tid * 16ull), sb[0], tid);
    if (tid < 128) {
      v4u av = valid_a ? load_t_v4u(inter_a4 + a_off) : (v4u){0u,0u,0u,0u};
      commit_128x32B_256t(av, sa[0], tid);
    }
  }
  lds_sync_wg();

  const int wm = (wave >> 2) * 32, wn = (wave & 3) * 32;
  const int rm0 = wm + col, rm1 = wm + 16 + col, rn0 = wn + col, rn1 = wn + 16 + col;
  const int idx_m0 = rm0 * 2 + (hi ^ ((rm0 >> 2) & 1));
  const int idx_m1 = rm1 * 2 + (hi ^ ((rm1 >> 2) & 1));
  const int idx_n0 = rn0 * 2 + (hi ^ ((rn0 >> 2) & 1));
  const int idx_n1 = rn1 * 2 + (hi ^ ((rn1 >> 2) & 1));

  v8f acc_f[2][2] = {};
  #pragma nounroll
  for (int k64 = 0; k64 < 8; ++k64) {
    const int slot = k64 & 1, nxt = slot ^ 1, g128 = k64 >> 1, is_hi64 = k64 & 1;
    if (k64 + 1 < 8) {
      commit_128x32B_256t(load_t_v4u(dn_q + (u64)(k64 + 1) * 4096ull + (u64)tid * 16ull), sb[nxt], tid);
      if (tid < 128) {
        v4u av = valid_a ? load_t_v4u(inter_a4 + a_off + (u64)((k64 + 1) * 32)) : (v4u){0u,0u,0u,0u};
        commit_128x32B_256t(av, sa[nxt], tid);
      }
    }
    const v4u b0 = sb[slot][idx_n0], b1 = sb[slot][idx_n1];
    const u16* sd_p = dn_s + g128 * 128;
    const u16 pd0 = sd_p[rn0], pd1 = sd_p[rn1];
#if PREFILL_DUAL_UE4M3
    const float sw0 = is_hi64 ? ue4m3_hi_f32(pd0) : ue4m3_lo_f32(pd0);
    const float sw1 = is_hi64 ? ue4m3_hi_f32(pd1) : ue4m3_lo_f32(pd1);
#else
    const float sw0 = (float)__builtin_bit_cast(half, pd0);
    const float sw1 = (float)__builtin_bit_cast(half, pd1);
#endif
    if (wm < count) {
      const v4u a0 = sa[slot][idx_m0];
      v8i c0 = {}, c1 = {};
      c0 = wmma_iu4_ss((v2i){(int)a0[0], (int)a0[1]}, (v2i){(int)b0[0], (int)b0[1]}, c0);
      c1 = wmma_iu4_ss((v2i){(int)a0[0], (int)a0[1]}, (v2i){(int)b1[0], (int)b1[1]}, c1);
      c0 = wmma_iu4_ss((v2i){(int)a0[2], (int)a0[3]}, (v2i){(int)b0[2], (int)b0[3]}, c0);
      c1 = wmma_iu4_ss((v2i){(int)a0[2], (int)a0[3]}, (v2i){(int)b1[2], (int)b1[3]}, c1);
      #pragma unroll
      for (int r = 0; r < 8; ++r) {
        float sh = (float)s_is[(wm + hi * 8 + r) * 4 + g128];
        acc_f[0][0][r] += (float)c0[r] * (sh * sw0);
        acc_f[0][1][r] += (float)c1[r] * (sh * sw1);
      }
    }
    if (wm + 16 < count) {
      const v4u a1 = sa[slot][idx_m1];
      v8i c0 = {}, c1 = {};
      c0 = wmma_iu4_ss((v2i){(int)a1[0], (int)a1[1]}, (v2i){(int)b0[0], (int)b0[1]}, c0);
      c1 = wmma_iu4_ss((v2i){(int)a1[0], (int)a1[1]}, (v2i){(int)b1[0], (int)b1[1]}, c1);
      c0 = wmma_iu4_ss((v2i){(int)a1[2], (int)a1[3]}, (v2i){(int)b0[2], (int)b0[3]}, c0);
      c1 = wmma_iu4_ss((v2i){(int)a1[2], (int)a1[3]}, (v2i){(int)b1[2], (int)b1[3]}, c1);
      #pragma unroll
      for (int r = 0; r < 8; ++r) {
        float sh = (float)s_is[(wm + 16 + hi * 8 + r) * 4 + g128];
        acc_f[1][0][r] += (float)c0[r] * (sh * sw0);
        acc_f[1][1][r] += (float)c1[r] * (sh * sw1);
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
// 3A) GPU Init Kernel: Precompute MoE GU k64 Weight Sums (gu_wsum[256, 4, 32, 2, 128] FP16)!
//     Runs ONCE per layer at startup (< 0.25 ms/layer = 5 ms total for 22L)!
//     Grid: (256, 4, 1), Local: (256, 1, 1) -> tid = gu*128 + r!
// =============================================================================
#ifdef KERN_compute_moe_gu_wsum_v22
GLOBAL WG256
void compute_moe_gu_wsum_v22(const u8* __restrict__ W_layer, half* __restrict__ gu_wsum) {
  const int ex = GX, gf = GY, tid = TID;
  const int gu = tid >> 7, r = tid & 127;
  const u8*  exp_p = W_layer + (u64)ex * Q4_EXP_STRIDE;
  const u8*  gf_q  = exp_p + Q4_GU_Q_OFF + (u64)gf * (32ull * 8192ull);
  const u16* gf_s  = (const u16*)(exp_p + Q4_GU_S_OFF) + (u64)gf * (16ull * 256ull);
  half*      out_p = gu_wsum + ((u64)ex * 4ull + (u64)gf) * (32ull * 256ull);

  #pragma nounroll
  for (int k64 = 0; k64 < 32; ++k64) {
    const u8* row = gf_q + (u64)k64 * 8192ull + (u64)tid * 32ull;
    int s_int = 0;
    #pragma unroll
    for (int b = 0; b < 32; ++b) {
      u8 byte = row[b];
      int lo = (int)(byte & 0xFu); if (lo >= 8) lo -= 16;
      int hi = (int)(byte >> 4);   if (hi >= 8) hi -= 16;
      s_int += lo + hi;
    }
    const int g128 = k64 >> 1, is_hi64 = k64 & 1;
    const u16 pk = gf_s[g128 * 256 + gu * 128 + r];
    const float sw = is_hi64 ? ue4m3_hi_f32(pk) : ue4m3_lo_f32(pk);
    out_p[(u64)k64 * 256ull + (u64)tid] = clamp_h((float)s_int * sw);
  }
}
#endif

// =============================================================================
// 3B) Unclipped Asym-U4 MoE GU BM=64 V2.2 (wmma_iu4_us, 16-level full range, 0 clipping!)
//     Same ~0.94 ms/L speed as Sym-S4 W4A4, with W4A8-grade accuracy!
//     Grid: (4, max_tiles, 1), Local: (512, 1, 1)
// =============================================================================
#ifdef KERN_moe_gu_bm64_w4a4_asym_v22
GLOBAL WG512
void moe_gu_bm64_w4a4_asym_v22(const u8* __restrict__ W_layer, const half* __restrict__ gu_wsum,
                               const u8* __restrict__ X_u4, const half* __restrict__ sX,
                               const half* __restrict__ zX,
                               const int* __restrict__ sorted_pairs,
                               const int* __restrict__ tiles, const int* __restrict__ ntiles,
                               u8* __restrict__ inter_hi, u8* __restrict__ inter_lo,
                               half* __restrict__ inter_s,
                               int fwht_tag, int dn_a4) {
  const int ti = GY;
  if (ti >= *ntiles) return;

  union MoeGuLds {
    struct {
      v4u sa_hi[2][128];
      v4u sb_g[2][256];
      v4u sb_u[2][256];
    } kbuf;
    float h_lds[32 * 128];
  };
  LDS MoeGuLds lds;
  LDS int  s_tok[64];
  LDS half s_xs[64 * 16];
  LDS half s_xz[64 * 16];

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
    s_xz[i] = (tk >= 0) ? zX[(long)tk * 16 + g] : (half)0.0f;
  }
  const int my_a_r = (tid < 128) ? (tid >> 1) : 0;
  const int my_a_c = tid & 1;
  const int my_tok = (tid < 128) ? s_tok[my_a_r] : -1;

  const u8*   exp_p = W_layer + (u64)ex * Q4_EXP_STRIDE;
  const u8*   gf_q  = exp_p + Q4_GU_Q_OFF + (u64)gf * (32ull * 8192ull);
  const u16*  gf_s  = (const u16*)(exp_p + Q4_GU_S_OFF) + (u64)gf * (16ull * 256ull);
  const half* gf_ws = gu_wsum + ((u64)ex * 4ull + (u64)gf) * (32ull * 256ull);

  {
    const v4u wv = *(const v4u*)(gf_q + (u64)tid * 16ull);
    if (tid < 256) commit_128x32B_256t(wv, lds.kbuf.sb_g[0], tid);
    else           commit_128x32B_256t(wv, lds.kbuf.sb_u[0], tid - 256);
    if (tid < 128) {
      v4u av = (my_tok >= 0) ? *(const v4u*)(X_u4 + (u64)my_tok * 1024ull + (u64)(my_a_c * 16)) : (v4u){0u,0u,0u,0u};
      commit_128x32B_256t(av, lds.kbuf.sa_hi[0], tid);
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
      const v4u wv = *(const v4u*)(gf_q + (u64)(k64 + 1) * 8192ull + (u64)tid * 16ull);
      if (tid < 256) commit_128x32B_256t(wv, lds.kbuf.sb_g[nxt], tid);
      else           commit_128x32B_256t(wv, lds.kbuf.sb_u[nxt], tid - 256);
      if (tid < 128) {
        v4u av = (my_tok >= 0) ? *(const v4u*)(X_u4 + (u64)my_tok * 1024ull + (u64)((k64 + 1) * 32 + my_a_c * 16)) : (v4u){0u,0u,0u,0u};
        commit_128x32B_256t(av, lds.kbuf.sa_hi[nxt], tid);
      }
    }
    if (wave_active) {
      const v4u ah  = lds.kbuf.sa_hi[slot][idx_m];
      const v4u bg0 = lds.kbuf.sb_g[slot][idx_n0], bg1 = lds.kbuf.sb_g[slot][idx_n1];
      const v4u bu0 = lds.kbuf.sb_u[slot][idx_n0], bu1 = lds.kbuf.sb_u[slot][idx_n1];
      v8i cg0 = {}, cg1 = {}, cu0 = {}, cu1 = {};
      cg0 = wmma_iu4_us((v2i){(int)ah[0], (int)ah[1]}, (v2i){(int)bg0[0], (int)bg0[1]}, cg0);
      cg1 = wmma_iu4_us((v2i){(int)ah[0], (int)ah[1]}, (v2i){(int)bg1[0], (int)bg1[1]}, cg1);
      cu0 = wmma_iu4_us((v2i){(int)ah[0], (int)ah[1]}, (v2i){(int)bu0[0], (int)bu0[1]}, cu0);
      cu1 = wmma_iu4_us((v2i){(int)ah[0], (int)ah[1]}, (v2i){(int)bu1[0], (int)bu1[1]}, cu1);
      cg0 = wmma_iu4_us((v2i){(int)ah[2], (int)ah[3]}, (v2i){(int)bg0[2], (int)bg0[3]}, cg0);
      cg1 = wmma_iu4_us((v2i){(int)ah[2], (int)ah[3]}, (v2i){(int)bg1[2], (int)bg1[3]}, cg1);
      cu0 = wmma_iu4_us((v2i){(int)ah[2], (int)ah[3]}, (v2i){(int)bu0[2], (int)bu0[3]}, cu0);
      cu1 = wmma_iu4_us((v2i){(int)ah[2], (int)ah[3]}, (v2i){(int)bu1[2], (int)bu1[3]}, cu1);

      const u16* sg_p = gf_s + g128 * 256;
      const u16* su_p = sg_p + 128;
      const float swg0 = is_hi64 ? ue4m3_hi_f32(sg_p[rn0]) : ue4m3_lo_f32(sg_p[rn0]);
      const float swg1 = is_hi64 ? ue4m3_hi_f32(sg_p[rn1]) : ue4m3_lo_f32(sg_p[rn1]);
      const float swu0 = is_hi64 ? ue4m3_hi_f32(su_p[rn0]) : ue4m3_lo_f32(su_p[rn0]);
      const float swu1 = is_hi64 ? ue4m3_hi_f32(su_p[rn1]) : ue4m3_lo_f32(su_p[rn1]);
      const half* wg_p = gf_ws + k64 * 256;
      const half* wu_p = wg_p + 128;
      const float wsg0 = (float)wg_p[rn0], wsg1 = (float)wg_p[rn1];
      const float wsu0 = (float)wu_p[rn0], wsu1 = (float)wu_p[rn1];
      #pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int sr = (wm + hi * 8 + r) * 16 + g128;
        const float sx = (float)s_xs[sr];
        const float zx = (float)s_xz[sr];
        acc_g[0][r] = __builtin_fmaf((float)cg0[r], sx * swg0, __builtin_fmaf(zx, wsg0, acc_g[0][r]));
        acc_g[1][r] = __builtin_fmaf((float)cg1[r], sx * swg1, __builtin_fmaf(zx, wsg1, acc_g[1][r]));
        acc_u[0][r] = __builtin_fmaf((float)cu0[r], sx * swu0, __builtin_fmaf(zx, wsu0, acc_u[0][r]));
        acc_u[1][r] = __builtin_fmaf((float)cu1[r], sx * swu1, __builtin_fmaf(zx, wsu1, acc_u[1][r]));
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
        if (dn_a4) {
          half sh4 = amax > 0.0f ? (half)(amax * (0.86f / 7.0f)) : (half)1.0f;
          if (lane == 0) inter_s[(long)pos * 4 + gf] = sh4;
          float inv4 = (amax > 0.0f && (float)sh4 > 0.0f) ? (1.0f / (float)sh4) : 0.0f;
          i8 q4[4] = { quant_s4(v[0]*inv4), quant_s4(v[1]*inv4), quant_s4(v[2]*inv4), quant_s4(v[3]*inv4) };
          u8* hp = inter_hi + (long)pos * 256 + gf * 64 + lane * 2;
          hp[0] = (u8)((q4[0] & 0xF) | ((q4[1] & 0xF) << 4));
          hp[1] = (u8)((q4[2] & 0xF) | ((q4[3] & 0xF) << 4));
        } else {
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
    }
    lds_sync_wg();
  }
}
#endif

#ifdef KERN_moe_route_prefix_v22
GLOBAL WG256_CAP128
void moe_route_prefix_v22(int* counts, int* exp_cursor, int* tiles, int* ntiles, int tile_m) {
  LDS int wave_tiles[8];
  const int tid = TID, wave = tid >> 5, lane = tid & 31;
  int cnt = counts[tid];
  counts[tid] = 0; // self-reset for next layer!
  int nt_loc = (cnt + tile_m - 1) / tile_m;
  int p_tiles = nt_loc;
  #pragma unroll
  for (int s = 1; s < 32; s <<= 1) {
    int pt = bperm_i32(p_tiles, (lane - s) & 31);
    if (lane >= s) p_tiles += pt;
  }
  if (lane == 31) wave_tiles[wave] = p_tiles;
  sync_wg();

  int tile0 = p_tiles - nt_loc;
  for (int w = 0; w < wave; ++w) tile0 += wave_tiles[w];
  exp_cursor[tid] = tile0 * tile_m;
  for (int k = 0; k < nt_loc; ++k) {
    int ti = tile0 + k;
    int valid = cnt - k * tile_m;
    if (valid > tile_m) valid = tile_m;
    tiles[ti * 3 + 0] = tid;
    tiles[ti * 3 + 1] = ti * tile_m;
    tiles[ti * 3 + 2] = valid;
  }
  if (tid == 255) {
    *ntiles = tile0 + nt_loc;
  }
}
#endif

#ifdef KERN_moe_route_scatter_par_v22
GLOBAL WG256_CAP128
void moe_route_scatter_par_v22(int* exp_cursor, const int* top_exps, const float* top_wts,
                               int* pair_pos, int* sorted_pairs, half* pair_wt, int M) {
  const int idx = GX * 256 + TID;
  if (idx >= M * 8) return;
  const int ex = top_exps[idx];
  const int dst = __atomic_fetch_add(&exp_cursor[ex], 1, __ATOMIC_RELAXED);
  pair_pos[idx] = dst;
  sorted_pairs[dst] = idx;
  pair_wt[dst] = (half)top_wts[idx];
}
#endif

// ============================================================================
// 3. Parallel 2-Stage 256-Expert Router + Large-M Grouped Dual-UE4M3 MoE
// ============================================================================

#ifdef KERN_moe_route_topk
// Parallel Top-8 Softmax Router + Expert Histogram!
// Grid: ((M + 7) / 8, 1, 1), Local: (256, 1, 1) -> 1 wave per token!
// NOTE: counts[256] must be zeroed beforehand (or zeroed by moe_route_scatter of prev layer / zero kernel).
GLOBAL __attribute__((amdgpu_flat_work_group_size(256, 256)))
void moe_route_topk(const float* logits, float* top_wts, float* sh_gate,
                    int* top_exps, int* counts, int M) {
  const int tid = TID, wave = tid >> 5, lane = tid & 31;
  const int t = GX * 8 + wave;
  if (t >= M) return;
  const float* row = logits + (long)t * 288;
  if (lane == 0) sh_gate[t] = row[256];
  float v[8], mx = -__builtin_inff();
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    v[i] = row[lane + i * 32];
    mx = __builtin_fmaxf(mx, v[i]);
  }
  mx = wave_max(mx, lane);
  float sum = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    v[i] = fast_exp(v[i] - mx);
    sum += v[i];
  }
  sum = wave_sum(sum, lane);
  float rcp = 1.0f / sum;
  #pragma unroll
  for (int i = 0; i < 8; ++i) v[i] *= rcp;

  float sel = 0.0f, ssum = 0.0f;
  for (int rank = 0; rank < 8; ++rank) {
    float best = v[0]; int ex = lane;
    #pragma unroll
    for (int i = 1; i < 8; ++i) {
      if (v[i] > best) { best = v[i]; ex = lane + i * 32; }
    }
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
      float ob = bperm_f32(best, lane ^ s);
      int   oe = bperm_i32(ex,   lane ^ s);
      if (ob > best || (ob == best && oe < ex)) { best = ob; ex = oe; }
    }
    if ((ex & 31) == lane) {
      v[ex >> 5] = -__builtin_inff();
      top_exps[t * 8 + rank] = ex;
      __atomic_fetch_add(&counts[ex], 1, __ATOMIC_RELAXED);
      ssum += best;
    }
    if (rank == lane) sel = best;
  }
  ssum = wave_sum(ssum, lane);
  ssum = __builtin_fmaxf(ssum, 6.103515625e-5f);
  if (lane < 8) top_wts[t * 8 + lane] = sel / ssum;
}
#endif

#ifdef KERN_moe_route_scatter
// Prefix-scan 256 expert counts -> tiles[ti*3+{ex,base,valid}] + sorted_pairs + pair_wt + pair_pos!
// Also zeroes counts[256] at end so next layer's moe_route_topk needs 0 memset!
// Grid: (1, 1, 1), Local: (256, 1, 1)
GLOBAL __attribute__((amdgpu_flat_work_group_size(256, 256)))
void moe_route_scatter(int* counts, const int* top_exps, const float* top_wts,
                       int* pair_pos, int* sorted_pairs, half* pair_wt,
                       int* tiles, int* ntiles, int M, int tile_m) {
  LDS int cursor[256], wave_tiles[8], s_tot;
  const int tid = TID, wave = tid >> 5, lane = tid & 31;
  int cnt = counts[tid];
  counts[tid] = 0; // self-reset for next layer!
  int nt_loc = (cnt + tile_m - 1) / tile_m;
  int p_tiles = nt_loc;
  #pragma unroll
  for (int s = 1; s < 32; s <<= 1) {
    int pt = bperm_i32(p_tiles, (lane - s) & 31);
    if (lane >= s) p_tiles += pt;
  }
  if (lane == 31) wave_tiles[wave] = p_tiles;
  sync_wg();

  int tile0 = p_tiles - nt_loc;
  for (int w = 0; w < wave; ++w) tile0 += wave_tiles[w];
  cursor[tid] = tile0 * tile_m;
  for (int k = 0; k < nt_loc; ++k) {
    int ti = tile0 + k;
    int valid = cnt - k * tile_m;
    if (valid > tile_m) valid = tile_m;
    tiles[ti * 3 + 0] = tid;
    tiles[ti * 3 + 1] = ti * tile_m;
    tiles[ti * 3 + 2] = valid;
  }
  if (tid == 255) {
    int tt = tile0 + nt_loc;
    s_tot = tt;
    *ntiles = tt;
  }
  sync_wg();

  int tot_rows = s_tot * tile_m;
  for (int i = tid; i < tot_rows; i += 256) {
    sorted_pairs[i] = -1;
    pair_wt[i] = (half)0.0f;
  }
  sync_wg();

  for (int i = tid; i < M * 8; i += 256) {
    int ex = top_exps[i];
    int dst = __atomic_fetch_add(&cursor[ex], 1, __ATOMIC_RELAXED);
    pair_pos[i] = dst;
    sorted_pairs[dst] = i;
    pair_wt[dst] = (half)top_wts[i];
  }
}
#endif

// Fused Large-M Dual-UE4M3 Grouped MoE Gate + Up + SwiGLU + FWHT-128(2000+il) + INT8 Split-Nibble!
// Supports BM=32 and BM=64 AND both W4A8 (383 TOPS) and W4A4 (766 TOPS)!
// Pre-tiled expert GU layout in W_layer:
//   gu_q: [E=256][g_f=0..3][k64=0..31][gu=0..1][r=0..127][32B]  (each gu block = 4096 B contiguous!)
//   gu_s: [E=256][g_f=0..3][g128=0..15][gu=0..1][r=0..127] u16  (each gu block = 256 B contiguous!)
// Grid: (4, max_tiles, 1), Local: (256, 1, 1) -> GX = g_f in 0..3, GY = tile idx!
#if defined(KERN_moe_gu_bm32_w4a8) || defined(KERN_moe_gu_bm32_w4a4) || defined(KERN_moe_gu_bm64_w4a8) || defined(KERN_moe_gu_bm64_w4a4)
#if defined(KERN_moe_gu_bm64_w4a8) || defined(KERN_moe_gu_bm64_w4a4)
#define MOE_BM 64
#else
#define MOE_BM 32
#endif
#if defined(KERN_moe_gu_bm32_w4a4) || defined(KERN_moe_gu_bm64_w4a4)
#define MOE_IS_A4 1
#else
#define MOE_IS_A4 0
#endif

#ifdef KERN_moe_gu_bm32_w4a8
#define MOE_GU_NAME moe_gu_bm32_w4a8
#elif defined(KERN_moe_gu_bm32_w4a4)
#define MOE_GU_NAME moe_gu_bm32_w4a4
#elif defined(KERN_moe_gu_bm64_w4a8)
#define MOE_GU_NAME moe_gu_bm64_w4a8
#else
#define MOE_GU_NAME moe_gu_bm64_w4a4
#endif

#if MOE_BM == 64
// BM=64 uses 512 threads (16 waves = 4 M-waves x 4 N-waves -> NW=2 -> ~105 VGPRs, 0 scratch!)
#define MOE_THREADS 512
#else
#define MOE_THREADS 256
#endif

GLOBAL __attribute__((amdgpu_flat_work_group_size(MOE_THREADS, MOE_THREADS)))
void MOE_GU_NAME(const u8* W_layer, const u8* X_hi, const u8* X_lo, const half* sX,
                 const int* sorted_pairs, const int* tiles, const int* ntiles,
                 u8* inter_hi, u8* inter_lo, half* inter_s, int fwht_tag) {
  if (GY >= *ntiles) return;

  LDS v2i   sa_hi[MOE_BM * 4];    // 2 KiB (BM=32) or 4 KiB (BM=64)
#if !MOE_IS_A4
  LDS v2i   sa_lo[MOE_BM * 4];    // 2 KiB or 4 KiB
#endif
  LDS v2i   sb[128 * 4];          // 4 KiB (reused for Gate then Up!)
  LDS int   s_tok[MOE_BM];        // 128 or 256 B
  LDS half  s_xs[MOE_BM * 16];    // 1 or 2 KiB
  LDS float h_lds[32 * 128];      // 16 KiB (processed in 1 pass for BM=32, 2 passes of 32 for BM=64!)

  const int tid = TID, wave = tid >> 5, lane = tid & 31, col = lane & 15, hi = (lane >> 4) & 1;
  const int gf = GX, ti = GY;
  const int ex = tiles[ti * 3 + 0], base = tiles[ti * 3 + 1], count = tiles[ti * 3 + 2];

  if (tid < MOE_BM) {
    int pr = (tid < count) ? sorted_pairs[base + tid] : -1;
    s_tok[tid] = (pr >= 0) ? (pr >> 3) : -1;
  }
  sync_wg();
  for (int i = tid; i < MOE_BM * 16; i += MOE_THREADS) {
    int r = i >> 4, g = i & 15;
    int tk = s_tok[r];
    s_xs[i] = (tk >= 0) ? sX[(long)tk * 16 + g] : (half)0.0f;
  }
  sync_wg();

  // Wave tiling: BOTH BM=32 (8 waves) and BM=64 (16 waves) use 4 waves in N (NW=2 -> 32 VGPRs acc)!
  const int wm = (wave >> 2) * 16; // BM=32: 0,16 | BM=64: 0,16,32,48
  const int wn = (wave & 3) * 32;  // 0, 32, 64, 96
  constexpr int NW = 2;
  const bool wave_active = (wm < count);

  const u8* exp_p = W_layer + (u64)ex * Q4_EXP_STRIDE;
  const u8* gf_q  = exp_p + Q4_GU_Q_OFF + (u64)gf * (32ull * 8192ull);
  const u16* gf_s = (const u16*)(exp_p + Q4_GU_S_OFF) + (u64)gf * (16ull * 256ull);

  v8f acc_g[NW] = {}, acc_u[NW] = {};

  #pragma nounroll
  for (int k64 = 0; k64 < 32; ++k64) {
    const int g128 = k64 >> 1, is_hi64 = k64 & 1;
    // Stage A_hi (and A_lo) for k64 (BM * 32B)
    {
#if MOE_BM == 64
      if (tid < 256) {
        int r = tid >> 2, sub = tid & 3;
        int tk = s_tok[r];
        long off = (long)tk * 1024 + k64 * 32 + sub * 8;
        sa_hi[swz4(r, sub)] = (tk >= 0) ? *(const v2i*)(X_hi + off) : (v2i){};
      }
#if !MOE_IS_A4
      else {
        int t2 = tid - 256, r = t2 >> 2, sub = t2 & 3;
        int tk = s_tok[r];
        long off = (long)tk * 1024 + k64 * 32 + sub * 8;
        sa_lo[swz4(r, sub)] = (tk >= 0) ? *(const v2i*)(X_lo + off) : (v2i){};
      }
#endif
#else
      if (tid < 128) {
        int r = tid >> 2, sub = tid & 3;
        int tk = s_tok[r];
        long off = (long)tk * 1024 + k64 * 32 + sub * 8;
        sa_hi[swz4(r, sub)] = (tk >= 0) ? *(const v2i*)(X_hi + off) : (v2i){};
#if !MOE_IS_A4
        sa_lo[swz4(r, sub)] = (tk >= 0) ? *(const v2i*)(X_lo + off) : (v2i){};
#endif
      }
#endif
    }
    // Stage Gate weights [128, 32B] = 4096 B contiguous!
    const u8* w_base = gf_q + (u64)k64 * 8192ull;
    {
#if MOE_BM == 64
      int r = tid >> 2, sub = tid & 3;
      sb[swz4(r, sub)] = *(const v2i*)(w_base + tid * 8);
#else
      v4u pkt = *(const v4u*)(w_base + tid * 16);
      int r = tid >> 1, s0 = (tid & 1) * 2;
      sb[swz4(r, s0 + 0)] = (v2i){(int)pkt[0], (int)pkt[1]};
      sb[swz4(r, s0 + 1)] = (v2i){(int)pkt[2], (int)pkt[3]};
#endif
    }
    sync_wg();

    // Compute Gate for k64
    if (wave_active) {
      const u16* sg_p = gf_s + g128 * 256;
      #pragma unroll
      for (int j = 0; j < NW; ++j) {
        v8i ih = {};
#if !MOE_IS_A4
        v8i il = {};
#endif
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          int sub = h * 2 + hi;
          v2i ah = sa_hi[swz4(wm + col, sub)];
          v2i b  = sb[swz4(wn + j * 16 + col, sub)];
          ih = wmma_iu4_s(ah, b, ih);
#if !MOE_IS_A4
          v2i al = sa_lo[swz4(wm + col, sub)];
          il = wmma_iu4_u(al, b, il);
#endif
        }
        u16 pg = sg_p[wn + j * 16 + col];
#if PREFILL_DUAL_UE4M3
        float sw = is_hi64 ? ue4m3_hi_f32(pg) : ue4m3_lo_f32(pg);
#else
        float sw = (float)__builtin_bit_cast(half, pg);
#endif
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
          float sx = (float)s_xs[(wm + hi * 8 + r) * 16 + g128];
#if MOE_IS_A4
          acc_g[j][r] = __builtin_fmaf((float)ih[r], sx * sw, acc_g[j][r]);
#else
          acc_g[j][r] = __builtin_fmaf((float)((ih[r] << 4) + il[r]), sx * sw, acc_g[j][r]);
#endif
        }
      }
    }
    sync_wg();

    // Stage Up weights [128, 32B] = 4096 B contiguous!
    {
#if MOE_BM == 64
      int r = tid >> 2, sub = tid & 3;
      sb[swz4(r, sub)] = *(const v2i*)(w_base + 4096ull + tid * 8);
#else
      v4u pkt = *(const v4u*)(w_base + 4096ull + tid * 16);
      int r = tid >> 1, s0 = (tid & 1) * 2;
      sb[swz4(r, s0 + 0)] = (v2i){(int)pkt[0], (int)pkt[1]};
      sb[swz4(r, s0 + 1)] = (v2i){(int)pkt[2], (int)pkt[3]};
#endif
    }
    sync_wg();

    // Compute Up for k64 (reuses sa_hi/sa_lo already in LDS!)
    if (wave_active) {
      const u16* su_p = gf_s + g128 * 256 + 128;
      #pragma unroll
      for (int j = 0; j < NW; ++j) {
        v8i ih = {};
#if !MOE_IS_A4
        v8i il = {};
#endif
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          int sub = h * 2 + hi;
          v2i ah = sa_hi[swz4(wm + col, sub)];
          v2i b  = sb[swz4(wn + j * 16 + col, sub)];
          ih = wmma_iu4_s(ah, b, ih);
#if !MOE_IS_A4
          v2i al = sa_lo[swz4(wm + col, sub)];
          il = wmma_iu4_u(al, b, il);
#endif
        }
        u16 pu = su_p[wn + j * 16 + col];
#if PREFILL_DUAL_UE4M3
        float sw = is_hi64 ? ue4m3_hi_f32(pu) : ue4m3_lo_f32(pu);
#else
        float sw = (float)__builtin_bit_cast(half, pu);
#endif
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
          float sx = (float)s_xs[(wm + hi * 8 + r) * 16 + g128];
#if MOE_IS_A4
          acc_u[j][r] = __builtin_fmaf((float)ih[r], sx * sw, acc_u[j][r]);
#else
          acc_u[j][r] = __builtin_fmaf((float)((ih[r] << 4) + il[r]), sx * sw, acc_u[j][r]);
#endif
        }
      }
    }
    sync_wg();
  }

  // Fused SwiGLU -> h_lds (in 1 pass of 32 for BM=32, or 2 passes of 32 for BM=64) -> FWHT-128(2000+il) -> INT8 split-nibble!
  const int n_passes = (MOE_BM == 64 && count > 32) ? 2 : 1;
  constexpr int ROWS_PER_WAVE = 32 / (MOE_THREADS / 32); // 4 for BM=32 (8 waves), 2 for BM=64 (16 waves)!
  #pragma nounroll
  for (int pass = 0; pass < n_passes; ++pass) {
    const int p_off = pass * 32;
    if (wm >= p_off && wm < p_off + 32) {
      #pragma unroll
      for (int j = 0; j < NW; ++j) {
        int c_loc = wn + j * 16 + col;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
          int r_sub = (wm - p_off) + hi * 8 + r;
          int r_tot = p_off + r_sub;
          h_lds[r_sub * 128 + c_loc] = (r_tot < count) ? (fast_silu(acc_g[j][r]) * acc_u[j][r]) : 0.0f;
        }
      }
    }
    sync_wg();
    #pragma nounroll
    for (int rr = 0; rr < ROWS_PER_WAVE; ++rr) {
      int r_sub = wave * ROWS_PER_WAVE + rr;
      int r_tot = p_off + r_sub;
      if (r_tot < count) {
        int pos = base + r_tot;
        v4f v = *(const v4f*)(h_lds + r_sub * 128 + lane * 4);
        fwht128_lane(v, lane, (u32)fwht_tag, (u32)(gf * 128 + lane * 4));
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
    if (pass + 1 < n_passes) sync_wg();
  }
}
#undef MOE_THREADS
#undef MOE_BM
#undef MOE_IS_A4
#undef MOE_GU_NAME
#endif

// Double-Buffered Large-M Dual-UE4M3 Grouped MoE Down [N=2048, K=512] + Pre-Multiply pair_wt!
// Pre-tiled dn_q: [E=256][n128=0..15][k64=0..7][r=0..127][32B] (4096 B contiguous!)
// Pre-tiled dn_s: [E=256][n128=0..15][g128=0..3][r=0..127] u16
// Grid: (16, max_tiles, 1), Local: (256, 1, 1) -> GX = n128 in 0..15, GY = tile idx!
#if defined(KERN_moe_dn_bm32) || defined(KERN_moe_dn_bm64)
#ifdef KERN_moe_dn_bm64
#define DN_BM 64
#define DN_NAME moe_dn_bm64
#else
#define DN_BM 32
#define DN_NAME moe_dn_bm32
#endif

GLOBAL __attribute__((amdgpu_flat_work_group_size(256, 256)))
void DN_NAME(const u8* W_layer, const u8* inter_hi, const u8* inter_lo, const half* inter_s,
             const half* pair_wt, const int* tiles, const int* ntiles, half* ye_out) {
  if (GY >= *ntiles) return;

  LDS v2i  sa_hi[2][DN_BM * 4]; // 4 KiB (BM=32) or 8 KiB (BM=64)
  LDS v2i  sa_lo[2][DN_BM * 4]; // 4 KiB or 8 KiB
  LDS v2i  sb[2][128 * 4];      // 8 KiB -> 16 or 24 KiB LDS!
  LDS half s_is[DN_BM * 4];
  LDS half s_wt[DN_BM];

  const int tid = TID, wave = tid >> 5, lane = tid & 31, col = lane & 15, hi = (lane >> 4) & 1;
  const int n128 = GX, ti = GY;
  const int ex = tiles[ti * 3 + 0], base = tiles[ti * 3 + 1], count = tiles[ti * 3 + 2];

  if (tid < DN_BM * 4) {
    int r = tid >> 2, g = tid & 3;
    s_is[tid] = (r < count) ? inter_s[(long)(base + r) * 4 + g] : (half)0.0f;
  }
  if (tid < DN_BM) s_wt[tid] = (tid < count) ? pair_wt[base + tid] : (half)0.0f;

#if DN_BM == 64
  const int wm = (wave >> 2) * 32; // 2 waves in M (2x16 = 32 rows/wave)
  const int wn = (wave & 3) * 32;  // 4 waves in N (2x16 = 32 cols/wave) -> 4 v8f = 32 VGPRs!
  constexpr int RM_TILES = 2;
#else
  const int wm = (wave >> 2) * 16; // 2 waves in M (1x16 = 16 rows/wave)
  const int wn = (wave & 3) * 32;  // 4 waves in N (2x16 = 32 cols/wave) -> 2 v8f = 16 VGPRs!
  constexpr int RM_TILES = 1;
#endif

  const u8* exp_p = W_layer + (u64)ex * Q4_EXP_STRIDE;
  const u8* dn_q  = exp_p + Q4_DN_Q_OFF + (u64)n128 * (8ull * 4096ull);
  const u16* dn_s = (const u16*)(exp_p + Q4_DN_S_OFF) + (u64)n128 * (4ull * 128ull);

  auto stage_k64 = [&](int slot, int k64) {
#if DN_BM == 64
    {
      int r = tid >> 2, sub = tid & 3;
      long off = (long)(base + r) * 256 + k64 * 32 + sub * 8;
      sa_hi[slot][swz4(r, sub)] = (r < count) ? *(const v2i*)(inter_hi + off) : (v2i){};
      sa_lo[slot][swz4(r, sub)] = (r < count) ? *(const v2i*)(inter_lo + off) : (v2i){};
    }
#else
    if (tid < 128) {
      int r = tid >> 2, sub = tid & 3;
      long off = (long)(base + r) * 256 + k64 * 32 + sub * 8;
      sa_hi[slot][swz4(r, sub)] = (r < count) ? *(const v2i*)(inter_hi + off) : (v2i){};
      sa_lo[slot][swz4(r, sub)] = (r < count) ? *(const v2i*)(inter_lo + off) : (v2i){};
    }
#endif
    v4u pkt = *(const v4u*)(dn_q + (u64)k64 * 4096ull + tid * 16);
    int rw = tid >> 1, s0 = (tid & 1) * 2;
    sb[slot][swz4(rw, s0 + 0)] = (v2i){(int)pkt[0], (int)pkt[1]};
    sb[slot][swz4(rw, s0 + 1)] = (v2i){(int)pkt[2], (int)pkt[3]};
  };

  v8f acc_f[RM_TILES][2] = {};
  stage_k64(0, 0);
  sync_wg();

  #pragma nounroll
  for (int k64 = 0; k64 < 8; ++k64) {
    int slot = k64 & 1;
    if (k64 + 1 < 8) stage_k64(slot ^ 1, k64 + 1);
    const int g128 = k64 >> 1, is_hi64 = k64 & 1;
    const u16* sd_p = dn_s + g128 * 128;

    u16 pd0 = sd_p[wn + 0  + col];
    u16 pd1 = sd_p[wn + 16 + col];
#if PREFILL_DUAL_UE4M3
    float sw0 = is_hi64 ? ue4m3_hi_f32(pd0) : ue4m3_lo_f32(pd0);
    float sw1 = is_hi64 ? ue4m3_hi_f32(pd1) : ue4m3_lo_f32(pd1);
#else
    float sw0 = (float)__builtin_bit_cast(half, pd0);
    float sw1 = (float)__builtin_bit_cast(half, pd1);
#endif

    #pragma unroll
    for (int i = 0; i < RM_TILES; ++i) {
      if (wm + i * 16 < count) {
        v8i ih0 = {}, il0 = {}, ih1 = {}, il1 = {};
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          int sub = h * 2 + hi;
          int rm = wm + i * 16 + col;
          v2i ah = sa_hi[slot][swz4(rm, sub)];
          v2i al = sa_lo[slot][swz4(rm, sub)];
          v2i b0 = sb[slot][swz4(wn + 0  + col, sub)];
          v2i b1 = sb[slot][swz4(wn + 16 + col, sub)];
          ih0 = wmma_iu4_s(ah, b0, ih0); il0 = wmma_iu4_u(al, b0, il0);
          ih1 = wmma_iu4_s(ah, b1, ih1); il1 = wmma_iu4_u(al, b1, il1);
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
          float sh = (float)s_is[(wm + i * 16 + hi * 8 + r) * 4 + g128];
          acc_f[i][0][r] = __builtin_fmaf((float)((ih0[r] << 4) + il0[r]), sh * sw0, acc_f[i][0][r]);
          acc_f[i][1][r] = __builtin_fmaf((float)((ih1[r] << 4) + il1[r]), sh * sw1, acc_f[i][1][r]);
        }
      }
    }
    sync_wg();
  }

  #pragma unroll
  for (int i = 0; i < RM_TILES; ++i) {
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
      int d_col = n128 * 128 + wn + j * 16 + col;
      #pragma unroll
      for (int r = 0; r < 8; ++r) {
        int r_loc = wm + i * 16 + hi * 8 + r;
        if (r_loc < count) {
          float w = (float)s_wt[r_loc];
          ye_out[(long)(base + r_loc) * 2048 + d_col] = clamp_h(acc_f[i][j][r] * w);
        }
      }
    }
  }
}
#undef DN_BM
#undef DN_NAME
#endif
