// =============================================================================
// dense.hip — Dense GEMM & Shared-Expert V2.2 Kernels (6 kernels)
// =============================================================================
#ifndef R9700_V22_COMMON_HIPH
#include "common.hiph"
#endif
// -----------------------------------------------------------------------------
// 4A) Dense W4A4 Sym-S4 G128 (226 TOPS LIVE! Double-Buffered 128x128x128, 0 global_inv!)
// -----------------------------------------------------------------------------
#ifdef KERN_gemm_dense_w4a4_iu4_g128_v22
GLOBAL WG512
void gemm_dense_w4a4_iu4_g128_v22(const u8* __restrict__ A_q4, const u8* __restrict__ W_q4,
                                  const half* __restrict__ sA_T, const half* __restrict__ sW_h,
                                  half* __restrict__ out, int M, int M_pad, int N, int K) {
  LDS v4u sa0[2][256], sa1[2][256];
  LDS v4u sb0[2][256], sb1[2][256];
  const int tid = TID, wave = tid >> 5, lane = tid & 31, col = lane & 15, hi = lane >> 4;
  int m0, n0;
  tile_swizzle_128(GX, M, N, m0, n0);
  const int wm = (wave >> 2) * 32, wn = (wave & 3) * 32;
  const int row_bytes = K >> 1, ng128 = K >> 7;
  v8f acc_f[2][2] = {};
  stage_q4_128x128_512t(A_q4, sa0[0], sa1[0], m0, M, 0, row_bytes, tid);
  stage_q4_128x128_512t(W_q4, sb0[0], sb1[0], n0, N, 0, row_bytes, tid);
  lds_sync_wg();

  const int rm0 = wm + col, rm1 = wm + 16 + col;
  const int rn0 = wn + col, rn1 = wn + 16 + col;
  const int sw_m0 = hi ^ ((rm0 >> 2) & 1), sw_m1 = hi ^ ((rm1 >> 2) & 1);
  const int sw_n0 = hi ^ ((rn0 >> 2) & 1), sw_n1 = hi ^ ((rn1 >> 2) & 1);
  const int n0_c = (n0 + rn0 < N) ? (n0 + rn0) : (N - 1);
  const int n1_c = (n0 + rn1 < N) ? (n0 + rn1) : (N - 1);

  #pragma nounroll
  for (int g = 0; g < ng128; ++g) {
    const int slot = g & 1, nxt = slot ^ 1;
    if (g + 1 < ng128) {
      stage_q4_128x128_512t(A_q4, sa0[nxt], sa1[nxt], m0, M, (g + 1) << 6, row_bytes, tid);
      stage_q4_128x128_512t(W_q4, sb0[nxt], sb1[nxt], n0, N, (g + 1) << 6, row_bytes, tid);
    }
    const float sw0 = (float)sW_h[(u64)n0_c * (u64)ng128 + (u64)g];
    const float sw1 = (float)sW_h[(u64)n1_c * (u64)ng128 + (u64)g];
    const v4u b0_0 = sb0[slot][rn0 * 2 + sw_n0], b1_0 = sb0[slot][rn1 * 2 + sw_n1];
    const v4u b0_1 = sb1[slot][rn0 * 2 + (sw_n0 ^ 1)], b1_1 = sb1[slot][rn1 * 2 + (sw_n1 ^ 1)];
    {
      const v8h sx0 = load_sa8_fast(sA_T, g, M_pad, m0 + wm + hi * 8);
      const v4u a0_0 = sa0[slot][rm0 * 2 + sw_m0], a0_1 = sa1[slot][rm0 * 2 + (sw_m0 ^ 1)];
      v8i c00 = {}, c01 = {};
      c00 = wmma_iu4_ss((v2i){(int)a0_0[0], (int)a0_0[1]}, (v2i){(int)b0_0[0], (int)b0_0[1]}, c00);
      c01 = wmma_iu4_ss((v2i){(int)a0_0[0], (int)a0_0[1]}, (v2i){(int)b1_0[0], (int)b1_0[1]}, c01);
      c00 = wmma_iu4_ss((v2i){(int)a0_0[2], (int)a0_0[3]}, (v2i){(int)b0_0[2], (int)b0_0[3]}, c00);
      c01 = wmma_iu4_ss((v2i){(int)a0_0[2], (int)a0_0[3]}, (v2i){(int)b1_0[2], (int)b1_0[3]}, c01);
      c00 = wmma_iu4_ss((v2i){(int)a0_1[0], (int)a0_1[1]}, (v2i){(int)b0_1[0], (int)b0_1[1]}, c00);
      c01 = wmma_iu4_ss((v2i){(int)a0_1[0], (int)a0_1[1]}, (v2i){(int)b1_1[0], (int)b1_1[1]}, c01);
      c00 = wmma_iu4_ss((v2i){(int)a0_1[2], (int)a0_1[3]}, (v2i){(int)b0_1[2], (int)b0_1[3]}, c00);
      c01 = wmma_iu4_ss((v2i){(int)a0_1[2], (int)a0_1[3]}, (v2i){(int)b1_1[2], (int)b1_1[3]}, c01);
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        float s0 = (float)sx0[i];
        acc_f[0][0][i] = __builtin_fmaf((float)c00[i], s0 * sw0, acc_f[0][0][i]);
        acc_f[0][1][i] = __builtin_fmaf((float)c01[i], s0 * sw1, acc_f[0][1][i]);
      }
    }
    {
      const v8h sx1 = load_sa8_fast(sA_T, g, M_pad, m0 + wm + 16 + hi * 8);
      const v4u a1_0 = sa0[slot][rm1 * 2 + sw_m1], a1_1 = sa1[slot][rm1 * 2 + (sw_m1 ^ 1)];
      v8i c10 = {}, c11 = {};
      c10 = wmma_iu4_ss((v2i){(int)a1_0[0], (int)a1_0[1]}, (v2i){(int)b0_0[0], (int)b0_0[1]}, c10);
      c11 = wmma_iu4_ss((v2i){(int)a1_0[0], (int)a1_0[1]}, (v2i){(int)b1_0[0], (int)b1_0[1]}, c11);
      c10 = wmma_iu4_ss((v2i){(int)a1_0[2], (int)a1_0[3]}, (v2i){(int)b0_0[2], (int)b0_0[3]}, c10);
      c11 = wmma_iu4_ss((v2i){(int)a1_0[2], (int)a1_0[3]}, (v2i){(int)b1_0[2], (int)b1_0[3]}, c11);
      c10 = wmma_iu4_ss((v2i){(int)a1_1[0], (int)a1_1[1]}, (v2i){(int)b0_1[0], (int)b0_1[1]}, c10);
      c11 = wmma_iu4_ss((v2i){(int)a1_1[0], (int)a1_1[1]}, (v2i){(int)b1_1[0], (int)b1_1[1]}, c11);
      c10 = wmma_iu4_ss((v2i){(int)a1_1[2], (int)a1_1[3]}, (v2i){(int)b0_1[2], (int)b0_1[3]}, c10);
      c11 = wmma_iu4_ss((v2i){(int)a1_1[2], (int)a1_1[3]}, (v2i){(int)b1_1[2], (int)b1_1[3]}, c11);
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        float s1 = (float)sx1[i];
        acc_f[1][0][i] = __builtin_fmaf((float)c10[i], s1 * sw0, acc_f[1][0][i]);
        acc_f[1][1][i] = __builtin_fmaf((float)c11[i], s1 * sw1, acc_f[1][1][i]);
      }
    }
    lds_sync_wg();
  }
  #pragma unroll
  for (int i = 0; i < 2; ++i)
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
      int n = n0 + wn + j * 16 + col;
      if (n < N)
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
          int m = m0 + wm + i * 16 + hi * 8 + g;
          if (m < M) out[(u64)m * (u64)N + (u64)n] = clamp_h(acc_f[i][j][g]);
        }
    }
}
#endif

// -----------------------------------------------------------------------------
// 4B) Dense W4A4 Asym-U4 G128 (181+ TOPS LIVE, ZERO Weight Repack, 0 global_inv!)
// -----------------------------------------------------------------------------
#ifdef KERN_gemm_dense_w4a4_asym_g128_v22
GLOBAL WG512
void gemm_dense_w4a4_asym_g128_v22(const u8* __restrict__ A_u4, const u8* __restrict__ W_s4,
                                   const half* __restrict__ sA_T, const half* __restrict__ zA_T,
                                   const half* __restrict__ sW_h, const half* __restrict__ wsum_h,
                                   half* __restrict__ out, int M, int M_pad, int N, int K) {
  LDS v4u sa0[2][256], sa1[2][256];
  LDS v4u sb0[2][256], sb1[2][256];
  const int tid = TID, wave = tid >> 5, lane = tid & 31, col = lane & 15, hi = lane >> 4;
  int m0, n0;
  tile_swizzle_128(GX, M, N, m0, n0);
  const int wm = (wave >> 2) * 32, wn = (wave & 3) * 32;
  const int row_bytes = K >> 1, ng128 = K >> 7;
  v8f acc_f[2][2] = {};
  stage_q4_128x128_512t(A_u4, sa0[0], sa1[0], m0, M, 0, row_bytes, tid);
  stage_q4_128x128_512t(W_s4, sb0[0], sb1[0], n0, N, 0, row_bytes, tid);
  lds_sync_wg();

  const int rm0 = wm + col, rm1 = wm + 16 + col;
  const int rn0 = wn + col, rn1 = wn + 16 + col;
  const int sw_m0 = hi ^ ((rm0 >> 2) & 1), sw_m1 = hi ^ ((rm1 >> 2) & 1);
  const int sw_n0 = hi ^ ((rn0 >> 2) & 1), sw_n1 = hi ^ ((rn1 >> 2) & 1);
  const int n0_c = (n0 + rn0 < N) ? (n0 + rn0) : (N - 1);
  const int n1_c = (n0 + rn1 < N) ? (n0 + rn1) : (N - 1);

  #pragma nounroll
  for (int g = 0; g < ng128; ++g) {
    const int slot = g & 1, nxt = slot ^ 1;
    if (g + 1 < ng128) {
      stage_q4_128x128_512t(A_u4, sa0[nxt], sa1[nxt], m0, M, (g + 1) << 6, row_bytes, tid);
      stage_q4_128x128_512t(W_s4, sb0[nxt], sb1[nxt], n0, N, (g + 1) << 6, row_bytes, tid);
    }
    const float sw0 = (float)sW_h[(u64)n0_c * (u64)ng128 + (u64)g];
    const float sw1 = (float)sW_h[(u64)n1_c * (u64)ng128 + (u64)g];
    const float ws0 = (float)wsum_h[(u64)n0_c * (u64)ng128 + (u64)g];
    const float ws1 = (float)wsum_h[(u64)n1_c * (u64)ng128 + (u64)g];
    const v4u b0_0 = sb0[slot][rn0 * 2 + sw_n0], b1_0 = sb0[slot][rn1 * 2 + sw_n1];
    const v4u b0_1 = sb1[slot][rn0 * 2 + (sw_n0 ^ 1)], b1_1 = sb1[slot][rn1 * 2 + (sw_n1 ^ 1)];
    {
      const v4u a0_0 = sa0[slot][rm0 * 2 + sw_m0], a0_1 = sa1[slot][rm0 * 2 + (sw_m0 ^ 1)];
      v8i c00 = {}, c01 = {};
      c00 = wmma_iu4_us((v2i){(int)a0_0[0], (int)a0_0[1]}, (v2i){(int)b0_0[0], (int)b0_0[1]}, c00);
      c01 = wmma_iu4_us((v2i){(int)a0_0[0], (int)a0_0[1]}, (v2i){(int)b1_0[0], (int)b1_0[1]}, c01);
      c00 = wmma_iu4_us((v2i){(int)a0_0[2], (int)a0_0[3]}, (v2i){(int)b0_0[2], (int)b0_0[3]}, c00);
      c01 = wmma_iu4_us((v2i){(int)a0_0[2], (int)a0_0[3]}, (v2i){(int)b1_0[2], (int)b1_0[3]}, c01);
      c00 = wmma_iu4_us((v2i){(int)a0_1[0], (int)a0_1[1]}, (v2i){(int)b0_1[0], (int)b0_1[1]}, c00);
      c01 = wmma_iu4_us((v2i){(int)a0_1[0], (int)a0_1[1]}, (v2i){(int)b1_1[0], (int)b1_1[1]}, c01);
      c00 = wmma_iu4_us((v2i){(int)a0_1[2], (int)a0_1[3]}, (v2i){(int)b0_1[2], (int)b0_1[3]}, c00);
      c01 = wmma_iu4_us((v2i){(int)a0_1[2], (int)a0_1[3]}, (v2i){(int)b1_1[2], (int)b1_1[3]}, c01);
      const v8h sx0 = load_sa8_fast(sA_T, g, M_pad, m0 + wm + hi * 8);
      const v8h zx0 = load_sa8_fast(zA_T, g, M_pad, m0 + wm + hi * 8);
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        float s0 = (float)sx0[i], z0 = (float)zx0[i];
        acc_f[0][0][i] = __builtin_fmaf((float)c00[i], s0 * sw0, __builtin_fmaf(z0, ws0, acc_f[0][0][i]));
        acc_f[0][1][i] = __builtin_fmaf((float)c01[i], s0 * sw1, __builtin_fmaf(z0, ws1, acc_f[0][1][i]));
      }
    }
    {
      const v4u a1_0 = sa0[slot][rm1 * 2 + sw_m1], a1_1 = sa1[slot][rm1 * 2 + (sw_m1 ^ 1)];
      v8i c10 = {}, c11 = {};
      c10 = wmma_iu4_us((v2i){(int)a1_0[0], (int)a1_0[1]}, (v2i){(int)b0_0[0], (int)b0_0[1]}, c10);
      c11 = wmma_iu4_us((v2i){(int)a1_0[0], (int)a1_0[1]}, (v2i){(int)b1_0[0], (int)b1_0[1]}, c11);
      c10 = wmma_iu4_us((v2i){(int)a1_0[2], (int)a1_0[3]}, (v2i){(int)b0_0[2], (int)b0_0[3]}, c10);
      c11 = wmma_iu4_us((v2i){(int)a1_0[2], (int)a1_0[3]}, (v2i){(int)b1_0[2], (int)b1_0[3]}, c11);
      c10 = wmma_iu4_us((v2i){(int)a1_1[0], (int)a1_1[1]}, (v2i){(int)b0_1[0], (int)b0_1[1]}, c10);
      c11 = wmma_iu4_us((v2i){(int)a1_1[0], (int)a1_1[1]}, (v2i){(int)b1_1[0], (int)b1_1[1]}, c11);
      c10 = wmma_iu4_us((v2i){(int)a1_1[2], (int)a1_1[3]}, (v2i){(int)b0_1[2], (int)b0_1[3]}, c10);
      c11 = wmma_iu4_us((v2i){(int)a1_1[2], (int)a1_1[3]}, (v2i){(int)b1_1[2], (int)b1_1[3]}, c11);
      const v8h sx1 = load_sa8_fast(sA_T, g, M_pad, m0 + wm + 16 + hi * 8);
      const v8h zx1 = load_sa8_fast(zA_T, g, M_pad, m0 + wm + 16 + hi * 8);
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        float s1 = (float)sx1[i], z1 = (float)zx1[i];
        acc_f[1][0][i] = __builtin_fmaf((float)c10[i], s1 * sw0, __builtin_fmaf(z1, ws0, acc_f[1][0][i]));
        acc_f[1][1][i] = __builtin_fmaf((float)c11[i], s1 * sw1, __builtin_fmaf(z1, ws1, acc_f[1][1][i]));
      }
    }
    lds_sync_wg();
  }
  #pragma unroll
  for (int i = 0; i < 2; ++i)
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
      int n = n0 + wn + j * 16 + col;
      if (n < N)
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
          int m = m0 + wm + i * 16 + hi * 8 + g;
          if (m < M) out[(u64)m * (u64)N + (u64)n] = clamp_h(acc_f[i][j][g]);
        }
    }
}
#endif

// -----------------------------------------------------------------------------
// 4C) Dense W4A8 Dual-IU4 Single-Buffer 128x192x64 FP16-G128 (95 VGPR = 16w/SIMD = 4 WGs/WGP!)
//     Adapted directly from v22-r9700-asm-pass's winning sb_w4a8_bf (112+ TOPS) to native FP16 G128!
//     Grid: (((M + 127) / 128) * ((N + 191) / 192), 1, 1), Local: (512, 1, 1)
// -----------------------------------------------------------------------------
#ifdef KERN_gemm_dense_w4a8_dualiu4_g128_sb_v22
GLOBAL WG512
void gemm_dense_w4a8_dualiu4_g128_sb_v22(const u8* __restrict__ A_hi, const u8* __restrict__ A_lo,
                                         const u8* __restrict__ W_q4,
                                         const half* __restrict__ sA_T, const half* __restrict__ sW_h,
                                         half* __restrict__ out, int M, int M_pad, int N, int K) {
  LDS v4u sah[256], sal[256];
  LDS v4u sb[384];
  LDS u16 l_sa[2][128];
  LDS u16 l_sw[2][192];

  const int tid = TID;
  int m0, n0;
  tile_swizzle_128x192(GX, M, N, m0, n0);
  const int row_bytes = K >> 1;
  const int nsg = K >> 6;
  const int ng128 = K >> 7;
  const u16* sA_u16 = (const u16*)sA_T;
  const u16* sW_u16 = (const u16*)sW_h;

  v8f acc_f[2][3] = {};

  const int ltid   = tid & 255;
  const int ra_loc = ltid >> 1, ca_loc = ltid & 1;
  const int rb_loc = tid >> 1,  cb_loc = tid & 1;
  const u8* Ahi_tile = A_hi + (u64)m0 * (u64)row_bytes;
  const u8* Alo_tile = A_lo + (u64)m0 * (u64)row_bytes;
  const u8* W_tile   = W_q4 + (u64)n0 * (u64)row_bytes;
  const u32 a_stg_off = (u32)ra_loc * (u32)row_bytes + (u32)(ca_loc * 16);
  const u32 b_stg_off = (u32)rb_loc * (u32)row_bytes + (u32)(cb_loc * 16);

  {
    v4u va = (m0 + ra_loc < M) ? ((tid < 256) ? load_t_v4u(Ahi_tile + a_stg_off)
                                              : load_t_v4u(Alo_tile + a_stg_off))
                               : (v4u){0u, 0u, 0u, 0u};
    v4u vb = (tid < 384 && n0 + rb_loc < N) ? load_t_v4u(W_tile + b_stg_off) : (v4u){0u, 0u, 0u, 0u};
    commit_128x32B_256t(va, (tid < 256) ? sah : sal, ltid);
    if (tid < 384) commit_128x32B_256t(vb, sb, tid);
    if (tid < 128) l_sa[0][tid] = (m0 + tid < M) ? sA_u16[m0 + tid] : (u16)0;
    if (tid < 192) l_sw[0][tid] = (n0 + tid < N) ? sW_u16[(u64)(n0 + tid) * (u64)ng128] : (u16)0;
    lds_sync_wg();
  }

  #pragma nounroll
  for (int sg = 0; sg < nsg; ++sg) {
    const int slot = sg & 1, nxt = slot ^ 1;
    const u32 sg_nxt = (u32)((sg + 1 < nsg) ? (sg + 1) : sg);
    const u32 g_nxt  = sg_nxt >> 1;
    const u32 kb_nxt = sg_nxt * 32u;
    const v4u raw_a = (m0 + ra_loc < M) ? ((tid < 256) ? load_t_v4u(Ahi_tile + (a_stg_off + kb_nxt))
                                                       : load_t_v4u(Alo_tile + (a_stg_off + kb_nxt)))
                                        : (v4u){0u, 0u, 0u, 0u};
    const v4u raw_b = (tid < 384 && n0 + rb_loc < N) ? load_t_v4u(W_tile + (b_stg_off + kb_nxt))
                                                     : (v4u){0u, 0u, 0u, 0u};
    if (tid < 128) l_sa[nxt][tid] = (m0 + tid < M) ? sA_u16[(u64)g_nxt * (u64)M_pad + (u64)(m0 + tid)] : (u16)0;
    if (tid < 192) l_sw[nxt][tid] = (n0 + tid < N) ? sW_u16[(u64)(n0 + tid) * (u64)ng128 + (u64)g_nxt] : (u16)0;

    const int wave = tid >> 5, lane = tid & 31, col = lane & 15, hi = lane >> 4;
    const int wm = (wave >> 2) * 32, wn = (wave & 3) * 48;
    const int rm0 = wm + col, rn0 = wn + col;
    const int a_idx = rm0 * 2 + (hi ^ ((rm0 >> 2) & 1));
    const int b_idx = rn0 * 2 + (hi ^ ((rn0 >> 2) & 1));

    {
      #pragma unroll
      for (int j = 0; j < 3; ++j) {
        const v4u b = sb[b_idx + j * 32];
        v8i c = {};
        {
          const v4u ah0 = sah[a_idx];
          c = wmma_iu4_ss((v2i){(int)ah0[0], (int)ah0[1]}, (v2i){(int)b[0], (int)b[1]}, c);
          c = wmma_iu4_ss((v2i){(int)ah0[2], (int)ah0[3]}, (v2i){(int)b[2], (int)b[3]}, c);
        }
        #pragma unroll
        for (int g = 0; g < 8; ++g) c[g] <<= 4;
        {
          const v4u al0 = sal[a_idx];
          c = wmma_iu4_us((v2i){(int)al0[0], (int)al0[1]}, (v2i){(int)b[0], (int)b[1]}, c);
          c = wmma_iu4_us((v2i){(int)al0[2], (int)al0[3]}, (v2i){(int)b[2], (int)b[3]}, c);
        }
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        __builtin_amdgcn_sched_group_barrier(0x002, 8, 0);
        dequant_tile_mix_vopd(acc_f[0][j], c, *(const v4u*)&l_sa[slot][wm + hi * 8], (u32)l_sw[slot][rn0 + j * 16]);
      }
    }

    v8i c_last = {};
    {
      #pragma unroll
      for (int j = 0; j < 2; ++j) {
        const v4u b = sb[b_idx + j * 32];
        v8i c = {};
        {
          const v4u ah1 = sah[a_idx + 32];
          c = wmma_iu4_ss((v2i){(int)ah1[0], (int)ah1[1]}, (v2i){(int)b[0], (int)b[1]}, c);
          c = wmma_iu4_ss((v2i){(int)ah1[2], (int)ah1[3]}, (v2i){(int)b[2], (int)b[3]}, c);
        }
        #pragma unroll
        for (int g = 0; g < 8; ++g) c[g] <<= 4;
        {
          const v4u al1 = sal[a_idx + 32];
          c = wmma_iu4_us((v2i){(int)al1[0], (int)al1[1]}, (v2i){(int)b[0], (int)b[1]}, c);
          c = wmma_iu4_us((v2i){(int)al1[2], (int)al1[3]}, (v2i){(int)b[2], (int)b[3]}, c);
        }
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        __builtin_amdgcn_sched_group_barrier(0x002, 8, 0);
        dequant_tile_mix_vopd(acc_f[1][j], c, *(const v4u*)&l_sa[slot][wm + 16 + hi * 8], (u32)l_sw[slot][rn0 + j * 16]);
      }
      {
        const v4u b = sb[b_idx + 64];
        {
          const v4u ah1 = sah[a_idx + 32];
          c_last = wmma_iu4_ss((v2i){(int)ah1[0], (int)ah1[1]}, (v2i){(int)b[0], (int)b[1]}, c_last);
          c_last = wmma_iu4_ss((v2i){(int)ah1[2], (int)ah1[3]}, (v2i){(int)b[2], (int)b[3]}, c_last);
        }
        const v4u al1 = sal[a_idx + 32];
        lds_barrier_signal();
        #pragma unroll
        for (int g = 0; g < 8; ++g) c_last[g] <<= 4;
        c_last = wmma_iu4_us((v2i){(int)al1[0], (int)al1[1]}, (v2i){(int)b[0], (int)b[1]}, c_last);
        c_last = wmma_iu4_us((v2i){(int)al1[2], (int)al1[3]}, (v2i){(int)b[2], (int)b[3]}, c_last);
      }
    }

    lds_barrier_wait();
    commit_128x32B_256t(raw_a, (tid < 256) ? sah : sal, ltid);
    if (tid < 384) commit_128x32B_256t(raw_b, sb, tid);
    const v4u sa_last = *(const v4u*)&l_sa[slot][wm + 16 + hi * 8];
    const u32 sw_last = (u32)l_sw[slot][rn0 + 32];
    lds_barrier_signal();
    dequant_tile_mix_vopd(acc_f[1][2], c_last, sa_last, sw_last);
    lds_barrier_wait();
  }

  const int wave = tid >> 5, lane = tid & 31, col = lane & 15, hi = lane >> 4;
  const int wm = (wave >> 2) * 32, wn = (wave & 3) * 48;
  #pragma unroll
  for (int i = 0; i < 2; ++i)
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
      int n = n0 + wn + j * 16 + col;
      if (n < N)
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
          int m = m0 + wm + i * 16 + hi * 8 + g;
          if (m < M) out[(u64)m * (u64)N + (u64)n] = clamp_h(acc_f[i][j][g]);
        }
    }
}
#endif

#ifdef KERN_gemm_w8a8_g128_f16
// Double-Buffered BM=64, BN=128, BK=32 W8A8 (per-row sW, per-G128 half sA) for R08 INT8 Shared Expert!
// Grid: (((M+63)/64) * ((N+127)/128), 1, 1), Local: (512, 1, 1) (16 waves = 4M x 4N -> 1x2 tiles/wave!)
GLOBAL __attribute__((amdgpu_flat_work_group_size(512, 512)))
void gemm_w8a8_g128_f16(const i8* A, const half* sA, const i8* W, const float* sW,
                        half* out, int M, int N, int K) {
  LDS v2i sa[2][64 * 4];   // 4 KiB
  LDS v2i sb[2][128 * 4];  // 8 KiB -> 12 KiB LDS
  const int tid = TID, wave = tid >> 5, lane = tid & 31, col = lane & 15, hi = (lane >> 4) & 1;
  const int tile = GX, nm = (M + 63) >> 6, nn = (N + 127) >> 7;
  const int m0 = (tile % nm) * 64, n0 = (tile / nm) * 128;
  const int wm = (wave >> 2) * 16, wn = (wave & 3) * 32;
  const int ng = K >> 7;

  auto stage = [&](int slot, int k0) {
    if (tid < 256) {
      int r = tid >> 2, sub = tid & 3;
      sa[slot][swz4(r, sub)] = (m0 + r < M) ? *(const v2i*)(A + (long)(m0 + r) * K + k0 + sub * 8) : (v2i){};
    }
    int rw = tid >> 2, sw = tid & 3;
    sb[slot][swz4(rw, sw)] = (n0 + rw < N) ? *(const v2i*)(W + (long)(n0 + rw) * K + k0 + sw * 8) : (v2i){};
  };

  v8f acc_f[2] = {};
  stage(0, 0);
  sync_wg();

  #pragma nounroll
  for (int g = 0; g < ng; ++g) {
    v8i acc_i0 = {}, acc_i1 = {};
    #pragma nounroll
    for (int step = 0; step < 4; ++step) {
      int k0 = g * 128 + step * 32;
      int slot = step & 1;
      if (k0 + 32 < K) stage(slot ^ 1, k0 + 32);
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        int sub = h * 2 + hi;
        v2i a  = sa[slot][swz4(wm + col, sub)];
        v2i b0 = sb[slot][swz4(wn + 0  + col, sub)];
        v2i b1 = sb[slot][swz4(wn + 16 + col, sub)];
        acc_i0 = wmma_iu8(a, b0, acc_i0);
        acc_i1 = wmma_iu8(a, b1, acc_i1);
      }
      sync_wg();
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
      int m = m0 + wm + hi * 8 + r;
      float sx = (m < M) ? (float)sA[(long)m * ng + g] : 0.0f;
      acc_f[0][r] = __builtin_fmaf((float)acc_i0[r], sx, acc_f[0][r]);
      acc_f[1][r] = __builtin_fmaf((float)acc_i1[r], sx, acc_f[1][r]);
    }
  }

  #pragma unroll
  for (int j = 0; j < 2; ++j) {
    int n = n0 + wn + j * 16 + col;
    if (n < N) {
      float sw = sW[n];
      #pragma unroll
      for (int r = 0; r < 8; ++r) {
        int m = m0 + wm + hi * 8 + r;
        if (m < M) out[(long)m * N + n] = clamp_h(acc_f[j][r] * sw);
      }
    }
  }
}
#endif

#ifdef KERN_shexp_swiglu_fwht_g128
// Fused Shared Expert SwiGLU + FWHT-128(6000+il) + G128 INT8 Quant!
// Grid: (4, (M + 7) / 8, 1), Local: (256, 1, 1) -> 8 rows/WG, 1 wave per (row, g128)!
GLOBAL __attribute__((amdgpu_flat_work_group_size(256, 256)))
void shexp_swiglu_fwht_g128(const half* gu, i8* hi_out, half* sh_out, int M, int fwht_tag) {
  const int tid = TID, wave = tid >> 5, lane = tid & 31;
  const int g = GX, m = GY * 8 + wave;
  if (m >= M) return;
  const int f = g * 128 + lane * 4;
  const half* row = gu + (long)m * 1024;
  v4f v;
  #pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = fast_silu((float)row[f + i]) * (float)row[512 + f + i];
  fwht128_lane(v, lane, (u32)fwht_tag, (u32)f);
  float amax = __builtin_fmaxf(__builtin_fmaxf(__builtin_fabsf(v[0]), __builtin_fabsf(v[1])),
                               __builtin_fmaxf(__builtin_fabsf(v[2]), __builtin_fabsf(v[3])));
  amax = wave_max(amax, lane);
  half sh = amax > 0.0f ? (half)(amax * (1.0f / 127.0f)) : (half)1.0f;
  if (lane == 0) sh_out[(long)m * 4 + g] = sh;
  float inv = (amax > 0.0f && (float)sh > 0.0f) ? (1.0f / (float)sh) : 0.0f;
  *(u32*)(hi_out + (long)m * 512 + f) =
      ((u32)(u8)quant_s8(v[0] * inv))       | ((u32)(u8)quant_s8(v[1] * inv) << 8) |
      ((u32)(u8)quant_s8(v[2] * inv) << 16) | ((u32)(u8)quant_s8(v[3] * inv) << 24);
}
#endif

#ifdef KERN_gemm_f16_f32
// Exact FP16 WMMA -> FP32 output for Router [288, 2048] and GDN beta_alpha [64, 2048]
// Grid: ((N + 63) / 64, (M + 63) / 64, 1), Local: (256, 1, 1)
GLOBAL __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_f16_f32(const half* A, const half* W, float* out, int M, int N, int K) {
  LDS v8h sa[64 * 4], sb[64 * 4];
  const int tid = TID, wave = tid >> 5, lane = tid & 31, col = lane & 15, hi = (lane >> 4) & 1;
  const int n0 = GX * 64, m0 = GY * 64;
  const int wm = (wave >> 1) * 16, wn = (wave & 1) * 32;

  v8f acc[2] = {};
  for (int k0 = 0; k0 < K; k0 += 32) {
    {
      int r = tid >> 2, sub = tid & 3;
      sa[swz4(r, sub)] = (m0 + r < M) ? *(const v8h*)(A + (long)(m0 + r) * K + k0 + sub * 8) : (v8h){};
      sb[swz4(r, sub)] = (n0 + r < N) ? *(const v8h*)(W + (long)(n0 + r) * K + k0 + sub * 8) : (v8h){};
    }
    sync_wg();
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      int sub = h * 2 + hi;
      v8h a  = sa[swz4(wm + col, sub)];
      v8h b0 = sb[swz4(wn + 0  + col, sub)];
      v8h b1 = sb[swz4(wn + 16 + col, sub)];
      acc[0] = wmma_f16(a, b0, acc[0]);
      acc[1] = wmma_f16(a, b1, acc[1]);
    }
    sync_wg();
  }
  #pragma unroll
  for (int j = 0; j < 2; ++j) {
    int n = n0 + wn + j * 16 + col;
    if (n < N) {
      #pragma unroll
      for (int g = 0; g < 8; ++g) {
        int m = m0 + wm + hi * 8 + g;
        if (m < M) out[(long)m * N + n] = acc[j][g];
      }
    }
  }
}
#endif
