// =============================================================================
// head.hip — 248K Vocab LM Head Kernels (3 kernels)
// =============================================================================
#ifndef R9700_V22_COMMON_HIPH
#include "common.hiph"
#endif
#ifdef KERN_head_248k_gemv_stage1
// Ultra-fast Last-Token-Only 248K R08 INT8 Head GEMV (streams 508.6 MB @ ~550 GB/s -> < 0.95 ms!)
// Reads x_rot_i8[row_idx, 2048] + half x_s[row_idx, 16] (G128!), W_i8[248320, 2048], sW[248320]!
// Grid: (1940, 1, 1), Local: (256, 1, 1) -> 128 vocab rows/WG, 16 vocab rows/wave (1 wave sweeps 2048 in 16 G128 steps)!
GLOBAL __attribute__((amdgpu_flat_work_group_size(256, 256)))
void head_248k_gemv_stage1(const i8* X_i8, const half* sX, const i8* W_i8, const float* sW,
                           float* cand_val, int* cand_tok, int row_idx) {
  LDS u32   s_x[512];  // 2 KiB: x_rot_i8[2048] cached in LDS!
  LDS float s_xs[16];
  LDS float s_bv[8];
  LDS int   s_bk[8];

  const int tid = TID, wave = tid >> 5, lane = tid & 31;
  const int n0 = GX * 128;

  // Coalesced load of X[row_idx, 2048] into LDS (256 threads x 8 bytes = 2048 bytes!)
  const v2u* xp = (const v2u*)(X_i8 + (long)row_idx * 2048);
  v2u xv = xp[tid];
  s_x[tid * 2 + 0] = xv[0];
  s_x[tid * 2 + 1] = xv[1];
  if (tid < 16) s_xs[tid] = (float)sX[(long)row_idx * 16 + tid];
  sync_wg();

  // Each wave owns 16 consecutive vocab rows (n = n0 + wave*16 + r), 32 lanes sweep K=2048 (16 G128 groups x 4B/lane -> 128B/step)!
  float best_v = -__builtin_inff();
  int   best_k = 0x7fffffff;
  const int n_base = n0 + wave * 16;

  #pragma nounroll
  for (int r = 0; r < 16; ++r) {
    int tok = n_base + r;
    const u32* wp = (const u32*)(W_i8 + (long)tok * 2048);
    float acc = 0.0f;
    #pragma unroll
    for (int g = 0; g < 16; ++g) {
      int k_u32 = g * 32 + lane;
      int dot4 = __builtin_amdgcn_sudot4(true, (int)s_x[k_u32], true, (int)wp[k_u32], 0, false);
      acc = __builtin_fmaf((float)dot4, s_xs[g], acc);
    }
    acc = wave_sum(acc, lane) * sW[tok];
    if (lane == 0 && (acc > best_v || (acc == best_v && tok < best_k))) {
      best_v = acc;
      best_k = tok;
    }
  }
  if (lane == 0) { s_bv[wave] = best_v; s_bk[wave] = best_k; }
  sync_wg();
  if (tid < 8) {
    float bv = s_bv[tid]; int bk = s_bk[tid];
    #pragma unroll
    for (int s = 4; s > 0; s >>= 1) {
      float ov = bperm_f32(bv, lane ^ s);
      int   ok = bperm_i32(bk, lane ^ s);
      if (ov > bv || (ov == bv && ok < bk)) { bv = ov; bk = ok; }
    }
    if (tid == 0) { cand_val[GX] = bv; cand_tok[GX] = bk; }
  }
}
#endif

#ifdef KERN_head_248k_wmma_stage1
// Batched R08 INT8 248K Head WMMA (for multi-token verification M_head <= M; per-G128 half sX!)
// Grid: (1940, (M + 63) / 64, 1), Local: (512, 1, 1) -> BM=64, BN=128 (16 waves = 4M x 4N -> 1x2 tiles/wave!)
GLOBAL __attribute__((amdgpu_flat_work_group_size(512, 512)))
void head_248k_wmma_stage1(const i8* X_i8, const half* sX, const i8* W_i8, const float* sW,
                           float* cand_val, int* cand_tok, int M) {
  constexpr int NTILES = 1940;
  LDS v2i sa[2][64 * 4];
  LDS v2i sb[2][128 * 4];
  const int tid = TID, wave = tid >> 5, lane = tid & 31, col = lane & 15, hi = (lane >> 4) & 1;
  const int tile_n = GX, m0 = GY * 64, n0 = tile_n * 128;
  const int wm = (wave >> 2) * 16, wn = (wave & 3) * 32;

  auto stage = [&](int slot, int k0) {
    if (tid < 256) {
      int r = tid >> 2, sub = tid & 3;
      sa[slot][swz4(r, sub)] = (m0 + r < M) ? *(const v2i*)(X_i8 + (long)(m0 + r) * 2048 + k0 + sub * 8) : (v2i){};
    }
    int rw = tid >> 2, sw = tid & 3;
    sb[slot][swz4(rw, sw)] = *(const v2i*)(W_i8 + (long)(n0 + rw) * 2048 + k0 + sw * 8);
  };

  v8f acc_f[2] = {};
  stage(0, 0);
  sync_wg();

  #pragma nounroll
  for (int g = 0; g < 16; ++g) {
    v8i acc_i0 = {}, acc_i1 = {};
    #pragma nounroll
    for (int step = 0; step < 4; ++step) {
      int k0 = g * 128 + step * 32;
      int slot = step & 1;
      if (k0 + 32 < 2048) stage(slot ^ 1, k0 + 32);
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
      float sx = (m < M) ? (float)sX[(long)m * 16 + g] : 0.0f;
      acc_f[0][r] = __builtin_fmaf((float)acc_i0[r], sx, acc_f[0][r]);
      acc_f[1][r] = __builtin_fmaf((float)acc_i1[r], sx, acc_f[1][r]);
    }
  }

  float* s_val = (float*)&sa[0][0]; // [64 rows x 4 wn_quads]
  int*   s_idx = (int*)&sb[0][0];
  const int wn_q = wave & 3;
  float sw0 = sW[n0 + wn + 0  + col];
  float sw1 = sW[n0 + wn + 16 + col];

  #pragma nounroll
  for (int r = 0; r < 8; ++r) {
    int r_loc = wm + hi * 8 + r;
    int m = m0 + r_loc;
    if (m < M) {
      float v0 = acc_f[0][r] * sw0; int k0 = n0 + wn + 0  + col;
      float v1 = acc_f[1][r] * sw1; int k1 = n0 + wn + 16 + col;
      float bv = (v1 > v0 || (v1 == v0 && k1 < k0)) ? v1 : v0;
      int   bk = (v1 > v0 || (v1 == v0 && k1 < k0)) ? k1 : k0;
      #pragma unroll
      for (int s = 8; s > 0; s >>= 1) {
        float ov = bperm_f32(bv, lane ^ s);
        int   ok = bperm_i32(bk, lane ^ s);
        if (ov > bv || (ov == bv && ok < bk)) { bv = ov; bk = ok; }
      }
      if (col == 0) {
        s_val[r_loc * 4 + wn_q] = bv;
        s_idx[r_loc * 4 + wn_q] = bk;
      }
    }
  }
  sync_wg();
  if (tid < 64 && m0 + tid < M) {
    float bv = s_val[tid * 4 + 0]; int bk = s_idx[tid * 4 + 0];
    #pragma unroll
    for (int q = 1; q < 4; ++q) {
      float ov = s_val[tid * 4 + q]; int ok = s_idx[tid * 4 + q];
      if (ov > bv || (ov == bv && ok < bk)) { bv = ov; bk = ok; }
    }
    cand_val[(long)(m0 + tid) * NTILES + tile_n] = bv;
    cand_tok[(long)(m0 + tid) * NTILES + tile_n] = bk;
  }
}
#endif

#ifdef KERN_head_248k_stage2
// Grid: (M_head, 1, 1), Local: (256, 1, 1). Reduces 1940 candidates -> out_tokens, out_max_logit!
GLOBAL __attribute__((amdgpu_flat_work_group_size(256, 256)))
void head_248k_stage2(const float* cand_val, const int* cand_tok, int* out_tokens, float* out_max_logit, int M_head) {
  constexpr int NTILES = 1940;
  LDS float s_v[8];
  LDS int   s_k[8];
  const int m = GX, tid = TID, wave = tid >> 5, lane = tid & 31;
  if (m >= M_head) return;
  const float* rv = cand_val + (long)m * NTILES;
  const int*   rk = cand_tok + (long)m * NTILES;
  float bv = -__builtin_inff(); int bk = 0x7fffffff;
  for (int i = tid; i < NTILES; i += 256) {
    float v = rv[i]; int k = rk[i];
    if (v > bv || (v == bv && k < bk)) { bv = v; bk = k; }
  }
  #pragma unroll
  for (int s = 16; s > 0; s >>= 1) {
    float ov = bperm_f32(bv, lane ^ s); int ok = bperm_i32(bk, lane ^ s);
    if (ov > bv || (ov == bv && ok < bk)) { bv = ov; bk = ok; }
  }
  if (lane == 0) { s_v[wave] = bv; s_k[wave] = bk; }
  sync_wg();
  if (wave == 0) {
    bv = lane < 8 ? s_v[lane] : -__builtin_inff();
    bk = lane < 8 ? s_k[lane] : 0x7fffffff;
    #pragma unroll
    for (int s = 4; s > 0; s >>= 1) {
      float ov = bperm_f32(bv, lane ^ s); int ok = bperm_i32(bk, lane ^ s);
      if (ov > bv || (ov == bv && ok < bk)) { bv = ov; bk = ok; }
    }
    if (lane == 0) { out_tokens[m] = bk; out_max_logit[m] = bv; }
  }
}
#endif
