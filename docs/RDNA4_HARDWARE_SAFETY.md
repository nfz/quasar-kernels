# AMD RDNA4 (`gfx1201`) Hardware Safety & Microarchitecture Guide

This document distills the hardware-verified engineering rules behind **Quasar-kernels** on AMD RDNA4 (`gfx1201`: Radeon AI PRO R9700 32 GiB / RX 9070 XT — 32 WGPs = 64 CUs, 128 KiB LDS per WGP, 1,536 VGPRs per SIMD32, 64 MiB MALL L3, 640 GB/s GDDR6).

Every kernel in `kernels/` is statically verified offline by [`scripts/audit_isa.py`](../scripts/audit_isa.py) via `libamd_comgr` **before** ever touching live silicon.

---

## 1. WGP-Mode (`-mno-cumode`) & Static ISA Safety Invariants

### Why WGP-Mode (`-mno-cumode`) Is Mandatory on `gfx1201`
RDNA4 organizes execution into **Workgroup Processors (WGPs)**, each pairing 2 Compute Units (4 SIMD32 vector units) around a unified **128 KiB Local Data Share (LDS)**.
- Legacy CU-mode (`-mcumode`, `.amdhsa_workgroup_processor_mode 0`) partitions LDS to 64 KiB/CU and restricts workgroup scheduling across SIMD32 units.
- WGP-mode (`-mno-cumode`, `.amdhsa_workgroup_processor_mode 1`) exposes the full **128 KiB LDS/WGP** and all 4 SIMD32s to workgroups, unlocking **2–4 WGs/WGP** residency for 32–58 KiB tiles (`+50%` to `+100%` occupancy on heavy GEMM/Attention tiles).

### GFX12 Dependency Counters (`s_wait_alu`) & Zero-`global_inv` Local Fences
RDNA4 (`gfx1201`) replaces legacy RDNA2/3 monolithic `s_waitcnt` with decoupled hardware dependency counters:
- `s_wait_dscnt` (LDS/GDS operations),
- `s_wait_loadcnt` / `s_wait_storecnt` / `s_wait_samplecnt` / `s_wait_bvhcnt` (memory pipelines),
- **`s_wait_alu`** (VALU / SALU / WMMA data-hazard dependencies inside WGP execution).

**Critical WGP-Mode Hazard Discovered in LLVM Codegen**:
Compiling an unscoped `__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup")` (or standard `__syncthreads()`) under `-mno-cumode` causes LLVM to emit **`2–4 × global_inv scope:SCOPE_SE`** instructions inside every K-loop iteration — flushing the L1 vector cache on every tile step and destroying temporal activation/weight residency.

**Fix (implemented in [`kernels/common.hiph`](../kernels/common.hiph))**:
```cpp
DEV_INL void lds_barrier_signal() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier_signal(-1);
}
DEV_INL void lds_barrier_wait() {
  __builtin_amdgcn_s_barrier_wait(-1);
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
DEV_INL void sync_wg() { lds_barrier_signal(); lds_barrier_wait(); }
```
Using the `"local"` memory scope emits `s_wait_dscnt 0x0` + split `s_barrier_signal(-1)` / `s_barrier_wait(-1)` with **exactly `0` `global_inv` instructions** across all **61/61 kernels**, while also letting split barriers hide 9–35 WMMA/FMAC/VOPD instructions between signal and wait.

### Five Non-Negotiable Static ISA Safety Gates
Every ELF produced by `compiler/wgp_compiler.py` and audited by `scripts/audit_isa.py` MUST pass all 5 invariants:

| Gate | Threshold | Hardware Rationale (`gfx1201`) |
|---|---|---|
| `vgpr` | **`<= 128`** (measured max across 61 kernels: **`121`**) | 1,536 VGPRs/SIMD32 allocated in 24-VGPR granules: `<= 120` locks 12 waves/SIMD; `<= 96` unlocks 16 waves/SIMD (64 waves/WGP hardware max). Exceeding 128 collapses wave occupancy and exposes latency stalls. |
| `scratch` | **`== 0 B`** (and `0` `scratch_load`/`scratch_store`) | Private-segment spills hammer global memory & L1/L2 bandwidth, silently degrading throughput and risking scratch aperture faults on minimal user-space runtimes. |
| `wgp_mode` | **`== 1`** (`COMPUTE_PGM_RSRC1[29] == 1`) | Enforces native 128 KiB LDS/WGP and 4-SIMD32 workgroup scheduling. |
| `global_inv` | **`== 0`** | Prohibits accidental L1 cache invalidations inside workgroup barriers. |
| `lds` | **`<= 65,536 B`** (measured max: **`61,824 B`**) | Guarantees `>= 2` workgroups per 128 KiB WGP (or clean single-WG headroom for 512-thread tiles). |

### LLVM `#204254` WMMA 4-Bank VGPR Conflict Eliminator (`compiler/fix_vgpr_banks.py`)
On `gfx1201`, the 4-bank VGPR file (`vgpr % 4`) feeds `v_wmma_*` operands `srcA`, `srcB`, and `srcC` concurrently. LLVM's register allocator aligns 64-bit `srcA`/`srcB` tuples to even banks `{0, 2}` and 256-bit `srcC` accumulators to bank `0`, leaving banks `{1, 3}` underutilized and causing up to **42% `all3_same`** and **75%–100% `A==B`** bank conflicts — even though `gfx1201` legally accepts odd-aligned VGPR tuples (`v[85:86]`, `v[87:90]`).

`compiler/fix_vgpr_banks.py` eliminates these stalls offline with **0 inserted instructions**:
1. Compiles HIP -> `.s` via `libamd_comgr` with `-mno-cumode`.
2. Builds the exact CFG, `exec_lo` partial-mask dataflow, rigid contiguous-tuple Super-Webs, WMMA early-clobber hazards, and VOPD dual-issue bank constraints (`dstX%2 != dstY%2`, `srcX%4 != srcY%4`).
3. Recolors `srcA`/`srcB` Super-Webs across odd/even banks within the target VGPR cap (`<= 128`).
4. Runs a **zero-trust formal reaching-definitions isomorphism verifier** proving identical def-use semantics on every instruction, operand, and sub-register lane across all CFG paths.
5. Re-assembles `.s -> .o -> ELF` via `libamd_comgr` and verifies byte-exact HSA `.note` kernarg ABI parity.
- Measured impact on real R9700 silicon: peak IU4 WMMA jumped **`652.70` (`-mcumode`) -> `672.03` (`-mno-cumode`) -> `697.96 TOPS` (`+bankfix`, `+7.0%`)**; across all 7 production WMMA bankfix kernels, `all3_same` drops **`11 -> 0`** and `A==B` drops **`39 -> 4`**.

---

## 2. Telescoping-Ratio G128-A × Pre-Scaled FP8 Dense GEMM (`128×256`)

Implemented in [`kernels/pd_ple_l1.hip`](../kernels/pd_ple_l1.hip):
- **`dequant_w4_g128_to_fp8_row_v24`** (`22` VGPR, `0 B` LDS): converts 4-bit group-128 weights (`W_q4 + sW_g128`) on-GPU into row-wise pre-scaled OCP E4M3 FP8 (`W_fp8` + `sW_row[n]`), folding all per-group weight scales into the FP8 mantissa/exponent range (`amax / 240.0`).
- **`gemm_dense_fp8_g128a_128x256_k64db_v24`** (`112` VGPR, `50,688 B` = `49.5 KiB` LDS, `512` threads, `k64` double-buffered):

**Why Naive G128 Dequantization Spills VGPRs**:
Maintaining separate `acc_fp32` and `tile_fp32` accumulators per G128 group doubles accumulator VGPRs (`64 -> 128`), immediately blowing past the 128-VGPR ceiling.

**Telescoping-Ratio Identity (0 Extra Accumulator VGPRs)**:
For K partitioned into `G = K / 128` groups with per-token activation scales $s_A[g] > 0$:
$$\sum_{g=0}^{G-1} s_A[g]\, P_g = s_A[G-1] \cdot \left(\cdots\left(\left(P_0 \cdot \frac{s_A[0]}{s_A[1]} + P_1\right)\cdot \frac{s_A[1]}{s_A[2]} + P_2\right)\cdots + P_{G-1}\right)$$
- During `k64` even slots (`slot == 0`), threads `0..127` prefetch `sA[g+1]` into `l_sa[g_nxt]` and precompute `l_rat[m] = sA[g] * rcp(sA[g+1])`.
- At the end of each G128 group (`slot == 1`), each lane multiplies its existing `v8f acc[2][4]` in-place by `l_rat`, requiring **zero secondary accumulator registers**.
- In the epilogue, a single multiply `acc * sA[G-1] * sW_row[n]` yields exact per-G128 scaled FP16 outputs at native **383 TFLOPS FP8 E4M3 WMMA** throughput, handling arbitrary `M >= 1` (including `M=1` last-layer row cropping).

---

## 3. 1-Barrier W4A8 `BM=64` (and `BM=128`) MoE Grouped GEMM

Implemented in [`kernels/pd_ple_l1.hip`](../kernels/pd_ple_l1.hip) (`moe_gu_bm64_w4a8_v24`, `moe_dn_bm64_v24`, `moe_gu_bm128_w4a8_v24`, `moe_dn_bm128_v24`) and [`kernels/moe.hip`](../kernels/moe.hip):
- **1-Barrier-per-`k64` Double-Buffered Pipeline**: Both activation nibbles (`sa_hi[2]`, `sa_lo[2]`) and Gate/Up weight slabs (`sb_g[2]`, `sb_u[2]`) are double-buffered in LDS (`26,880 B` total for `moe_gu_bm64_w4a8_v24`, `108` VGPR, `512` threads -> 2 WGs/WGP; `17,024 B` for `moe_dn_bm64_v24`, `92` VGPR, `256` threads -> 3 WGs/WGP). Only **1 `lds_sync_wg()` per `k64`** iteration is needed, cutting synchronization overhead in half.
- **Temporal 64 MiB MALL Reuse (Critical Finding)**: Unlike streaming dense layers, grouped MoE at `M = 2048..4096` averages `>= 2.56` tiles per active expert. Using temporal `v4u` loads (`load_t_v4u`) keeps active expert slabs resident in R9700's **64 MiB MALL**, outperforming non-temporal `TH_LOAD_NT` loads by **`2.3×–3.9×`** (`1.23 ms` vs `4.82 ms` on GU, `0.89 ms` vs `2.11 ms` on Down).
- **Exact Signed INT8 -> Dual-IU4 Decomposition**: Every signed `i8` activation $q \in [-128, 127]$ decomposes without approximation into $q = 16 \cdot \text{s4}(q \gg 4) + \text{u4}(q \mathbin{\&} \text{0xF})$, executed via native `wmma_iu4_ss` (`<< 4`) + `wmma_iu4_us` with Dual-UE4M3 exponent-packed expert weight scales.
- **LDS Union Epilogue**: The 24 KiB `kbuf` union-overlaps with `h_lds[32 * 128]` (`16 KiB`) in the epilogue, fusing `SiLU(gate) * up`, 128-point FWHT (`fwht128_lane`), and Dual-IU4 requantization with zero extra LDS footprint.

---

## 4. 512K FP8 QSA FlashAttention-2 + Native Lightning Indexer Exact Top-32

Implemented in [`kernels/qsa.hip`](../kernels/qsa.hip):
1. **`qsa_prep_fp8_v23_dyn`** (`20` VGPR, `1,032 B` LDS): RMSNorm + NEOX RoPE-64 + per-token OCP E4M3 FP8 quantization (`pack_fp8x4`) with dynamic `pos_offset` read from GPU memory (`dyn_meta[4]`) for zero-CPU-re-encode streaming.
2. **`qsa_idx_prep_fp8_v23`** (`25` VGPR, `520 B` LDS) + **`qsa_idx_score_blk64_v23`** (`86` VGPR, `42,496 B` LDS): Native Lightning Indexer computes block-64 importance scores over up to **8,192 KV blocks (524,288 tokens / 512K)**.
3. **`qsa_idx_topk32_v23`** (**`25` VGPR, `34,948 B` = `34.1 KiB` LDS**, `256` threads):
   - Stages all `8,192` block scores in `LDS float s_sc[8192]` (`32 KiB`) + per-thread 32-block argmax trackers (`2 KiB`).
   - Always preserves **Sink block 0** + **4 causal local blocks** `[n_valid-4 .. n_valid-1]`, then extracts **exact Top-27** iteratively — only the single winning thread refreshes its 32-element slice per round (`O(27)` wave reductions, `< 35 us` at 512K!).
   - Sorts the final 32 block indices ascending via a 1-wave `ds_bpermute` bitonic sort.
4. **`qsa_flash_gqa8_fp8_v23`** (`110` VGPR, `54,800 B` LDS, `512` threads):
   - Unified single-kernel dispatch: executes exact dense causal FlashAttention-2 when `kv_tot <= sparse_thresh` (e.g. `8192`), and seamlessly switches to $O(1)$ Sparse Top-32 (`32 × 64 = 2,048` selected tokens) up to **512K context** (`10,868 tok/s` full-40L solo throughput on R9700!).
   - Uses in-register 8×8 FP8 byte transpose (`transpose_8x8_u8`, 5 `ds_bpermute` ops, zero LDS bank conflicts) to feed native `wmma_fp8` (`383 TFLOPS` peak).

---

## 5. 30-Layer GDN WY Chunked Scan (`kernels/gdn.hip`)

Across 30 Gated DeltaNet (GDN) linear-attention layers, [`kernels/gdn.hip`](../kernels/gdn.hip) executes an exact 5-kernel chunk-64 WY pipeline (`0.783 ms/layer` @ `M=2048`, `1.68×` faster than legacy CU-mode):
1. **`gdn_conv_qk_v_v22`** (`48` VGPR, `19,200 B` LDS): Single-pass coalesced `v8h` load of `67 × 128` (3-token causal halo + 64 tokens), 4-tap depthwise Conv1D + SiLU + wave-reduced L2-norm on Q/K, plus inline writeback of the last 3 raw tokens into `hist_out` for streaming chunk continuity.
2. **`gdn_ba_chunk_prefix_v22`** (`9` VGPR, `256 B` LDS): Exact FP32 Hillis-Steele wave prefix sum of log-decay $g_t = \text{softplus}(\cdot + b) \cdot a$ and $\beta_t = \sigma(\cdot)$ per 64-token chunk.
3. **`gdn_chunk64_wy_paired_v22`** (`121` VGPR, `41,472 B` LDS -> 3 WGs/WGP):
   - **Paired `hk = hv % 16`**: Each workgroup handles both `hv = hk` and `hv = hk + 16`, computing $K K^T$ **once** (`2×` less work).
   - **In-Place $(I + L)^{-1}$**: Factorizes strictly lower-triangular $L$ to $T = (I + L)^{-1}$ in-place inside a single `16 KiB` `s_LT[64*64]` buffer.
   - **Triangular K-skip**: Skips upper-triangular WMMA blocks (`k0 <= wm`) on $T K$ and $T V$ (`-37.5%` WMMAs) and eliminates the intermediate `M_out` tensor completely (`-16 MiB/layer` global read+write).
4. **`gdn_scan_h_v22`** (`119` VGPR, `28,928 B` LDS): 128-WG cross-chunk recurrent state scan updating $H \in \mathbb{R}^{32 \times 128 \times 128}$ (`512 KiB/layer` in Q8 + FP16 row scales).
5. **`gdn_chunk_o_fwht_v22`** (`105` VGPR, `57,600 B` LDS): Fused chunk readout, RMSNorm-G gating, and 128-point FWHT + quantization directly feeding the output projection GEMM.

---

## 6. 64 MiB DART FIRST RULE & 12 Mandatory Stability Environment Variables

When running `gfx1201` GPUs over **Thunderbolt-5 / USB4 PCIe eGPU** or direct user-space PCIe (`TinyGPU` / KFD-free runtimes), two host/firmware rules are mandatory for 100% hang-free multi-hour stability:

### The 64 MiB DART FIRST RULE
On Apple Silicon Thunderbolt-5 eGPU bridges (IOMMU/DART), DMA aperture fragmentation or oversized host-mapped BAR/DART allocations after heavy VRAM pressure can trigger PCIe completion timeouts or DART mapping failures.
1. **Allocate the fixed 64 MiB DART ping-pong arena FIRST** — strictly **before** uploading any model weights or KV slabs to VRAM.
2. **Hard Cap `<= 64 MiB` usable payload** (`2 × 32 MiB` ping-pong slots, `64 KiB` aligned header, `max_m <= 4096`):
   - **Compact H2D input (`6,176 B/tok`, `3×` less TB5 traffic)**: `embd_bf16[M, 2048]` (`4,096 B`) + `ple_i8[M, 2048]` (`2,048 B`) + `ple_s[M, 16]` (`32 B`), expanded on-GPU to 4-stream HC via `pd_embd_expand_bf16_v24`.
   - **Zero-copy SDMA D2H state export (`6.28 GB/s` sustained over TB5)**:
     - All 30L GDN recurrent states + 1L PLE conv history = **`16.92 MiB`** in a single SDMA D2H burst.
     - All 10L QSA FP8 KV + scales streamed in **`<= 52 MiB`** SDMA bursts inside the same 64 MiB DART arena.
3. **Pre-allocate Fixed VRAM Pools**: Pre-allocate KV cache and optional VRAM prefix-cache pools at startup with zero dynamic `valloc`/`free` during inference.

### The 12 Mandatory SMU / MMHUB / GFXOFF Stability Environment Variables
Set **all 12 variables before importing or initializing the GPU runtime** (see [`.env.example`](../.env.example)):

| # | Environment Variable | Value | Stability Purpose |
|---|---|---|---|
| 1 | `TINYGPU_NO_MODE1_RESET` | `1` | Prevents unsafe PCIe Mode-1 resets over Thunderbolt-5 bridges on daemon reconnect/teardown. |
| 2 | `TINYGPU_SMU_COMPUTE_PROFILE` | `1` | Switches RDNA4 SMU DPM to sustained compute power/clock profile (eliminates burst ramp latency jitter). |
| 3 | `TINYGPU_SMU_HARD_UCLK` | `1` | Locks GDDR6 UCLK (`640 GB/s`) to prevent memory-clock transition stalls during 290–300 W sustained prefill. |
| 4 | `TINYGPU_SMU_DISABLE_MMHUB_PG` | `1` | Disables MMHUB power gating — prevents SDMA/MMHUB wake-race timeouts on rapid TB5 DMA bursts. |
| 5 | `TINYGPU_DISALLOW_GFXOFF` | `1` | Disables GFXOFF idle power-gating — eliminates GPU ring hang / wakeup glitches between back-to-back dispatches. |
| 6 | `APL_REMOTE_SOCK` | `/tmp/tinygpu_r9700.sock` | Unix domain socket path for isolated user-space TinyGPU PCIe bridge daemon. |
| 7 | `DEV` | `PCI+AMD` | Selects direct PCIe AMD backend (zero ROCm KFD dependency). |
| 8 | `COMGR_PATH` | `/path/to/libamd_comgr.{dylib,so}` | Points offline compiler & ISA auditor to `libamd_comgr` (v2 or v3). |
| 9 | `COMGR_3_PATH` | `/path/to/libamd_comgr.{dylib,so}` | Explicit override for runtimes probing comgr v3 separately from v2. |
| 10 | `TINYGPU_SMALL_MAX` | `0` | Disables small-transfer staging heuristics so every SDMA DMA follows deterministic DART alignment. |
| 11 | `AMD_USB_POLL_US` | `0` | Disables artificial USB/TB5 polling sleep (`0 us`) to achieve `6.28–6.81 GB/s` peak TB5 throughput and minimal RTT. |
| 12 | `PARALLEL` | `0` | Prevents uncoordinated host-side thread contention on the PCIe/SDMA doorbell ring. |
