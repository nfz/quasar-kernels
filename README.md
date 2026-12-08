<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/quasar-kernels-lockup-dark.png">
    <img src="docs/assets/quasar-kernels-lockup-light.png" alt="Quasar / kernels" width="460">
  </picture>
</p>

<p align="center">
  <b>English</b> · <a href="README_CN.md">简体中文</a> · <a href="https://github.com/nfz/quasar">quasar</a> · <a href="https://github.com/nfz/quasar-egpu">quasar-egpu</a> · <a href="https://github.com/nfz/quasar-theory">quasar-theory</a>
</p>

Quasar-kernels is a standalone WGP-mode HIP kernel library, pure-Python `libamd_comgr` compiler, LLVM `#204254` WMMA VGPR bank-conflict pass, and static ISA checker for **AMD RDNA4 (`gfx1201`)** GPUs (Radeon AI PRO R9700 32 GiB and Radeon RX 9070 XT). It was developed and tested on an **Apple M5 Ultra (macOS) connected to an R9700 32 GiB in a Thunderbolt 5 PCIe eGPU enclosure** (via [`quasar-egpu`](https://github.com/nfz/quasar-egpu) / `tinygrad`), without ROCm or a macOS AMD driver.

Offline compilation, ELF64 / AMDHSA `.note` parsing, bank-recoloring verification, and all 61 kernel ISA checks require only Python 3.10+ and `libamd_comgr.{dylib,so}`—no ROCm runtime, no live GPU, and no third-party Python packages.

---

## Key Capabilities

- **61 Production WGP-Mode (`-mno-cumode`) Kernels across 7 Modular Domains**:
  - **Dense GEMM (`dense.hip`, `pd_ple_l1.hip`)**: Telescoping-Ratio Per-G128-A × Pre-Scaled FP8 `128×256` (`112` VGPR, `49.5 KiB` LDS), 95-VGPR Single-Buffer Dual-IU4 W4A8 (`16 waves/SIMD` = 64 waves/WGP max), W4A4 G128, Asym-U4 G128, Double-Buf W8A8 `128×256`, and FP16->FP32.
  - **MoE Grouped GEMM & Router (`moe.hip`, `pd_ple_l1.hip`)**: 1-Barrier/k64 Temporal-MALL W4A8 Gate/Up & Down (`BM=64` and `BM=128`), W4A4 / Asym-U4 `BM=64`, and parallel prefix/scatter routing.
  - **512K FP8 QSA FlashAttention-2 + Native Lightning Indexer (`qsa.hip`)**: Exact Top-32 over **8,192 KV blocks (524,288 tokens)** in `34.1 KiB` LDS & `25` VGPR (`< 35 us`), fused with unified Dense (`<= 8K`) + Sparse Top-32 (`<= 512K`) FP8 E4M3 WMMA FlashAttention-2.
  - **30-Layer GDN WY Chunked Scan (`gdn.hip`)**: Causal Conv1D + SiLU + L2-norm, FP32 chunk-64 log-decay prefix, Paired `hk = hv % 16` in-place $(I+L)^{-1}$ WY factorizer (triangular K-skip, `-37.5%` WMMAs), 128-WG recurrent state scan, and fused RMSNorm-G + FWHT-128 output quantizer.
  - **Hyper-Connections & Layer-0/1 PLE (`hc.hip`, `pd_ple_l1.hip`)**: Race-free vectorized BF16->INT8 norms, fused MoE combine, high-occupancy 2×-WG/WGP G128 HC Down/Up+FWHT, compact Layer-0 embedding expand (`3×` less H2D traffic), and Layer-1 dilated short-conv PLE epilogue.
  - **248K Vocabulary LM-Head (`head.hip`)**: Batched WMMA & GEMV split-N argmax stages.
- **Zero-Dependency Pure-Python `libamd_comgr` Compiler ([`compiler/wgp_compiler.py`](compiler/wgp_compiler.py))**: Direct `ctypes` bindings auto-detecting `libamd_comgr` v2/v3 on macOS & Linux, built-in ELF64 + AMDHSA `.rodata`/`.note` msgpack parser, and persistent SQLite ELF cache (`QUASAR_ELF_CACHE_DIR`).
- **Formal LLVM `#204254` WMMA VGPR Bank-Conflict Eliminator ([`compiler/fix_vgpr_banks.py`](compiler/fix_vgpr_banks.py))**: Zero-instruction-overhead live-range recoloring with a zero-trust CFG reaching-definitions isomorphism verifier (`all3_same: 11 -> 0`, `A==B: 39 -> 4` across 7 WMMA kernels; `+7.0%` peak IU4 WMMA `652.7 -> 698.0 TOPS`).
- **Hard 5-Gate Offline Static ISA Safety Auditor ([`scripts/audit_isa.py`](scripts/audit_isa.py))**: Compiles and proves **`61/61 PASS`** in **`< 2.0 s`** (`vgpr <= 128`, `scratch == 0 B`, `wgp_mode == 1`, `global_inv == 0`, `lds <= 65,536 B`).

---

## Verified Silicon Benchmarks — AMD Radeon AI PRO R9700 (`gfx1201`)

<p align="center">
  <img src="docs/assets/kernels_benchmarks.png" alt="Quasar-kernels RDNA4 ISA safety audit and silicon throughput" width="96%">
  <br>
  <sub>LLVM #204254 VGPR bank-conflict elimination (+7.0% peak IU4 WMMA), 61-kernel static ISA audit (max 121 VGPR, 0 scratch, 0 global_inv), and R9700 2K–512K full-40L prefill scaling.</sub>
</p>

Full-40L solo prefill (30L GDN + 10L QSA + Layer-0/1 PLE + 248K Head, 0% host GPU contact) measured live on **AMD Radeon AI PRO R9700 32 GiB** over Thunderbolt-5 eGPU:

| Context Length | Full-40L R9700 Solo Throughput | Active Attention Mode |
|---:|---:|---|
| **2K** (`2,048`) | **12,150 tok/s** | Exact Dense FP8 E4M3 FlashAttention-2 |
| **4K** (`4,096`) | **12,101 tok/s** | Exact Dense FP8 E4M3 FlashAttention-2 |
| **16K** (`16,384`) | **11,773 tok/s** | Native Lightning Indexer Exact Top-32 (`2,048` tok) |
| **64K** (`65,536`) | **11,818 tok/s** | Native Lightning Indexer Exact Top-32 (`2,048` tok) |
| **256K** (`262,144`) | **11,399 tok/s** | Native Lightning Indexer Exact Top-32 (`2,048` tok) |
| **512K** (`524,288`) | **10,868 tok/s** | Native Lightning Indexer Exact Top-32 (`8,192` blocks) |

- **Thunderbolt-5 Zero-Copy SDMA D2H State Handoff**: **`6.28 GB/s`** sustained inside a fixed **64 MiB DART** arena (`16.92 MiB` 30L GDN + 1L PLE exported in a single SDMA burst; 10L QSA FP8 KV streamed in `<= 52 MiB` bursts).
- **Static Hardware Safety Score**: **`61/61 PASS`**, max `121` VGPR (`<= 128`), max `61,824 B` LDS (`<= 65,536 B`), **`0 B`** scratch spill, **`0`** `global_inv`, **`100%`** `wgp_mode = 1`.

---

## Quickstart: Offline Static ISA Audit (Zero ROCm / Zero GPU)

Only Python 3.10+ and a copy of `libamd_comgr.dylib` (macOS) or `libamd_comgr.so` (Linux) are needed.

```bash
# 1. Point COMGR_PATH to libamd_comgr (auto-detected if in /opt/rocm/lib or standard macOS paths)
export COMGR_PATH=/path/to/libamd_comgr.dylib   # or /opt/rocm/lib/libamd_comgr.so

# 2. Quick 7-kernel representative audit (1 flagship kernel per module, < 1.5s)
python3 scripts/audit_isa.py --quick

# 3. Full 61-kernel offline static ISA audit + LLVM #204254 formal bankfix verification (~2s)
python3 scripts/audit_isa.py --workers 6

# 4. Filter by module or export machine-readable JSON
python3 scripts/audit_isa.py --module qsa --module pd_ple_l1 --json /tmp/quasar_isa_audit.json

# 5. Run formal verifier unit tests for LLVM #204254 VGPR bank-conflict pass
python3 compiler/fix_vgpr_banks.py --self-test
```

### Using the Offline Compiler Python API

```python
import pathlib, re
from compiler import compile_hip_wgp, audit_isa_safety

common = pathlib.Path("kernels/common.hiph").read_text()
mod = re.sub(r'#include\s+"common\.hiph"', "", pathlib.Path("kernels/pd_ple_l1.hip").read_text())
src = "#define KERN_gemm_dense_fp8_g128a_128x256_k64db_v24 1\n" + common + "\n" + mod

elf_bytes, asm_txt, meta = compile_hip_wgp(src, arch="gfx1201", wgp=True, want_asm=True)
report = audit_isa_safety(meta, asm_txt)
assert report["ok"], report["violations"]
print(meta)  # {'name': 'gemm_dense_fp8_g128a_128x256_k64db_v24', 'vgpr': 112, 'lds': 50688, 'scratch': 0, 'wgp_mode': 1, ...}
```

### Environment Variables

See [`.env.example`](.env.example) and [`docs/RDNA4_HARDWARE_SAFETY.md`](docs/RDNA4_HARDWARE_SAFETY.md) for:
- `COMGR_PATH` / `COMGR_3_PATH`: path to `libamd_comgr.{dylib,so}` (auto-detected when unset).
- `QUASAR_ELF_CACHE_DIR`: directory for SQLite ELF cache (default: `/tmp/quasar_kernels_elf_cache.db`).
- All **12 mandatory SMU / MMHUB / GFXOFF stability variables** and the **64 MiB DART FIRST RULE** for live PCIe/Thunderbolt-5 `gfx1201` execution.

---

## Complete 61-Kernel Offline ISA Inventory (`gfx1201`, `-mno-cumode`)

Measured directly with `python3 scripts/audit_isa.py --workers 6` (`libamd_comgr 3.0`, wall time `1.89 s`, **61/61 PASS**):

| # | Module | Kernel | VGPR | SGPR | LDS (B) | Scratch | WGP | `global_inv` | Bankfix (`A==B`) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | `hc` | `hc_norm_bf16_i8_v22` | 27 | 16 | 32 | 0 | 1 | 0 | - |
| 2 | `hc` | `hc_moe_combine_norm_bf16_v22` | 77 | 31 | 32 | 0 | 1 | 0 | - |
| 3 | `hc` | `hc_down_i8` | 93 | 26 | 8,192 | 0 | 1 | 0 | - |
| 4 | `hc` | `hc_down_act` | 13 | 16 | 32 | 0 | 1 | 0 | - |
| 5 | `hc` | `hc_down_act_fused_v22` | 121 | 23 | 46,848 | 0 | 1 | 0 | `3 -> 0` |
| 6 | `hc` | `hc_up_fwht_quant_v22` | 61 | 50 | 28,672 | 0 | 1 | 0 | - |
| 7 | `hc` | `hc_up_fwht_quant_fast_v22` | 61 | 52 | 58,624 | 0 | 1 | 0 | - |
| 8 | `dense` | `gemm_dense_w4a4_iu4_g128_v22` | 120 | 26 | 32,768 | 0 | 1 | 0 | `12 -> 0` |
| 9 | `dense` | `gemm_dense_w4a4_asym_g128_v22` | 119 | 30 | 32,768 | 0 | 1 | 0 | `12 -> 0` |
| 10 | `dense` | `gemm_dense_w4a8_dualiu4_g128_sb_v22` | 95 | 32 | 15,616 | 0 | 1 | 0 | `4 -> 0` |
| 11 | `dense` | `gemm_w8a8_g128_f16` | 74 | 36 | 12,288 | 0 | 1 | 0 | - |
| 12 | `dense` | `shexp_swiglu_fwht_g128` | 27 | 12 | 0 | 0 | 1 | 0 | - |
| 13 | `dense` | `gemm_f16_f32` | 54 | 15 | 8,192 | 0 | 1 | 0 | - |
| 14 | `moe` | `compute_moe_gu_wsum_v22` | 31 | 16 | 0 | 0 | 1 | 0 | - |
| 15 | `moe` | `moe_route_topk` | 38 | 20 | 0 | 0 | 1 | 0 | - |
| 16 | `moe` | `moe_route_scatter` | 17 | 24 | 1,060 | 0 | 1 | 0 | - |
| 17 | `moe` | `moe_route_prefix_v22` | 16 | 15 | 32 | 0 | 1 | 0 | - |
| 18 | `moe` | `moe_route_scatter_par_v22` | 10 | 14 | 0 | 0 | 1 | 0 | - |
| 19 | `moe` | `moe_gu_bm32_w4a8` | 112 | 28 | 23,680 | 0 | 1 | 0 | - |
| 20 | `moe` | `moe_gu_bm32_w4a4` | 89 | 28 | 22,656 | 0 | 1 | 0 | - |
| 21 | `moe` | `moe_gu_bm64_w4a8` | 114 | 34 | 26,880 | 0 | 1 | 0 | - |
| 22 | `moe` | `moe_gu_bm64_w4a4_v22` | 117 | 30 | 22,784 | 0 | 1 | 0 | `8 -> 4` |
| 23 | `moe` | `moe_gu_bm64_w4a4_asym_v22` | 110 | 34 | 24,832 | 0 | 1 | 0 | `0 -> 0` |
| 24 | `moe` | `moe_dn_bm32` | 95 | 30 | 12,608 | 0 | 1 | 0 | - |
| 25 | `moe` | `moe_dn_bm64` | 117 | 30 | 17,024 | 0 | 1 | 0 | - |
| 26 | `moe` | `moe_dn_bm64_w4a4_v22` | 88 | 24 | 12,928 | 0 | 1 | 0 | `0 -> 0` |
| 27 | `gdn` | `gdn_conv_qk_v_v22` | 48 | 22 | 19,200 | 0 | 1 | 0 | - |
| 28 | `gdn` | `gdn_ba_chunk_prefix_v22` | 9 | 18 | 256 | 0 | 1 | 0 | - |
| 29 | `gdn` | `gdn_chunk64_wy_paired_v22` | 121 | 88 | 41,472 | 0 | 1 | 0 | - |
| 30 | `gdn` | `gdn_scan_h_v22` | 119 | 34 | 28,928 | 0 | 1 | 0 | - |
| 31 | `gdn` | `gdn_chunk_o_fwht_v22` | 105 | 60 | 57,600 | 0 | 1 | 0 | - |
| 32 | `qsa` | `qsa_prep_prefill_v22` | 17 | 20 | 1,032 | 0 | 1 | 0 | - |
| 33 | `qsa` | `qsa_flash_gqa8_v22` | 92 | 46 | 61,824 | 0 | 1 | 0 | - |
| 34 | `qsa` | `qsa_prep_fp8_v22` | 21 | 38 | 1,032 | 0 | 1 | 0 | - |
| 35 | `qsa` | `qsa_flash_gqa8_fp8_v22` | 117 | 50 | 54,800 | 0 | 1 | 0 | - |
| 36 | `qsa` | `qsa_prep_fp8_v23_dyn` | 20 | 38 | 1,032 | 0 | 1 | 0 | - |
| 37 | `qsa` | `qsa_idx_prep_fp8_v23` | 25 | 30 | 520 | 0 | 1 | 0 | - |
| 38 | `qsa` | `qsa_idx_score_blk64_v23` | 86 | 24 | 42,496 | 0 | 1 | 0 | - |
| 39 | `qsa` | `qsa_idx_topk32_v23` | 25 | 25 | 34,948 | 0 | 1 | 0 | - |
| 40 | `qsa` | `qsa_flash_gqa8_fp8_v23` | 110 | 55 | 54,800 | 0 | 1 | 0 | - |
| 41 | `head` | `head_248k_gemv_stage1` | 64 | 18 | 2,176 | 0 | 1 | 0 | - |
| 42 | `head` | `head_248k_wmma_stage1` | 78 | 34 | 12,288 | 0 | 1 | 0 | - |
| 43 | `head` | `head_248k_stage2` | 11 | 12 | 64 | 0 | 1 | 0 | - |
| 44 | `pd_ple_l1` | `pd_embd_expand_bf16_v24` | 5 | 8 | 0 | 0 | 1 | 0 | - |
| 45 | `pd_ple_l1` | `pd_ple_i8_to_dualiu4_v24` | 14 | 16 | 0 | 0 | 1 | 0 | - |
| 46 | `pd_ple_l1` | `pd_ple_i8_to_fp8_v24` | 12 | 12 | 0 | 0 | 1 | 0 | - |
| 47 | `pd_ple_l1` | `pd_ple_gate_stats_v24` | 46 | 20 | 128 | 0 | 1 | 0 | - |
| 48 | `pd_ple_l1` | `pd_ple_short_conv_add_v24` | 59 | 24 | 10,496 | 0 | 1 | 0 | - |
| 49 | `pd_ple_l1` | `pd_hc_down_act_g128_v24` | 105 | 23 | 46,848 | 0 | 1 | 0 | - |
| 50 | `pd_ple_l1` | `pd_hc_down_act_g128_fast_v24` | 90 | 25 | 26,640 | 0 | 1 | 0 | - |
| 51 | `pd_ple_l1` | `pd_hc_up_fwht_quant_g128_v24` | 76 | 54 | 42,496 | 0 | 1 | 0 | - |
| 52 | `pd_ple_l1` | `pd_hc_norm_bf16_i8_v24` | 27 | 16 | 84 | 0 | 1 | 0 | - |
| 53 | `pd_ple_l1` | `pd_hc_moe_combine_norm_bf16_v24` | 79 | 31 | 84 | 0 | 1 | 0 | - |
| 54 | `pd_ple_l1` | `dequant_w4_g128_to_fp8_row_v24` | 22 | 14 | 0 | 0 | 1 | 0 | - |
| 55 | `pd_ple_l1` | `gemm_dense_fp8_g128a_128x256_k64db_v24` | 112 | 38 | 50,688 | 0 | 1 | 0 | - |
| 56 | `pd_ple_l1` | `moe_gu_bm64_w4a8_v24` | 108 | 34 | 26,880 | 0 | 1 | 0 | - |
| 57 | `pd_ple_l1` | `moe_dn_bm64_v24` | 92 | 26 | 17,024 | 0 | 1 | 0 | - |
| 58 | `pd_ple_l1` | `moe_gu_bm128_w4a8_v24` | 117 | 32 | 37,376 | 0 | 1 | 0 | - |
| 59 | `pd_ple_l1` | `moe_dn_bm128_v24` | 92 | 26 | 25,856 | 0 | 1 | 0 | - |
| 60 | `pd_ple_l1` | `gemm_w8a8_g128_128x256_k64db_v24` | 120 | 27 | 50,176 | 0 | 1 | 0 | - |
| 61 | `pd_ple_l1` | `gemm_f16_f32_128x64_v24` | 81 | 17 | 24,576 | 0 | 1 | 0 | - |

---

## Repository Structure

```text
quasar-kernels/
├── compiler/
│   ├── __init__.py                # Public compiler & ELF/ISA API exports
│   ├── wgp_compiler.py            # Zero-dep ctypes libamd_comgr v2/v3 compiler + ELF64/.note parser + SQLite cache
│   └── fix_vgpr_banks.py          # LLVM #204254 WMMA VGPR bank-conflict eliminator + formal CFG verifier
├── kernels/
│   ├── common.hiph                # Shared gfx1201 WGP types, 0-global_inv fences, WMMA/FWHT/XOR-swizzle helpers
│   ├── dense.hip                  # 6 Dense GEMM kernels (W4A4, Asym-U4, SB W4A8, W8A8, SharedExp, FP16)
│   ├── gdn.hip                    # 5 GDN Linear Attention WY chunked-scan kernels
│   ├── hc.hip                     # 7 Hyper-Connections kernels
│   ├── head.hip                   # 3 248K Vocab LM-Head kernels
│   ├── moe.hip                    # 13 MoE Router & Grouped GEMM kernels
│   ├── qsa.hip                    # 9 QSA FlashAttention-2 & 512K Native Lightning Indexer kernels
│   └── pd_ple_l1.hip              # 18 V2.4 PD / PLE / FP8 Dense 128x256 / 1-Barrier MoE / Race-Free HC kernels
├── scripts/
│   └── audit_isa.py               # Standalone 61-kernel offline static ISA auditor CLI
├── docs/
│   └── RDNA4_HARDWARE_SAFETY.md   # Deep RDNA4/gfx1201 microarchitecture, DART & stability guide
├── .env.example                   # Clean env var template (COMGR_PATH, cache, 12 stability vars)
├── LICENSE                        # MIT License
├── README.md                      # English documentation
└── README_CN.md                   # Chinese documentation (简体中文)
```

---

## Companion Repositories

**Quasar-kernels** is part of the four-repository **Quasar** suite:

- **[`quasar`](https://github.com/nfz/quasar)**: Heterogeneous dual-GPU inference engine (Apple M5 Metal 4.0 + AMD R9700 TB5 eGPU, OpenAI `/v1` server, continuous batching, DFlash2 speculative decoding).
- **[`quasar-egpu`](https://github.com/nfz/quasar-egpu)**: Apple Silicon Thunderbolt 5 AMD eGPU driver overlay, per-engine soft recovery, SMU v14 telemetry, and zero-copy Metal DMA bridge.
- **`quasar-kernels`** *(this repository)*: Standalone zero-ROCm offline WGP-mode `gfx1201` HIP kernel library, LLVM `#204254` bank-conflict pass, and 61-kernel static ISA checker.
- **[`quasar-theory`](https://github.com/nfz/quasar-theory)**: Formal Lean 4 proofs (`35` theorems, `0 sorry`), mathematical lower bounds, and pure-CPU numerical experiments.

---

## Credits

- **Upstream & Ecosystem:** Developed as the AMD RDNA4 (`gfx1201`) kernel library for [`quasar`](https://github.com/nfz/quasar), which builds upon [Strata](https://github.com/Niko1221/Strata) (Niko1221 and contributors, MIT) and draws on precision/quality-gate conventions from [Basalt](https://github.com/jesdga95/basalt) (Jesús Gulfo and contributors, MIT); [tinygrad](https://github.com/tinygrad/tinygrad) (MIT) & TinyGPU for the user-space PCIe/Thunderbolt AMD HCQ/SDMA runtime that dispatches these compiled ELF objects without ROCm; and LLVM / AMD `libamd_comgr` for offline `gfx1201` HIP-to-ISA/ELF compilation.

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Quasar Contributors.
