<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/quasar-kernels-lockup-dark.png">
    <img src="docs/assets/quasar-kernels-lockup-light.png" alt="Quasar / kernels" width="460">
  </picture>
</p>

<p align="center">
  <a href="README.md">English</a> · <b>简体中文</b> · <a href="https://github.com/nfz/quasar">quasar</a> · <a href="https://github.com/nfz/quasar-egpu">quasar-egpu</a> · <a href="https://github.com/nfz/quasar-theory">quasar-theory</a>
</p>

Quasar-kernels 是一个面向 **AMD RDNA4（`gfx1201`）** GPU（Radeon AI PRO R9700 32 GiB 与 Radeon RX 9070 XT）的独立 WGP 模式 HIP 核函数库、纯 Python `libamd_comgr` 编译器、LLVM `#204254` WMMA VGPR Bank 冲突重着色器及静态 ISA 检查工具。本库在 **Apple M5 Ultra（macOS）通过雷电 5（Thunderbolt 5）PCIe 显卡坞外接 R9700 32 GiB** 的环境下开发并验证（配合 [`quasar-egpu`](https://github.com/nfz/quasar-egpu) / `tinygrad` 用户态调度），无需 ROCm 或 macOS AMD 驱动。

离线编译、ELF64 / AMDHSA `.note` 解析、Bank 重着色验证与全部 61 个核函数的静态 ISA 检查仅需 Python 3.10+ 与 `libamd_comgr.{dylib,so}`，不依赖 ROCm 运行时、真实 GPU 或任何第三方 Python 包。

---

## 核心特性

- **覆盖 7 大模块的 61 个生产级 WGP 模式（`-mno-cumode`）核函数**：
  - **Dense GEMM（`dense.hip`、`pd_ple_l1.hip`）**：望远镜比值（Telescoping-Ratio）逐 G128 激活缩放 × 预缩放 FP8 `128×256` GEMM（`112` VGPR、`49.5 KiB` LDS）、95-VGPR 单缓冲 Dual-IU4 W4A8（`16 waves/SIMD` 满波占用）、W4A4 G128、Asym-U4 G128、双缓冲 W8A8 `128×256` 与 FP16->FP32。
  - **MoE 分组矩阵乘与路由（`moe.hip`、`pd_ple_l1.hip`）**：每 `k64` 仅 1 次同步屏障的 Temporal-MALL W4A8 Gate/Up 与 Down（`BM=64` 与 `BM=128`）、W4A4 / Asym-U4 `BM=64`、并行前缀和与 Token-Expert Scatter 路由。
  - **512K FP8 QSA FlashAttention-2 + 原生 Lightning Indexer 精确 Top-32（`qsa.hip`）**：在 `34.1 KiB` LDS 与仅 `25` VGPR 内对多达 **8,192 个 KV 块（524,288 Token）** 完成精确 Top-32 选择（`< 35 us`），并与稠密（`<= 8K`）/ 稀疏 Top-32（`<= 512K`）一体化 FP8 E4M3 WMMA FlashAttention-2 无缝衔接。
  - **30 层 GDN WY 分块扫描（`gdn.hip`）**：因果 Conv1D + SiLU + L2 归一化、FP32 64-Token 分块对数衰减前缀、配对 `hk = hv % 16` 原地 $(I+L)^{-1}$ WY 分解（上三角 K 跳过减少 `37.5%` WMMA）、128-WG 跨块状态扫描及融合 RMSNorm-G + FWHT-128 输出量化。
  - **Hyper-Connections 与 Layer-0/1 PLE（`hc.hip`、`pd_ple_l1.hip`）**：无数据竞争的向量化 BF16->INT8 RMSNorm、融合 MoE Combine、高占用 2×-WG/WGP G128 HC Down/Up+FWHT、紧凑 Layer-0 Embedding 展开（TB5 H2D 流量降低 `3×`）以及 Layer-1 空洞短卷积 PLE 尾处理。
  - **248K 词表 LM-Head（`head.hip`）**：批处理 WMMA 与 GEMV Split-N Argmax 两阶段归约。
- **零外部依赖纯 Python `libamd_comgr` 编译器（[`compiler/wgp_compiler.py`](compiler/wgp_compiler.py)）**：纯 `ctypes` 绑定，自动检测 macOS / Linux 上的 `libamd_comgr` v2/v3 枚举布局，内置 ELF64 + AMDHSA `.rodata`/`.note` Msgpack 解析器与 SQLite ELF 缓存（`QUASAR_ELF_CACHE_DIR`）。
- **形式化验证的 LLVM `#204254` WMMA VGPR Bank 冲突消除器（[`compiler/fix_vgpr_banks.py`](compiler/fix_vgpr_banks.py)）**：零额外指令的活跃区间重着色 + 零信任 CFG 到达定值同构形式化验证器（7 个核心 WMMA 核函数实现 `all3_same: 11 -> 0`、`A==B: 39 -> 4`；实测 IU4 WMMA 峰值由 `652.7 -> 698.0 TOPS`，提升 `+7.0%`）。
- **5 重硬件安全门控离线 ISA 审计 CLI（[`scripts/audit_isa.py`](scripts/audit_isa.py)）**：`2 秒`内离线编译并验证全部 **61/61 核函数 PASS**（`vgpr <= 128`、`scratch == 0 B`、`wgp_mode == 1`、`global_inv == 0`、`lds <= 65,536 B`）。

---

## 实测硅片性能 — AMD Radeon AI PRO R9700 (`gfx1201`)

<p align="center">
  <img src="docs/assets/kernels_benchmarks.png" alt="Quasar-kernels RDNA4 静态 ISA 安全审计与实测吞吐" width="96%">
  <br>
  <sub>LLVM #204254 VGPR Bank 冲突消除（IU4 WMMA 峰值 +7.0%）、61 核静态 ISA 审计分布（最大 121 VGPR、0 scratch、0 global_inv）及 R9700 2K–512K 全 40 层 Prefill 曲线。</sub>
</p>

在 **AMD Radeon AI PRO R9700 32 GiB**（Thunderbolt-5 eGPU，0% 宿主机 GPU 接触）上实测的全 40 层单卡 Prefill 吞吐（30 层 GDN + 10 层 QSA + Layer-0/1 PLE + 248K Head）：

| 上下文长度 | R9700 全 40 层单卡吞吐 | 注意力执行模式 |
|---:|---:|---|
| **2K** (`2,048`) | **12,150 tok/s** | 精确稠密 FP8 E4M3 FlashAttention-2 |
| **4K** (`4,096`) | **12,101 tok/s** | 精确稠密 FP8 E4M3 FlashAttention-2 |
| **16K** (`16,384`) | **11,773 tok/s** | 原生 Lightning Indexer 精确 Top-32（`2,048` tok） |
| **64K** (`65,536`) | **11,818 tok/s** | 原生 Lightning Indexer 精确 Top-32（`2,048` tok） |
| **256K** (`262,144`) | **11,399 tok/s** | 原生 Lightning Indexer 精确 Top-32（`2,048` tok） |
| **512K** (`524,288`) | **10,868 tok/s** | 原生 Lightning Indexer 精确 Top-32（`8,192` 块） |

- **Thunderbolt-5 零拷贝 SDMA D2H 状态导出**：固定 **64 MiB DART** 区域内持续带宽 **`6.28 GB/s`**（30 层 GDN 递归状态 + 1 层 PLE 卷积历史共 `16.92 MiB` 单次 SDMA 突发导出；10 层 QSA FP8 KV 以 `<= 52 MiB` 突发流式导出）。
- **静态 ISA 安全审计结果**：**`61/61 PASS`**，最大 VGPR `121`（`<= 128`），最大 LDS `61,824 B`（`<= 65,536 B`），**`0 B`** Scratch 溢出，**`0`** 条 `global_inv`，**`100%`** `wgp_mode = 1`。

---

## 快速上手：零 ROCm / 零 GPU 离线 ISA 安全审计

仅需 Python 3.10+ 与 `libamd_comgr.dylib`（macOS）或 `libamd_comgr.so`（Linux）。

```bash
# 1. 指定 libamd_comgr 路径（若安装在 /opt/rocm/lib 或 macOS 标准路径则自动探测）
export COMGR_PATH=/path/to/libamd_comgr.dylib   # 或 /opt/rocm/lib/libamd_comgr.so

# 2. 快速审计 7 个代表性旗舰核函数（每模块 1 个，< 1.5 秒）
python3 scripts/audit_isa.py --quick

# 3. 完整离线审计全部 61 个 WGP 核函数 + LLVM #204254 形式化 Bankfix 验证（约 2 秒）
python3 scripts/audit_isa.py --workers 6

# 4. 按模块过滤并导出 JSON 审计报告
python3 scripts/audit_isa.py --module qsa --module pd_ple_l1 --json /tmp/quasar_isa_audit.json

# 5. 运行 LLVM #204254 VGPR Bank 冲突消除器形式化验证单元测试
python3 compiler/fix_vgpr_banks.py --self-test
```

### Python 离线编译 API 示例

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

### 环境变量与硬件稳定性指南

详见 [`.env.example`](.env.example) 与深度工程手册 [`docs/RDNA4_HARDWARE_SAFETY.md`](docs/RDNA4_HARDWARE_SAFETY.md)：
- `COMGR_PATH` / `COMGR_3_PATH`：`libamd_comgr.{dylib,so}` 路径（未设置时自动探测）。
- `QUASAR_ELF_CACHE_DIR`：SQLite ELF 缓存目录（默认 `/tmp/quasar_kernels_elf_cache.db`）。
- 完整记录 **64 MiB DART 优先分配铁律（DART FIRST RULE）** 与实卡运行的 **12 项强制 SMU / MMHUB / GFXOFF 稳定性环境变量**。

---

## 全部 61 个 WGP 核函数离线 ISA 审计清单（`gfx1201`, `-mno-cumode`）

以下数据由 `python3 scripts/audit_isa.py --workers 6`（`libamd_comgr 3.0`，总耗时 `1.89 s`）离线实测生成，**61/61 全部 PASS**：

| # | 模块 | 核函数名 | VGPR | SGPR | LDS (B) | Scratch | WGP | `global_inv` | Bankfix (`A==B`) |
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

## 目录结构

```text
quasar-kernels/
├── compiler/
│   ├── __init__.py                # 编译器与 ELF/ISA 公共 API 导出
│   ├── wgp_compiler.py            # 零依赖纯 Python ctypes libamd_comgr v2/v3 编译器 + ELF64/.note 解析器 + SQLite 缓存
│   └── fix_vgpr_banks.py          # LLVM #204254 WMMA VGPR Bank 冲突消除器与形式化 CFG 验证器
├── kernels/
│   ├── common.hiph                # gfx1201 WGP 公共类型、零 global_inv 屏障、WMMA/FWHT/XOR 置换辅助函数
│   ├── dense.hip                  # 6 个 Dense GEMM 核函数（W4A4、Asym-U4、单缓冲 W4A8、W8A8、共享专家、FP16）
│   ├── gdn.hip                    # 5 个 GDN 线性注意力 WY 分块扫描核函数
│   ├── hc.hip                     # 7 个 Hyper-Connections 核函数
│   ├── head.hip                   # 3 个 248K 词表 LM-Head 核函数
│   ├── moe.hip                    # 13 个 MoE 路由与分组 GEMM 核函数
│   ├── qsa.hip                    # 9 个 QSA FlashAttention-2 与 512K 原生 Lightning Indexer 核函数
│   └── pd_ple_l1.hip              # 18 个 V2.4 PD / PLE / FP8 Dense 128x256 / 1-Barrier MoE / 无竞争 HC 核函数
├── scripts/
│   └── audit_isa.py               # 独立 61 核离线静态 ISA 安全审计 CLI
├── docs/
│   └── RDNA4_HARDWARE_SAFETY.md   # RDNA4/gfx1201 微架构、DART 规则与稳定性工程手册
├── .env.example                   # 环境变量配置模板（COMGR_PATH、缓存与 12 项稳定性参数）
├── LICENSE                        # MIT 开源许可证
├── README.md                      # 英文文档
└── README_CN.md                   # 中文文档（本文件）
```

---

## 相关仓库

**Quasar-kernels** 是 **Quasar** 四仓库开源套件的核函数库：

- **[`quasar`](https://github.com/nfz/quasar)**：异构双卡 PD 分离大模型推理引擎（Apple M5 Metal 4.0 + AMD R9700 雷电 5 显卡坞、OpenAI `/v1` 服务、连续批处理、DFlash2 投机解码）。
- **[`quasar-egpu`](https://github.com/nfz/quasar-egpu)**：Apple Silicon 雷电 5 AMD eGPU 驱动覆盖层、局部软恢复、SMU v14 遥测与零拷贝 Metal DMA 桥接。
- **`quasar-kernels`** *(本仓库)*：独立零 ROCm 离线 WGP 模式 `gfx1201` HIP 核函数库、LLVM `#204254` Bank 冲突重着色器与 61 核静态 ISA 检查器。
- **[`quasar-theory`](https://github.com/nfz/quasar-theory)**：混合线性注意力 MoE 推理的 Lean 4 形式化证明（35 条定理，0 sorry）、数学下界分析与纯 CPU 可复现数值实验。

---

## 致谢与上游渊源

- **上游与生态：** 本仓库作为 [`quasar`](https://github.com/nfz/quasar) 的 AMD RDNA4（`gfx1201`）核函数库诞生；旗舰引擎 Quasar 基于 [Strata](https://github.com/Niko1221/Strata)（Niko1221 及贡献者，MIT）的 Qwen4 本地推理基础构建，并参考了 [Basalt](https://github.com/jesdga95/basalt)（Jesús Gulfo 及贡献者，MIT）的精度与质量门控方法；感谢 [tinygrad](https://github.com/tinygrad/tinygrad)（MIT）与 TinyGPU 提供零 ROCm 的用户态 PCIe/Thunderbolt AMD HCQ/SDMA 调度运行时，以及 LLVM / AMD `libamd_comgr` 提供离线 `gfx1201` HIP-to-ISA/ELF 编译工具链。

## 许可证

本项目基于 [MIT License](LICENSE) 开源。Copyright (c) 2026 Quasar Contributors.
