#!/usr/bin/env python3
"""Offline WGP-Mode (-mno-cumode) Static ISA Safety Auditor for all 61 Quasar-kernels Kernels.

Compiles every kernel directly via libamd_comgr (zero ROCm runtime, zero live GPU required)
and enforces the five hard RDNA4 / gfx1201 hardware safety invariants:
  1. vgpr       <= 128    (guarantees >= 12 waves/SIMD32 in 24-VGPR hardware granules)
  2. scratch    == 0      (zero private-segment register spills)
  3. wgp_mode   == 1      (Workgroup Processor mode: 128 KiB LDS/WGP, 4 SIMD32s/WG)
  4. global_inv == 0      (local-only workgroup fences: zero L1 cache invalidations per K-loop)
  5. lds        <= 65536  (<= 64 KiB per workgroup -> >= 2 WGs/WGP residency)

For the 7 WMMA compute kernels affected by LLVM #204254, runs compiler/fix_vgpr_banks.py
with full formal CFG reaching-definitions isomorphism verification (verify=True).

Usage:
  COMGR_PATH=/path/to/libamd_comgr.dylib python3 scripts/audit_isa.py
  COMGR_PATH=/path/to/libamd_comgr.dylib python3 scripts/audit_isa.py --quick
  python3 scripts/audit_isa.py --module qsa --module pd_ple_l1
  python3 scripts/audit_isa.py --list
"""
from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import json
import os
import pathlib
import re
import sys
import time
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
KERNELS_DIR = REPO_ROOT / "kernels"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@dataclasses.dataclass(frozen=True)
class KernelSpec:
    name: str
    module: str
    use_bankfix: bool
    lpt_weight: int
    quick: bool
    role: str


MODULE_FILES: dict[str, str] = {
    "hc": "hc.hip",
    "dense": "dense.hip",
    "moe": "moe.hip",
    "gdn": "gdn.hip",
    "qsa": "qsa.hip",
    "head": "head.hip",
    "pd_ple_l1": "pd_ple_l1.hip",
}

MODULE_ORDER: tuple[str, ...] = ("hc", "dense", "moe", "gdn", "qsa", "head", "pd_ple_l1")

# Complete 61-kernel Quasar-kernels inventory (43 modular V2.2/V2.3 + 18 V2.4 PD/PLE/FP8/1-Barrier MoE)
KERNEL_REGISTRY: tuple[KernelSpec, ...] = (
    # --- HC: Hyper-Connections (7 kernels) ---
    KernelSpec("hc_norm_bf16_i8_v22", "hc", False, 1, False, "BF16->INT8 RMSNorm for 4-stream HC"),
    KernelSpec("hc_moe_combine_norm_bf16_v22", "hc", False, 1, False, "Fused MoE combine + BF16 residual + next HC norm"),
    KernelSpec("hc_down_i8", "hc", False, 1, False, "INT8 HC down-projection"),
    KernelSpec("hc_down_act", "hc", False, 1, False, "HC down activation epilogue"),
    KernelSpec("hc_down_act_fused_v22", "hc", True, 70, True, "Single-pass WG640 fused HC down+SiLU (bankfix)"),
    KernelSpec("hc_up_fwht_quant_v22", "hc", False, 2, False, "HC up + FWHT-128 + quant"),
    KernelSpec("hc_up_fwht_quant_fast_v22", "hc", False, 2, False, "Coalesced BM=64 HC up + FWHT-128 + quant"),
    # --- Dense: Quantized & FP16 Dense GEMMs (6 kernels) ---
    KernelSpec("gemm_dense_w4a4_iu4_g128_v22", "dense", True, 200, False, "W4A4 IU4 G128 128x128 Dense GEMM (bankfix)"),
    KernelSpec("gemm_dense_w4a4_asym_g128_v22", "dense", True, 130, False, "Asymmetric U4 G128 Dense GEMM (bankfix)"),
    KernelSpec("gemm_dense_w4a8_dualiu4_g128_sb_v22", "dense", True, 90, True, "Single-buf 95-VGPR Dual-IU4 W4A8 Dense GEMM (bankfix)"),
    KernelSpec("gemm_w8a8_g128_f16", "dense", False, 2, False, "INT8 W8A8 G128 -> FP16 GEMM"),
    KernelSpec("shexp_swiglu_fwht_g128", "dense", False, 1, False, "Shared-expert SwiGLU + FWHT-128 + G128 quant"),
    KernelSpec("gemm_f16_f32", "dense", False, 1, False, "FP16 -> FP32 small-N GEMM (GDN BA / router)"),
    # --- MoE: Router & Grouped Expert GEMMs (13 kernels) ---
    KernelSpec("compute_moe_gu_wsum_v22", "moe", False, 1, False, "Asym-U4 MoE Gate/Up weight-sum prepass"),
    KernelSpec("moe_route_topk", "moe", False, 2, False, "Top-K MoE router softmax & expert histograms"),
    KernelSpec("moe_route_scatter", "moe", False, 1, False, "Token-expert pair scatter into grouped tiles"),
    KernelSpec("moe_route_prefix_v22", "moe", False, 1, False, "Parallel exclusive prefix sum over expert counts"),
    KernelSpec("moe_route_scatter_par_v22", "moe", False, 1, False, "Parallel token-expert scatter into BM tiles"),
    KernelSpec("moe_gu_bm32_w4a8", "moe", False, 3, False, "MoE Gate/Up BM=32 W4A8 Dual-UE4M3"),
    KernelSpec("moe_gu_bm32_w4a4", "moe", False, 3, False, "MoE Gate/Up BM=32 W4A4"),
    KernelSpec("moe_gu_bm64_w4a8", "moe", False, 3, False, "MoE Gate/Up BM=64 W4A8 temporal-MALL"),
    KernelSpec("moe_gu_bm64_w4a4_v22", "moe", True, 105, True, "MoE Gate/Up BM=64 W4A4 (bankfix)"),
    KernelSpec("moe_gu_bm64_w4a4_asym_v22", "moe", True, 75, False, "MoE Gate/Up BM=64 Asym-U4 (bankfix)"),
    KernelSpec("moe_dn_bm32", "moe", False, 2, False, "MoE Down BM=32 W4A8"),
    KernelSpec("moe_dn_bm64", "moe", False, 2, False, "MoE Down BM=64 W4A8"),
    KernelSpec("moe_dn_bm64_w4a4_v22", "moe", True, 65, False, "MoE Down BM=64 W4A4 (bankfix)"),
    # --- GDN: Gated DeltaNet Linear Attention (5 kernels) ---
    KernelSpec("gdn_conv_qk_v_v22", "gdn", False, 1, False, "Causal Conv1D(k=4) + SiLU + L2-norm Q/K + V"),
    KernelSpec("gdn_ba_chunk_prefix_v22", "gdn", False, 1, False, "Chunk-64 FP32 log-decay prefix & beta"),
    KernelSpec("gdn_chunk64_wy_paired_v22", "gdn", False, 5, True, "Paired hk=hv%16 in-place (I+L)^-1 WY factorizer"),
    KernelSpec("gdn_scan_h_v22", "gdn", False, 3, False, "128-WG cross-chunk recurrent state scan (FP32/Q8)"),
    KernelSpec("gdn_chunk_o_fwht_v22", "gdn", False, 3, False, "GDN chunk output + RMSNorm-G + FWHT-128 quant"),
    # --- QSA: FlashAttention-2 & 512K Native Lightning Indexer (9 kernels) ---
    KernelSpec("qsa_prep_prefill_v22", "qsa", False, 1, False, "QSA FP16 RMSNorm + NEOX RoPE-64 + KV store"),
    KernelSpec("qsa_flash_gqa8_v22", "qsa", False, 5, False, "QSA FlashAttention-2 FP16 GQA-8"),
    KernelSpec("qsa_prep_fp8_v22", "qsa", False, 1, False, "QSA OCP E4M3 FP8 prep & per-token scale"),
    KernelSpec("qsa_flash_gqa8_fp8_v22", "qsa", False, 4, False, "QSA FlashAttention-2 FP8 E4M3 WMMA GQA-8"),
    KernelSpec("qsa_prep_fp8_v23_dyn", "qsa", False, 1, False, "Dynamic-offset 512K FP8 QSA prep"),
    KernelSpec("qsa_idx_prep_fp8_v23", "qsa", False, 1, False, "Native Lightning Indexer FP8 Q/K prep"),
    KernelSpec("qsa_idx_score_blk64_v23", "qsa", False, 3, False, "Lightning Indexer Block-64 ReLU score matrix"),
    KernelSpec("qsa_idx_topk32_v23", "qsa", False, 2, True, "Exact Top-32 over 8,192 blocks (512K, 34.1 KiB LDS)"),
    KernelSpec("qsa_flash_gqa8_fp8_v23", "qsa", False, 5, False, "Unified Dense(<=8K) + Sparse Top-32(512K) FP8 FA2"),
    # --- Head: 248K Vocabulary LM-Head (3 kernels) ---
    KernelSpec("head_248k_gemv_stage1", "head", False, 1, False, "248K vocab GEMV Stage-1 split-N argmax"),
    KernelSpec("head_248k_wmma_stage1", "head", False, 2, True, "248K vocab batched WMMA Stage-1 argmax"),
    KernelSpec("head_248k_stage2", "head", False, 1, False, "248K vocab Stage-2 global reduction"),
    # --- PD / PLE / V2.4 FP8 Dense + 1-Barrier MoE + Race-Free G128 HC (18 kernels) ---
    KernelSpec("pd_embd_expand_bf16_v24", "pd_ple_l1", False, 1, False, "Layer-0 compact BF16 embedding -> 4-stream HC expand"),
    KernelSpec("pd_ple_i8_to_dualiu4_v24", "pd_ple_l1", False, 1, False, "Layer-1 PLE INT8 -> Dual-IU4 nibble splitter"),
    KernelSpec("pd_ple_i8_to_fp8_v24", "pd_ple_l1", False, 1, False, "Layer-1 PLE INT8 -> OCP E4M3 FP8 converter"),
    KernelSpec("pd_ple_gate_stats_v24", "pd_ple_l1", False, 1, False, "Layer-1 PLE gate + Conv-RMS statistics"),
    KernelSpec("pd_ple_short_conv_add_v24", "pd_ple_l1", False, 1, False, "Layer-1 PLE dilated Conv1D(k=4,d=3) + SiLU + add"),
    KernelSpec("pd_hc_down_act_g128_v24", "pd_ple_l1", False, 2, False, "G128-quantized HC down + SiLU + inject (BM=32)"),
    KernelSpec("pd_hc_down_act_g128_fast_v24", "pd_ple_l1", False, 2, False, "High-occupancy 2x-WG/WGP G128 HC down (BM=64)"),
    KernelSpec("pd_hc_up_fwht_quant_g128_v24", "pd_ple_l1", False, 2, False, "G128 HC up + mix + FWHT-128 + FP8/INT8 quant"),
    KernelSpec("pd_hc_norm_bf16_i8_v24", "pd_ple_l1", False, 1, False, "Race-free vectorized HC norm BF16 -> INT8"),
    KernelSpec("pd_hc_moe_combine_norm_bf16_v24", "pd_ple_l1", False, 1, False, "Race-free fused MoE combine + BF16 R + HC norm"),
    KernelSpec("dequant_w4_g128_to_fp8_row_v24", "pd_ple_l1", False, 1, False, "On-GPU W4+sW_g128 -> Pre-Scaled FP8 W + sW_row"),
    KernelSpec("gemm_dense_fp8_g128a_128x256_k64db_v24", "pd_ple_l1", False, 4, True, "Telescoping-Ratio G128-A x Pre-Scaled FP8 Dense 128x256"),
    KernelSpec("moe_gu_bm64_w4a8_v24", "pd_ple_l1", False, 3, False, "1-Barrier/k64 Temporal-MALL W4A8 MoE GU (BM=64)"),
    KernelSpec("moe_dn_bm64_v24", "pd_ple_l1", False, 2, False, "Temporal-MALL v4u W4A8 MoE Down (BM=64)"),
    KernelSpec("moe_gu_bm128_w4a8_v24", "pd_ple_l1", False, 4, False, "1-Barrier/k64 Double-Buf W4A8 MoE GU (BM=128)"),
    KernelSpec("moe_dn_bm128_v24", "pd_ple_l1", False, 3, False, "1-Barrier/k64 Double-Buf W4A8 MoE Down (BM=128)"),
    KernelSpec("gemm_w8a8_g128_128x256_k64db_v24", "pd_ple_l1", False, 3, False, "Double-Buf 128x256 k64db INT8 W8A8 G128 GEMM"),
    KernelSpec("gemm_f16_f32_128x64_v24", "pd_ple_l1", False, 2, False, "Double-Buf 128x64 k32db FP16->FP32 GEMM"),
)

assert len(KERNEL_REGISTRY) == 61, f"Expected 61 kernels, got {len(KERNEL_REGISTRY)}"
KERNEL_BY_NAME: dict[str, KernelSpec] = {k.name: k for k in KERNEL_REGISTRY}


def _strip_common_include(src: str) -> str:
    return re.sub(r'#include\s+"[^"]*common\.hiph"', "", src)


def _audit_one_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Compile and audit one kernel offline inside a worker process."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from compiler import wgp_compiler as wc
    from compiler.fix_vgpr_banks import compile_hip_wgp_bankfix

    name = task["kernel"]
    module = task["module"]
    use_bf = bool(task["use_bankfix"])
    arch = task["arch"]
    max_vgpr = int(task["max_vgpr"])
    max_lds = int(task["max_lds"])

    ksrc = f"#define KERN_{name} 1\n" + task["common_src"] + "\n" + task["module_src"]
    t0 = time.perf_counter()
    try:
        if use_bf:
            elf, st = compile_hip_wgp_bankfix(
                ksrc,
                arch=arch,
                wgp_mode=True,
                max_vgpr_cap=max_vgpr,
                verify=True,
            )
            asm_txt = st.get("patched_asm") or ""
            meta = wc.parse_elf_meta(elf)
            safety = wc.audit_isa_safety(meta, asm_txt, max_vgpr=max_vgpr, max_lds=max_lds, require_wgp=True)
            bf_verified = bool(st["verification"]["verified"])
            abi_match = bool(st["abi_exact_match"])
            violations = list(safety["violations"])
            if not bf_verified:
                violations.append("bankfix_verify=False")
            if not abi_match:
                violations.append("bankfix_abi_mismatch")
            return {
                "kernel": name,
                "module": module,
                "use_bankfix": True,
                "vgpr": meta["vgpr"],
                "sgpr": meta["sgpr"],
                "lds": meta["lds"],
                "scratch": meta["scratch"],
                "wgp_mode": meta["wgp_mode"],
                "wave": meta["wave"],
                "n_args": meta["n_args"],
                "kernarg_bytes": meta["kernarg_bytes"],
                "global_inv": safety["global_inv"],
                "wmma_ops": safety["wmma_ops"],
                "ab_before": int(st["before"]["ab_conflict"]),
                "ab_after": int(st["after"]["ab_conflict"]),
                "all3_before": int(st["before"]["all3_same"]),
                "all3_after": int(st["after"]["all3_same"]),
                "bankfix_verified": bf_verified and abi_match,
                "elf_bytes": len(elf),
                "compile_s": round(time.perf_counter() - t0, 3),
                "ok": len(violations) == 0,
                "violations": violations,
                "error": None,
            }
        else:
            elf, asm_txt, meta = wc.compile_hip_wgp(
                ksrc,
                arch=arch,
                wgp=True,
                want_asm=True,
                use_cache=False,
            )
            safety = wc.audit_isa_safety(meta, asm_txt or "", max_vgpr=max_vgpr, max_lds=max_lds, require_wgp=True)
            return {
                "kernel": name,
                "module": module,
                "use_bankfix": False,
                "vgpr": meta["vgpr"],
                "sgpr": meta["sgpr"],
                "lds": meta["lds"],
                "scratch": meta["scratch"],
                "wgp_mode": meta["wgp_mode"],
                "wave": meta["wave"],
                "n_args": meta["n_args"],
                "kernarg_bytes": meta["kernarg_bytes"],
                "global_inv": safety["global_inv"],
                "wmma_ops": safety["wmma_ops"],
                "ab_before": None,
                "ab_after": None,
                "all3_before": None,
                "all3_after": None,
                "bankfix_verified": None,
                "elf_bytes": len(elf),
                "compile_s": round(time.perf_counter() - t0, 3),
                "ok": safety["ok"],
                "violations": safety["violations"],
                "error": None,
            }
    except Exception as exc:
        return {
            "kernel": name,
            "module": module,
            "use_bankfix": use_bf,
            "vgpr": -1,
            "sgpr": -1,
            "lds": -1,
            "scratch": -1,
            "wgp_mode": -1,
            "wave": -1,
            "n_args": -1,
            "kernarg_bytes": -1,
            "global_inv": -1,
            "wmma_ops": 0,
            "ab_before": None,
            "ab_after": None,
            "all3_before": None,
            "all3_after": None,
            "bankfix_verified": False if use_bf else None,
            "elf_bytes": 0,
            "compile_s": round(time.perf_counter() - t0, 3),
            "ok": False,
            "violations": [str(exc)],
            "error": str(exc),
        }


def _select_specs(args: argparse.Namespace) -> list[KernelSpec]:
    if args.kernel:
        selected: list[KernelSpec] = []
        for name in args.kernel:
            if name not in KERNEL_BY_NAME:
                raise SystemExit(f"Unknown kernel: {name!r}. Run with --list to see all 61 kernels.")
            selected.append(KERNEL_BY_NAME[name])
        return selected
    specs = list(KERNEL_REGISTRY)
    if args.module:
        mods = set(args.module)
        unknown = mods - set(MODULE_FILES)
        if unknown:
            raise SystemExit(f"Unknown module(s): {sorted(unknown)}. Valid: {', '.join(MODULE_ORDER)}")
        specs = [s for s in specs if s.module in mods]
    if args.quick:
        specs = [s for s in specs if s.quick]
    return specs


def _print_list() -> None:
    print(f"Quasar-kernels Kernel Inventory ({len(KERNEL_REGISTRY)} WGP-mode kernels across {len(MODULE_ORDER)} modules):")
    print(f"{'#':>2}  {'Module':<10} {'Kernel':<40} {'BF':<3} {'Role'}")
    print("-" * 110)
    for idx, s in enumerate(KERNEL_REGISTRY, 1):
        bf = "yes" if s.use_bankfix else "-"
        print(f"{idx:>2}  {s.module:<10} {s.name:<40} {bf:<3} {s.role}")


def _print_table(results: list[dict[str, Any]], max_vgpr: int, max_lds: int) -> None:
    hdr = (
        f"{'#':>2}  {'Module':<9} {'Kernel':<40} {'VGPR':>4} {'SGPR':>4} "
        f"{'LDS(B)':>7} {'Scr':>3} {'WGP':>3} {'ginv':>4} {'Bankfix':<13} {'Time':>5} {'Status'}"
    )
    print(hdr)
    print("-" * len(hdr))
    for idx, r in enumerate(results, 1):
        if r["use_bankfix"] and r["ab_before"] is not None:
            bf_s = f"AB:{r['ab_before']}->{r['ab_after']}"
        elif r["use_bankfix"]:
            bf_s = "ERR"
        else:
            bf_s = "-"
        status = "PASS" if r["ok"] else f"FAIL ({'; '.join(r['violations'])})"
        print(
            f"{idx:>2}  {r['module']:<9} {r['kernel']:<40} {r['vgpr']:>4} {r['sgpr']:>4} "
            f"{r['lds']:>7} {r['scratch']:>3} {r['wgp_mode']:>3} {r['global_inv']:>4} "
            f"{bf_s:<13} {r['compile_s']:>5.2f} {status}"
        )


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Quasar-kernels Zero-ROCm Offline WGP-Mode Static ISA Safety Auditor (61 kernels)"
    )
    ap.add_argument("--quick", action="store_true", help="Audit 7 representative flagship kernels (1 per module)")
    ap.add_argument("--module", action="append", help=f"Filter by module ({', '.join(MODULE_ORDER)})")
    ap.add_argument("--kernel", action="append", help="Audit specific kernel name(s)")
    ap.add_argument("--arch", default="gfx1201", help="Target AMDGPU ISA (default: gfx1201)")
    ap.add_argument("--max-vgpr", type=int, default=128, help="Maximum allowed VGPRs (default: 128)")
    ap.add_argument("--max-lds", type=int, default=65536, help="Maximum allowed LDS bytes per WG (default: 65536)")
    ap.add_argument("--no-bankfix", action="store_true", help="Disable LLVM #204254 VGPR bank-conflict pass")
    ap.add_argument(
        "--workers",
        type=int,
        default=min(6, os.cpu_count() or 4),
        help="Parallel worker processes (default: min(6, cpu_count))",
    )
    ap.add_argument("--json", type=pathlib.Path, default=None, help="Optional path to write JSON audit report")
    ap.add_argument("--list", action="store_true", help="List all 61 registered kernels and exit")
    args = ap.parse_args()

    if args.list:
        _print_list()
        return 0

    from compiler.wgp_compiler import comgr_version

    maj, minv, lib_path = comgr_version()
    specs = _select_specs(args)
    common_src = (KERNELS_DIR / "common.hiph").read_text(encoding="utf-8")
    mod_srcs = {
        m: _strip_common_include((KERNELS_DIR / fname).read_text(encoding="utf-8"))
        for m, fname in MODULE_FILES.items()
    }

    workers = max(1, min(int(args.workers), len(specs)))
    print(
        f"Quasar-kernels Offline Static ISA Auditor | arch={args.arch} (-mno-cumode WGP) | "
        f"comgr={maj}.{minv} ({os.path.basename(lib_path)})"
    )
    print(
        f"Gates: vgpr <= {args.max_vgpr}, scratch == 0, wgp_mode == 1, global_inv == 0, "
        f"lds <= {args.max_lds} B | kernels={len(specs)} | workers={workers}\n"
    )

    # LPT scheduling: dispatch heaviest bankfix kernels first to minimize parallel makespan
    tasks_sorted = [
        {
            "kernel": s.name,
            "module": s.module,
            "use_bankfix": s.use_bankfix and (not args.no_bankfix),
            "arch": args.arch,
            "max_vgpr": args.max_vgpr,
            "max_lds": args.max_lds,
            "common_src": common_src,
            "module_src": mod_srcs[s.module],
        }
        for s in sorted(specs, key=lambda x: -x.lpt_weight)
    ]

    t_wall0 = time.perf_counter()
    by_name: dict[str, dict[str, Any]] = {}
    if workers == 1:
        for t in tasks_sorted:
            res = _audit_one_worker(t)
            by_name[res["kernel"]] = res
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            for res in ex.map(_audit_one_worker, tasks_sorted):
                by_name[res["kernel"]] = res
    wall_s = time.perf_counter() - t_wall0

    ordered_results = [by_name[s.name] for s in specs]
    _print_table(ordered_results, args.max_vgpr, args.max_lds)

    passed = sum(1 for r in ordered_results if r["ok"])
    failed = len(ordered_results) - passed
    ok_rows = [r for r in ordered_results if r["vgpr"] >= 0]
    max_v = max((r["vgpr"] for r in ok_rows), default=0)
    max_l = max((r["lds"] for r in ok_rows), default=0)
    tot_scr = sum(max(0, r["scratch"]) for r in ok_rows)
    tot_ginv = sum(max(0, r["global_inv"]) for r in ok_rows)
    bf_rows = [r for r in ordered_results if r["use_bankfix"] and r["ab_before"] is not None]
    ab_b = sum(r["ab_before"] for r in bf_rows)
    ab_a = sum(r["ab_after"] for r in bf_rows)
    all3_b = sum(r["all3_before"] for r in bf_rows)
    all3_a = sum(r["all3_after"] for r in bf_rows)

    print()
    print(
        f"SUMMARY: {passed}/{len(ordered_results)} PASS ({failed} FAIL) | "
        f"max_vgpr={max_v}/{args.max_vgpr} | max_lds={max_l}/{args.max_lds} B | "
        f"total_scratch={tot_scr} B | total_global_inv={tot_ginv} | wall={wall_s:.2f}s"
    )
    if bf_rows:
        print(
            f"BANKFIX: {len(bf_rows)} WMMA kernels formally verified | "
            f"A==B conflicts: {ab_b}->{ab_a} | all3_same conflicts: {all3_b}->{all3_a}"
        )

    if args.json is not None:
        payload = {
            "arch": args.arch,
            "comgr_version": f"{maj}.{minv}",
            "gates": {
                "max_vgpr": args.max_vgpr,
                "max_lds": args.max_lds,
                "scratch": 0,
                "wgp_mode": 1,
                "global_inv": 0,
            },
            "total": len(ordered_results),
            "passed": passed,
            "failed": failed,
            "max_vgpr": max_v,
            "max_lds": max_l,
            "total_scratch": tot_scr,
            "total_global_inv": tot_ginv,
            "wall_s": round(wall_s, 3),
            "kernels": ordered_results,
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote JSON report: {args.json}")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
