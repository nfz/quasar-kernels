#!/usr/bin/env python3
"""
fix_vgpr_banks.py — AMD RDNA4 (gfx1201) LLVM #204254 WMMA VGPR Bank-Conflict Eliminator
& WGP-Mode (-mno-cumode) Offline comgr Compiler Wrapper.

Zero GPU calls — 100% offline libamd_comgr HIP -> .s -> bank-recolored .s -> .o -> ELF!

What it fixes (LLVM Issue #204254 on gfx1201 / RDNA4):
  LLVM's greedy register allocator aligns 64-bit WMMA A/B fragments to EVEN VGPR banks ({0,2})
  and 256-bit C accumulators to bank 0, leaving odd banks ({1,3}) idle and causing up to
  42% all-3-same bank conflicts and 75%–100% A==B bank conflicts on v_wmma_* instructions.
  Meanwhile gfx1201 hardware legally accepts 1-VGPR-aligned odd tuples (e.g. v[87:90], v[109:112]).

How it works (0 inserted instructions, 100% dataflow-isomorphic live-range recoloring):
  1. Compiles HIP -> gfx1201 assembly (.s) via libamd_comgr with -mno-cumode (WGP mode,
     128 KiB LDS/WGP, +50% occupancy for 16-wave 32 KiB kernels!).
  2. Parses every AMDGPU instruction, CFG basic block, exec_lo mask region, VOPD dual-issue pair,
     multi-register VGPR tuple v[lo:hi], and WMMA early-clobber hazard.
  3. Builds exact per-lane def-use webs, interference graph, and rigid contiguous-tuple Super-Webs.
  4. Recolors WMMA A/B (and helper) Super-Webs so A%4 in {0,2}, B%4 in {1,3} (or vice versa),
     driving all3_same -> 0% and A==B -> 0% while minimizing A==C + B==C, preserving every VOPD
     dual-issue bank constraint, and staying within the original 24-VGPR hardware granule (<= 120,
     strictly <= 128 VGPRs) whenever possible.
  5. Runs a zero-trust FORMAL DATAFLOW-ISOMORPHISM VERIFIER proving exact reaching-definition set
     equality at EVERY instruction, EVERY operand, and EVERY sub-register lane across the CFG.
  6. Re-assembles patched .s -> .o -> ELF via comgr (ASSEMBLE_SOURCE_TO_RELOCATABLE ->
     LINK_RELOCATABLE_TO_EXECUTABLE) and verifies 0 errors, 0 scratch spill, VGPR <= 128,
     WGP mode == 1, and byte-exact HSA .note kernarg ABI preservation.

Drop-in Python API:
    from compiler.fix_vgpr_banks import compile_hip_wgp_bankfix
    elf, stats = compile_hip_wgp_bankfix(hip_src, arch="gfx1201")
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pathlib
import re
import sys
from collections import defaultdict
from typing import Optional

try:
    from .wgp_compiler import (
        assemble_asm_to_elf,
        compile_hip_to_asm,
        parse_elf_hsa_note,
    )
except ImportError:
    _THIS_DIR = str(pathlib.Path(__file__).resolve().parent)
    if _THIS_DIR not in sys.path:
        sys.path.insert(0, _THIS_DIR)
    from wgp_compiler import (  # type: ignore[no-redef]
        assemble_asm_to_elf,
        compile_hip_to_asm,
        parse_elf_hsa_note,
    )


# =============================================================================
# 1. AMDGPU gfx1201 Assembly IR Parser & Bank-Conflict Auditor
#    (ELF64 .note parser + offline comgr wrappers imported from wgp_compiler)
# =============================================================================
VGPR_TOK_RE = re.compile(r"(?<![\w.])(v\[(\d+):(\d+)\]|v(\d+))(?:\.([lh]))?(?!\w)")
LABEL_DEF_RE = re.compile(r"^([A-Za-z0-9_.$]+):")


@dataclasses.dataclass
class VgprRef:
    """Single VGPR or contiguous VGPR tuple reference in one instruction."""
    line_idx: int
    char_start: int
    char_end: int
    lo: int
    hi: int
    suffix: str         # "", "l", "h"
    is_def: bool
    is_use: bool
    is_tied_rmw: bool   # same operand is read-modify-write (e.g. v_fmac dst)
    op_half: int        # 0 for normal / VOPD-X, 1 for VOPD-Y
    arg_pos: int        # operand index in its half (0 = dst/first, 1 = src0, ...)
    wmma_role: str      # "", "D", "A", "B", "C"
    webs: list[int] = dataclasses.field(default_factory=list)

    @property
    def width(self) -> int:
        return self.hi - self.lo + 1


@dataclasses.dataclass
class ParsedInst:
    inst_idx: int
    line_idx: int
    code: str           # stripped of comments
    opcodes: list[str]  # len 1 normally, len 2 for VOPD ::
    refs: list[VgprRef]
    is_vopd: bool
    is_wmma: bool
    branch_target: Optional[str]
    is_uncond_branch: bool
    is_terminator: bool
    # Raw split operand metadata for VOPD checks
    vopd_ops: list[tuple[str, list[Optional[VgprRef]]]] = dataclasses.field(default_factory=list)


def _split_operands(rest: str) -> list[str]:
    """Split comma-separated AMDGPU operands while respecting [...] brackets."""
    out: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in rest:
        if ch == "[":
            depth += 1
            cur.append(ch)
        elif ch == "]":
            depth -= 1
            cur.append(ch)
        elif ch == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        s = "".join(cur).strip()
        if s:
            out.append(s)
    return out


def _classify_half_operands(opcode: str, full_half: str) -> tuple[bool, bool, bool, bool]:
    """Return (op0_is_def, op0_is_use, op0_is_tied_rmw, is_wmma) for one instruction half."""
    op = opcode.lower()

    # Pure stores: ALL VGPR operands are uses
    if (
        op.startswith(("global_store_", "flat_store_", "scratch_store_", "buffer_store_", "ds_store_", "ds_write_"))
        or op in ("global_inv", "global_wb", "global_wbinv")
    ):
        return (False, True, False, False)

    # Atomics: rtn / TH_ATOMIC_RETURN writes op0, else all uses
    if "_atomic_" in op:
        has_rtn = ("rtn" in op) or ("th_atomic_return" in full_half.lower()) or ("glc" in full_half.lower())
        return (has_rtn, True, False, False)

    # Compares & lane-read-to-SGPR: NO VGPR defs
    if op.startswith(("v_cmp_", "v_cmpx_", "v_readfirstlane", "v_readlane")):
        return (False, True, False, False)

    # Pure scalar instructions: never write VGPRs
    if op.startswith("s_"):
        return (False, True, False, False)

    # WMMA / SWMMAC
    if op.startswith(("v_wmma_", "v_swmmac_")):
        return (True, False, False, True)

    # Read-modify-write accumulators & single-lane writes
    if (
        op.startswith(("v_fmac_", "v_dual_fmac_", "v_mac_", "v_fmac_legacy_", "v_writelane"))
        or "acc_" in op
    ):
        return (True, True, True, False)

    # DPP with partial row/bank mask or missing bound_ctrl:1 can preserve old dst lanes
    if "_dpp" in op:
        rm = re.search(r"row_mask:0x([0-9a-fA-F]+)", full_half)
        bm = re.search(r"bank_mask:0x([0-9a-fA-F]+)", full_half)
        bc = "bound_ctrl:1" in full_half
        full_write = (rm is not None and rm.group(1).lower() == "f" and
                      bm is not None and bm.group(1).lower() == "f" and bc)
        return (True, not full_write, not full_write, False)

    # Loads (global/flat/scratch/buffer/ds_load/ds_read/ds_bpermute) & standard VALU (v_*)
    if op.startswith(("global_load_", "flat_load_", "scratch_load_", "buffer_load_", "ds_load_", "ds_read_", "ds_bpermute", "ds_permute", "ds_swizzle", "v_")):
        return (True, False, False, False)

    # Conservative fallback: unknown opcode with VGPRs -> treat op0 as RMW
    return (True, True, True, False)


def _find_kernel_bounds(lines: list[str]) -> tuple[str, int, int, int]:
    """Return (kernel_name, body_start_line, body_end_line, tidig_comp_cnt)."""
    kname = None
    body_start = -1
    body_end = -1
    for i, ln in enumerate(lines):
        m = re.match(r"^\s*\.type\s+([A-Za-z0-9_.$]+),@function", ln)
        if m:
            kname = m.group(1)
            for j in range(i + 1, len(lines)):
                if re.match(rf"^{re.escape(kname)}:", lines[j]):
                    body_start = j + 1
                    break
            break
    if kname is None or body_start < 0:
        raise ValueError("Could not locate AMDGPU kernel function in assembly")

    for j in range(body_start, len(lines)):
        s = lines[j].strip()
        if s.startswith(f".Lfunc_end") or s.startswith(".section") or s.startswith(f".size\t{kname}") or s.startswith(f".size {kname}"):
            body_end = j
            break
    if body_end < 0:
        body_end = len(lines)

    # Check live-in system VGPR workitem IDs (0 -> v0, 1 -> v0..v1, 2 -> v0..v2)
    full_txt = "\n".join(lines)
    m_tid = re.search(r"\.amdhsa_system_vgpr_workitem_id\s+(\d+)", full_txt)
    tidig = int(m_tid.group(1)) if m_tid else 0
    return kname, body_start, body_end, tidig


def parse_kernel_asm(asm_txt: str):
    """Parse gfx1201 assembly into instructions, labels, CFG, and VgprRef spans."""
    lines = asm_txt.splitlines()
    kname, body_start, body_end, tidig = _find_kernel_bounds(lines)

    insts: list[ParsedInst] = []
    label_to_inst: dict[str, int] = {}

    for li in range(body_start, body_end):
        raw = lines[li]
        code_part = raw.split(";", 1)[0]
        s = code_part.strip()
        if not s:
            continue
        if s.startswith("."):
            # Label like .LBB0_1: vs directive like .p2align
            ml = LABEL_DEF_RE.match(s)
            if ml:
                label_to_inst[ml.group(1)] = len(insts)
            continue
        ml = LABEL_DEF_RE.match(s)
        if ml:
            label_to_inst[ml.group(1)] = len(insts)
            continue

        # Parse instruction (possibly VOPD with '::')
        is_vopd = "::" in code_part
        # Find exact column offsets for each half in raw line
        if is_vopd:
            sep_idx = code_part.index("::")
            half_spans = [(0, sep_idx), (sep_idx + 2, len(code_part))]
        else:
            half_spans = [(0, len(code_part))]

        opcodes: list[str] = []
        refs: list[VgprRef] = []
        vopd_ops: list[tuple[str, list[Optional[VgprRef]]]] = []
        is_wmma = False

        for h_idx, (hs, he) in enumerate(half_spans):
            h_str = code_part[hs:he]
            m_op = re.match(r"^(\s*)(\S+)(.*)$", h_str)
            if not m_op:
                continue
            lead_ws, op, rest = m_op.group(1), m_op.group(2), m_op.group(3)
            opcodes.append(op)
            op0_def, op0_use, op0_rmw, half_wmma = _classify_half_operands(op, h_str)
            if half_wmma:
                is_wmma = True

            # Compute exact spans of each comma-separated operand within h_str
            rest_base = hs + len(lead_ws) + len(op)
            # Split rest with offsets
            arg_spans: list[tuple[int, int, str]] = []
            cur_start = 0
            depth = 0
            for idx, ch in enumerate(rest):
                if ch == "[":
                    depth += 1
                elif ch == "]":
                    depth -= 1
                elif ch == "," and depth == 0:
                    arg_spans.append((rest_base + cur_start, rest_base + idx, rest[cur_start:idx]))
                    cur_start = idx + 1
            if cur_start < len(rest):
                arg_spans.append((rest_base + cur_start, rest_base + len(rest), rest[cur_start:]))

            half_arg_refs: list[Optional[VgprRef]] = []
            for a_idx, (a_s, _a_e, a_txt) in enumerate(arg_spans):
                # Strip trailing modifiers from last operand if space-separated (e.g. "off offset:512", "neg_lo:[1,1,0]")
                m_v = VGPR_TOK_RE.search(a_txt)
                if not m_v:
                    half_arg_refs.append(None)
                    continue
                # Check if VGPR token is inside a modifier word (shouldn't happen due to regex)
                tok_start = a_s + m_v.start(1)
                tok_end = a_s + m_v.end(1)
                if m_v.group(2) is not None:
                    lo, hi = int(m_v.group(2)), int(m_v.group(3))
                else:
                    lo = hi = int(m_v.group(4))
                suf = m_v.group(5) or ""

                if a_idx == 0:
                    is_def = op0_def
                    is_use = op0_use
                    is_rmw = op0_rmw
                    # 16-bit half sub-register write (.h or .l) preserves other half!
                    if is_def and suf in ("l", "h"):
                        is_use = True
                        is_rmw = True
                else:
                    is_def = False
                    is_use = True
                    is_rmw = False

                wmma_role = ""
                if half_wmma:
                    wmma_role = {0: "D", 1: "A", 2: "B", 3: "C"}.get(a_idx, "")

                ref = VgprRef(
                    line_idx=li,
                    char_start=tok_start,
                    char_end=tok_end,
                    lo=lo,
                    hi=hi,
                    suffix=suf,
                    is_def=is_def,
                    is_use=is_use,
                    is_tied_rmw=is_rmw,
                    op_half=h_idx,
                    arg_pos=a_idx,
                    wmma_role=wmma_role,
                )
                refs.append(ref)
                half_arg_refs.append(ref)

            if is_vopd:
                vopd_ops.append((op.lower(), half_arg_refs))

        # Branch / CFG info
        first_op = opcodes[0].lower() if opcodes else ""
        branch_target = None
        is_uncond_branch = False
        is_terminator = False
        if first_op == "s_branch":
            parts = s.split()
            branch_target = parts[1] if len(parts) > 1 else None
            is_uncond_branch = True
            is_terminator = True
        elif first_op.startswith("s_cbranch_"):
            parts = s.split()
            branch_target = parts[1] if len(parts) > 1 else None
        elif first_op in ("s_endpgm", "s_setpc_b64"):
            is_terminator = True

        insts.append(
            ParsedInst(
                inst_idx=len(insts),
                line_idx=li,
                code=s,
                opcodes=opcodes,
                refs=refs,
                is_vopd=is_vopd,
                is_wmma=is_wmma,
                branch_target=branch_target,
                is_uncond_branch=is_uncond_branch,
                is_terminator=is_terminator,
                vopd_ops=vopd_ops,
            )
        )

    # Build CFG successors & predecessors on instruction level
    n = len(insts)
    succs: list[list[int]] = [[] for _ in range(n)]
    preds: list[list[int]] = [[] for _ in range(n)]
    for i, ins in enumerate(insts):
        if ins.branch_target is not None and ins.branch_target in label_to_inst:
            tgt = label_to_inst[ins.branch_target]
            if tgt < n:
                succs[i].append(tgt)
        if not ins.is_terminator and i + 1 < n:
            succs[i].append(i + 1)
    for i in range(n):
        for s_idx in succs[i]:
            preds[s_idx].append(i)

    # Entry ABI live-in VGPRs
    live_in_abi = list(range(tidig + 1))  # 0 -> [0], 1 -> [0,1], 2 -> [0,1,2]
    m_nv = re.search(r"\.amdhsa_next_free_vgpr\s+(\d+)", asm_txt)
    orig_vgprs = int(m_nv.group(1)) if m_nv else (max((r.hi for ins in insts for r in ins.refs), default=-1) + 1)

    return {
        "kname": kname,
        "lines": lines,
        "body_start": body_start,
        "body_end": body_end,
        "tidig": tidig,
        "live_in_abi": live_in_abi,
        "orig_vgprs": orig_vgprs,
        "insts": insts,
        "label_to_inst": label_to_inst,
        "succs": succs,
        "preds": preds,
    }


def audit_wmma_banks(asm_txt: str) -> dict:
    """Count all WMMA/SWMMAC VGPR bank conflicts on gfx1201 (4 banks: reg % 4)."""
    wmma_re = re.compile(
        r"\b(v_(?:wmma|swmmac)_\S+)\s+v\[(\d+):(\d+)\],\s*v\[(\d+):(\d+)\],\s*v\[(\d+):(\d+)\],\s*(v\[(\d+):(\d+)\]|0)"
    )
    total = 0
    nonzero_c = 0
    all3 = 0
    ab = 0
    bc = 0
    ac = 0
    any_conflict = 0
    details = []
    for m in wmma_re.finditer(asm_txt):
        total += 1
        op = m.group(1)
        d_lo, a_lo, b_lo = int(m.group(2)), int(m.group(4)), int(m.group(6))
        c_lo = int(m.group(9)) if m.group(9) is not None else None
        ba, bb = a_lo % 4, b_lo % 4
        bc_b = (c_lo % 4) if c_lo is not None else None
        c_ab = (ba == bb)
        c_bc = (bc_b is not None and bb == bc_b)
        c_ac = (bc_b is not None and ba == bc_b)
        c_all3 = (bc_b is not None and ba == bb == bc_b)
        if bc_b is not None:
            nonzero_c += 1
        if c_ab:
            ab += 1
        if c_bc:
            bc += 1
        if c_ac:
            ac += 1
        if c_all3:
            all3 += 1
        if c_ab or c_bc or c_ac:
            any_conflict += 1
        details.append((op, d_lo, a_lo, b_lo, c_lo, ba, bb, bc_b))
    return {
        "wmma_total": total,
        "wmma_nonzero_c": nonzero_c,
        "all3_same": all3,
        "all3_pct": round(100.0 * all3 / nonzero_c, 2) if nonzero_c else 0.0,
        "ab_conflict": ab,
        "ab_pct": round(100.0 * ab / total, 2) if total else 0.0,
        "bc_conflict": bc,
        "ac_conflict": ac,
        "any_conflict": any_conflict,
    }


# =============================================================================
# 3. Sound exec_lo Mask Dataflow & Exact Reaching Definitions
# =============================================================================
def _compute_exec_masked(parsed: dict) -> list[bool]:
    """Conservative forward dataflow marking instructions where exec_lo may be partial."""
    insts: list[ParsedInst] = parsed["insts"]
    succs: list[list[int]] = parsed["succs"]
    preds: list[list[int]] = parsed["preds"]
    n = len(insts)
    if n == 0:
        return []

    # State is Optional[tuple[frozenset[str], tuple[tuple[str, str], ...]]]:
    #   (active_saves, comp_pairs)
    #   where active_saves == frozenset() means guaranteed FULL unmasked exec_lo!
    #   comp_pairs maps sComp -> sOrig for LLVM's exact if/else lowering:
    #     1. s_and_saveexec_b32 sA, cond       -> active_saves += {sA}
    #     2. s_xor_b32 sComp, exec_lo, sA      -> comp_pairs[sComp] = sA
    #     3. s_or_saveexec_b32 sThen, sComp    -> exec_lo restored to sA! active_saves -= {sA}
    #     4. s_xor_b32 exec_lo, exec_lo, sThen -> active_saves += {sThen}
    #     5. s_or_b32 exec_lo, exec_lo, sThen  -> active_saves -= {sThen}
    #   None => unknown / maybe masked (lattice TOP)
    UNVISITED = object()
    in_state: list = [UNVISITED] * n
    out_state: list = [UNVISITED] * n
    INIT_STATE = (frozenset(), ())
    in_state[0] = INIT_STATE

    def _join(a, b):
        if a is UNVISITED:
            return b
        if b is UNVISITED:
            return a
        if a is None or b is None:
            return None
        sa, ca = a
        sb, cb = b
        if sa == sb:
            # Keep only comp_pairs common to both paths
            common_c = tuple(sorted(set(ca) & set(cb)))
            return (sa, common_c)
        return None  # differing active save sets -> conservative TOP

    def _step(st, ins: ParsedInst):
        if st is UNVISITED or st is None:
            return st
        saves, comps_t = st
        comps = dict(comps_t)
        code = ins.code
        op = ins.opcodes[0].lower() if ins.opcodes else ""

        # Track s_and_saveexec_b32 / s_and_not1_saveexec_b32
        if op in ("s_and_saveexec_b32", "s_and_not1_saveexec_b32", "s_xor_saveexec_b32"):
            m = re.match(r"^\S+\s+(s\d+),", code)
            if not m:
                return None
            sdst = m.group(1)
            comps.pop(sdst, None)
            return (saves | {sdst}, tuple(sorted(comps.items())))

        # Track s_or_saveexec_b32 sThen, sComp (exact if/else join!)
        if op == "s_or_saveexec_b32":
            m = re.match(r"^s_or_saveexec_b32\s+(s\d+),\s*(s\d+)", code)
            if not m:
                return None
            s_then, s_comp = m.group(1), m.group(2)
            comps.pop(s_then, None)
            if s_comp in comps and comps[s_comp] in saves:
                s_orig = comps[s_comp]
                new_saves = saves - {s_orig}
                comps.pop(s_comp, None)
                return (new_saves, tuple(sorted(comps.items())))
            return (saves | {s_then}, tuple(sorted(comps.items())))

        # Track s_xor_b32 sComp, exec_lo, sOrig (or sOrig, exec_lo)
        if op == "s_xor_b32":
            m_comp = re.match(r"^s_xor_b32\s+(s\d+),\s*(?:exec_lo,\s*(s\d+)|(s\d+),\s*exec_lo)", code)
            if m_comp:
                s_comp = m_comp.group(1)
                s_orig = m_comp.group(2) or m_comp.group(3)
                if s_orig in saves:
                    comps[s_comp] = s_orig
                else:
                    comps.pop(s_comp, None)
                return (saves, tuple(sorted(comps.items())))
            m_flip = re.match(r"^s_xor_b32\s+exec_lo,\s*(?:exec_lo,\s*(s\d+)|(s\d+),\s*exec_lo)", code)
            if m_flip:
                s_then = m_flip.group(1) or m_flip.group(2)
                # Flipping exec_lo ^= s_then enters the else-mask saved by s_then!
                return (saves | {s_then}, tuple(sorted(comps.items())))

        # Track s_mov_b32 sSave, exec_lo followed by v_cmpx_*
        if op == "s_mov_b32":
            m_save = re.match(r"^s_mov_b32\s+(s\d+),\s*exec_lo\b", code)
            if m_save:
                comps["__last_exec_copy__"] = m_save.group(1)
                return (saves, tuple(sorted(comps.items())))
            m_rest = re.match(r"^s_mov_b32\s+exec_lo,\s*(s\d+)", code)
            if m_rest:
                sk = m_rest.group(1)
                if sk in saves:
                    return (saves - {sk}, tuple(sorted(comps.items())))
                if "__cmpx__" in saves:
                    return (saves - {"__cmpx__"}, tuple(sorted(comps.items())))
                return None

        if op.startswith("v_cmpx_"):
            sk = comps.pop("__last_exec_copy__", "__cmpx__")
            return (saves | {sk}, tuple(sorted(comps.items())))

        if op == "s_or_b32":
            m_rest = re.match(r"^s_or_b32\s+exec_lo,\s*(?:exec_lo,\s*(s\d+)|(s\d+),\s*exec_lo)", code)
            if m_rest:
                sk = m_rest.group(1) or m_rest.group(2)
                if sk in saves:
                    return (saves - {sk}, tuple(sorted(comps.items())))
                if "__cmpx__" in saves:
                    return (saves - {"__cmpx__"}, tuple(sorted(comps.items())))
                return (saves, tuple(sorted(comps.items())))

        if re.search(r"\bexec_lo\b", code):
            m_dst = re.match(r"^\S+\s+([^,]+)", code)
            if m_dst and "exec_lo" in m_dst.group(1):
                return None
        return (saves, tuple(sorted(comps.items())))

    work = [0]
    in_q = {0}
    while work:
        i = work.pop()
        in_q.discard(i)
        st_in = INIT_STATE if i == 0 else UNVISITED
        for p in preds[i]:
            st_in = _join(st_in, out_state[p])
        if st_in is UNVISITED:
            continue
        st_out = _step(st_in, insts[i])
        if st_in != in_state[i] or st_out != out_state[i]:
            in_state[i] = st_in
            out_state[i] = st_out
            for s_idx in succs[i]:
                if s_idx not in in_q:
                    work.append(s_idx)
                    in_q.add(s_idx)

    # Instruction i is maybe_masked if exec is not guaranteed full (saves == frozenset())
    return [(in_state[i] is None or in_state[i] is UNVISITED or len(in_state[i][0]) > 0) for i in range(n)]


def compute_reaching_defs(parsed: dict, maybe_masked: list[bool]):
    """Exact reaching definitions per physical VGPR: def_id = (inst_idx, ref_idx, lane_off).

    Entry ABI live-ins have def_id = (-1, reg_num, 0).
    Returns reach_in[i][reg] -> frozenset of def_ids reaching instruction i.
    """
    insts: list[ParsedInst] = parsed["insts"]
    succs: list[list[int]] = parsed["succs"]
    preds: list[list[int]] = parsed["preds"]
    n = len(insts)

    # Precompute per-instruction def map: reg -> set of def_ids, and whether reg is killed
    inst_defs: list[dict[int, set[tuple[int, int, int]]]] = [defaultdict(set) for _ in range(n)]
    inst_kills: list[set[int]] = [set() for _ in range(n)]
    for i, ins in enumerate(insts):
        masked = maybe_masked[i]
        for r_idx, ref in enumerate(ins.refs):
            if ref.is_def:
                for off in range(ref.width):
                    reg = ref.lo + off
                    inst_defs[i][reg].add((i, r_idx, off))
                    # A def kills prior defs ONLY if unmasked AND full 32-bit write
                    if not masked and ref.suffix == "":
                        inst_kills[i].add(reg)

    # Forward dataflow over bit-sets / dicts of frozensets
    entry_state: dict[int, frozenset[tuple[int, int, int]]] = {
        r: frozenset([(-1, r, 0)]) for r in parsed["live_in_abi"]
    }
    reach_in: list[dict[int, frozenset[tuple[int, int, int]]]] = [{} for _ in range(n)]
    reach_out: list[dict[int, frozenset[tuple[int, int, int]]]] = [{} for _ in range(n)]
    visited = [False] * n

    work = [0]
    in_q = {0}
    while work:
        i = work.pop()
        in_q.discard(i)

        # Join predecessors
        merged: dict[int, set[tuple[int, int, int]]] = defaultdict(set)
        if i == 0:
            for r, ds in entry_state.items():
                merged[r].update(ds)
        for p in preds[i]:
            if not visited[p]:
                continue
            for r, ds in reach_out[p].items():
                merged[r].update(ds)
        new_in = {r: frozenset(ds) for r, ds in merged.items() if ds}

        # Apply transfer
        new_out = dict(new_in)
        for r in inst_kills[i]:
            new_out.pop(r, None)
        for r, dset in inst_defs[i].items():
            prev = new_out.get(r, frozenset())
            new_out[r] = prev | frozenset(dset)

        if (not visited[i]) or new_in != reach_in[i] or new_out != reach_out[i]:
            visited[i] = True
            reach_in[i] = new_in
            reach_out[i] = new_out
            for s_idx in succs[i]:
                if s_idx not in in_q:
                    work.append(s_idx)
                    in_q.add(s_idx)

    return reach_in, reach_out, inst_defs


# =============================================================================
# 4. Formal Dataflow-Isomorphism Equivalence Verifier (Zero-Trust!)
# =============================================================================
def verify_semantic_equivalence(asm_orig: str, asm_patched: str) -> dict:
    """Formally prove that asm_patched is 100% dataflow-isomorphic to asm_orig.

    Checks:
      1. Identical instruction count, opcodes, CFG, non-VGPR tokens (zero inserted/reordered ops).
      2. Identical ABI live-in VGPRs (v0, etc.).
      3. Contiguous tuple widths preserved & all VGPRs < new_num_vgpr <= 128.
      4. Hardware WMMA non-overlap hazard: vdst disjoint from srcA/srcB; vdst == srcC or disjoint.
      5. Hardware VOPD bank rules: dstX%2 != dstY%2, src0X%4 != src0Y%4, src1X%4 != src1Y%4.
      6. Exact Reaching-Definitions Isomorphism: at EVERY instruction i, EVERY VGPR use ref u,
         and EVERY sub-register lane t, the exact set of producer (def_inst, def_ref, def_lane)
         reaching (i, u, t) is IDENTICAL between asm_orig and asm_patched!
    """
    p0 = parse_kernel_asm(asm_orig)
    p1 = parse_kernel_asm(asm_patched)
    i0, i1 = p0["insts"], p1["insts"]
    assert len(i0) == len(i1), f"Instruction count mismatch: {len(i0)} vs {len(i1)}"
    assert p0["kname"] == p1["kname"], "Kernel name mismatch"
    assert p0["live_in_abi"] == p1["live_in_abi"], "ABI live-in mismatch"
    assert p0["succs"] == p1["succs"], "CFG mismatch"
    assert p1["orig_vgprs"] <= 128, f"VGPR count {p1['orig_vgprs']} exceeds 128 red line!"

    def _strip_vgpr_nums(line_code: str) -> str:
        return VGPR_TOK_RE.sub(lambda m: "v[X:Y]" if m.group(2) is not None else "vX", line_code)

    max_reg_used = -1
    wmma_checked = 0
    vopd_checked = 0

    for idx, (a, b) in enumerate(zip(i0, i1)):
        assert a.opcodes == b.opcodes, f"Opcode mismatch at inst {idx}: {a.opcodes} vs {b.opcodes}"
        assert _strip_vgpr_nums(a.code) == _strip_vgpr_nums(b.code), (
            f"Non-VGPR token changed at inst {idx}:\n  ORIG: {a.code}\n  NEW : {b.code}"
        )
        assert len(a.refs) == len(b.refs), f"Ref count mismatch at inst {idx}"
        for ra, rb in zip(a.refs, b.refs):
            assert ra.width == rb.width, f"Tuple width changed at inst {idx}"
            assert ra.is_def == rb.is_def and ra.is_use == rb.is_use
            assert rb.lo >= 0 and rb.hi < p1["orig_vgprs"], (
                f"VGPR v[{rb.lo}:{rb.hi}] out of declared .amdhsa_next_free_vgpr={p1['orig_vgprs']} at inst {idx}"
            )
            if rb.hi > max_reg_used:
                max_reg_used = rb.hi

        # Hardware WMMA operand non-overlap hazard check
        if b.is_wmma:
            wmma_checked += 1
            by_role = {r.wmma_role: r for r in b.refs if r.wmma_role}
            rd, ra, rb_op, rc = by_role.get("D"), by_role.get("A"), by_role.get("B"), by_role.get("C")
            assert rd is not None and ra is not None and rb_op is not None
            d_set = set(range(rd.lo, rd.hi + 1))
            a_set = set(range(ra.lo, ra.hi + 1))
            b_set = set(range(rb_op.lo, rb_op.hi + 1))
            assert d_set.isdisjoint(a_set), f"WMMA hazard: dst overlaps srcA at inst {idx}: {b.code}"
            assert d_set.isdisjoint(b_set), f"WMMA hazard: dst overlaps srcB at inst {idx}: {b.code}"
            if rc is not None:
                c_set = set(range(rc.lo, rc.hi + 1))
                assert (d_set == c_set) or d_set.isdisjoint(c_set), (
                    f"WMMA hazard: dst partially overlaps srcC at inst {idx}: {b.code}"
                )

        # Hardware VOPD bank constraint check
        if b.is_vopd:
            vopd_checked += 1
            assert len(b.vopd_ops) == 2
            (op_x, args_x), (op_y, args_y) = b.vopd_ops
            dx = args_x[0] if len(args_x) > 0 else None
            dy = args_y[0] if len(args_y) > 0 else None
            assert dx is not None and dy is not None
            assert (dx.lo % 2) != (dy.lo % 2), f"VOPD dst parity violation at inst {idx}: {b.code}"
            s0x = args_x[1] if len(args_x) > 1 else None
            s0y = args_y[1] if len(args_y) > 1 else None
            both_mov = (op_x == "v_dual_mov_b32" and op_y == "v_dual_mov_b32")
            if (not both_mov) and s0x is not None and s0y is not None:
                assert (s0x.lo % 4) != (s0y.lo % 4), f"VOPD src0 bank violation at inst {idx}: {b.code}"
            s1x = args_x[2] if len(args_x) > 2 else None
            s1y = args_y[2] if len(args_y) > 2 else None
            if s1x is not None and s1y is not None:
                assert (s1x.lo % 4) != (s1y.lo % 4), f"VOPD src1 bank violation at inst {idx}: {b.code}"

    # Independent Reaching-Definitions Isomorphism Proof!
    m0 = _compute_exec_masked(p0)
    m1 = _compute_exec_masked(p1)
    assert m0 == m1, "exec_lo mask dataflow diverged"
    rin0, _, _ = compute_reaching_defs(p0, m0)
    rin1, _, _ = compute_reaching_defs(p1, m1)

    total_use_lanes_verified = 0
    for idx, (a, b) in enumerate(zip(i0, i1)):
        for r_idx, (ra, rb) in enumerate(zip(a.refs, b.refs)):
            # Check explicit uses AND implicit masked-write lane preservation!
            check_use = ra.is_use or (m0[idx] and ra.is_def)
            if not check_use:
                continue
            for off in range(ra.width):
                reg0 = ra.lo + off
                reg1 = rb.lo + off
                ds0 = rin0[idx].get(reg0, frozenset())
                ds1 = rin1[idx].get(reg1, frozenset())
                if ds0 != ds1:
                    raise AssertionError(
                        f"DATAFLOW MISMATCH at inst {idx} ref {r_idx} lane {off}:\n"
                        f"  ORIG ({a.code}): v{reg0} reached by {sorted(ds0)}\n"
                        f"  NEW  ({b.code}): v{reg1} reached by {sorted(ds1)}"
                    )
                total_use_lanes_verified += 1

    return {
        "verified": True,
        "insts_verified": len(i0),
        "use_lanes_verified": total_use_lanes_verified,
        "wmma_hazards_checked": wmma_checked,
        "vopd_constraints_checked": vopd_checked,
        "max_vgpr_used": max_reg_used,
        "declared_vgprs": p1["orig_vgprs"],
    }


# =============================================================================
# 5. Live-Range Web + Rigid Super-Web Graph & Bank-Conflict Eliminator
# =============================================================================
class _UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def _build_webs_and_superwebs(parsed: dict):
    """Build exact per-lane def-use Webs, per-Web liveness/interference, and Rigid Super-Webs."""
    insts: list[ParsedInst] = parsed["insts"]
    succs: list[list[int]] = parsed["succs"]
    preds: list[list[int]] = parsed["preds"]
    n = len(insts)
    maybe_masked = _compute_exec_masked(parsed)
    reach_in, _, inst_defs = compute_reaching_defs(parsed, maybe_masked)

    # 1. Assign unique node IDs to every def_id = (inst_idx, ref_idx, lane_off)
    def_id_to_node: dict[tuple[int, int, int], int] = {}
    node_orig_reg: list[int] = []
    node_is_abi: list[bool] = []

    def _get_node(did: tuple[int, int, int], reg: int, is_abi: bool = False) -> int:
        nid = def_id_to_node.get(did)
        if nid is None:
            nid = len(node_orig_reg)
            def_id_to_node[did] = nid
            node_orig_reg.append(reg)
            node_is_abi.append(is_abi)
        return nid

    for r in parsed["live_in_abi"]:
        _get_node((-1, r, 0), r, is_abi=True)
    for i, ins in enumerate(insts):
        for r_idx, ref in enumerate(ins.refs):
            if ref.is_def:
                for off in range(ref.width):
                    _get_node((i, r_idx, off), ref.lo + off, is_abi=False)

    # Also handle any undef use (e.g. compiler implicit-def) by creating a synthetic def node
    for i, ins in enumerate(insts):
        for r_idx, ref in enumerate(ins.refs):
            if ref.is_use:
                for off in range(ref.width):
                    reg = ref.lo + off
                    if not reach_in[i].get(reg):
                        _get_node((-2 - i, r_idx, off), reg, is_abi=False)

    uf = _UnionFind(len(node_orig_reg))

    # Union all reaching defs for every use, AND tie RMW / masked-def / WMMA D==C!
    for i, ins in enumerate(insts):
        masked = maybe_masked[i]
        # Map WMMA D == C
        wmma_dc_tie = False
        if ins.is_wmma:
            by_r = {r.wmma_role: r for r in ins.refs if r.wmma_role}
            if "D" in by_r and "C" in by_r and by_r["D"].lo == by_r["C"].lo and by_r["D"].hi == by_r["C"].hi:
                wmma_dc_tie = True

        for r_idx, ref in enumerate(ins.refs):
            if ref.is_use:
                for off in range(ref.width):
                    reg = ref.lo + off
                    rdefs = list(reach_in[i].get(reg, ()))
                    if len(rdefs) >= 2:
                        n0 = def_id_to_node[rdefs[0]]
                        for d in rdefs[1:]:
                            uf.union(n0, def_id_to_node[d])
            if ref.is_def:
                tie_prev = ref.is_tied_rmw or masked or (wmma_dc_tie and ref.wmma_role == "D")
                if tie_prev:
                    for off in range(ref.width):
                        reg = ref.lo + off
                        rdefs = list(reach_in[i].get(reg, ()))
                        if rdefs:
                            n_def = def_id_to_node[(i, r_idx, off)]
                            for d in rdefs:
                                uf.union(n_def, def_id_to_node[d])

    # Compress roots -> compact web IDs 0..W-1
    root_to_web: dict[int, int] = {}
    web_orig_reg: list[int] = []
    web_pinned: list[bool] = []
    for nid in range(len(node_orig_reg)):
        rt = uf.find(nid)
        w = root_to_web.get(rt)
        if w is None:
            w = len(web_orig_reg)
            root_to_web[rt] = w
            web_orig_reg.append(node_orig_reg[nid])
            web_pinned.append(node_is_abi[nid])
        else:
            assert web_orig_reg[w] == node_orig_reg[nid], "Web merged distinct physical regs!"
            if node_is_abi[nid]:
                web_pinned[w] = True

    W = len(web_orig_reg)

    # Attach exact web IDs to every VgprRef lane!
    # Wait: if a ref is BOTH def and use (tied RMW), def_node and use_node are ALREADY unioned!
    inst_web_uses: list[set[int]] = [set() for _ in range(n)]
    inst_web_defs: list[set[int]] = [set() for _ in range(n)]
    for i, ins in enumerate(insts):
        for r_idx, ref in enumerate(ins.refs):
            ref.webs = []
            for off in range(ref.width):
                reg = ref.lo + off
                if ref.is_def:
                    w = root_to_web[uf.find(def_id_to_node[(i, r_idx, off)])]
                    inst_web_defs[i].add(w)
                    if ref.is_use or (maybe_masked[i] and reach_in[i].get(reg)):
                        inst_web_uses[i].add(w)
                else:
                    rdefs = list(reach_in[i].get(reg, ()))
                    if rdefs:
                        w = root_to_web[uf.find(def_id_to_node[rdefs[0]])]
                    else:
                        w = root_to_web[uf.find(def_id_to_node[(-2 - i, r_idx, off)])]
                    inst_web_uses[i].add(w)
                ref.webs.append(w)

    # 2. Backward Liveness over Webs (exact!)
    # Notice: for an unmasked non-RMW def, the web is killed below i; for masked def it's already in inst_web_uses[i]!
    live_in: list[set[int]] = [set() for _ in range(n)]
    live_out: list[set[int]] = [set() for _ in range(n)]
    work = list(range(n - 1, -1, -1))
    in_q = set(work)
    while work:
        i = work.pop()
        in_q.discard(i)
        lo_set: set[int] = set()
        for s_idx in succs[i]:
            lo_set.update(live_in[s_idx])
        li_set = inst_web_uses[i] | (lo_set - inst_web_defs[i])
        if lo_set != live_out[i] or li_set != live_in[i]:
            live_out[i] = lo_set
            live_in[i] = li_set
            for p in preds[i]:
                if p not in in_q:
                    work.append(p)
                    in_q.add(p)

    # 3. Build Web Interference Graph
    web_interf: list[set[int]] = [set() for _ in range(W)]

    def _add_interf(a: int, b: int):
        if a != b:
            web_interf[a].add(b)
            web_interf[b].add(a)

    # Entry ABI live-ins interfere with each other and with live_in[0]
    abi_webs = [root_to_web[uf.find(def_id_to_node[(-1, r, 0)])] for r in parsed["live_in_abi"]]
    entry_live = set(abi_webs) | (live_in[0] if n > 0 else set())
    for a in entry_live:
        for b in entry_live:
            _add_interf(a, b)

    for i, ins in enumerate(insts):
        defs_i = inst_web_defs[i]
        out_i = live_out[i]
        # Every def interferes with every other def at i and every web live_out at i
        for d in defs_i:
            for o in out_i:
                _add_interf(d, o)
            for d2 in defs_i:
                _add_interf(d, d2)

        # WMMA hardware early-clobber hazard: vdst interferes with ALL srcA, srcB (and srcC if D != C)
        if ins.is_wmma:
            by_r = {r.wmma_role: r for r in ins.refs if r.wmma_role}
            rd = by_r.get("D")
            if rd is not None:
                for role in ("A", "B"):
                    ro = by_r.get(role)
                    if ro is not None:
                        for wd in rd.webs:
                            for wo in ro.webs:
                                _add_interf(wd, wo)
                rc = by_r.get("C")
                if rc is not None and rc.webs != rd.webs:
                    for wd in rd.webs:
                        for wc in rc.webs:
                            _add_interf(wd, wc)

        # Defensive: if an instruction defines multiple lanes of a tuple AND reads another operand
        # on the SAME instruction where hardware writes while reading (e.g., ds_load_b128 v[1:4], v1 is OK
        # because address is read before LDS return, global_load_b128 v[1:4], v[1:2] is OK on gfx12).
        # Also if a def is dead (not in live_out[i]), it still overwrites the physical reg at i,
        # which is already handled above because `for d in defs_i: for o in out_i: _add_interf(d, o)`!

    # 4. Build Rigid Super-Webs (connected components of contiguous v[lo:hi] tuples!)
    suf = _UnionFind(W)
    for ins in insts:
        for ref in ins.refs:
            if ref.width >= 2:
                w0 = ref.webs[0]
                for w_t in ref.webs[1:]:
                    suf.union(w0, w_t)

    s_root_to_id: dict[int, int] = {}
    s_members: list[list[int]] = []
    web_to_sw: list[int] = [0] * W
    for w in range(W):
        rt = suf.find(w)
        sid = s_root_to_id.get(rt)
        if sid is None:
            sid = len(s_members)
            s_root_to_id[rt] = sid
            s_members.append([])
        s_members[sid].append(w)
        web_to_sw[w] = sid

    S = len(s_members)
    sw_orig_base: list[int] = [0] * S
    sw_width: list[int] = [0] * S
    sw_pinned: list[bool] = [False] * S
    web_offset: list[int] = [0] * W
    for sid, members in enumerate(s_members):
        min_r = min(web_orig_reg[w] for w in members)
        max_r = max(web_orig_reg[w] for w in members)
        sw_orig_base[sid] = min_r
        sw_width[sid] = max_r - min_r + 1
        sw_pinned[sid] = any(web_pinned[w] for w in members)
        for w in members:
            web_offset[w] = web_orig_reg[w] - min_r

    # Precompute Super-Web forbidden relative shifts:
    # For each sid1, sw_forbid[sid1][sid2] = set of delta such that base[sid1] == base[sid2] + delta is FORBIDDEN!
    # Condition: base[sid1] + off(w1) == base[sid2] + off(w2) <=> base[sid1] == base[sid2] + (off(w2) - off(w1))
    sw_forbid: list[dict[int, set[int]]] = [defaultdict(set) for _ in range(S)]
    for w1 in range(W):
        s1 = web_to_sw[w1]
        o1 = web_offset[w1]
        for w2 in web_interf[w1]:
            s2 = web_to_sw[w2]
            o2 = web_offset[w2]
            if s1 == s2:
                # Internal consistency check: orig coloring must not self-collide!
                assert o1 != o2, f"Internal interference inside Super-Web {s1} at offset {o1}!"
            else:
                sw_forbid[s1][s2].add(o2 - o1)

    # Convert to compact tuples for fast inner loop
    sw_forbid_list: list[list[tuple[int, tuple[int, ...]]]] = [
        [(s2, tuple(sorted(ds))) for s2, ds in dmap.items()] for dmap in sw_forbid
    ]

    # Collect VOPD constraints on Super-Webs:
    # Each constraint: (s1, off1, s2, off2, mod) requiring (base[s1]+off1) % mod != (base[s2]+off2) % mod
    vopd_constrs: list[tuple[int, int, int, int, int]] = []
    sw_vopd: list[list[int]] = [[] for _ in range(S)]
    for ins in insts:
        if not ins.is_vopd:
            continue
        (op_x, args_x), (op_y, args_y) = ins.vopd_ops
        both_mov = (op_x == "v_dual_mov_b32" and op_y == "v_dual_mov_b32")
        pairs = [
            (args_x[0] if len(args_x) > 0 else None, args_y[0] if len(args_y) > 0 else None, 2),
            (None if both_mov else (args_x[1] if len(args_x) > 1 else None),
             None if both_mov else (args_y[1] if len(args_y) > 1 else None), 4),
            (args_x[2] if len(args_x) > 2 else None, args_y[2] if len(args_y) > 2 else None, 4),
        ]
        for rx, ry, mod in pairs:
            if rx is not None and ry is not None:
                wx, wy = rx.webs[0], ry.webs[0]
                sx, ox = web_to_sw[wx], web_offset[wx]
                sy, oy = web_to_sw[wy], web_offset[wy]
                c_idx = len(vopd_constrs)
                vopd_constrs.append((sx, ox, sy, oy, mod))
                sw_vopd[sx].append(c_idx)
                if sy != sx:
                    sw_vopd[sy].append(c_idx)

    # Collect WMMA bank terms:
    # Each term: (sA, offA, sB, offB, sC_or_neg1, offC)
    wmma_terms: list[tuple[int, int, int, int, int, int]] = []
    sw_wmma: list[list[int]] = [[] for _ in range(S)]
    wmma_role_sws = {"A": set(), "B": set(), "C": set()}
    for ins in insts:
        if not ins.is_wmma:
            continue
        by_r = {r.wmma_role: r for r in ins.refs if r.wmma_role}
        ra, rb = by_r.get("A"), by_r.get("B")
        rc = by_r.get("C")
        if ra is None or rb is None:
            continue
        sa, oa = web_to_sw[ra.webs[0]], web_offset[ra.webs[0]]
        sb, ob = web_to_sw[rb.webs[0]], web_offset[rb.webs[0]]
        if rc is not None:
            sc, oc = web_to_sw[rc.webs[0]], web_offset[rc.webs[0]]
            wmma_role_sws["C"].add(sc)
        else:
            sc, oc = -1, 0
        wmma_role_sws["A"].add(sa)
        wmma_role_sws["B"].add(sb)
        t_idx = len(wmma_terms)
        wmma_terms.append((sa, oa, sb, ob, sc, oc))
        for s_id in {sa, sb, sc}:
            if s_id >= 0:
                sw_wmma[s_id].append(t_idx)

    # Verify original LLVM coloring satisfies EVERY interference & VOPD constraint!
    for s1 in range(S):
        b1 = sw_orig_base[s1]
        for s2, deltas in sw_forbid_list[s1]:
            b2 = sw_orig_base[s2]
            for d in deltas:
                assert b1 != b2 + d, (
                    f"Self-check failed: original coloring violates interference between SW {s1} (base {b1}) "
                    f"and SW {s2} (base {b2}, delta {d})"
                )
    for sx, ox, sy, oy, mod in vopd_constrs:
        assert (sw_orig_base[sx] + ox) % mod != (sw_orig_base[sy] + oy) % mod, (
            f"Self-check failed: original coloring violates VOPD constraint"
        )

    return {
        "W": W,
        "S": S,
        "web_orig_reg": web_orig_reg,
        "web_to_sw": web_to_sw,
        "web_offset": web_offset,
        "sw_orig_base": sw_orig_base,
        "sw_width": sw_width,
        "sw_pinned": sw_pinned,
        "sw_forbid_list": sw_forbid_list,
        "vopd_constrs": vopd_constrs,
        "sw_vopd": sw_vopd,
        "wmma_terms": wmma_terms,
        "sw_wmma": sw_wmma,
        "wmma_role_sws": wmma_role_sws,
    }


def _solve_bank_recoloring(graph: dict, orig_vgprs: int, max_vgpr_cap: int = 128) -> tuple[list[int], int]:
    """Recolor Super-Webs to eliminate all3_same & A==B WMMA VGPR bank conflicts.

    Strategy:
      - Try tightest occupancy granule cap first (e.g. <= 120 if orig_vgprs <= 120, keeping
        exact 12 waves/SIMD32 on gfx1201!), relaxing to max_vgpr_cap (<= 128) only if needed.
      - Test both global parity orientations (A even / B odd vs A odd / B even) + unconstrained.
      - Uses exact conflict-eviction search (relocating blocking non-WMMA or helper Super-Webs
        to free slots) followed by bank-polish (minimizing A==C + B==C) and VGPR compaction.
    """
    S = graph["S"]
    orig_base = graph["sw_orig_base"]
    widths = graph["sw_width"]
    pinned = graph["sw_pinned"]
    forbid = graph["sw_forbid_list"]
    vopd_constrs = graph["vopd_constrs"]
    sw_vopd = graph["sw_vopd"]
    wmma_terms = graph["wmma_terms"]
    sw_wmma = graph["sw_wmma"]
    role_sws = graph["wmma_role_sws"]

    if not wmma_terms:
        return list(orig_base), orig_vgprs

    # Compute exact gfx1201 24-VGPR hardware granule ceiling for orig_vgprs
    gran24_cap = min(max_vgpr_cap, ((max(orig_vgprs, 1) + 23) // 24) * 24)
    # Also try orig_vgprs itself first, then gran24_cap (e.g. 120), then max_vgpr_cap (128)!
    caps_to_try = []
    for c in (orig_vgprs, gran24_cap, min(120, max_vgpr_cap), max_vgpr_cap):
        if c >= orig_vgprs and c <= max_vgpr_cap and c not in caps_to_try:
            caps_to_try.append(c)

    def eval_wmma(base: list[int]) -> tuple[int, int, int, int]:
        """Return (all3, ab, bc+ac, max_vgpr_used+1)."""
        all3 = ab = bc_ac = 0
        for sa, oa, sb, ob, sc, oc in wmma_terms:
            ba = (base[sa] + oa) & 3
            bb = (base[sb] + ob) & 3
            if ba == bb:
                ab += 1
            if sc >= 0:
                bc = (base[sc] + oc) & 3
                if ba == bb == bc:
                    all3 += 1
                if bb == bc:
                    bc_ac += 1
                if ba == bc:
                    bc_ac += 1
        peak = max((base[s] + widths[s] for s in range(S)), default=0)
        return (all3, ab, bc_ac, peak)

    def wmma_score_for_sw(base: list[int], sid: int) -> tuple[int, int, int]:
        all3 = ab = bc_ac = 0
        for t_idx in sw_wmma[sid]:
            sa, oa, sb, ob, sc, oc = wmma_terms[t_idx]
            ba = (base[sa] + oa) & 3
            bb = (base[sb] + ob) & 3
            if ba == bb:
                ab += 1
            if sc >= 0:
                bc = (base[sc] + oc) & 3
                if ba == bb == bc:
                    all3 += 1
                if bb == bc:
                    bc_ac += 1
                if ba == bc:
                    bc_ac += 1
        return (all3, ab, bc_ac)

    def vopd_ok(base: list[int], sid: int, cand_val: int) -> bool:
        for c_idx in sw_vopd[sid]:
            sx, ox, sy, oy, mod = vopd_constrs[c_idx]
            vx = (cand_val if sx == sid else base[sx]) + ox
            vy = (cand_val if sy == sid else base[sy]) + oy
            if (vx % mod) == (vy % mod):
                return False
        return True

    def blockers(base: list[int], sid: int, cand_val: int) -> list[int]:
        bl = []
        for s2, deltas in forbid[sid]:
            diff = cand_val - base[s2]
            if diff in deltas:
                bl.append(s2)
        return bl

    def find_free_slot(
        base: list[int],
        sid: int,
        cap: int,
        locked: set[int],
        prefer_mod4: Optional[int] = None,
        prefer_mod2: Optional[int] = None,
        keep_bank: bool = False,
    ) -> Optional[int]:
        if pinned[sid]:
            return None
        w = widths[sid]
        max_b = cap - w
        if max_b < 0:
            return None
        orig_b = base[sid]
        # Order candidates near original position or lowest available
        cands = list(range(max_b + 1))
        if keep_bank:
            cands = [v for v in cands if (v & 3) == (orig_b & 3)]
        elif prefer_mod4 is not None:
            cands = [v for v in cands if (v & 3) == prefer_mod4]
        elif prefer_mod2 is not None:
            cands = [v for v in cands if (v & 1) == prefer_mod2]
        # Sort by: prefer staying <= orig_vgprs, then proximity to orig_b
        cands.sort(key=lambda v: (0 if v + w <= orig_vgprs else 1, abs(v - orig_b), v))
        for v in cands:
            if v == orig_b:
                continue
            if not vopd_ok(base, sid, v):
                continue
            if not blockers(base, sid, v):
                return v
        return None

    def try_move_with_evict(
        base: list[int],
        sid: int,
        target_val: int,
        cap: int,
        locked: set[int],
        max_evict: int = 6,
        desired_parity_map: Optional[dict[int, int]] = None,
    ) -> Optional[dict[int, int]]:
        """Try moving sid -> target_val, relocating blocking Super-Webs into free slots."""
        if pinned[sid] or target_val < 0 or target_val + widths[sid] > cap:
            return None
        if not vopd_ok(base, sid, target_val):
            return None
        bls = blockers(base, sid, target_val)
        if not bls:
            return {sid: target_val}
        if len(bls) > max_evict:
            return None
        if any(b in locked or pinned[b] for b in bls):
            return None

        # Tentatively apply sid -> target_val and relocate blockers one by one
        saved = {sid: base[sid]}
        base[sid] = target_val
        ok = True
        new_locked = locked | {sid}
        # Sort blockers widest first (hardest to place first)
        for b in sorted(bls, key=lambda x: -widths[x]):
            is_wmma_b = bool(sw_wmma[b])
            if desired_parity_map is not None and b in desired_parity_map:
                slot = find_free_slot(base, b, cap, new_locked, prefer_mod2=desired_parity_map[b], keep_bank=False)
                if slot is None:
                    slot = find_free_slot(base, b, cap, new_locked, keep_bank=False)
            else:
                slot = find_free_slot(base, b, cap, new_locked, keep_bank=is_wmma_b)
            if slot is None:
                ok = False
                break
            saved[b] = base[b]
            base[b] = slot
            new_locked.add(b)
        if ok:
            # Verify all VOPD constraints for moved nodes
            for m_s in saved:
                if not vopd_ok(base, m_s, base[m_s]):
                    ok = False
                    break
        result = {m_s: base[m_s] for m_s in saved} if ok else None
        # Restore base (caller decides whether to commit)
        for m_s, old_v in saved.items():
            base[m_s] = old_v
        return result

    wmma_ab_sws = sorted(role_sws["A"] | role_sws["B"])
    wmma_all_sws = sorted(role_sws["A"] | role_sws["B"] | role_sws["C"])

    best_overall_base = list(orig_base)
    best_overall_eval = eval_wmma(best_overall_base)

    # Try caps in order of occupancy preservation
    for cap in caps_to_try:
        # Try 3 orientation strategies:
        #   0: A -> even (0), B -> odd (1)
        #   1: A -> odd (1),  B -> even (0)
        #   2: greedy local search without fixed A/B polarity (handles A==B shared webs if any!)
        for orient in (0, 1, 2):
            base = list(orig_base)
            # Determine desired parity per WMMA A/B Super-Web
            desired_parity: dict[int, int] = {}
            if orient in (0, 1):
                pa, pb = (0, 1) if orient == 0 else (1, 0)
                for s in role_sws["A"]:
                    desired_parity[s] = pa
                for s in role_sws["B"]:
                    if s not in desired_parity:
                        desired_parity[s] = pb

            # Pass 1: Enforce desired parity on WMMA A/B Super-Webs using eviction!
            locked_good: set[int] = set()
            if desired_parity:
                # Prioritize webs currently violating desired parity, widest first
                to_fix = [s for s, p in desired_parity.items() if (base[s] & 1) != p]
                to_fix.sort(key=lambda s: (-widths[s], -len(sw_wmma[s])))
                for s in to_fix:
                    p = desired_parity[s]
                    if (base[s] & 1) == p:
                        locked_good.add(s)
                        continue
                    w = widths[s]
                    # Try all slots with parity p, prioritizing minimal WMMA conflict & proximity
                    cand_slots = [v for v in range(cap - w + 1) if (v & 1) == p]
                    # Score candidate slots quickly by WMMA score + distance + blocker count
                    best_patch = None
                    best_key = None
                    for v in cand_slots:
                        bls = blockers(base, s, v)
                        if len(bls) > 8 or any(b in locked_good or pinned[b] for b in bls):
                            continue
                        patch = try_move_with_evict(
                            base, s, v, cap, locked_good, max_evict=10, desired_parity_map=desired_parity
                        )
                        if patch is None:
                            continue
                        # Evaluate resulting WMMA score
                        old_vals = {k: base[k] for k in patch}
                        for k, nv in patch.items():
                            base[k] = nv
                        sc = eval_wmma(base)
                        for k, ov in old_vals.items():
                            base[k] = ov
                        key = (sc[0], sc[1], sc[2], sc[3], len(patch), abs(v - orig_base[s]))
                        if best_key is None or key < best_key:
                            best_key = key
                            best_patch = patch
                    if best_patch is not None:
                        for k, nv in best_patch.items():
                            base[k] = nv
                        locked_good.add(s)

            # Pass 2: Iterative coordinate descent with eviction across ALL WMMA Super-Webs (A, B, C)
            # Eliminates any remaining all3 / A==B AND minimizes A==C + B==C!
            for _round in range(6):
                improved = False
                cur_eval = eval_wmma(base)
                # Order WMMA Super-Webs by worst local conflict score first
                order = sorted(wmma_all_sws, key=lambda s: wmma_score_for_sw(base, s), reverse=True)
                for s in order:
                    if pinned[s]:
                        continue
                    w = widths[s]
                    cur_local = wmma_score_for_sw(base, s)
                    if cur_local == (0, 0, 0):
                        continue
                    best_patch = None
                    best_eval = cur_eval
                    # Prefer candidates in banks that differ from current bank first
                    cand_vals = list(range(cap - w + 1))
                    cand_vals.sort(key=lambda v: (0 if v + w <= orig_vgprs else 1, abs(v - base[s])))
                    # Limit eviction attempts to top-2 per bank mod 4 if many candidates
                    seen_zero_blk = set()
                    for v in cand_vals:
                        if v == base[s]:
                            continue
                        # Quick check: would this bank even improve local WMMA score?
                        old_s = base[s]
                        base[s] = v
                        new_local = wmma_score_for_sw(base, s)
                        base[s] = old_s
                        if new_local >= cur_local:
                            continue
                        bank_key = (v & 3, new_local)
                        if bank_key in seen_zero_blk:
                            continue
                        patch = try_move_with_evict(base, s, v, cap, set(), max_evict=8)
                        if patch is None:
                            continue
                        old_vals = {k: base[k] for k in patch}
                        for k, nv in patch.items():
                            base[k] = nv
                        ev = eval_wmma(base)
                        for k, ov in old_vals.items():
                            base[k] = ov
                        if ev[:3] < best_eval[:3] or (ev[:3] == best_eval[:3] and ev[3] < best_eval[3]):
                            best_eval = ev
                            best_patch = patch
                            if len(patch) == 1 and v + w <= orig_vgprs:
                                seen_zero_blk.add(bank_key)
                    if best_patch is not None:
                        for k, nv in best_patch.items():
                            base[k] = nv
                        cur_eval = best_eval
                        improved = True
                if not improved:
                    break

            # Pass 3: Compact peak VGPR downward (preserving % 4 bank of every WMMA Super-Web!)
            for _ in range(3):
                moved = False
                peak = max((base[s] + widths[s] for s in range(S)), default=0)
                if peak <= orig_vgprs:
                    break
                high_sws = [s for s in range(S) if not pinned[s] and base[s] + widths[s] > orig_vgprs]
                high_sws.sort(key=lambda s: -(base[s] + widths[s]))
                for s in high_sws:
                    keep_b = bool(sw_wmma[s])
                    w = widths[s]
                    for v in range(base[s]):
                        if keep_b and (v & 3) != (base[s] & 3):
                            continue
                        if vopd_ok(base, s, v) and not blockers(base, s, v):
                            base[s] = v
                            moved = True
                            break
                if not moved:
                    break

            ev = eval_wmma(base)
            # Compare against best_overall:
            # Primary: all3 == 0, ab == 0; Secondary: keep within gran24_cap (<=120), then bc+ac, then peak VGPR!
            def _rank(e):
                over_gran = 1 if e[3] > gran24_cap else 0
                return (e[0], e[1], over_gran, e[2], e[3])

            if _rank(ev) < _rank(best_overall_eval):
                best_overall_eval = ev
                best_overall_base = list(base)

        # Early exit if we achieved 0 all3 AND 0 A==B within this tight occupancy cap!
        if best_overall_eval[0] == 0 and best_overall_eval[1] == 0:
            break

    new_vgprs = max(
        orig_vgprs if best_overall_eval[3] <= orig_vgprs else best_overall_eval[3],
        best_overall_eval[3],
    )
    return best_overall_base, new_vgprs


# =============================================================================
# 6. Assembly Rewriter & Metadata Updater
# =============================================================================
def _rewrite_asm(parsed: dict, graph: dict, new_sw_base: list[int], new_vgprs: int, force_wgp: bool = True) -> str:
    """Rewrite VGPR operands in place + cleanly update VGPR count & WGP directives."""
    lines = list(parsed["lines"])
    web_to_sw = graph["web_to_sw"]
    web_offset = graph["web_offset"]

    # Group VgprRefs by line_idx and replace right-to-left so character offsets stay exact!
    refs_by_line: dict[int, list[VgprRef]] = defaultdict(list)
    for ins in parsed["insts"]:
        for ref in ins.refs:
            refs_by_line[ref.line_idx].append(ref)

    for li, refs in refs_by_line.items():
        ln = lines[li]
        for ref in sorted(refs, key=lambda r: r.char_start, reverse=True):
            w0 = ref.webs[0]
            new_lo = new_sw_base[web_to_sw[w0]] + web_offset[w0]
            new_hi = new_lo + ref.width - 1
            # Sanity-check contiguity across all lanes of this ref
            for t, wt in enumerate(ref.webs):
                ct = new_sw_base[web_to_sw[wt]] + web_offset[wt]
                assert ct == new_lo + t, f"Contiguity broken on line {li}: expected {new_lo+t}, got {ct}"
            repl = f"v[{new_lo}:{new_hi}]" if ref.width > 1 else f"v{new_lo}"
            ln = ln[: ref.char_start] + repl + ln[ref.char_end :]
        lines[li] = ln

    out = "\n".join(lines) + "\n"
    kname = parsed["kname"]

    # Update VGPR counts consistently in KD, .set symbol, csdata comment, and .amdgpu_metadata YAML!
    out = re.sub(r"(\.amdhsa_next_free_vgpr\s+)\d+", rf"\g<1>{new_vgprs}", out)
    out = re.sub(rf"(\.set\s+{re.escape(kname)}\.num_vgpr,\s*)\d+", rf"\g<1>{new_vgprs}", out)
    out = re.sub(r"(\.vgpr_count:\s*)\d+", rf"\g<1>{new_vgprs}", out)
    out = re.sub(r"(;\s*NumVgprs:\s*)\d+", rf"\g<1>{new_vgprs}", out)
    out = re.sub(r"(;\s*NumVGPRsForWavesPerEU:\s*)\d+", rf"\g<1>{new_vgprs}", out)

    if force_wgp:
        out = re.sub(r"(\.amdhsa_workgroup_processor_mode\s+)\d+", r"\g<1>1", out)
        out = re.sub(r"(\.workgroup_processor_mode:\s*)\d+", r"\g<1>1", out)

    return out


# =============================================================================
# 7. Public High-Level API (Drop-In for Live R9700 Harnesses!)
# =============================================================================
def optimize_asm_vgpr_banks(
    asm_txt: str,
    max_vgpr_cap: int = 128,
    force_wgp: bool = True,
    verify: bool = True,
) -> tuple[str, dict]:
    """Run LLVM #204254 VGPR bank-conflict elimination on gfx1201 assembly text.

    Returns (patched_asm_txt, stats_dict). Raises AssertionError if formal verification fails.
    """
    before = audit_wmma_banks(asm_txt)
    parsed = parse_kernel_asm(asm_txt)
    graph = _build_webs_and_superwebs(parsed)
    new_base, new_vgprs = _solve_bank_recoloring(graph, parsed["orig_vgprs"], max_vgpr_cap=max_vgpr_cap)
    patched = _rewrite_asm(parsed, graph, new_base, new_vgprs, force_wgp=force_wgp)
    after = audit_wmma_banks(patched)

    verif = verify_semantic_equivalence(asm_txt, patched) if verify else {"verified": False}
    stats = {
        "kernel": parsed["kname"],
        "orig_vgprs": parsed["orig_vgprs"],
        "new_vgprs": new_vgprs,
        "webs": graph["W"],
        "superwebs": graph["S"],
        "before": before,
        "after": after,
        "verification": verif,
    }
    return patched, stats


def compile_hip_wgp_bankfix(
    hip_src: str,
    arch: str = "gfx1201",
    wgp_mode: bool = True,
    max_vgpr_cap: int = 128,
    verify: bool = True,
    extra_opts: Optional[list[str]] = None,
    extra_cg_opts: Optional[list[str]] = None,
) -> tuple[bytes, dict]:
    """Drop-in compiler wrapper: HIP -> WGP (-mno-cumode) .s -> VGPR bank fix -> verified ELF!

    Checks:
      - 0 comgr compile/assemble/link errors
      - 0 scratch bytes & 0 scratch_load/store ops
      - VGPR <= max_vgpr_cap (<= 128)
      - WGP mode == 1 (when wgp_mode=True)
      - Exact HSA .note kernarg ABI match vs unpatched ELF
      - Formal instruction-graph dataflow-isomorphism proof PASS
    """
    orig_elf, orig_asm = compile_hip_to_asm(
        hip_src, arch=arch, wgp_mode=wgp_mode, extra_opts=extra_opts, extra_cg_opts=extra_cg_opts
    )
    orig_meta = parse_elf_hsa_note(orig_elf)

    patched_asm, stats = optimize_asm_vgpr_banks(
        orig_asm, max_vgpr_cap=max_vgpr_cap, force_wgp=wgp_mode, verify=verify
    )
    patched_elf = assemble_asm_to_elf(patched_asm, arch=arch)
    patched_meta = parse_elf_hsa_note(patched_elf)

    # Exact HSA .note kernarg ABI check
    abi_fields = ("name", "sgpr", "lds", "scratch", "wave", "kernarg_size", "kernarg_align", "args")
    for f in abi_fields:
        assert patched_meta[f] == orig_meta[f], (
            f"HSA .note ABI mismatch on '{f}': orig={orig_meta[f]} vs patched={patched_meta[f]}"
        )
    if wgp_mode:
        assert patched_meta["wgp_mode"] == 1 and patched_meta["rsrc1_wgp_mode"] == 1, (
            f"WGP mode not enabled in ELF KD! meta={patched_meta}"
        )
    scratch_ops = len(re.findall(r"\bscratch_(?:load|store)", patched_asm))
    assert patched_meta["scratch"] == 0 and scratch_ops == 0, (
        f"Scratch spill detected: scratch={patched_meta['scratch']}B, ops={scratch_ops}"
    )
    assert patched_meta["vgpr"] <= max_vgpr_cap, (
        f"VGPR {patched_meta['vgpr']} > cap {max_vgpr_cap}"
    )

    stats["orig_elf_meta"] = {k: v for k, v in orig_meta.items() if k != "args"}
    stats["patched_elf_meta"] = {k: v for k, v in patched_meta.items() if k != "args"}
    stats["n_args"] = len(patched_meta["args"])
    stats["abi_exact_match"] = True
    stats["scratch_ops"] = scratch_ops
    stats["orig_asm"] = orig_asm
    stats["patched_asm"] = patched_asm
    return patched_elf, stats


# =============================================================================
# 8. CLI Entry Point & Self-Test Suite
# =============================================================================
def _run_unit_tests() -> dict:
    """Strict synthetic + adversarial unit tests proving verifier catches clobbers & recolorer works."""
    print("=== Running fix_vgpr_banks.py Formal Verifier & Recolorer Unit Tests ===")

    # Test 1: Verifier MUST reject an intentional live-range clobber!
    sample_asm = """\t.amdgcn_target "amdgcn-amd-amdhsa--gfx1201"
\t.amdhsa_code_object_version 6
\t.text
\t.globl\ttest_synth
\t.type\ttest_synth,@function
test_synth:
\tds_load_b128 v[4:7], v0
\tds_load_b128 v[8:11], v0 offset:64
\ts_wait_dscnt 0x0
\tv_wmma_i32_16x16x32_iu4 v[18:25], v[4:5], v[8:9], 0 neg_lo:[1,1,0]
\tv_wmma_i32_16x16x32_iu4 v[18:25], v[6:7], v[10:11], v[18:25] neg_lo:[1,1,0]
\tglobal_store_b128 v[0:1], v[18:21], off
\ts_endpgm
.Lfunc_end0:
\t.size\ttest_synth, .Lfunc_end0-test_synth
\t.amdhsa_kernel test_synth
\t\t.amdhsa_system_vgpr_workitem_id 0
\t\t.amdhsa_next_free_vgpr 26
\t\t.amdhsa_workgroup_processor_mode 1
\t.end_amdhsa_kernel
"""
    # Clobber v[8:11] onto v[4:7] (destroys A!) -> MUST raise AssertionError!
    clobbered_asm = sample_asm.replace("ds_load_b128 v[8:11]", "ds_load_b128 v[4:7]").replace(
        "v[8:9]", "v[4:5]"
    ).replace("v[10:11]", "v[6:7]")
    caught_clobber = False
    try:
        verify_semantic_equivalence(sample_asm, clobbered_asm)
    except AssertionError:
        caught_clobber = True
    assert caught_clobber, "Verifier FAILED to catch intentional live-range clobber!"
    print("  [PASS] Unit Test 1: Verifier caught intentional live-range clobber")

    # Test 2: Verifier MUST reject WMMA dst/srcA overlap hazard!
    hazard_asm = sample_asm.replace("v[18:25]", "v[4:11]")
    caught_hazard = False
    try:
        verify_semantic_equivalence(sample_asm, hazard_asm)
    except AssertionError:
        caught_hazard = True
    assert caught_hazard, "Verifier FAILED to catch WMMA dst/srcA overlap hazard!"
    print("  [PASS] Unit Test 2: Verifier caught WMMA dst/srcA hardware overlap hazard")

    # Test 3: Recolorer eliminates 100% of conflicts on synthetic kernel (all3=1, A==B=2 -> 0, 0!)
    patched, st = optimize_asm_vgpr_banks(sample_asm, max_vgpr_cap=32, verify=True)
    assert st["before"]["all3_same"] == 1 and st["before"]["ab_conflict"] == 2
    assert st["after"]["all3_same"] == 0 and st["after"]["ab_conflict"] == 0
    assert st["verification"]["verified"] is True
    print(
        f"  [PASS] Unit Test 3: Synthetic kernel fixed: all3 {st['before']['all3_same']}->{st['after']['all3_same']}, "
        f"A==B {st['before']['ab_conflict']}->{st['after']['ab_conflict']}, "
        f"B==C {st['before']['bc_conflict']}->{st['after']['bc_conflict']}, "
        f"A==C {st['before']['ac_conflict']}->{st['after']['ac_conflict']} "
        f"(vgpr {st['orig_vgprs']}->{st['new_vgprs']}, {st['verification']['use_lanes_verified']} lanes verified)"
    )

    # Test 4: Verifier MUST reject VOPD dst parity / src bank violation!
    vopd_asm = """\t.amdgcn_target "amdgcn-amd-amdhsa--gfx1201"
\t.amdhsa_code_object_version 6
\t.text
\t.globl\ttest_vopd
\t.type\ttest_vopd,@function
test_vopd:
\tv_dual_mov_b32 v2, 0 :: v_dual_mov_b32 v3, 0
\tv_dual_fmac_f32 v2, v0, v4 :: v_dual_fmac_f32 v3, v5, v6
\ts_endpgm
.Lfunc_end0:
\t.size\ttest_vopd, .Lfunc_end0-test_vopd
\t.amdhsa_kernel test_vopd
\t\t.amdhsa_system_vgpr_workitem_id 0
\t\t.amdhsa_next_free_vgpr 8
\t\t.amdhsa_workgroup_processor_mode 1
\t.end_amdhsa_kernel
"""
    bad_vopd = vopd_asm.replace("v_dual_mov_b32 v3, 0", "v_dual_mov_b32 v4, 0").replace(
        "v_dual_fmac_f32 v3,", "v_dual_fmac_f32 v4,"
    )
    caught_vopd = False
    try:
        verify_semantic_equivalence(vopd_asm, bad_vopd)
    except AssertionError:
        caught_vopd = True
    assert caught_vopd, "Verifier FAILED to catch VOPD dst parity violation!"
    print("  [PASS] Unit Test 4: Verifier caught VOPD dst parity violation")

    return {"unit_tests_passed": 4, "all_pass": True}


def main() -> int:
    ap = argparse.ArgumentParser(description="gfx1201 LLVM #204254 WMMA VGPR Bank-Conflict Eliminator + WGP Wrapper")
    ap.add_argument("hip_file", nargs="?", type=pathlib.Path, help="HIP source file")
    ap.add_argument("--kernels", default="", help="Comma-separated -DKERN_<name> list (or 'ALL' to auto-detect)")
    ap.add_argument("--arch", default="gfx1201")
    ap.add_argument("--max-vgpr", type=int, default=128)
    ap.add_argument("--dump-dir", type=pathlib.Path, default=None, help="Save orig/patched .s and .hsaco ELFs")
    ap.add_argument("--out", type=pathlib.Path, default=None, help="Save JSON report")
    ap.add_argument("--self-test", action="store_true", help="Run formal verifier unit tests")
    args = ap.parse_args()

    ut_res = None
    if args.self_test or args.hip_file is None:
        ut_res = _run_unit_tests()
        if args.hip_file is None:
            return 0

    src = args.hip_file.read_text()
    if args.kernels.upper() == "ALL" or not args.kernels:
        kernels = re.findall(r"#ifdef\s+KERN_(\w+)", src)
        # Also detect `#if defined(KERN_x)`
        for m in re.findall(r"defined\(KERN_(\w+)\)", src):
            if m not in kernels:
                kernels.append(m)
    else:
        kernels = [k.strip() for k in args.kernels.split(",") if k.strip()]

    print(f"\n=== fix_vgpr_banks.py ({args.arch}, -mno-cumode WGP mode, cap={args.max_vgpr} VGPRs) ===")
    report = {}
    all_ok = True
    for kname in kernels:
        ks = f"#define KERN_{kname}\n" + src
        elf, st = compile_hip_wgp_bankfix(ks, arch=args.arch, wgp_mode=True, max_vgpr_cap=args.max_vgpr, verify=True)
        b, a = st["before"], st["after"]
        v = st["verification"]
        ok = (
            a["all3_same"] == 0
            and a["ab_conflict"] == 0
            and st["patched_elf_meta"]["scratch"] == 0
            and st["scratch_ops"] == 0
            and st["patched_elf_meta"]["vgpr"] <= args.max_vgpr
            and st["patched_elf_meta"]["wgp_mode"] == 1
            and v["verified"]
            and st["abi_exact_match"]
        )
        all_ok = all_ok and ok
        if args.dump_dir is not None:
            args.dump_dir.mkdir(parents=True, exist_ok=True)
            (args.dump_dir / f"{kname}.orig.s").write_text(st["orig_asm"])
            (args.dump_dir / f"{kname}.patched.s").write_text(st["patched_asm"])
            (args.dump_dir / f"{kname}.hsaco").write_bytes(elf)

        # Strip huge asm text from JSON report
        st_clean = {k: val for k, val in st.items() if k not in ("orig_asm", "patched_asm")}
        st_clean["pass_gate"] = ok
        report[kname] = st_clean
        tag = "PASS" if ok else "FAIL"
        print(
            f"  [{tag}] {kname:38s} vgpr={st['orig_vgprs']:3d}->{st['new_vgprs']:3d} "
            f"lds={st['patched_elf_meta']['lds']:5d} wgp={st['patched_elf_meta']['wgp_mode']} "
            f"scr=0 | wmma={a['wmma_total']:2d} "
            f"all3:{b['all3_same']:2d}->{a['all3_same']:2d} "
            f"AB:{b['ab_conflict']:2d}->{a['ab_conflict']:2d} "
            f"BC:{b['bc_conflict']:2d}->{a['bc_conflict']:2d} "
            f"AC:{b['ac_conflict']:2d}->{a['ac_conflict']:2d} | "
            f"lanes_eq={v['use_lanes_verified']}"
        )

    summary = {
        "arch": args.arch,
        "wgp_mode": True,
        "max_vgpr_cap": args.max_vgpr,
        "unit_tests": ut_res,
        "all_pass": all_ok,
        "kernels_total": len(report),
        "kernels_passed": sum(1 for r in report.values() if r["pass_gate"]),
        "kernels": report,
    }
    if args.out is not None:
        args.out.write_text(json.dumps(summary, indent=2))
    print(f"\n[SUMMARY] all_pass={all_ok} ({summary['kernels_passed']}/{summary['kernels_total']} kernels PASS)")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
