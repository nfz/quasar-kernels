#!/usr/bin/env python3
"""Zero-ROCm offline WGP-mode (-mno-cumode) gfx1201 comgr compiler, ELF64 HSA parser & ISA gate.

Zero external Python dependencies (pure stdlib + ctypes direct bindings to libamd_comgr):
  - Auto-detects libamd_comgr.dylib (macOS) / libamd_comgr.so* (Linux) or reads COMGR_PATH.
  - Supports both AMD comgr v2.x and v3.x enum layouts automatically via amd_comgr_get_version.
  - Parses ELF64 .rodata AMDHSA kernel descriptors (wgp_mode, VGPR granule, scratch_en) and
    .note AMDGPU msgpack metadata (vgpr, sgpr, lds, scratch, wave, kernarg ABI) with zero external tools.
  - Optional persistent SQLite ELF cache controlled by QUASAR_ELF_CACHE_DIR (default:
    /tmp/quasar_gfx1201_elf_cache.db).
"""
from __future__ import annotations

import ctypes
import ctypes.util
import dataclasses
import hashlib
import os
import pathlib
import platform
import re
import sqlite3
import struct
from typing import Any, Optional

# =============================================================================
# 1. Cache Location & libamd_comgr Auto-Discovery (Zero Hardcoded User Paths)
# =============================================================================
def get_cache_db_path() -> pathlib.Path:
    """Resolve ELF cache SQLite DB path via QUASAR_ELF_CACHE_DIR / QUASAR_ELF_CACHE_DB."""
    explicit_db = os.environ.get("QUASAR_ELF_CACHE_DB", "").strip()
    if explicit_db:
        p = pathlib.Path(explicit_db).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        return p
    cache_dir = os.environ.get("QUASAR_ELF_CACHE_DIR", "").strip()
    if cache_dir:
        d = pathlib.Path(cache_dir).expanduser()
        d.mkdir(parents=True, exist_ok=True)
        return d / "quasar_gfx1201_elf_cache.db"
    return pathlib.Path("/tmp/quasar_gfx1201_elf_cache.db")


def find_comgr_path() -> str:
    """Locate libamd_comgr.dylib / libamd_comgr.so via env vars or standard system locations."""
    for env_key in ("COMGR_PATH", "COMGR_3_PATH", "AMD_COMGR_PATH"):
        val = os.environ.get(env_key, "").strip()
        if val:
            p = pathlib.Path(val).expanduser()
            if p.is_file():
                return str(p)
            raise FileNotFoundError(
                f"{env_key}={val!r} does not exist. Point COMGR_PATH to a valid "
                "libamd_comgr.dylib (macOS) or libamd_comgr.so (Linux)."
            )

    sys_name = platform.system()
    candidates: list[str] = []
    rocm_path = os.environ.get("ROCM_PATH", "/opt/rocm")

    if sys_name == "Darwin":
        candidates.extend([
            "/Applications/TinyGPU.app/Contents/Frameworks/libamd_comgr.dylib",
            "/opt/homebrew/lib/libamd_comgr.dylib",
            "/usr/local/lib/libamd_comgr.dylib",
            str(pathlib.Path.cwd() / "lib/libamd_comgr.dylib"),
            str(pathlib.Path.cwd() / "libamd_comgr.dylib"),
        ])
    else:
        candidates.extend([
            f"{rocm_path}/lib/libamd_comgr.so",
            f"{rocm_path}/lib/libamd_comgr.so.3",
            f"{rocm_path}/lib/libamd_comgr.so.2",
            "/opt/rocm/lib/libamd_comgr.so",
            "/opt/rocm/lib/libamd_comgr.so.3",
            "/opt/rocm/lib/libamd_comgr.so.2",
            "/usr/lib/x86_64-linux-gnu/libamd_comgr.so",
            "/usr/lib/x86_64-linux-gnu/libamd_comgr.so.3",
            "/usr/lib/x86_64-linux-gnu/libamd_comgr.so.2",
            "/usr/lib64/libamd_comgr.so",
            "/usr/local/lib/libamd_comgr.so",
        ])

    for cand in candidates:
        if os.path.isfile(cand):
            return cand

    found = ctypes.util.find_library("amd_comgr")
    if found:
        return found

    raise FileNotFoundError(
        "Could not locate libamd_comgr.dylib / libamd_comgr.so automatically.\n"
        "Set COMGR_PATH=/path/to/libamd_comgr.dylib (macOS) or "
        "COMGR_PATH=/opt/rocm/lib/libamd_comgr.so (Linux)."
    )


# =============================================================================
# 2. Pure-Python ctypes Bindings for AMD Code Object Manager (comgr v2 & v3)
# =============================================================================
class _ComgrHandle(ctypes.Structure):
    _fields_ = [("handle", ctypes.c_uint64)]


class amd_comgr_data_t(_ComgrHandle):
    pass


class amd_comgr_data_set_t(_ComgrHandle):
    pass


class amd_comgr_action_info_t(_ComgrHandle):
    pass


class _ComgrBackend:
    """Lazy-loaded libamd_comgr wrapper supporting both comgr v2.x and v3.x enum tables."""

    def __init__(self, lib_path: Optional[str] = None) -> None:
        self.lib_path = lib_path or find_comgr_path()
        self.dll = ctypes.CDLL(self.lib_path)
        self._bind_functions()

        maj = ctypes.c_uint64(0)
        minv = ctypes.c_uint64(0)
        self.dll.amd_comgr_get_version(ctypes.byref(maj), ctypes.byref(minv))
        self.major = int(maj.value)
        self.minor = int(minv.value)

        # Data kinds are identical across comgr v2 and v3
        self.DATA_KIND_SOURCE = 1
        self.DATA_KIND_LOG = 5
        self.DATA_KIND_BC = 6
        self.DATA_KIND_RELOCATABLE = 7
        self.DATA_KIND_EXECUTABLE = 8

        if self.major >= 3:
            # comgr 3.x (ROCm 6.4+ / LLVM 19+): enum layout updated
            self.LANGUAGE_HIP = 3
            self.ACTION_CODEGEN_BC_TO_RELOCATABLE = 4
            self.ACTION_CODEGEN_BC_TO_ASSEMBLY = 5
            self.ACTION_LINK_RELOCATABLE_TO_EXECUTABLE = 7
            self.ACTION_ASSEMBLE_SOURCE_TO_RELOCATABLE = 8
            self.ACTION_COMPILE_SOURCE_WITH_DEVICE_LIBS_TO_BC = 12
        else:
            # comgr 2.x (ROCm 6.0 - 6.3)
            self.LANGUAGE_HIP = 4
            self.ACTION_CODEGEN_BC_TO_RELOCATABLE = 6
            self.ACTION_CODEGEN_BC_TO_ASSEMBLY = 7
            self.ACTION_LINK_RELOCATABLE_TO_EXECUTABLE = 9
            self.ACTION_ASSEMBLE_SOURCE_TO_RELOCATABLE = 10
            self.ACTION_COMPILE_SOURCE_WITH_DEVICE_LIBS_TO_BC = 15

    def _bind_functions(self) -> None:
        d = self.dll
        st = ctypes.c_uint32
        sz = ctypes.c_uint64
        c_str = ctypes.c_char_p
        c_pstr = ctypes.POINTER(ctypes.c_char)

        d.amd_comgr_get_version.argtypes = [ctypes.POINTER(sz), ctypes.POINTER(sz)]
        d.amd_comgr_get_version.restype = None

        d.amd_comgr_status_string.argtypes = [st, ctypes.POINTER(c_pstr)]
        d.amd_comgr_status_string.restype = st

        d.amd_comgr_create_action_info.argtypes = [ctypes.POINTER(amd_comgr_action_info_t)]
        d.amd_comgr_create_action_info.restype = st

        d.amd_comgr_destroy_action_info.argtypes = [amd_comgr_action_info_t]
        d.amd_comgr_destroy_action_info.restype = st

        d.amd_comgr_action_info_set_language.argtypes = [amd_comgr_action_info_t, ctypes.c_uint32]
        d.amd_comgr_action_info_set_language.restype = st

        d.amd_comgr_action_info_set_isa_name.argtypes = [amd_comgr_action_info_t, c_str]
        d.amd_comgr_action_info_set_isa_name.restype = st

        d.amd_comgr_action_info_set_logging.argtypes = [amd_comgr_action_info_t, ctypes.c_bool]
        d.amd_comgr_action_info_set_logging.restype = st

        d.amd_comgr_action_info_set_option_list.argtypes = [
            amd_comgr_action_info_t,
            ctypes.POINTER(c_str),
            sz,
        ]
        d.amd_comgr_action_info_set_option_list.restype = st

        d.amd_comgr_create_data_set.argtypes = [ctypes.POINTER(amd_comgr_data_set_t)]
        d.amd_comgr_create_data_set.restype = st

        d.amd_comgr_destroy_data_set.argtypes = [amd_comgr_data_set_t]
        d.amd_comgr_destroy_data_set.restype = st

        d.amd_comgr_create_data.argtypes = [ctypes.c_uint32, ctypes.POINTER(amd_comgr_data_t)]
        d.amd_comgr_create_data.restype = st

        d.amd_comgr_release_data.argtypes = [amd_comgr_data_t]
        d.amd_comgr_release_data.restype = st

        d.amd_comgr_set_data.argtypes = [amd_comgr_data_t, sz, c_str]
        d.amd_comgr_set_data.restype = st

        d.amd_comgr_set_data_name.argtypes = [amd_comgr_data_t, c_str]
        d.amd_comgr_set_data_name.restype = st

        d.amd_comgr_data_set_add.argtypes = [amd_comgr_data_set_t, amd_comgr_data_t]
        d.amd_comgr_data_set_add.restype = st

        d.amd_comgr_do_action.argtypes = [
            ctypes.c_uint32,
            amd_comgr_action_info_t,
            amd_comgr_data_set_t,
            amd_comgr_data_set_t,
        ]
        d.amd_comgr_do_action.restype = st

        d.amd_comgr_action_data_get_data.argtypes = [
            amd_comgr_data_set_t,
            ctypes.c_uint32,
            sz,
            ctypes.POINTER(amd_comgr_data_t),
        ]
        d.amd_comgr_action_data_get_data.restype = st

        d.amd_comgr_get_data.argtypes = [amd_comgr_data_t, ctypes.POINTER(sz), ctypes.c_void_p]
        d.amd_comgr_get_data.restype = st

    def check(self, status: int) -> None:
        if status != 0:
            msg_ptr = ctypes.POINTER(ctypes.c_char)()
            self.dll.amd_comgr_status_string(status, ctypes.byref(msg_ptr))
            msg = ctypes.string_at(msg_ptr).decode("utf-8", "replace") if msg_ptr else "unknown"
            raise RuntimeError(f"libamd_comgr error {status}: {msg}")

    def set_options(self, ai: amd_comgr_action_info_t, options: bytes) -> None:
        toks = [t for t in options.split(b" ") if t]
        if not toks:
            arr = (ctypes.c_char_p * 1)(b"")
            self.check(self.dll.amd_comgr_action_info_set_option_list(ai, arr, 0))
            return
        arr = (ctypes.c_char_p * len(toks))(*toks)
        self.check(self.dll.amd_comgr_action_info_set_option_list(ai, arr, len(toks)))

    def get_data(self, ds: amd_comgr_data_set_t, kind: int) -> bytes:
        data_obj = amd_comgr_data_t()
        self.check(self.dll.amd_comgr_action_data_get_data(ds, kind, 0, ctypes.byref(data_obj)))
        sz = ctypes.c_uint64(0)
        self.check(self.dll.amd_comgr_get_data(data_obj, ctypes.byref(sz), None))
        buf = ctypes.create_string_buffer(sz.value)
        self.check(self.dll.amd_comgr_get_data(data_obj, ctypes.byref(sz), buf))
        self.check(self.dll.amd_comgr_release_data(data_obj))
        return buf.raw


_COMGR_INSTANCE: Optional[_ComgrBackend] = None


def _get_comgr() -> _ComgrBackend:
    global _COMGR_INSTANCE
    if _COMGR_INSTANCE is None:
        _COMGR_INSTANCE = _ComgrBackend()
    return _COMGR_INSTANCE


def comgr_version() -> tuple[int, int, str]:
    """Return (major, minor, library_path) for the active libamd_comgr library."""
    cg = _get_comgr()
    return cg.major, cg.minor, cg.lib_path


# =============================================================================
# 3. Pure-Python ELF64 & AMDHSA .note Msgpack Metadata Parser
# =============================================================================
@dataclasses.dataclass(frozen=True)
class ElfSection:
    name: str
    sh_type: int
    sh_flags: int
    sh_addr: int
    sh_offset: int
    sh_size: int
    content: bytes


def parse_elf_sections(elf: bytes) -> list[ElfSection]:
    """Parse ELF64 section headers directly from bytes (zero external dependencies)."""
    if len(elf) < 64 or elf[:4] != b"\x7fELF":
        raise ValueError("Input buffer is not a valid ELF binary")
    if elf[4] != 2:
        raise ValueError(f"Expected 64-bit ELF (ELFCLASS64), got class {elf[4]}")

    (
        _ident, _e_type, _e_machine, _e_version, _e_entry, _e_phoff,
        e_shoff, _e_flags, _e_ehsize, _e_phentsize, _e_phnum,
        e_shentsize, e_shnum, e_shstrndx,
    ) = struct.unpack_from("<16sHHIQQQIHHHHHH", elf, 0)

    raw_shdrs = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        raw_shdrs.append(struct.unpack_from("<IIQQQQIIQQ", elf, off))

    shstr_off = raw_shdrs[e_shstrndx][4]
    shstr_sz = raw_shdrs[e_shstrndx][5]
    shstrtab = elf[shstr_off : shstr_off + shstr_sz]

    sections: list[ElfSection] = []
    for sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size, *_ in raw_shdrs:
        end = shstrtab.find(b"\x00", sh_name)
        name = shstrtab[sh_name:end].decode("utf-8", "replace") if end >= 0 else ""
        sections.append(
            ElfSection(
                name=name,
                sh_type=sh_type,
                sh_flags=sh_flags,
                sh_addr=sh_addr,
                sh_offset=sh_offset,
                sh_size=sh_size,
                content=elf[sh_offset : sh_offset + sh_size],
            )
        )
    return sections


def _unpack_msgpack(buf: bytes) -> Any:
    pos = 0

    def rd() -> Any:
        nonlocal pos
        b = buf[pos]
        pos += 1
        if b <= 0x7F:
            return b
        if b >= 0xE0:
            return b - 256
        if 0x80 <= b <= 0x8F:
            return {rd(): rd() for _ in range(b & 0x0F)}
        if 0x90 <= b <= 0x9F:
            return [rd() for _ in range(b & 0x0F)]
        if 0xA0 <= b <= 0xBF:
            n = b & 0x1F
            s = buf[pos : pos + n].decode("utf-8", "replace")
            pos += n
            return s
        if b == 0xC0:
            return None
        if b == 0xC2:
            return False
        if b == 0xC3:
            return True
        if b in (0xC4, 0xC5, 0xC6):
            fmt = {0xC4: ">B", 0xC5: ">H", 0xC6: ">I"}[b]
            n = struct.unpack_from(fmt, buf, pos)[0]
            pos += struct.calcsize(fmt)
            out = buf[pos : pos + n]
            pos += n
            return out
        if b in (0xCA, 0xCB, 0xCC, 0xCD, 0xCE, 0xCF, 0xD0, 0xD1, 0xD2, 0xD3):
            fmt = {
                0xCA: ">f", 0xCB: ">d",
                0xCC: ">B", 0xCD: ">H", 0xCE: ">I", 0xCF: ">Q",
                0xD0: ">b", 0xD1: ">h", 0xD2: ">i", 0xD3: ">q",
            }[b]
            v = struct.unpack_from(fmt, buf, pos)[0]
            pos += struct.calcsize(fmt)
            return v
        if b in (0xD9, 0xDA, 0xDB):
            fmt = {0xD9: ">B", 0xDA: ">H", 0xDB: ">I"}[b]
            n = struct.unpack_from(fmt, buf, pos)[0]
            pos += struct.calcsize(fmt)
            s = buf[pos : pos + n].decode("utf-8", "replace")
            pos += n
            return s
        if b in (0xDC, 0xDD):
            fmt = ">H" if b == 0xDC else ">I"
            n = struct.unpack_from(fmt, buf, pos)[0]
            pos += struct.calcsize(fmt)
            return [rd() for _ in range(n)]
        if b in (0xDE, 0xDF):
            fmt = ">H" if b == 0xDE else ">I"
            n = struct.unpack_from(fmt, buf, pos)[0]
            pos += struct.calcsize(fmt)
            return {rd(): rd() for _ in range(n)}
        raise ValueError(f"Unsupported msgpack tag 0x{b:02x}")

    return rd()


def parse_elf_hsa_note(elf: bytes) -> dict[str, Any]:
    """Parse AMDGPU HSA .note metadata + .rodata COMPUTE_PGM_RSRC1/2 from executable ELF."""
    sections = parse_elf_sections(elf)
    kd_info: dict[str, int] = {}
    for sec in sections:
        if sec.name == ".rodata" and len(sec.content) >= 56:
            # llvm_amdhsa_kernel_descriptor_t: +44 rsrc3, +48 rsrc1, +52 rsrc2
            _rsrc3, rsrc1, rsrc2 = struct.unpack_from("<III", sec.content, 44)
            kd_info = {
                "rsrc1_gran_vgpr": int(rsrc1 & 0x3F),
                "rsrc1_vgpr_alloc_8": int(((rsrc1 & 0x3F) + 1) * 8),
                "rsrc1_wgp_mode": int((rsrc1 >> 29) & 1),
                "rsrc2_scratch_en": int(rsrc2 & 1),
            }
            break

    for sec in sections:
        if sec.name != ".note":
            continue
        data = sec.content
        pos = 0
        while pos + 12 <= len(data):
            ns, ds, kind = struct.unpack_from("<III", data, pos)
            pos += 12
            owner = data[pos : pos + ns].rstrip(b"\0")
            pos += (ns + 3) & ~3
            desc = data[pos : pos + ds]
            pos += (ds + 3) & ~3
            if owner == b"AMDGPU" and kind == 32:
                k = _unpack_msgpack(desc)["amdhsa.kernels"][0]
                user_args = [
                    a for a in k.get(".args", [])
                    if not str(a.get(".value_kind", "")).startswith("hidden_")
                ]
                wgp_mode = kd_info.get("rsrc1_wgp_mode")
                if wgp_mode is None:
                    wgp_mode = int(k.get(".workgroup_processor_mode", 0))
                return {
                    "name": str(k[".name"]),
                    "vgpr": int(k[".vgpr_count"]),
                    "sgpr": int(k[".sgpr_count"]),
                    "lds": int(k[".group_segment_fixed_size"]),
                    "scratch": int(k[".private_segment_fixed_size"]),
                    "wave": int(k[".wavefront_size"]),
                    "n_args": len(user_args),
                    "kernarg_bytes": int(k.get(".kernarg_segment_size", 0)),
                    "kernarg_size": int(k.get(".kernarg_segment_size", 0)),
                    "kernarg_align": int(k.get(".kernarg_segment_align", 0)),
                    "args": k.get(".args", []),
                    "wgp_mode": int(wgp_mode),
                    **kd_info,
                }
    raise RuntimeError("Missing AMDGPU HSA .note metadata (NT_AMDGPU_METADATA kind=32) in ELF")


def parse_elf_meta(elf: bytes) -> dict[str, Any]:
    """Return compact ELF kernel metadata dictionary (compatible with legacy wgp_compiler API)."""
    full = parse_elf_hsa_note(elf)
    return {
        "name": full["name"],
        "vgpr": full["vgpr"],
        "sgpr": full["sgpr"],
        "lds": full["lds"],
        "scratch": full["scratch"],
        "wave": full["wave"],
        "n_args": full["n_args"],
        "kernarg_bytes": full["kernarg_bytes"],
        "wgp_mode": full["wgp_mode"],
    }


# =============================================================================
# 4. Offline HIP Compilation, Assembly & Strict gfx1201 ISA Safety Audit
# =============================================================================
def audit_isa_safety(
    meta: dict[str, Any],
    asm_txt: Optional[str] = None,
    *,
    max_vgpr: int = 128,
    max_lds: int = 65536,
    require_wgp: bool = True,
) -> dict[str, Any]:
    """Verify static RDNA4/gfx1201 hardware safety invariants against ELF metadata & disassembly."""
    ginv = len(re.findall(r"\bglobal_inv\b", asm_txt)) if asm_txt is not None else 0
    scratch_ops = (
        len(re.findall(r"\bscratch_(?:load|store)_", asm_txt))
        if asm_txt is not None
        else 0
    )
    wmma_ops = len(re.findall(r"\bv_wmma_", asm_txt)) if asm_txt is not None else 0
    wait_alu_ops = len(re.findall(r"\bs_wait_alu\b", asm_txt)) if asm_txt is not None else 0

    violations: list[str] = []
    if meta["vgpr"] > max_vgpr:
        violations.append(f"vgpr={meta['vgpr']} > {max_vgpr}")
    if meta["scratch"] != 0 or scratch_ops != 0:
        violations.append(f"scratch={meta['scratch']}B (ops={scratch_ops}) != 0")
    if require_wgp and meta.get("wgp_mode") != 1:
        violations.append(f"wgp_mode={meta.get('wgp_mode')} != 1")
    if ginv != 0:
        violations.append(f"global_inv={ginv} != 0")
    if meta["lds"] > max_lds:
        violations.append(f"lds={meta['lds']} > {max_lds}")

    return {
        "ok": len(violations) == 0,
        "violations": violations,
        "global_inv": ginv,
        "scratch_ops": scratch_ops,
        "wmma_ops": wmma_ops,
        "wait_alu_ops": wait_alu_ops,
    }


def compile_hip_to_asm(
    prg: str,
    arch: str = "gfx1201",
    wgp_mode: bool = True,
    extra_opts: Optional[list[str]] = None,
    extra_cg_opts: Optional[list[str]] = None,
) -> tuple[bytes, str]:
    """Compile HIP source offline via libamd_comgr -> (executable ELF bytes, AMDGPU .s assembly)."""
    cg = _get_comgr()
    d = cg.dll

    ai = amd_comgr_action_info_t()
    cg.check(d.amd_comgr_create_action_info(ctypes.byref(ai)))
    cg.check(d.amd_comgr_action_info_set_language(ai, cg.LANGUAGE_HIP))
    cg.check(d.amd_comgr_action_info_set_isa_name(ai, b"amdgcn-amd-amdhsa--" + arch.encode()))
    cg.check(d.amd_comgr_action_info_set_logging(ai, True))

    ds_src = amd_comgr_data_set_t()
    ds_bc = amd_comgr_data_set_t()
    ds_asm = amd_comgr_data_set_t()
    ds_reloc = amd_comgr_data_set_t()
    ds_exec = amd_comgr_data_set_t()
    d_src = amd_comgr_data_t()

    try:
        for ds in (ds_src, ds_bc, ds_asm, ds_reloc, ds_exec):
            cg.check(d.amd_comgr_create_data_set(ctypes.byref(ds)))
        cg.check(d.amd_comgr_create_data(cg.DATA_KIND_SOURCE, ctypes.byref(d_src)))
        raw = prg.encode("utf-8")
        cg.check(d.amd_comgr_set_data(d_src, len(raw), raw))
        cg.check(d.amd_comgr_set_data_name(d_src, b"<null>"))
        cg.check(d.amd_comgr_data_set_add(ds_src, d_src))

        cm_flag = "-mno-cumode" if wgp_mode else "-mcumode"
        options = [
            "-O3", cm_flag, "--hip-version=6.0.32830",
            "-DHIP_VERSION_MAJOR=6", "-DHIP_VERSION_MINOR=0", "-DHIP_VERSION_PATCH=32830",
            "-D__HIPCC_RTC__", "-std=c++14", "-nogpuinc", "-Wno-gnu-line-marker",
            "-Wno-missing-prototypes", f"--offload-arch={arch}",
            "-I/opt/rocm/include", "-Xclang", "-disable-llvm-passes",
            "-Xclang", "-aux-triple", "-Xclang", "x86_64-unknown-linux-gnu",
        ]
        if extra_opts:
            options.extend(extra_opts)
        cg.set_options(ai, " ".join(options).encode("utf-8"))
        st = d.amd_comgr_do_action(cg.ACTION_COMPILE_SOURCE_WITH_DEVICE_LIBS_TO_BC, ai, ds_src, ds_bc)
        if st != 0:
            log = cg.get_data(ds_bc, cg.DATA_KIND_LOG).decode("utf-8", "replace")
            raise RuntimeError(f"HIP compile failed:\n{log}")

        cg_opts = ["-O3", "-mllvm", "-amdgpu-internalize-symbols", cm_flag]
        if extra_cg_opts:
            cg_opts.extend(extra_cg_opts)
        cg.set_options(ai, " ".join(cg_opts).encode("utf-8"))

        st = d.amd_comgr_do_action(cg.ACTION_CODEGEN_BC_TO_ASSEMBLY, ai, ds_bc, ds_asm)
        if st != 0:
            log = cg.get_data(ds_asm, cg.DATA_KIND_LOG).decode("utf-8", "replace")
            raise RuntimeError(f"Codegen BC->ASM failed:\n{log}")
        asm_txt = cg.get_data(ds_asm, cg.DATA_KIND_SOURCE).decode("utf-8", "replace")

        st = d.amd_comgr_do_action(cg.ACTION_CODEGEN_BC_TO_RELOCATABLE, ai, ds_bc, ds_reloc)
        if st != 0:
            log = cg.get_data(ds_reloc, cg.DATA_KIND_LOG).decode("utf-8", "replace")
            raise RuntimeError(f"Codegen BC->OBJ failed:\n{log}")

        cg.set_options(ai, b"")
        st = d.amd_comgr_do_action(cg.ACTION_LINK_RELOCATABLE_TO_EXECUTABLE, ai, ds_reloc, ds_exec)
        if st != 0:
            log = cg.get_data(ds_exec, cg.DATA_KIND_LOG).decode("utf-8", "replace")
            raise RuntimeError(f"Link OBJ->ELF failed:\n{log}")
        elf = cg.get_data(ds_exec, cg.DATA_KIND_EXECUTABLE)
        return elf, asm_txt
    finally:
        if d_src.handle:
            d.amd_comgr_release_data(d_src)
        for ds in (ds_src, ds_bc, ds_asm, ds_reloc, ds_exec):
            if ds.handle:
                d.amd_comgr_destroy_data_set(ds)
        if ai.handle:
            d.amd_comgr_destroy_action_info(ai)


def assemble_asm_to_elf(asm_txt: str, arch: str = "gfx1201") -> bytes:
    """Assemble AMDGPU .s text -> relocatable .o -> executable ELF via libamd_comgr."""
    cg = _get_comgr()
    d = cg.dll

    ai = amd_comgr_action_info_t()
    cg.check(d.amd_comgr_create_action_info(ctypes.byref(ai)))
    cg.check(d.amd_comgr_action_info_set_language(ai, cg.LANGUAGE_HIP))
    cg.check(d.amd_comgr_action_info_set_isa_name(ai, b"amdgcn-amd-amdhsa--" + arch.encode()))
    cg.check(d.amd_comgr_action_info_set_logging(ai, True))

    ds_src = amd_comgr_data_set_t()
    ds_reloc = amd_comgr_data_set_t()
    ds_exec = amd_comgr_data_set_t()
    d_src = amd_comgr_data_t()

    try:
        for ds in (ds_src, ds_reloc, ds_exec):
            cg.check(d.amd_comgr_create_data_set(ctypes.byref(ds)))
        cg.check(d.amd_comgr_create_data(cg.DATA_KIND_SOURCE, ctypes.byref(d_src)))
        raw = asm_txt.encode("utf-8")
        cg.check(d.amd_comgr_set_data(d_src, len(raw), raw))
        cg.check(d.amd_comgr_set_data_name(d_src, b"patched.s"))
        cg.check(d.amd_comgr_data_set_add(ds_src, d_src))

        st = d.amd_comgr_do_action(cg.ACTION_ASSEMBLE_SOURCE_TO_RELOCATABLE, ai, ds_src, ds_reloc)
        if st != 0:
            log = cg.get_data(ds_reloc, cg.DATA_KIND_LOG).decode("utf-8", "replace")
            raise RuntimeError(f"ASM assemble failed:\n{log}")

        cg.set_options(ai, b"")
        st = d.amd_comgr_do_action(cg.ACTION_LINK_RELOCATABLE_TO_EXECUTABLE, ai, ds_reloc, ds_exec)
        if st != 0:
            log = cg.get_data(ds_exec, cg.DATA_KIND_LOG).decode("utf-8", "replace")
            raise RuntimeError(f"Link OBJ->ELF failed:\n{log}")
        return cg.get_data(ds_exec, cg.DATA_KIND_EXECUTABLE)
    finally:
        if d_src.handle:
            d.amd_comgr_release_data(d_src)
        for ds in (ds_src, ds_reloc, ds_exec):
            if ds.handle:
                d.amd_comgr_destroy_data_set(ds)
        if ai.handle:
            d.amd_comgr_destroy_action_info(ai)


def compile_hip_wgp(
    prg: str,
    arch: str = "gfx1201",
    wgp: bool = True,
    want_asm: bool = False,
    extra_cg_opts: str = "",
    use_cache: bool = True,
) -> tuple[bytes, Optional[str], dict[str, Any]]:
    """Compile HIP source to gfx1201 ELF with -mno-cumode (WGP mode) or -mcumode (CU mode).

    Enforces hard RDNA4 hardware safety gates: scratch == 0, vgpr <= 128, lds <= 65536.
    """
    cache_db = get_cache_db_path()
    cache_key: Optional[str] = None
    if use_cache and not want_asm:
        cache_key = hashlib.sha256(f"v2|{arch}|{int(wgp)}|{extra_cg_opts}|{prg}".encode("utf-8")).hexdigest()
        conn = sqlite3.connect(str(cache_db), timeout=30.0)
        try:
            conn.execute("CREATE TABLE IF NOT EXISTS elfs (k TEXT PRIMARY KEY, elf BLOB)")
            row = conn.execute("SELECT elf FROM elfs WHERE k=?", (cache_key,)).fetchone()
            if row is not None:
                elf = bytes(row[0])
                return elf, None, parse_elf_meta(elf)
        finally:
            conn.close()

    extra_cg_list = [tok for tok in extra_cg_opts.split() if tok]
    if want_asm:
        elf, asm_txt = compile_hip_to_asm(
            prg, arch=arch, wgp_mode=wgp, extra_cg_opts=extra_cg_list
        )
    else:
        cg = _get_comgr()
        d = cg.dll
        ai = amd_comgr_action_info_t()
        cg.check(d.amd_comgr_create_action_info(ctypes.byref(ai)))
        cg.check(d.amd_comgr_action_info_set_language(ai, cg.LANGUAGE_HIP))
        cg.check(d.amd_comgr_action_info_set_isa_name(ai, b"amdgcn-amd-amdhsa--" + arch.encode()))
        cg.check(d.amd_comgr_action_info_set_logging(ai, True))

        ds_src = amd_comgr_data_set_t()
        ds_bc = amd_comgr_data_set_t()
        ds_reloc = amd_comgr_data_set_t()
        ds_exec = amd_comgr_data_set_t()
        d_src = amd_comgr_data_t()
        try:
            for ds in (ds_src, ds_bc, ds_reloc, ds_exec):
                cg.check(d.amd_comgr_create_data_set(ctypes.byref(ds)))
            cg.check(d.amd_comgr_create_data(cg.DATA_KIND_SOURCE, ctypes.byref(d_src)))
            raw = prg.encode("utf-8")
            cg.check(d.amd_comgr_set_data(d_src, len(raw), raw))
            cg.check(d.amd_comgr_set_data_name(d_src, b"<null>"))
            cg.check(d.amd_comgr_data_set_add(ds_src, d_src))

            cm_flag = "-mno-cumode" if wgp else "-mcumode"
            options = [
                "-O3", cm_flag, "--hip-version=6.0.32830",
                "-DHIP_VERSION_MAJOR=6", "-DHIP_VERSION_MINOR=0", "-DHIP_VERSION_PATCH=32830",
                "-D__HIPCC_RTC__", "-std=c++14", "-nogpuinc", "-Wno-gnu-line-marker",
                "-Wno-missing-prototypes", f"--offload-arch={arch}",
                "-I/opt/rocm/include", "-Xclang", "-disable-llvm-passes",
                "-Xclang", "-aux-triple", "-Xclang", "x86_64-unknown-linux-gnu",
            ]
            cg.set_options(ai, " ".join(options).encode("utf-8"))
            st = d.amd_comgr_do_action(cg.ACTION_COMPILE_SOURCE_WITH_DEVICE_LIBS_TO_BC, ai, ds_src, ds_bc)
            if st != 0:
                log = cg.get_data(ds_bc, cg.DATA_KIND_LOG).decode("utf-8", "replace")
                raise RuntimeError(f"HIP compile failed:\n{log}")

            cg_opts = ["-O3", "-mllvm", "-amdgpu-internalize-symbols", cm_flag] + extra_cg_list
            cg.set_options(ai, " ".join(cg_opts).encode("utf-8"))
            st = d.amd_comgr_do_action(cg.ACTION_CODEGEN_BC_TO_RELOCATABLE, ai, ds_bc, ds_reloc)
            if st != 0:
                log = cg.get_data(ds_reloc, cg.DATA_KIND_LOG).decode("utf-8", "replace")
                raise RuntimeError(f"Codegen BC->OBJ failed:\n{log}")

            cg.set_options(ai, b"")
            st = d.amd_comgr_do_action(cg.ACTION_LINK_RELOCATABLE_TO_EXECUTABLE, ai, ds_reloc, ds_exec)
            if st != 0:
                log = cg.get_data(ds_exec, cg.DATA_KIND_LOG).decode("utf-8", "replace")
                raise RuntimeError(f"Link OBJ->ELF failed:\n{log}")
            elf = cg.get_data(ds_exec, cg.DATA_KIND_EXECUTABLE)
            asm_txt = None
        finally:
            if d_src.handle:
                d.amd_comgr_release_data(d_src)
            for ds in (ds_src, ds_bc, ds_reloc, ds_exec):
                if ds.handle:
                    d.amd_comgr_destroy_data_set(ds)
            if ai.handle:
                d.amd_comgr_destroy_action_info(ai)

    meta = parse_elf_meta(elf)
    if meta["scratch"] != 0:
        raise RuntimeError(f"FATAL: scratch spill ({meta['scratch']} B) in {meta['name']}!")
    if meta["vgpr"] > 128:
        raise RuntimeError(f"FATAL: VGPR {meta['vgpr']} > 128 in {meta['name']}!")
    if meta["lds"] > 65536:
        raise RuntimeError(f"FATAL: LDS {meta['lds']} > 65536 in {meta['name']}!")

    if cache_key is not None:
        conn = sqlite3.connect(str(cache_db), timeout=30.0)
        try:
            conn.execute("CREATE TABLE IF NOT EXISTS elfs (k TEXT PRIMARY KEY, elf BLOB)")
            conn.execute("INSERT OR REPLACE INTO elfs (k, elf) VALUES (?, ?)", (cache_key, elf))
            conn.commit()
        finally:
            conn.close()
    return elf, asm_txt, meta


if __name__ == "__main__":
    # Quick offline self-check of WGP mode bit on a single kernel from kernels/dense.hip
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    common_src = (repo_root / "kernels/common.hiph").read_text(encoding="utf-8")
    dense_src = (repo_root / "kernels/dense.hip").read_text(encoding="utf-8")
    dense_src = re.sub(r'#include\s+"common\.hiph"', "", dense_src)
    maj, minv, path = comgr_version()
    print(f"libamd_comgr {maj}.{minv} ({path})")
    for wgp_flag in (False, True):
        _elf, asm, meta = compile_hip_wgp(
            "#define KERN_shexp_swiglu_fwht_g128 1\n" + common_src + "\n" + dense_src,
            wgp=wgp_flag,
            want_asm=True,
            use_cache=False,
        )
        m_wgp = re.search(r"\.amdhsa_workgroup_processor_mode\s+(\d+)", asm or "")
        print(f"wgp={wgp_flag}: meta={meta}, asm_wgp_mode={m_wgp.group(1) if m_wgp else 'N/A'}")
