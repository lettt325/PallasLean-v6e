"""tpuverify: Python frontend of PallasLean (Cloud TPU Pallas kernel verification).

Supports **TPU v6e (Trillium)** as the first-class default target while
maintaining full backward compatibility with **TPU v7x (`TPU7x`)**.
"""
from __future__ import annotations

from importlib import import_module

from .arch import DEFAULT_TARGET, TPU_V6E, TPU_V7X, TPUArchSpec, get_arch

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # mosaic
    "MosaicSummary": (".mosaic", "MosaicSummary"),
    "MosaicV7xSummary": (".mosaic", "MosaicV7xSummary"),
    "V6E_VMEM_CAPACITY_BYTES": (".mosaic", "V6E_VMEM_CAPACITY_BYTES"),
    "V6E_SCOPED_VMEM_DEFAULT_BYTES": (".mosaic", "V6E_SCOPED_VMEM_DEFAULT_BYTES"),
    "V6E_SMEM_CAPACITY_BYTES": (".mosaic", "V6E_SMEM_CAPACITY_BYTES"),
    "V7X_VMEM_CAPACITY_BYTES": (".mosaic", "V7X_VMEM_CAPACITY_BYTES"),
    "V7X_SMEM_CAPACITY_BYTES": (".mosaic", "V7X_SMEM_CAPACITY_BYTES"),
    "analyze_mosaic": (".mosaic", "analyze_mosaic"),
    "analyze_v7x_mosaic": (".mosaic", "analyze_v7x_mosaic"),
    "clear_cache": (".mosaic", "clear_cache"),
    "export": (".mosaic", "export"),
    "tpu_context": (".mosaic", "tpu_context"),
    "tpu_v6e_context": (".mosaic", "tpu_v6e_context"),
    "tpu_v7x_context": (".mosaic", "tpu_v7x_context"),
    # extract (import `extract` from `tpuverify.extract` to avoid shadowing submodule)
    "Block": (".extract", "Block"),
    "KernelModel": (".extract", "KernelModel"),
    # obligations (requires z3)
    "Result": (".obligations", "Result"),
    "check_kernel": (".obligations", "check_kernel"),
    # llo_verify
    "LLOSummary": (".llo_verify", "LLOSummary"),
    "collect_llo_summaries": (".llo_verify", "collect_llo_summaries"),
    "parse_final_bundles": (".llo_verify", "parse_final_bundles"),
    # roundoff
    "AttnShape": (".roundoff", "AttnShape"),
    "DivModel": (".roundoff", "DivModel"),
    "Exp2Model": (".roundoff", "Exp2Model"),
    "ExpModel": (".roundoff", "ExpModel"),
    "dtype_chain": (".roundoff", "dtype_chain"),
    "exp2_rel": (".roundoff", "exp2_rel"),
    "exp_rel": (".roundoff", "exp_rel"),
    "gmm_roundoff": (".roundoff", "gmm_roundoff"),
    "load_v6e_calibration": (".roundoff", "load_v6e_calibration"),
    "online_exp2_normalized": (".roundoff", "online_exp2_normalized"),
    "online_normalized": (".roundoff", "online_normalized"),
    "qk_norm_rope_roundoff": (".roundoff", "qk_norm_rope_roundoff"),
    "softmax_then_pv": (".roundoff", "softmax_then_pv"),
    # cert_gen
    "generate_certificates_lean": (".cert_gen", "generate_certificates_lean"),
}

__all__ = [
    "DEFAULT_TARGET",
    "TPU_V6E",
    "TPU_V7X",
    "TPUArchSpec",
    "get_arch",
    *_LAZY_EXPORTS.keys(),
]


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        mod_name, attr_name = _LAZY_EXPORTS[name]
        mod = import_module(mod_name, __name__)
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
