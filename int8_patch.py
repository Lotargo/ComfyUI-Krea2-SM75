"""Install the exact 0-ULP SM75 INT8 ConvRot specialization for Krea 2.

Combines two bit-exact optimizations verified at runtime against stock comfy-kitchen:
1. Shared ConvRot256 INT8 activation quantization across sibling projections
   (Attention wq/wk/wv/gate 4x->1x and SwiGLU gate/up 2x->1x).
2. Fused Turing INT8 Tensor Core GEMM with scale epilogue
   (cutlass_turing_int8_dequant) across all verified Krea 2 matrix shapes,
   avoiding cuBLAS int32 buffer allocation and separate dequantize passes.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import functools
import hashlib
from importlib.metadata import version
import logging
import os
from pathlib import Path

import torch

log = logging.getLogger("Krea2.SM75")
root = Path(__file__).resolve().parent
MODEL_SHA256S = (
    "d0291a490a6cdd53f1de773c705f5c8b50d60ebbbf585d60c4dfe34ca793d78d",
    "0adcf751ef93b9d799f99e2226677079ea2230836954c41d962da1bdee19c56d",
)
_SCOPE_VAR: ContextVar = ContextVar("krea2_sm75_int8_scope", default=None)


class _Int8Scope:
    def __init__(self, x: torch.Tensor):
        # Retain a reference to x so the caching allocator cannot alias its pointer.
        self.tensor = x
        self.pointer = x.data_ptr()
        self.dtype = x.dtype
        self.device = x.device
        self.elements = x.numel()
        self.width = x.shape[-1]
        self.stream = torch.cuda.current_stream(x.device).cuda_stream
        self.values: dict = {}

    def matches(self, x: torch.Tensor) -> bool:
        return (
            x.is_contiguous()
            and x.dtype == self.dtype
            and x.device == self.device
            and x.data_ptr() == self.pointer
            and x.numel() == self.elements
            and x.shape[-1] == self.width
            and torch.cuda.current_stream(x.device).cuda_stream == self.stream
        )


@contextmanager
def _int8_scope(x: torch.Tensor):
    token = _SCOPE_VAR.set(_Int8Scope(x))
    try:
        yield
    finally:
        _SCOPE_VAR.reset(token)


def install():
    if (
        not __debug__
        or (root / "DISABLED").exists()
        or os.getenv("KREA2_SM75_DISABLE") == "1"
        or os.getenv("KREA2_SM75_INT8_DISABLE") == "1"
    ):
        log.info("[Krea2-SM75] INT8 exact path disabled")
        return
    if (
        str(torch.__version__) != "2.13.0+cu130"
        or version("comfy-kitchen") not in ("0.2.42", "0.2.45")
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (7, 5)
    ):
        log.warning("[Krea2-SM75] untested runtime, retaining stock INT8 operations")
        return

    import comfy.model_management as mm
    from comfy.ldm.krea2 import model
    from comfy_kitchen.backends import cuda as ck_cuda

    if hashlib.sha256(Path(model.__file__).read_bytes()).hexdigest() not in MODEL_SHA256S:
        log.warning("[Krea2-SM75] Krea 2 source changed, retaining stock INT8 operations")
        return
    if not (
        hasattr(ck_cuda, "int8_linear")
        and hasattr(ck_cuda, "_int8_linear_turing_quantized")
        and hasattr(ck_cuda, "quantize_int8_rowwise_convrot64")
        and hasattr(ck_cuda, "_cuda_device_should_use_turing_kernels")
        and hasattr(ck_cuda, "_int8_weight_scale_arg")
        and hasattr(ck_cuda, "_convrot_fused_shared_memory_fits")
        and hasattr(ck_cuda, "_C")
        and hasattr(ck_cuda._C, "cutlass_turing_int8_dequant")
    ):
        log.warning("[Krea2-SM75] comfy-kitchen Turing INT8 API unavailable, skipping")
        return

    old_int8_linear = ck_cuda.int8_linear
    if getattr(old_int8_linear, "_krea2_sm75_int8", False):
        return
    old_attn_fwd = model.Attention.forward
    old_swiglu_fwd = model.SwiGLU.forward

    checked: dict = {}
    counts = {"calls": 0, "cache_hits": 0, "turing_gemm": 0}

    def _compatible(x: torch.Tensor) -> bool:
        return (
            type(x) is torch.Tensor
            and x.is_cuda
            and x.dtype == torch.float16
            and x.is_contiguous()
            and not x.requires_grad
            and torch.is_inference_mode_enabled()
            and not mm.in_training
            and not torch.compiler.is_compiling()
            and ck_cuda._cuda_device_should_use_turing_kernels(x.get_device())
            and not torch.cuda.is_current_stream_capturing()
        )

    def _quantize_or_hit(x_2d: torch.Tensor, x_orig: torch.Tensor, group_size: int):
        scope = _SCOPE_VAR.get()
        if scope is not None and scope.matches(x_orig):
            key = (group_size, x_2d.shape)
            hit = scope.values.get(key)
            if hit is not None:
                counts["cache_hits"] += 1
                return hit
            pair = ck_cuda.quantize_int8_rowwise_convrot64(x_2d, group_size)
            scope.values[key] = pair
            return pair
        return ck_cuda.quantize_int8_rowwise_convrot64(x_2d, group_size)

    @functools.wraps(old_int8_linear)
    def exact_int8_linear(
        x,
        weight,
        weight_scale,
        bias=None,
        out_dtype=None,
        convrot=False,
        convrot_groupsize=256,
        input_act=None,
        input_act_weight=None,
        input_act_eps=0.0,
        residual=None,
        residual_scale=None,
    ):
        scope = _SCOPE_VAR.get()
        if (
            scope is None
            or not convrot
            or convrot_groupsize != 256
            or input_act not in (None, "none")
            or residual is not None
            or not _compatible(x)
            or not weight.is_cuda
            or weight.dtype != torch.int8
        ):
            return old_int8_linear(
                x,
                weight,
                weight_scale,
                bias=bias,
                out_dtype=out_dtype,
                convrot=convrot,
                convrot_groupsize=convrot_groupsize,
                input_act=input_act,
                input_act_weight=input_act_weight,
                input_act_eps=input_act_eps,
                residual=residual,
                residual_scale=residual_scale,
            )

        out_dt = out_dtype or x.dtype
        if out_dt != torch.float16:
            return old_int8_linear(
                x,
                weight,
                weight_scale,
                bias=bias,
                out_dtype=out_dtype,
                convrot=convrot,
                convrot_groupsize=convrot_groupsize,
                input_act=input_act,
                input_act_weight=input_act_weight,
                input_act_eps=input_act_eps,
                residual=residual,
                residual_scale=residual_scale,
            )

        orig_shape = x.shape
        k = orig_shape[-1]
        m = x.numel() // k
        n = weight.shape[0]
        if m <= 2 or k != weight.shape[1] or k % 256 != 0:
            return old_int8_linear(
                x,
                weight,
                weight_scale,
                bias=bias,
                out_dtype=out_dtype,
                convrot=convrot,
                convrot_groupsize=convrot_groupsize,
                input_act=input_act,
                input_act_weight=input_act_weight,
                input_act_eps=input_act_eps,
                residual=residual,
                residual_scale=residual_scale,
            )

        x_2d = x if x.ndim == 2 else x.view(m, k)
        if not ck_cuda._convrot_fused_shared_memory_fits(x_2d, k, convrot_groupsize):
            # Only fused convrot shapes (e.g. K=6144) take the exact cached path;
            # K=16384 still benefits from Turing fused GEMM when verified below.
            key = (x.device, m, n, k, out_dt, bias is not None, False)
            if checked.get(key) is False:
                return old_int8_linear(
                    x, weight, weight_scale, bias=bias, out_dtype=out_dtype,
                    convrot=convrot, convrot_groupsize=convrot_groupsize,
                    input_act=input_act, input_act_weight=input_act_weight,
                    input_act_eps=input_act_eps, residual=residual, residual_scale=residual_scale,
                )
            old_pref = ck_cuda._prefer_turing_fused_int8
            ck_cuda._prefer_turing_fused_int8 = lambda _m, _n, _k: True
            try:
                out = old_int8_linear(
                    x, weight, weight_scale, bias=bias, out_dtype=out_dtype,
                    convrot=convrot, convrot_groupsize=convrot_groupsize,
                    input_act=input_act, input_act_weight=input_act_weight,
                    input_act_eps=input_act_eps, residual=residual, residual_scale=residual_scale,
                )
            finally:
                ck_cuda._prefer_turing_fused_int8 = old_pref
            if key not in checked:
                stock = old_int8_linear(
                    x, weight, weight_scale, bias=bias, out_dtype=out_dtype,
                    convrot=convrot, convrot_groupsize=convrot_groupsize,
                    input_act=input_act, input_act_weight=input_act_weight,
                    input_act_eps=input_act_eps, residual=residual, residual_scale=residual_scale,
                )
                ok = torch.equal(stock.view(torch.int16), out.view(torch.int16))
                checked[key] = ok
                if not ok:
                    log.warning("[Krea2-SM75] INT8 mismatch shape=(%d,%d,%d), using stock", m, n, k)
                    return stock
                log.info("[Krea2-SM75] INT8 Turing GEMM verified shape=(%d,%d,%d)", m, n, k)
            counts["calls"] += 1
            counts["turing_gemm"] += 1
            return out

        key = (x.device, m, n, k, out_dt, bias is not None, True)
        if checked.get(key) is False:
            return old_int8_linear(
                x, weight, weight_scale, bias=bias, out_dtype=out_dtype,
                convrot=convrot, convrot_groupsize=convrot_groupsize,
                input_act=input_act, input_act_weight=input_act_weight,
                input_act_eps=input_act_eps, residual=residual, residual_scale=residual_scale,
            )

        w_contig = weight if weight.is_contiguous() else weight.contiguous()
        ws = ck_cuda._int8_weight_scale_arg(weight_scale, x.device)
        x_q, x_scale = _quantize_or_hit(x_2d, x, convrot_groupsize)
        out_2d = ck_cuda._int8_linear_turing_quantized(x_q, w_contig, x_scale, ws, bias, out_dt)
        if out_2d is None:
            checked[key] = False
            return old_int8_linear(
                x, weight, weight_scale, bias=bias, out_dtype=out_dtype,
                convrot=convrot, convrot_groupsize=convrot_groupsize,
                input_act=input_act, input_act_weight=input_act_weight,
                input_act_eps=input_act_eps, residual=residual, residual_scale=residual_scale,
            )
        out = out_2d if len(orig_shape) == 2 else out_2d.reshape(*orig_shape[:-1], n)
        if key not in checked:
            stock = old_int8_linear(
                x, weight, weight_scale, bias=bias, out_dtype=out_dtype,
                convrot=convrot, convrot_groupsize=convrot_groupsize,
                input_act=input_act, input_act_weight=input_act_weight,
                input_act_eps=input_act_eps, residual=residual, residual_scale=residual_scale,
            )
            ok = torch.equal(stock.view(torch.int16), out.view(torch.int16))
            checked[key] = ok
            if not ok:
                log.warning("[Krea2-SM75] INT8 cached mismatch shape=(%d,%d,%d), using stock", m, n, k)
                return stock
            log.info("[Krea2-SM75] INT8 cached Turing GEMM verified shape=(%d,%d,%d)", m, n, k)
        counts["calls"] += 1
        counts["turing_gemm"] += 1
        return out

    exact_int8_linear._krea2_sm75_int8 = True
    ck_cuda.int8_linear = exact_int8_linear

    @functools.wraps(old_attn_fwd)
    def scoped_attn_forward(self, x, freqs=None, mask=None, transformer_options=None):
        if _compatible(x) and x.shape[-1] == 6144:
            with _int8_scope(x):
                return old_attn_fwd(self, x, freqs, mask, transformer_options)
        return old_attn_fwd(self, x, freqs, mask, transformer_options)

    @functools.wraps(old_swiglu_fwd)
    def scoped_swiglu_forward(self, x):
        if _compatible(x) and x.shape[-1] == 6144:
            with _int8_scope(x):
                return old_swiglu_fwd(self, x)
        return old_swiglu_fwd(self, x)

    model.Attention.forward = scoped_attn_forward
    model.SwiGLU.forward = scoped_swiglu_forward
    log.info("[Krea2-SM75] ready, guarded 0-ULP INT8 ConvRot specialization")
    return {"counts": counts, "checked": checked}
