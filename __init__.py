"""Automatic local Krea 2 specialization. Create DISABLED here and restart for stock ComfyUI."""

# ruff: noqa: N999  # ComfyUI package folder follows the local plugin naming convention.
import functools
import hashlib
import logging
import os
from pathlib import Path

NODE_CLASS_MAPPINGS = {}
log = logging.getLogger("Krea2.SM75")
root = Path(__file__).resolve().parent


def install():
    if (
        not __debug__
        or (root / "DISABLED").exists()
        or os.getenv("KREA2_SM75_DISABLE") == "1"
    ):
        log.info("[Krea2-SM75] disabled")
        return
    import torch

    if (
        str(torch.__version__) != "2.13.0+cu130"
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (7, 5)
    ):
        log.warning(
            "[Krea2-SM75] different hardware or PyTorch, retaining stock attention"
        )
        return
    from importlib.metadata import version

    import comfy.model_management as mm
    from comfy.ldm.flux import math as rope
    from comfy.ldm.krea2 import model
    from comfy.ldm.modules import attention as attn

    if (
        version("comfy-kitchen") not in ("0.2.42", "0.2.45")
        or model.optimized_attention_masked is not attn.attention_pytorch
    ):
        log.warning("[Krea2-SM75] untested backend, retaining stock attention")
        return
    for module, digests in [
        (
            model,
            (
                "d0291a490a6cdd53f1de773c705f5c8b50d60ebbbf585d60c4dfe34ca793d78d",
                "0adcf751ef93b9d799f99e2226677079ea2230836954c41d962da1bdee19c56d",
            ),
        ),
        (
            rope,
            ("142d86d8e87792eaf06606ef86665874ce2476d155db678f2b0ee994549b4354",),
        ),
        (
            attn,
            (
                "2e688c4c96ba10915c7ca847ea692faea3be4b9c2605d74d785b7abb23ee2502",
                "81337298133e7190fdc343896906ec5903c936b5ad102d116657f236de11155a",
            ),
        ),
    ]:
        if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() not in digests:
            log.warning(
                "[Krea2-SM75] %s changed, retaining stock attention", module.__name__
            )
            return
    old = model.Attention.forward
    if getattr(old, "_sm75", False) or old.__code__.co_filename != model.__file__:
        log.warning("[Krea2-SM75] existing attention override, skipping")
        return
    from . import edge_ops, grouped

    checked = {}
    count = 0

    def project(x, norm, freqs):
        scale = mm.cast_to(norm.scale, device=x.device, dtype=torch.float32) + 1.0
        return edge_ops.norm_rope(x, scale, freqs, norm.eps, 1)

    def supports(layer, x, freqs, mask, opts):
        if (
            layer.heads != 48
            or layer.kvheads != 12
            or layer.headdim != 128
            or layer.training
            or type(x) is not torch.Tensor
            or x.ndim != 3
            or x.shape[0] != 1
            or x.shape[2] != 6144
            or not x.is_cuda
            or x.dtype != torch.float16
            or not torch.is_inference_mode_enabled()
            or torch.compiler.is_compiling()
            or torch.cuda.get_device_capability(x.device) != (7, 5)
            or torch.cuda.is_current_stream_capturing()
            or mm.in_training
            or not torch.backends.cuda.mem_efficient_sdp_enabled()
            or model.optimized_attention_masked is not attn.attention_pytorch
            or attn.attention_pytorch.container_function is not None
            or layer.comfy_attention.function is not None
            or opts.get("patches")
            or opts.get("patches_replace")
            or "optimized_attention_override" in opts
            or type(layer.qknorm) is not model.QKNorm
            or type(layer.qknorm.qnorm) is not model.RMSNorm
            or type(layer.qknorm.knorm) is not model.RMSNorm
            or model.apply_rope is not rope.apply_rope
        ):
            return False
        n = x.shape[1]
        if not (
            2048 <= n <= 12288
            and type(freqs) is torch.Tensor
            and freqs.shape == (1, 1, n, 64, 2, 2)
            and freqs.device == x.device
            and freqs.dtype == torch.float32
            and freqs.is_contiguous()
            and freqs.data_ptr() % 16 == 0
        ):
            return False
        for mod in (layer.qknorm, layer.qknorm.qnorm, layer.qknorm.knorm):
            if mod._forward_hooks or mod._forward_pre_hooks or "forward" in vars(mod):
                return False
        return mask is None or (
            type(mask) is torch.Tensor
            and mask.shape == (1, 1, n, n)
            and mask.device == x.device
            and mask.dtype == torch.float16
            and mask.is_contiguous()
            and mask.data_ptr() % 16 == 0
        )

    @functools.wraps(old)
    def forward(self, x, freqs=None, mask=None, transformer_options=None):
        opts = {} if transformer_options is None else transformer_options
        if not supports(self, x, freqs, mask, opts):
            return old(self, x, freqs, mask, opts)
        n = x.shape[1]
        key = (x.device, n, mask is not None)
        if checked.get(key) is False:
            return old(self, x, freqs, mask, opts)
        try:
            return accelerated(self, x, freqs, mask, opts, n, key)
        except torch.cuda.OutOfMemoryError:
            checked[key] = False
            log.warning("[Krea2-SM75] insufficient VRAM L=%d, retrying stock", n)
        return old(self, x, freqs, mask, opts)

    def accelerated(self, x, freqs, mask, opts, n, key):
        nonlocal count
        q0, k0, v, g = self.wq(x), self.wk(x), self.wv(x), self.gate(x)
        if not all(
            t.is_contiguous()
            and t.dtype == x.dtype
            and t.device == x.device
            and t.data_ptr() % 16 == 0
            and t.shape == (1, n, d)
            for t, d in zip((q0, k0, v, g), (6144, 1536, 1536, 6144), strict=True)
        ):
            return old(self, x, freqs, mask, opts)
        v = v.view(1, n, 12, 128).transpose(1, 2)
        q = project(q0, self.qknorm.qnorm, freqs)
        k = project(k0, self.qknorm.knorm, freqs)
        if key in checked:
            del q0, k0
        out = grouped.attention(q, k, v, mask)
        del q, k
        out = edge_ops.apply_gate(out, g)
        if key not in checked:
            # One complete pre-output comparison per device, sequence length and bias type.
            qr, kr = self.qknorm(
                q0.view(1, n, 48, 128).transpose(1, 2),
                k0.view(1, n, 12, 128).transpose(1, 2),
            )
            qr, kr = model.apply_rope(qr, kr, freqs)
            ref = (
                attn.attention_pytorch(
                    qr,
                    kr.repeat_interleave(4, 1),
                    v.repeat_interleave(4, 1),
                    48,
                    mask=mask,
                    skip_reshape=True,
                    transformer_options=opts,
                )
                * g.sigmoid()
            )
            ok = torch.equal(ref.view(torch.int16), out.view(torch.int16))
            checked[key] = ok
            if not ok:
                log.warning(
                    "[Krea2-SM75] mismatch L=%d bias=%s, using stock",
                    n,
                    mask is not None,
                )
                return self.wo(ref)
            del ref, qr, kr, q0, k0
            log.info("[Krea2-SM75] verified L=%d bias=%s", n, mask is not None)
        count += 1
        if count % 224 == 0:
            log.info(
                "[Krea2-SM75] accelerated=%d L=%d bias=%s", count, n, mask is not None
            )
        return self.wo(out)

    forward._sm75 = True
    model.Attention.forward = forward
    log.info("[Krea2-SM75] ready, guarded FP16 attention")
    try:
        from .block_patch import install as install_blocks

        install_blocks()
    except (ImportError, RuntimeError, OSError, AttributeError) as err:
        log.warning("[Krea2-SM75] block kernels unavailable: %s", err)
    try:
        from .int8_patch import install as install_int8

        install_int8()
    except (ImportError, RuntimeError, OSError, AttributeError) as err:
        log.warning("[Krea2-SM75] INT8 specialization unavailable: %s", err)


try:
    install()
except (ImportError, RuntimeError, OSError, AttributeError) as err:
    log.warning("[Krea2-SM75] initialization skipped: %s", err)
