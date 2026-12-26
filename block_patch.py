"""Install the exact FP16 Krea 2 normalization and residual specializations."""

import functools
import hashlib
import logging
import os
from importlib.metadata import version
from pathlib import Path

import torch

log = logging.getLogger("Krea2.SM75")
root = Path(__file__).resolve().parent
MODEL_SHA256S = (
    "d0291a490a6cdd53f1de773c705f5c8b50d60ebbbf585d60c4dfe34ca793d78d",
    "0adcf751ef93b9d799f99e2226677079ea2230836954c41d962da1bdee19c56d",
)


def install():
    if (
        not __debug__
        or (root / "DISABLED").exists()
        or os.getenv("KREA2_SM75_DISABLE") == "1"
        or os.getenv("KREA2_SM75_BLOCKS_DISABLE") == "1"
    ):
        log.info("[Krea2-SM75] block kernels disabled")
        return
    if (
        str(torch.__version__) != "2.13.0+cu130"
        or version("comfy-kitchen") not in ("0.2.42", "0.2.45")
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (7, 5)
    ):
        log.warning("[Krea2-SM75] untested runtime, retaining stock block operations")
        return

    import comfy.model_management as mm
    from comfy.ldm.krea2 import model

    if hashlib.sha256(Path(model.__file__).read_bytes()).hexdigest() not in MODEL_SHA256S:
        log.warning("[Krea2-SM75] Krea 2 source changed, retaining stock block operations")
        return
    old_norm, old_block = model.RMSNorm.forward, model.SingleStreamBlock.forward
    if any(getattr(fn, "__code__", None) is None or fn.__code__.co_filename != model.__file__
           for fn in (old_norm, old_block)):
        log.warning("[Krea2-SM75] existing block override, skipping")
        return

    from . import block_ops as ops

    checked = {}
    counts = {"rmsnorm": 0, "rms_affine": 0, "residual": 0, "blocks": 0}

    def compatible(x):
        return (
            ops.eligible(x)
            and torch.is_inference_mode_enabled()
            and not mm.in_training
            and not torch.compiler.is_compiling()
            and torch.cuda.get_device_capability(x.device) == (7, 5)
            and not torch.cuda.is_current_stream_capturing()
        )

    def global_hooks():
        return (torch.nn.modules.module._global_forward_hooks
                or torch.nn.modules.module._global_forward_pre_hooks)

    def norm_allowed(module, x):
        return (type(module) is model.RMSNorm and not module.training
                and "forward" not in vars(module) and module.eps == 1e-5
                and type(module.scale) in (torch.Tensor, torch.nn.Parameter)
                and module.scale.shape == (x.shape[-1],)
                and not module._forward_hooks and not module._forward_pre_hooks)

    def weight_for(module, x):
        return mm.cast_to(module.scale, dtype=torch.float32, device=x.device) + 1.0

    def guarded(operation, stage, x, detail, accelerated, reference):
        key = (operation, stage, x.device, tuple(x.shape), detail)
        if checked.get(key) is False:
            return reference()
        out = None
        try:
            out = accelerated()
        except torch.cuda.OutOfMemoryError:
            checked[key] = False
            log.warning("[Krea2-SM75] %s insufficient VRAM shape=%s, using stock", operation, tuple(x.shape))
        if out is None:
            return reference()
        if key not in checked:
            stock = None
            try:
                stock = reference()
            except torch.cuda.OutOfMemoryError:
                checked[key] = False
                log.warning("[Krea2-SM75] %s could not verify shape=%s, using stock", operation, tuple(x.shape))
            if stock is None:
                del out
                return reference()
            ok = torch.equal(stock.view(torch.int16), out.view(torch.int16))
            checked[key] = ok and checked.get(key) is not False
            if not checked[key]:
                log.warning("[Krea2-SM75] %s mismatch stage=%s shape=%s, using stock",
                            operation, stage, tuple(x.shape))
                return stock
            log.info("[Krea2-SM75] %s verified stage=%s shape=%s", operation, stage, tuple(x.shape))
            del stock
        counts[operation] += 1
        return out

    @functools.wraps(old_norm)
    def norm_forward(self, x):
        if not compatible(x) or not norm_allowed(self, x) or global_hooks():
            return old_norm(self, x)
        return guarded("rmsnorm", "plain", x, self.eps,
                       lambda: ops.rmsnorm(x, weight_for(self, x), self.eps),
                       lambda: old_norm(self, x))

    def fused_norm(module, x, scale, shift, stage):
        if not (ops.eligible(x) and norm_allowed(module, x) and not global_hooks()
                and ops.broadcast(x, scale) and ops.broadcast(x, shift)):
            return (1 + scale) * module(x) + shift
        return guarded("rms_affine", stage, x, module.eps,
                       lambda: ops.rms_affine(x, weight_for(module, x), scale, shift, module.eps),
                       lambda: (1 + scale) * old_norm(module, x) + shift)

    def residual(x, activation, gate, stage):
        def reference():
            return x + gate * activation

        if (not ops.eligible(x) or not ops.eligible(activation) or activation.shape != x.shape
                or activation.device != x.device or not ops.broadcast(x, gate)):
            return reference()
        return guarded("residual", stage, x, None,
                       lambda: ops.gated_residual(x, activation, gate), reference)

    @functools.wraps(old_block)
    def block_forward(self, x, vec, freqs, mask=None, timestep_zero_index=None, transformer_options=None):
        opts = {} if transformer_options is None else transformer_options
        if (timestep_zero_index is not None or type(self) is not model.SingleStreamBlock
                or self.training or "forward" in vars(self) or not compatible(x)
                or x.ndim != 3 or x.shape[0] != 1 or x.shape[-1] != 6144
                or not norm_allowed(self.prenorm, x) or not norm_allowed(self.postnorm, x)
                or global_hooks()):
            return old_block(self, x, vec, freqs, mask, timestep_zero_index, opts)
        prescale, preshift, pregate, postscale, postshift, postgate = self.mod(vec)
        if not all(ops.broadcast(x, value) for value in (prescale, preshift, pregate, postscale, postshift, postgate)):
            x = x + pregate * self.attn((1 + prescale) * self.prenorm(x) + preshift, freqs, mask,
                                       transformer_options=opts)
            return x + postgate * self.mlp((1 + postscale) * self.postnorm(x) + postshift)
        pre = fused_norm(self.prenorm, x, prescale, preshift, "pre")
        attn = self.attn(pre, freqs, mask, transformer_options=opts)
        del pre
        x = residual(x, attn, pregate, "attention")
        del attn
        post = fused_norm(self.postnorm, x, postscale, postshift, "post")
        mlp = self.mlp(post)
        del post
        x = residual(x, mlp, postgate, "mlp")
        counts["blocks"] += 1
        if counts["blocks"] == 1 or counts["blocks"] % 224 == 0:
            log.info("[Krea2-SM75] block operations %s shape=%s", counts, tuple(x.shape))
        return x

    model.RMSNorm.forward = norm_forward
    model.SingleStreamBlock.forward = block_forward
    log.info("[Krea2-SM75] ready, guarded FP16 block operations")
    return {"counts": counts, "checked": checked}
