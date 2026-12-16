"""Açıklanabilirlik: Tekil model ve Ensemble için gerçek Ensemble Grad-CAM."""
import matplotlib
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


class GradCAM:
    """Topluluktaki tüm üyelerin son evrişim bloklarından Grad-CAM hesaplayıp ortalar."""

    def __init__(self, model):
        self.model = model
        layers = [m.last_conv_block for m in model.members] if hasattr(model, "members") else [model.last_conv_block]
        self.n_members = len(layers)
        self._acts: dict[int, torch.Tensor] = {}
        self._grads: dict[int, torch.Tensor] = {}

        for idx, layer in enumerate(layers):
            layer.register_forward_hook(self._make_fwd_hook(idx))
            layer.register_full_backward_hook(self._make_bwd_hook(idx))

    def _make_fwd_hook(self, idx: int):
        def hook(_m, _inp, out):
            self._acts[idx] = out
        return hook

    def _make_bwd_hook(self, idx: int):
        def hook(_m, _grad_in, grad_out):
            self._grads[idx] = grad_out[0]
        return hook

    def __call__(self, x: torch.Tensor, cls: int) -> np.ndarray:
        self._acts.clear()
        self._grads.clear()
        self.model.zero_grad(set_to_none=True)

        inp = x.detach().clone().requires_grad_(True)
        logits = self.model(inp)
        logits[0, cls].backward()

        cams = []
        for idx in range(self.n_members):
            act = self._acts[idx]
            grad = self._grads[idx]
            w = grad.mean(dim=(2, 3), keepdim=True)
            cam_i = F.relu((w * act).sum(1, keepdim=True))
            cam_i = F.interpolate(cam_i, size=x.shape[-2:], mode="bilinear", align_corners=False)
            c_min = cam_i.min()
            cam_i = (cam_i - c_min) / (cam_i.max() - c_min + 1e-8)
            cams.append(cam_i.detach())

        self._acts.clear()
        self._grads.clear()
        self.model.zero_grad(set_to_none=True)

        cam = torch.stack(cams).mean(0)[0, 0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.cpu().numpy()


def overlay_cam(gray: Image.Image, cam: np.ndarray, size: int = 240, alpha: float = 0.45) -> Image.Image:
    """Gri yüz görüntüsünün üzerine jet renk haritasıyla Grad-CAM ısı haritasını bindirir."""
    base = np.asarray(gray.convert("RGB").resize((size, size), Image.BICUBIC)) / 255.0
    cam_img = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((size, size), Image.BICUBIC)) / 255.0
    heat = matplotlib.colormaps["jet"](cam_img)[..., :3]
    return Image.fromarray(((1 - alpha) * base + alpha * heat).clip(0, 1).__mul__(255).astype(np.uint8))
