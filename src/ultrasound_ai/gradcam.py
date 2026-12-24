import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
    """Compute Grad-CAM saliency maps for CNN explainability on ultrasound scans."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._handles = [
            target_layer.register_forward_hook(self._save_activation),
            target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, _module: nn.Module, _inp: tuple, output: torch.Tensor) -> None:
        self.activations = output.detach()

    def _save_gradient(self, _module: nn.Module, _grad_in: tuple, grad_out: tuple) -> None:
        self.gradients = grad_out[0].detach()

    def generate(self, input_tensor: torch.Tensor, target_class: int | None = None) -> torch.Tensor:
        self.model.zero_grad()
        logits = self.model(input_tensor)
        if target_class is None:
            target_class = int(logits.argmax(dim=1).item())
        score = logits[:, target_class].sum()
        score.backward()

        assert self.activations is not None and self.gradients is not None
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=input_tensor.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze(0).squeeze(0)
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam.cpu()

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
