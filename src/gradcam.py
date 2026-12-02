"""Grad-CAM visualisation for the character CNN.

The implementation is intentionally dependency-free (apart from PyTorch):
it hooks the last convolutional feature map and weights each channel by
the gradient of the predicted class score.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .cnn import QalamCNN


class GradCAM:
    def __init__(self, model: QalamCNN, layer: torch.nn.Module) -> None:
        self.model = model
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        layer.register_forward_hook(self._forward_hook)
        layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, inputs, output) -> None:
        self.activations = output

    def _backward_hook(self, module, grad_input, grad_output) -> None:
        self.gradients = grad_output[0]

    def __call__(self, image: torch.Tensor, class_index: int | None = None) -> np.ndarray:
        """Return a 32x32 heat map in [0, 1] for one (1, 1, 32, 32) image."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        logits = self.model(image)
        if class_index is None:
            class_index = int(logits.argmax(dim=1).item())
        score = logits[0, class_index]
        score.backward()

        assert self.activations is not None and self.gradients is not None
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(32, 32), mode="bilinear", align_corners=False)
        cam = cam.squeeze().detach().cpu().numpy()
        cam -= cam.min()
        peak = cam.max()
        if peak > 0:
            cam /= peak
        return cam
