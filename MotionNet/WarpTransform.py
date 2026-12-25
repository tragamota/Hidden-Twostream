import torch
import torch.nn.functional as F


class WarpTransformation(torch.nn.Module):
    """Sample frame t+1 at (x + u, y + v) in pixel coordinates."""

    def _cache_grid(self, key, h, w, device):
        y, x = torch.meshgrid(
            torch.arange(h, device=device, dtype=torch.float32),
            torch.arange(w, device=device, dtype=torch.float32),
            indexing="ij",
        )
        # Match scalar division in the original warp. CUDA multiplies by
        # the reciprocal, which matters near integer sampling positions.
        dx, dy = max(w - 1, 1), max(h - 1, 1)
        grid = torch.stack((2 * x / dx - 1, 2 * y / dy - 1), dim=-1)
        scale = (2 / dx, 2 / dy) if device.type == "cuda" else (dx / 2, dy / 2)
        self.register_buffer(f"grid_{key}", grid.unsqueeze(0), persistent=False)
        self.register_buffer(f"scale_{key}", x.new_tensor(scale), persistent=False)

    def forward(self, image, flow):
        h, w = image.shape[-2:]
        key = f"{image.device.type}_{h}x{w}"
        if not hasattr(self, f"grid_{key}"):
            self._cache_grid(key, h, w, image.device)
        grid = getattr(self, f"grid_{key}")
        scale = getattr(self, f"scale_{key}")
        offsets = flow.movedim(1, -1)
        offsets = offsets * scale if image.is_cuda else offsets / scale
        # A single [1, H, W, 2] grid broadcasts across all frame pairs.
        return F.grid_sample(
            image, grid + offsets, mode="bilinear", padding_mode="zeros", align_corners=True
        )
