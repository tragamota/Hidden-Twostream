import torch
import torch.nn.functional as F

from torch import nn
if __package__:
    from .WarpTransform import WarpTransformation
else:
    from WarpTransform import WarpTransformation


class CharbonnierPenalty(nn.Module):
    def __init__(self):
        super(CharbonnierPenalty, self).__init__()

    def forward(self, x, epsilon=1e-3, alpha=0.4):
        return (x ** 2 + epsilon ** 2) ** alpha


class PixelwiseReconstructionLoss(nn.Module):
    charbonnier_penalty = CharbonnierPenalty()

    def __init__(self):
        super(PixelwiseReconstructionLoss, self).__init__()

    def forward(self, original, reconstructed, scaling=255):
        diff = original - reconstructed
        diff = diff * scaling

        return self.charbonnier_penalty(diff, alpha=0.4)


class SmoothnessLoss(nn.Module):
    charbonnier_penalty = CharbonnierPenalty()

    def __init__(self):
        super(SmoothnessLoss, self).__init__()

    def forward(self, flow: torch.Tensor):
        # Differentiate both components together. Sum u and v, then average
        # over frame pairs and pixels, preserving the original loss scale.
        dx = F.pad(flow.diff(dim=-1), (0, 1))
        dy = F.pad(flow.diff(dim=-2), (0, 0, 0, 1))
        loss = self.charbonnier_penalty(dx, alpha=0.3) + self.charbonnier_penalty(dy, alpha=0.3)
        return loss.unflatten(1, (-1, 2)).sum(dim=2).mean()


class SSIMLoss(nn.Module):
    def __init__(self, kernel_size=8, c1=1e-4, c2=1e-3):
        super().__init__()
        self.kernel_size = kernel_size
        self.c1 = c1
        self.c2 = c2

        self.register_buffer("gaussian_kernel", self._create_gaussian_kernel())

    def _create_gaussian_kernel(self):
        k = self.kernel_size
        sigma = k / 6
        x = torch.arange(k, dtype=torch.float32) - k / 2

        gauss = torch.exp(-(x**2) / (2 * sigma**2))
        gauss = gauss / gauss.sum()

        kernel_2d = gauss[:, None] * gauss[None, :]
        kernel_2d = kernel_2d.view(1, 1, k, k)

        return kernel_2d.repeat(3, 1, 1, 1)

    def _gauss_conv(self, x):
        # Caffe uses non-overlapping patches, including partial edge patches.
        k = self.kernel_size
        h, w = x.shape[-2:]
        if h % k or w % k:
            x = F.pad(x, (0, -w % k, 0, -h % k))
        return F.conv2d(x, self.gaussian_kernel, groups=3, stride=k)

    def forward(self, I1, I2):
        with torch.autocast(device_type=I1.device.type, enabled=False):
            return self._ssim_loss(I1.float(), I2.float())

    def _ssim_loss(self, I1, I2):
        # Filter all five moments in a single convolution.
        moments = torch.cat((I1, I2, I1.square(), I2.square(), I1 * I2), dim=0)
        mu1, mu2, e11, e22, e12 = self._gauss_conv(moments).chunk(5, dim=0)
        sigma1 = e11 - mu1.square()
        sigma2 = e22 - mu2.square()
        sigma12 = e12 - mu1 * mu2

        lp = (2 * mu1 * mu2 + self.c1) / (mu1 * mu1 + mu2 * mu2 + self.c1)
        cs = (2 * sigma12 + self.c2) / (sigma1 + sigma2 + self.c2)

        ssim_map = lp * cs

        return 1 - ssim_map.mean()


class MotionNetLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.warp_transformation = WarpTransformation()
        self.SSIMLoss = SSIMLoss()
        self.SmoothnessLoss = SmoothnessLoss()
        self.PixelwiseLoss = PixelwiseReconstructionLoss()

    def forward(self, images, flows):
        batch, channels, h, w = flows.shape
        pairs = channels // 2
        if images.shape[:2] != (batch, 3 * (pairs + 1)) or channels % 2:
            raise ValueError("Expected N+1 RGB frames for N (u, v) flow pairs")

        # Pair consecutive frames within each video before flattening time.
        frames = F.interpolate(images.float(), size=(h, w), mode="bilinear", align_corners=True)
        frames = frames.reshape(batch, pairs + 1, 3, h, w)
        reference = frames[:, :-1].flatten(0, 1)
        current = frames[:, 1:].flatten(0, 1)
        flow = flows.float().reshape(batch * pairs, 2, h, w)
        reconstructed = self.warp_transformation(current, flow)

        pixel = self.PixelwiseLoss(reference, reconstructed).mean()
        smooth = self.SmoothnessLoss(flow)
        ssim = self.SSIMLoss(reference, reconstructed)
        return pixel + smooth + ssim
