"""BEVNet losses: CenterNet focal loss on the BEV heatmap and the MVDet head/foot per-view loss."""
import torch
import torch.nn.functional as F

from .heatmap import focal_loss  # noqa: F401  (BEV loss)


@torch.no_grad()
def head_foot_target(points, size):
    """MVDet img_classifier targets: head/foot points rasterised at image/4 and blurred with MVDet's
    kernel (covariance 10/4 = 2.5, radius 10), as in demo_org/auxiliary_view.py."""
    height, width = size
    b, n, channels, people, _ = points.shape
    valid = torch.isfinite(points).all(-1) & (points.abs() <= 1).all(-1)
    safe = torch.nan_to_num(points).clamp(-1, 1)
    u = ((safe[..., 0] + 1) * .5 * (width - 1)).round().long()
    v = ((safe[..., 1] + 1) * .5 * (height - 1)).round().long()
    target = torch.zeros((b * n * channels, height * width), device=points.device, dtype=torch.float32)
    target.scatter_add_(1, (v * width + u).reshape(b * n * channels, people),
                        valid.reshape(b * n * channels, people).float())
    target = target.view(b * n * channels, 1, height, width)
    axis = torch.arange(-10, 11, device=points.device, dtype=torch.float32)
    kernel = torch.exp(-axis.square() / (2 * 2.5))
    target = F.conv2d(target, kernel.view(1, 1, 1, 21), padding=(0, 10))
    target = F.conv2d(target, kernel.view(1, 1, 21, 1), padding=(10, 0))
    return target.view(b, n, channels, height, width)


def head_foot_mse(predictions, points):
    """MVDet per-view loss: mean over cameras of the head/foot Gaussian MSE on the raw img_classifier output."""
    target = head_foot_target(points, predictions.shape[-2:])
    return F.mse_loss(predictions.float(), target)
