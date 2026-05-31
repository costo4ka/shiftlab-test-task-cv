from __future__ import annotations
import torch

FID_MAX = 2000


def _to_uint8(t: torch.Tensor) -> torch.Tensor:
    return ((t.clamp(-1, 1) + 1) / 2 * 255).round().to(torch.uint8)


@torch.no_grad()
def compute_fid(fake_imgs: torch.Tensor, real_imgs: torch.Tensor, device: str | None = None, batch: int = 32) -> float:
    from torchmetrics.image.fid import FrechetInceptionDistance
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    fid = FrechetInceptionDistance(feature=2048, normalize=False).to(device)
    fid.set_dtype(torch.float64)

    def feed(imgs, real):
        imgs = _to_uint8(imgs)
        for i in range(0, imgs.size(0), batch):
            fid.update(imgs[i:i + batch].to(device), real=real)

    feed(real_imgs[:FID_MAX], True)
    feed(fake_imgs[:FID_MAX], False)
    value = float(fid.compute())
    del fid
    if device == 'cuda':
        torch.cuda.empty_cache()
    return value


@torch.no_grad()
def compute_ssim_psnr(out_imgs: torch.Tensor, in_imgs: torch.Tensor, device: str | None = None) -> dict:
    from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    a = ((out_imgs.clamp(-1, 1) + 1) / 2).to(device)
    b = ((in_imgs.clamp(-1, 1) + 1) / 2).to(device)
    ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    psnr = PeakSignalNoiseRatio(data_range=1.0).to(device)
    return {'ssim': float(ssim(a, b)), 'psnr': float(psnr(a, b))}
