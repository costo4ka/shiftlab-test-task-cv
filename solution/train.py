from __future__ import annotations
import time
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.utils import make_grid, save_image
from . import config
from .data import UnpairedDataset
from .losses import GANLoss, ImagePool
from .models import build_cyclegan


def _set_requires_grad(nets, flag: bool):
    for net in nets:
        for p in net.parameters():
            p.requires_grad = flag


def _lr_lambda(cfg):
    def fn(epoch):
        if epoch < cfg.n_epochs:
            return 1.0
        return max(0.0, 1.0 - (epoch - cfg.n_epochs) / max(1, cfg.n_epochs_decay))

    return fn


def train(clean_dir: Path, degraded_dir: Path, cfg=config.DEFAULT, device: str | None = None,
          out_models: Path = config.MODELS_DIR, out_samples: Path = config.SAMPLES_DIR,
          max_iters_per_epoch: int | None = None):
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(cfg.seed)
    use_amp = cfg.amp and device == 'cuda' and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16
    ds = UnpairedDataset(clean_dir, degraded_dir, seed=cfg.seed)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, drop_last=True,
                        pin_memory=device == 'cuda', persistent_workers=cfg.num_workers > 0)
    G_A2B, G_B2A, D_A, D_B = build_cyclegan(cfg, device)
    criterion_gan = GANLoss(cfg.gan_mode).to(device)
    criterion_cycle = nn.L1Loss()
    criterion_idt = nn.L1Loss()
    criterion_content = nn.L1Loss()
    opt_G = torch.optim.Adam(list(G_A2B.parameters()) + list(G_B2A.parameters()), lr=cfg.lr,
                             betas=(cfg.beta1, cfg.beta2))
    opt_D = torch.optim.Adam(list(D_A.parameters()) + list(D_B.parameters()), lr=cfg.lr, betas=(cfg.beta1, cfg.beta2))
    sched_G = torch.optim.lr_scheduler.LambdaLR(opt_G, _lr_lambda(cfg))
    sched_D = torch.optim.lr_scheduler.LambdaLR(opt_D, _lr_lambda(cfg))
    pool_A, pool_B = (ImagePool(cfg.pool_size, cfg.seed), ImagePool(cfg.pool_size, cfg.seed + 1))
    out_models = Path(out_models)
    out_samples = Path(out_samples)
    out_models.mkdir(parents=True, exist_ok=True)
    out_samples.mkdir(parents=True, exist_ok=True)
    history: dict[str, list[float]] = {k: [] for k in ['G', 'D_A', 'D_B', 'cycle', 'idt', 'gan', 'content']}
    fixed = next(iter(loader))
    fixed_A = fixed['A'][:min(4, cfg.batch_size)].to(device)
    fixed_B = fixed['B'][:min(4, cfg.batch_size)].to(device)
    print(
        f'Устройство: {device} | AMP(bf16): {use_amp} | батч: {cfg.batch_size} | итераций/эпоху: {len(loader)} | эпох всего: {cfg.total_epochs}')
    global_step = 0
    for epoch in range(cfg.total_epochs):
        t0 = time.time()
        ep = {k: 0.0 for k in history}
        n_iter = 0
        for it, batch in enumerate(loader):
            if max_iters_per_epoch and it >= max_iters_per_epoch:
                break
            real_A = batch['A'].to(device, non_blocking=True)
            real_B = batch['B'].to(device, non_blocking=True)
            _set_requires_grad([D_A, D_B], False)
            opt_G.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', dtype=amp_dtype, enabled=use_amp):
                idt_B = G_A2B(real_B)
                idt_A = G_B2A(real_A)
                loss_idt = (criterion_idt(idt_B, real_B) + criterion_idt(idt_A, real_A)) * cfg.lambda_identity
                fake_B = G_A2B(real_A)
                fake_A = G_B2A(real_B)
                loss_gan = criterion_gan(D_B(fake_B), True) + criterion_gan(D_A(fake_A), True)
                loss_content = criterion_content(fake_B, real_A) * cfg.lambda_content
                rec_A = G_B2A(fake_B)
                rec_B = G_A2B(fake_A)
                loss_cycle = (criterion_cycle(rec_A, real_A) + criterion_cycle(rec_B, real_B)) * cfg.lambda_cycle
                loss_G = loss_gan + loss_cycle + loss_idt + loss_content
            loss_G.backward()
            opt_G.step()
            _set_requires_grad([D_A, D_B], True)
            opt_D.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', dtype=amp_dtype, enabled=use_amp):
                fb = pool_B.query(fake_B.detach())
                loss_D_B = 0.5 * (criterion_gan(D_B(real_B), True) + criterion_gan(D_B(fb), False))
                fa = pool_A.query(fake_A.detach())
                loss_D_A = 0.5 * (criterion_gan(D_A(real_A), True) + criterion_gan(D_A(fa), False))
                loss_D = loss_D_A + loss_D_B
            loss_D.backward()
            opt_D.step()
            v = {'G': loss_G, 'D_A': loss_D_A, 'D_B': loss_D_B, 'cycle': loss_cycle, 'idt': loss_idt, 'gan': loss_gan,
                 'content': loss_content}
            v = {k: x.detach().item() for k, x in v.items()}
            for k in history:
                ep[k] += v[k]
            n_iter += 1
            global_step += 1
            if global_step % cfg.log_every == 0:
                print(
                    f"  e{epoch:02d} it{it:04d} | G {v['G']:.3f} D_A {v['D_A']:.3f} D_B {v['D_B']:.3f} cyc {v['cycle']:.3f} idt {v['idt']:.3f} cnt {v['content']:.3f}")
            if global_step % cfg.sample_every == 0:
                _save_samples(G_A2B, G_B2A, fixed_A, fixed_B,
                              out_samples / f'sample_e{epoch:02d}_s{global_step:06d}.png', use_amp, amp_dtype)
        sched_G.step()
        sched_D.step()
        for k in history:
            history[k].append(ep[k] / max(1, n_iter))
        print(
            f"Эпоха {epoch:02d}/{cfg.total_epochs} | G {history['G'][-1]:.3f} D_A {history['D_A'][-1]:.3f} D_B {history['D_B'][-1]:.3f} | lr {sched_G.get_last_lr()[0]:.2e} | {time.time() - t0:.0f}s")
        if (epoch + 1) % cfg.save_every_epoch == 0 or epoch == cfg.total_epochs - 1:
            _save_ckpt(out_models / 'cyclegan_last.pt', G_A2B, G_B2A, D_A, D_B, cfg, epoch, history)
    ckpt = out_models / 'cyclegan_last.pt'
    _save_ckpt(ckpt, G_A2B, G_B2A, D_A, D_B, cfg, cfg.total_epochs - 1, history)
    print(f'Готово. Чекпойнт: {ckpt}')
    return (history, ckpt)


@torch.no_grad()
def _save_samples(G_A2B, G_B2A, fixed_A, fixed_B, path, use_amp, amp_dtype):
    G_A2B.eval()
    G_B2A.eval()
    with torch.autocast(device_type='cuda', dtype=amp_dtype, enabled=use_amp):
        fake_B = G_A2B(fixed_A)
        rec_A = G_B2A(fake_B)
        fake_A = G_B2A(fixed_B)
        rec_B = G_A2B(fake_A)
    grid = torch.cat([fixed_A, fake_B, rec_A, fixed_B, fake_A, rec_B], dim=0).float()
    save_image(make_grid((grid + 1) / 2, nrow=fixed_A.size(0)), path)
    G_A2B.train()
    G_B2A.train()


def _save_ckpt(path, G_A2B, G_B2A, D_A, D_B, cfg, epoch, history):
    torch.save(
        {'G_A2B': G_A2B.state_dict(), 'G_B2A': G_B2A.state_dict(), 'D_A': D_A.state_dict(), 'D_B': D_B.state_dict(),
         'cfg': cfg.__dict__, 'epoch': epoch, 'history': history}, path)


def load_generator(ckpt_path: Path, cfg=config.DEFAULT, device: str | None = None, which: str = 'A2B'):
    from .models import ResnetGenerator
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    saved = state.get('cfg', {})
    n_blocks = saved.get('n_resblocks', cfg.n_resblocks)
    ngf = saved.get('gen_filters', cfg.gen_filters)
    norm = saved.get('norm', cfg.norm)
    G = ResnetGenerator(3, 3, ngf, n_blocks, norm).to(device)
    G.load_state_dict(state['G_A2B' if which == 'A2B' else 'G_B2A'])
    G.eval()
    return G
