from __future__ import annotations
import functools
import torch
import torch.nn as nn


def get_norm_layer(norm: str):
    if norm == 'instance':
        return functools.partial(nn.InstanceNorm2d, affine=False, track_running_stats=False)
    if norm == 'batch':
        return functools.partial(nn.BatchNorm2d, affine=True, track_running_stats=True)
    raise ValueError(f'unknown norm: {norm}')


def init_weights(net: nn.Module, gain: float = 0.02) -> None:
    def fn(m):
        cls = m.__class__.__name__
        if hasattr(m, 'weight') and ('Conv' in cls or 'Linear' in cls):
            nn.init.normal_(m.weight.data, 0.0, gain)
            if getattr(m, 'bias', None) is not None:
                nn.init.constant_(m.bias.data, 0.0)
        elif 'BatchNorm2d' in cls and m.weight is not None:
            nn.init.normal_(m.weight.data, 1.0, gain)
            nn.init.constant_(m.bias.data, 0.0)

    net.apply(fn)


class ResnetBlock(nn.Module):

    def __init__(self, dim: int, norm_layer, use_bias: bool):
        super().__init__()
        self.block = nn.Sequential(nn.ReflectionPad2d(1), nn.Conv2d(dim, dim, kernel_size=3, bias=use_bias),
                                   norm_layer(dim), nn.ReLU(inplace=True), nn.ReflectionPad2d(1),
                                   nn.Conv2d(dim, dim, kernel_size=3, bias=use_bias), norm_layer(dim))

    def forward(self, x):
        return x + self.block(x)


class ResnetGenerator(nn.Module):

    def __init__(self, in_ch: int = 3, out_ch: int = 3, ngf: int = 64, n_blocks: int = 6, norm: str = 'instance'):
        super().__init__()
        norm_layer = get_norm_layer(norm)
        use_bias = norm == 'instance'
        layers: list[nn.Module] = [nn.ReflectionPad2d(3), nn.Conv2d(in_ch, ngf, kernel_size=7, bias=use_bias),
                                   norm_layer(ngf), nn.ReLU(inplace=True)]
        n_down = 2
        mult = 1
        for i in range(n_down):
            mult = 2 ** i
            layers += [nn.Conv2d(ngf * mult, ngf * mult * 2, kernel_size=3, stride=2, padding=1, bias=use_bias),
                       norm_layer(ngf * mult * 2), nn.ReLU(inplace=True)]
        mult = 2 ** n_down
        for _ in range(n_blocks):
            layers += [ResnetBlock(ngf * mult, norm_layer, use_bias)]
        for i in range(n_down):
            m = 2 ** (n_down - i)
            layers += [
                nn.ConvTranspose2d(ngf * m, int(ngf * m / 2), kernel_size=3, stride=2, padding=1, output_padding=1,
                                   bias=use_bias), norm_layer(int(ngf * m / 2)), nn.ReLU(inplace=True)]
        layers += [nn.ReflectionPad2d(3), nn.Conv2d(ngf, out_ch, kernel_size=7), nn.Tanh()]
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class PatchDiscriminator(nn.Module):

    def __init__(self, in_ch: int = 3, ndf: int = 64, n_layers: int = 3, norm: str = 'instance'):
        super().__init__()
        norm_layer = get_norm_layer(norm)
        use_bias = norm == 'instance'
        layers: list[nn.Module] = [nn.Conv2d(in_ch, ndf, kernel_size=4, stride=2, padding=1),
                                   nn.LeakyReLU(0.2, inplace=True)]
        mult = 1
        for n in range(1, n_layers):
            prev, mult = (mult, min(2 ** n, 8))
            layers += [nn.Conv2d(ndf * prev, ndf * mult, kernel_size=4, stride=2, padding=1, bias=use_bias),
                       norm_layer(ndf * mult), nn.LeakyReLU(0.2, inplace=True)]
        prev, mult = (mult, min(2 ** n_layers, 8))
        layers += [nn.Conv2d(ndf * prev, ndf * mult, kernel_size=4, stride=1, padding=1, bias=use_bias),
                   norm_layer(ndf * mult), nn.LeakyReLU(0.2, inplace=True),
                   nn.Conv2d(ndf * mult, 1, kernel_size=4, stride=1, padding=1)]
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


def build_cyclegan(cfg, device):
    G_A2B = ResnetGenerator(3, 3, cfg.gen_filters, cfg.n_resblocks, cfg.norm)
    G_B2A = ResnetGenerator(3, 3, cfg.gen_filters, cfg.n_resblocks, cfg.norm)
    D_A = PatchDiscriminator(3, cfg.disc_filters, 3, cfg.norm)
    D_B = PatchDiscriminator(3, cfg.disc_filters, 3, cfg.norm)
    for net in (G_A2B, G_B2A, D_A, D_B):
        init_weights(net)
        net.to(device)
    return (G_A2B, G_B2A, D_A, D_B)


if __name__ == '__main__':
    from . import config

    cfg = config.SmokeConfig()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    G_A2B, G_B2A, D_A, D_B = build_cyclegan(cfg, dev)
    x = torch.randn(2, 3, config.IMG_H, config.IMG_W, device=dev)
    y = G_A2B(x)
    d = D_B(y)
    n_params = sum((p.numel() for p in G_A2B.parameters()))
    print(f'G out: {tuple(y.shape)}  D out: {tuple(d.shape)}  G params: {n_params / 1000000.0:.2f}M  device: {dev}')
