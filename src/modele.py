"""U-Net compact conditionné par l'instant t et par la classe."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def encoder_temps(t, dim):
    """Transforme l'instant t en vecteur de sinus et cosinus."""
    demi = dim // 2
    freq = torch.exp(-math.log(10000) * torch.arange(demi, device=t.device) / demi)
    a = t.float()[:, None] * freq[None]
    return torch.cat([a.sin(), a.cos()], dim=1)


class BlocResiduel(nn.Module):
    """Deux convolutions ; le temps et la classe règlent l'échelle et le décalage."""

    def __init__(self, entree, sortie, dim_cond, dropout=0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, entree)
        self.conv1 = nn.Conv2d(entree, sortie, 3, padding=1)
        self.cond = nn.Linear(dim_cond, 2 * sortie)
        self.norm2 = nn.GroupNorm(8, sortie)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(sortie, sortie, 3, padding=1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)
        self.raccourci = nn.Conv2d(entree, sortie, 1) if entree != sortie else nn.Identity()

    def forward(self, x, cond):
        h = self.conv1(F.silu(self.norm1(x)))
        echelle, decalage = self.cond(F.silu(cond))[:, :, None, None].chunk(2, dim=1)
        h = self.norm2(h) * (1 + echelle) + decalage
        h = self.conv2(self.dropout(F.silu(h)))
        return h + self.raccourci(x)


class Attention(nn.Module):
    """Auto-attention : chaque zone de l'image regarde toutes les autres."""

    def __init__(self, canaux, tetes=4):
        super().__init__()
        self.tetes = tetes
        self.norm = nn.GroupNorm(8, canaux)
        self.qkv = nn.Conv2d(canaux, 3 * canaux, 1)
        self.sortie = nn.Conv2d(canaux, canaux, 1)
        nn.init.zeros_(self.sortie.weight)
        nn.init.zeros_(self.sortie.bias)

    def forward(self, x):
        b, c, h, l = x.shape
        q, k, v = (self.qkv(self.norm(x))
                   .reshape(b, 3, self.tetes, c // self.tetes, h * l)
                   .transpose(-1, -2).unbind(1))
        y = F.scaled_dot_product_attention(q, k, v)
        return x + self.sortie(y.transpose(-1, -2).reshape(b, c, h, l))


class UNet(nn.Module):
    """Trois résolutions : 28x28, 14x14 et 7x7 (attention à 7x7 seulement).

    L'étiquette numéro `nb_classes` signifie « aucune classe » : elle sert à la guidance.
    """

    def __init__(self, base=32, multiplicateurs=(1, 2, 4), nb_classes=10, dropout=0.0):
        super().__init__()
        c1, c2, c3 = [base * m for m in multiplicateurs]
        dim = 4 * base
        self.base, self.nb_classes = base, nb_classes
        self.temps = nn.Sequential(nn.Linear(base, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.classe = nn.Embedding(nb_classes + 1, dim)

        self.entree = nn.Conv2d(1, c1, 3, padding=1)
        self.bas1 = BlocResiduel(c1, c1, dim, dropout)
        self.reduire1 = nn.Conv2d(c1, c1, 3, stride=2, padding=1)
        self.bas2 = BlocResiduel(c1, c2, dim, dropout)
        self.bas2b = BlocResiduel(c2, c2, dim, dropout)
        self.reduire2 = nn.Conv2d(c2, c2, 3, stride=2, padding=1)
        self.bas3 = BlocResiduel(c2, c3, dim, dropout)

        self.attention = Attention(c3)
        self.milieu = BlocResiduel(c3, c3, dim, dropout)

        self.haut2 = BlocResiduel(c3 + c2, c2, dim, dropout)
        self.haut2b = BlocResiduel(c2, c2, dim, dropout)
        self.haut1 = BlocResiduel(c2 + c1, c1, dim, dropout)
        self.norme = nn.GroupNorm(8, c1)
        self.sortie = nn.Conv2d(c1, 1, 3, padding=1)
        nn.init.zeros_(self.sortie.weight)
        nn.init.zeros_(self.sortie.bias)

    def forward(self, x, t, y):
        cond = self.temps(encoder_temps(t, self.base)) + self.classe(y)
        a = self.bas1(self.entree(x), cond)                       # 28 x 28
        b = self.bas2b(self.bas2(self.reduire1(a), cond), cond)   # 14 x 14
        c = self.bas3(self.reduire2(b), cond)                     # 7 x 7
        c = self.milieu(self.attention(c), cond)
        h = torch.cat([F.interpolate(c, scale_factor=2.0), b], dim=1)
        h = self.haut2b(self.haut2(h, cond), cond)
        h = torch.cat([F.interpolate(h, scale_factor=2.0), a], dim=1)
        return self.sortie(F.silu(self.norme(self.haut1(h, cond))))


def nb_parametres(modele):
    return sum(p.numel() for p in modele.parameters())
