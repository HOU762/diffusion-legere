"""Baseline : un petit auto-encodeur variationnel conditionnel (CVAE).

Il génère une image en un seul passage : très rapide, mais souvent flou.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CVAE(nn.Module):
    def __init__(self, dim_latente=16, base=32, nb_classes=10):
        super().__init__()
        self.dim_latente, self.nb_classes = dim_latente, nb_classes
        self.encodeur = nn.Sequential(
            nn.Conv2d(1 + nb_classes, base, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(base, 2 * base, 4, 2, 1), nn.SiLU(), nn.Flatten(),
            nn.Linear(2 * base * 49, 256), nn.SiLU(), nn.Linear(256, 2 * dim_latente))
        self.decodeur = nn.Sequential(
            nn.Linear(dim_latente + nb_classes, 256), nn.SiLU(),
            nn.Linear(256, 2 * base * 49), nn.SiLU(), nn.Unflatten(1, (2 * base, 7, 7)),
            nn.ConvTranspose2d(2 * base, base, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(base, 1, 4, 2, 1))

    def _classe(self, y):
        return F.one_hot(y, self.nb_classes).float()

    def perte(self, x, y):
        """Reconstruction + rapprochement de la distribution latente vers N(0, 1)."""
        c = self._classe(y)
        carte = c[:, :, None, None].expand(-1, -1, 28, 28)
        mu, logvar = self.encodeur(torch.cat([x, carte], 1)).chunk(2, dim=1)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        logits = self.decodeur(torch.cat([z, c], 1))
        rec = F.binary_cross_entropy_with_logits(logits, (x + 1) / 2, reduction="sum")
        kl = -0.5 * (1 + logvar - mu**2 - logvar.exp()).sum()
        return (rec + kl) / len(x)

    @torch.no_grad()
    def generer(self, y, generateur=None):
        z = torch.randn(len(y), self.dim_latente, device=y.device, generator=generateur)
        return torch.sigmoid(self.decodeur(torch.cat([z, self._classe(y)], 1))) * 2 - 1
