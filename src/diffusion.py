"""Processus de diffusion : ajout du bruit et trois façons de le retirer.

Notations (une image x0, un bruit e, un instant t entre 0 et T-1) :
    x_t = a_t * x0 + s_t * e        avec a_t**2 + s_t**2 = 1
Le réseau prédit soit le bruit e (« eps »), soit la vitesse v = a_t * e - s_t * x0.
"""
import math

import torch
import torch.nn.functional as F

from .utils import precision_mixte

METHODES = ("ddpm", "ddim", "dpm++")


def calendrier(nom, T):
    """Renvoie abar_t : la part de signal qui reste après t étapes de bruit."""
    if nom == "lineaire":
        beta = torch.linspace(1e-4, 0.02, T, dtype=torch.float64) * (1000 / T)
    elif nom == "cosinus":
        u = torch.linspace(0, T, T + 1, dtype=torch.float64) / T
        f = torch.cos((u + 0.008) / 1.008 * math.pi / 2) ** 2
        beta = (1 - f[1:] / f[:-1]).clamp(max=0.999)
    else:
        raise ValueError(nom)
    return torch.cumprod(1 - beta, dim=0)


class Diffusion:
    def __init__(self, T=1000, calendrier_bruit="cosinus", prediction="v"):
        self.T, self.nom, self.prediction = T, calendrier_bruit, prediction
        self.abar = calendrier(calendrier_bruit, T)          # double précision
        self.a, self.s = self.abar.sqrt(), (1 - self.abar).sqrt()

    # --- Entraînement -------------------------------------------------------
    def bruiter(self, x0, t, bruit):
        a = self.a.to(x0.device)[t].float()[:, None, None, None]
        s = self.s.to(x0.device)[t].float()[:, None, None, None]
        return a * x0 + s * bruit, a * bruit - s * x0

    def perte(self, modele, x0, y, p_sans_classe=0.1, generateur=None):
        """Erreur quadratique ; la classe est cachée dans 10 % des cas (guidance)."""
        t = torch.randint(0, self.T, (len(x0),), device=x0.device, generator=generateur)
        bruit = torch.randn(x0.shape, device=x0.device, generator=generateur)
        cache = torch.rand(len(x0), device=x0.device, generator=generateur) < p_sans_classe
        y = torch.where(cache, modele.nb_classes, y)
        xt, v = self.bruiter(x0, t, bruit)
        sortie = modele(xt, t, y).float()
        return F.mse_loss(sortie, v if self.prediction == "v" else bruit)

    # --- Génération ---------------------------------------------------------
    def _predire_x0(self, modele, x, t, y, guidance):
        """Image propre estimée à l'instant t, avec guidance éventuelle."""
        n = len(x)
        tt = torch.full((n,), t, device=x.device)
        with precision_mixte(x.device):
            if guidance == 1:
                sortie = modele(x, tt, y)
            else:                       # deux passages : avec et sans la classe
                rien = torch.full_like(y, modele.nb_classes)
                avec, sans = modele(torch.cat([x, x]), torch.cat([tt, tt]),
                                    torch.cat([y, rien])).chunk(2)
                sortie = sans + guidance * (avec - sans)
        a, s = self.a[t].item(), self.s[t].item()
        sortie = sortie.float()
        x0 = a * x - s * sortie if self.prediction == "v" else (x - s * sortie) / a
        return x0.clamp(-1, 1)

    @torch.no_grad()
    def generer(self, modele, y, etapes=50, methode="ddim", guidance=1.0,
                generateur=None, garder=0):
        """Génère une image par étiquette de y.

        methode : "ddpm"  (retire le bruit en en remettant un peu à chaque étape)
                  "ddim"  (trajectoire sans hasard)
                  "dpm++" (DPM-Solver++ 2M : utilise aussi l'étape précédente)
        garder  : nombre d'images intermédiaires à renvoyer (0 = aucune)
        """
        if methode not in METHODES:
            raise ValueError(f"méthode inconnue : {methode}")
        modele.eval()
        dev = y.device
        x = torch.randn(len(y), 1, 28, 28, device=dev, generator=generateur)
        instants = torch.linspace(self.T - 1, 0, etapes).round().long().tolist()
        film, voulus = [], set(torch.linspace(0, etapes - 1, max(garder, 1)).long().tolist())
        x0_avant = h_avant = None
        for i, t in enumerate(instants):
            x0 = self._predire_x0(modele, x, t, y, guidance)
            if garder and i in voulus:
                film.append(x.clone())
            if i == len(instants) - 1:
                x = x0
                break
            u = instants[i + 1]                              # instant suivant
            a, s = self.a[t].item(), self.s[t].item()
            au, su = self.a[u].item(), self.s[u].item()
            if methode == "ddim":
                x = au * x0 + su * (x - a * x0) / s
            elif methode == "ddpm":
                rapport = (a / au) ** 2                      # alpha entre u et t
                moyenne = (au * (1 - rapport) * x0 + math.sqrt(rapport) * su**2 * x) / s**2
                variance = su**2 / s**2 * (1 - rapport)
                x = moyenne + math.sqrt(variance) * torch.randn(
                    x.shape, device=dev, generator=generateur)
            else:
                h = math.log(au / su) - math.log(a / s)
                d = x0
                # Ordre 2, sauf à la première étape et à la dernière (plus stable)
                if x0_avant is not None and i < len(instants) - 2:
                    r = h_avant / h
                    d = x0 + (x0 - x0_avant) / (2 * r)
                x = su / s * x - au * math.expm1(-h) * d
                x0_avant, h_avant = x0, h
        return (x, film) if garder else x
