"""Entraînement des modèles.

Usage :
    python -m src.entrainement juge
    python -m src.entrainement baseline
    python -m src.entrainement diffusion --config essai_cosinus_v
    python -m src.entrainement diffusion --config complet
"""
import argparse
import copy
import math
import time

import torch
import torch.nn.functional as F

from .baseline import CVAE
from .classifieur import Classifieur
from .diffusion import Diffusion
from .donnees import charger, lots
from .modele import UNet, nb_parametres
from .utils import (RACINE, appareil, charger_config, ecrire_json, fixer_graine,
                    memoire_max_mo, precision_mixte)

MODELES = RACINE / "modeles"
MODELES.mkdir(exist_ok=True)


def entrainer_juge(epoques=12, graine=0):
    """Classifieur d'évaluation, entraîné sur les 60 000 images réelles."""
    fixer_graine(graine)
    dev = appareil()
    x, y = charger("train")
    xt, yt = charger("test")
    xt, yt = xt.to(dev), yt.to(dev)
    juge = Classifieur().to(dev)
    opt = torch.optim.AdamW(juge.parameters(), 2e-3, weight_decay=1e-2)
    pas = epoques * (len(x) // 256)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=pas)
    for e in range(epoques):
        juge.train()
        for a, b in lots(x, y, 256):
            a, b = a.to(dev), b.to(dev)
            with precision_mixte(dev):
                perte = F.cross_entropy(juge(a), b)
            opt.zero_grad()
            perte.backward()
            opt.step()
            plan.step()
        exact = (juge.analyser(xt)[1] == yt).float().mean().item()
        print(f"époque {e + 1}/{epoques}  exactitude test {exact:.4f}", flush=True)
    torch.save(juge.state_dict(), MODELES / "juge.pt")
    ecrire_json({"exactitude_test": exact, "parametres": nb_parametres(juge)},
                RACINE / "results/tableaux/juge.json")
    return juge


def entrainer_baseline(epoques=15, graine=0):
    fixer_graine(graine)
    dev = appareil()
    x, y = charger("train")
    modele = CVAE().to(dev)
    opt = torch.optim.Adam(modele.parameters(), 1e-3)
    debut, courbe = time.time(), []
    for e in range(epoques):
        total = n = 0
        for a, b in lots(x, y, 256):
            perte = modele.perte(a.to(dev), b.to(dev))
            opt.zero_grad()
            perte.backward()
            opt.step()
            total, n = total + perte.item(), n + 1
        courbe.append(total / n)
        print(f"époque {e + 1}/{epoques}  perte {total / n:.2f}", flush=True)
    torch.save(modele.state_dict(), MODELES / "cvae.pt")
    ecrire_json({"courbe": courbe, "duree_s": time.time() - debut,
                 "parametres": nb_parametres(modele)}, RACINE / "results/tableaux/baseline.json")
    return modele


def entrainer_diffusion(cfg, compiler=False, etapes=None):
    """Entraîne le U-Net. On garde la moyenne mobile des poids (EMA), plus stable."""
    fixer_graine(cfg["graine"])
    dev = appareil()
    x, y = charger("train", cfg["classes"], cfg["par_classe"], cfg["graine"])
    # GPU : le jeu entier tient en mémoire (188 Mo en 32 bits)
    x, y = x.to(dev), y.to(dev)
    modele = UNet(cfg["base"], tuple(cfg["multiplicateurs"]), dropout=cfg["dropout"]).to(dev)
    ema = copy.deepcopy(modele).requires_grad_(False)
    diff = Diffusion(cfg["T"], cfg["calendrier"], cfg["prediction"])
    opt = torch.optim.AdamW(modele.parameters(), cfg["pas_apprentissage"], weight_decay=1e-4)
    reseau = torch.compile(modele) if compiler else modele
    total = etapes or cfg["etapes"]
    print(f"{cfg['nom']} : {len(x)} images, {nb_parametres(modele):,} paramètres, "
          f"{total} étapes, {dev}", flush=True)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    courbe, cumul, debut, k = [], 0.0, time.time(), 0
    modele.train()
    while k < total:
        for a, b in lots(x, y, cfg["lot"]):
            # montée en 200 étapes, puis décroissance en cosinus
            lr = cfg["pas_apprentissage"] * min(1, (k + 1) / 200) * \
                0.5 * (1 + math.cos(math.pi * k / total))
            for g in opt.param_groups:
                g["lr"] = lr
            with precision_mixte(dev):
                perte = diff.perte(reseau, a, b, cfg["p_sans_classe"])
            opt.zero_grad()
            perte.backward()
            torch.nn.utils.clip_grad_norm_(modele.parameters(), 1.0)
            opt.step()
            d = min(cfg["ema"], (k + 1) / (k + 10))
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(modele.parameters()), 1 - d)
            cumul, k = cumul + perte.item(), k + 1
            if k % 100 == 0:
                courbe.append([k, cumul / 100])
                print(f"étape {k}/{total}  perte {cumul / 100:.4f}  "
                      f"{time.time() - debut:.0f} s", flush=True)
                cumul = 0.0
            if k >= total:
                break
    torch.save({"config": cfg, "poids": ema.half().state_dict()}, MODELES / f"{cfg['nom']}.pt")
    ecrire_json({"config": cfg, "images": len(x), "etapes": total, "courbe": courbe,
                 "duree_s": time.time() - debut, "appareil": str(dev),
                 "memoire_max_mo": memoire_max_mo(dev), "parametres": nb_parametres(modele)},
                RACINE / f"results/tableaux/entrainement_{cfg['nom']}.json")
    return ema.float(), diff


def charger_diffusion(nom, dev=None):
    """Recharge un modèle entraîné : (réseau, diffusion, configuration)."""
    dev = dev or appareil()
    sauvegarde = torch.load(MODELES / f"{nom}.pt", map_location="cpu", weights_only=True)
    cfg = sauvegarde["config"]
    modele = UNet(cfg["base"], tuple(cfg["multiplicateurs"]), dropout=cfg["dropout"])
    modele.load_state_dict(sauvegarde["poids"])
    return modele.float().to(dev).eval(), Diffusion(cfg["T"], cfg["calendrier"],
                                                    cfg["prediction"]), cfg


def charger_juge(dev=None):
    dev = dev or appareil()
    juge = Classifieur()
    juge.load_state_dict(torch.load(MODELES / "juge.pt", map_location="cpu", weights_only=True))
    return juge.to(dev).eval()


def charger_baseline(dev=None):
    dev = dev or appareil()
    m = CVAE()
    m.load_state_dict(torch.load(MODELES / "cvae.pt", map_location="cpu", weights_only=True))
    return m.to(dev).eval()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("modele", choices=["juge", "baseline", "diffusion"])
    p.add_argument("--config", default="complet")
    p.add_argument("--etapes", type=int, help="remplace le nombre d'étapes de la configuration")
    p.add_argument("--compiler", action="store_true", help="torch.compile (utile sur processeur)")
    o = p.parse_args()
    if o.modele == "juge":
        entrainer_juge()
    elif o.modele == "baseline":
        entrainer_baseline()
    else:
        entrainer_diffusion(charger_config(o.config), o.compiler, o.etapes)
