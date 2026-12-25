"""Toutes les mesures du projet. Chaque étape écrit un fichier dans results/tableaux/.

Usage :
    python -m src.evaluation essais guidance methodes vitesse copie
    python -m src.evaluation tout --compiler
"""
import argparse
import statistics
import time

import torch

from . import metriques
from .donnees import CLASSES, charger
from .entrainement import charger_baseline, charger_diffusion, charger_juge
from .utils import RACINE, appareil, attendre, ecrire_json, lire_json

TABLEAUX = RACINE / "results" / "tableaux"
N = 1000                     # images générées pour chaque réglage
LOT = 250
ESSAIS = ["essai_lineaire_eps", "essai_cosinus_eps", "essai_cosinus_v"]
VALEURS_GUIDANCE = [1.0, 1.5, 2.0, 3.0, 5.0]
# (méthode, étapes, nombre de graines) ; le DDPM complet est trop long pour 3 graines
GRILLE = [(m, k, 3) for k in (5, 10, 20, 50) for m in ("ddpm", "ddim", "dpm++")]
GRILLE += [(m, 100, 1) for m in ("ddpm", "ddim", "dpm++")] + [("ddpm", 1000, 1)]


def etiquettes(classes, n=N):
    """Le même nombre d'images par classe, dans un ordre mélangé fixe."""
    y = torch.tensor(classes).repeat_interleave(n // len(classes))
    return y[torch.randperm(len(y), generator=torch.Generator().manual_seed(0))]


class Banc:
    """Banc d'essai : données réelles, juge et génération par lots."""

    def __init__(self, classes=None, compiler=False):
        self.dev, self.compiler = appareil(), compiler
        self.classes = classes or list(range(10))
        self.juge = charger_juge(self.dev)
        x, _ = charger("test", self.classes)
        self.tout_test = self.juge.analyser(x.to(self.dev))[0]
        x, y = charger("test", self.classes, N // len(self.classes), graine=1)
        self.rx, self.ry = x.to(self.dev), y.to(self.dev)
        self.y = etiquettes(self.classes).to(self.dev)

    def reseau(self, nom):
        modele, diff, cfg = charger_diffusion(nom, self.dev)
        if self.compiler:
            nb = modele.nb_classes
            modele = torch.compile(modele)
            modele.nb_classes = nb
        return modele, diff, cfg

    def generer(self, modele, diff, graine=0, **options):
        g = torch.Generator(self.dev).manual_seed(1000 + graine)
        return torch.cat([diff.generer(modele, p, generateur=g, **options)
                          for p in self.y.split(LOT)])

    def noter(self, images):
        res = metriques.evaluer(images, self.y, self.juge, self.rx, self.ry)
        f, _ = self.juge.analyser(images)
        res["fd"] = metriques.distance_frechet(self.tout_test, f)   # référence : tout le test
        return res


def resumer(notes):
    """Moyenne et écart-type sur les graines."""
    res = {}
    for cle in notes[0]:
        v = [n[cle] for n in notes]
        res[cle] = statistics.mean(v)
        res[cle + "_ecart"] = statistics.stdev(v) if len(v) > 1 else None
    return {**res, "graines": len(notes)}


def essais(compiler):
    """Phase 1 : trois réglages sur 5 classes."""
    banc, lignes = Banc([0, 1, 3, 7, 8], compiler), []
    for nom in ESSAIS:
        modele, diff, cfg = banc.reseau(nom)
        for k in (10, 50):
            notes = [banc.noter(banc.generer(modele, diff, g, etapes=k, methode="ddim"))
                     for g in range(3)]
            lignes.append({"modele": nom, "calendrier": cfg["calendrier"],
                           "prediction": cfg["prediction"], "etapes": k, **resumer(notes)})
            print(lignes[-1], flush=True)
    ecrire_json(lignes, TABLEAUX / "essais.json")


def guidance(compiler):
    """Phase 2 : effet de la guidance (DDIM, 50 étapes)."""
    banc, lignes = Banc(compiler=compiler), []
    modele, diff, _ = banc.reseau("complet")
    for w in VALEURS_GUIDANCE:
        notes = [banc.noter(banc.generer(modele, diff, g, etapes=50, methode="ddim", guidance=w))
                 for g in range(2)]
        lignes.append({"guidance": w, **resumer(notes)})
        print(lignes[-1], flush=True)
    meilleure = min(lignes, key=lambda r: r["fd"])["guidance"]
    ecrire_json({"lignes": lignes, "choisie": meilleure}, TABLEAUX / "guidance.json")


def methodes(compiler):
    """Comparaison principale : DDPM, DDIM et DPM-Solver++ à différents nombres d'étapes."""
    banc, lignes = Banc(compiler=compiler), []
    w = lire_json(TABLEAUX / "guidance.json")["choisie"]
    # Repères : vraies images d'entraînement (meilleur score possible) et baseline CVAE
    notes = []
    for g in range(3):
        x, y = charger("train", par_classe=N // 10, graine=10 + g)
        f, pred = banc.juge.analyser(x.to(banc.dev))
        n = metriques.evaluer(x.to(banc.dev), y.to(banc.dev), banc.juge, banc.rx, banc.ry)
        n["fd"] = metriques.distance_frechet(banc.tout_test, f)
        notes.append(n)
    lignes.append({"methode": "reel", "etapes": 0, **resumer(notes)})
    cvae = charger_baseline(banc.dev)
    notes = [banc.noter(cvae.generer(banc.y, torch.Generator(banc.dev).manual_seed(g)))
             for g in range(3)]
    lignes.append({"methode": "cvae", "etapes": 1, **resumer(notes)})
    modele, diff, _ = banc.reseau("complet")
    for m, k, graines in GRILLE:
        notes = [banc.noter(banc.generer(modele, diff, g, etapes=k, methode=m, guidance=w))
                 for g in range(graines)]
        lignes.append({"methode": m, "etapes": k, **resumer(notes)})
        print(lignes[-1], flush=True)
        ecrire_json({"guidance": w, "n": N, "lignes": lignes}, TABLEAUX / "methodes.json")


def vitesse(compiler=False, passages=5):
    """Temps de génération, sans compilation, comme dans la démo.

    Les réglages sont chronométrés à tour de rôle, plusieurs fois, puis on garde la médiane :
    un ralentissement passager de la machine ne pénalise ainsi pas une seule méthode.
    """
    dev = appareil()
    modele, diff, _ = charger_diffusion("complet", dev)
    cvae = charger_baseline(dev)
    w = lire_json(TABLEAUX / "guidance.json")["choisie"]
    reglages = [("cvae", 1)] + [(m, k) for k in (5, 10, 20, 50, 100)
                                for m in ("ddpm", "ddim", "dpm++")]

    def chrono(m, k, y):
        attendre(dev)
        t = time.perf_counter()
        cvae.generer(y) if m == "cvae" else diff.generer(modele, y, k, m, w)
        attendre(dev)
        return time.perf_counter() - t

    lignes = []
    for lot in (1, 64):
        y = torch.arange(lot, device=dev) % 10
        chrono("ddim", 5, y)                          # mise en route
        temps = {r: [] for r in reglages}
        for _ in range(passages):
            for r in reglages:
                temps[r].append(chrono(*r, y))
        temps["ddpm", 1000] = [chrono("ddpm", 1000, y)]     # une seule fois : trop long
        lignes += [{"methode": m, "etapes": k, "lot": lot, "secondes": statistics.median(v),
                    "min": min(v), "max": max(v)} for (m, k), v in temps.items()]
        print(*lignes[-len(temps):], sep="\n", flush=True)
    nom = torch.cuda.get_device_name() if dev.type == "cuda" else "processeur, 2 coeurs"
    ecrire_json({"appareil": nom, "guidance": w, "lignes": lignes}, TABLEAUX / "vitesse.json")


def copie(compiler):
    """Le modèle recopie-t-il ses images d'entraînement ?"""
    banc = Banc(compiler=compiler)
    modele, diff, _ = banc.reseau("complet")
    w = lire_json(TABLEAUX / "guidance.json")["choisie"]
    base = charger("train")[0].to(banc.dev)
    images = banc.generer(modele, diff, 0, etapes=20, methode="dpm++", guidance=w)
    dg, ig = metriques.plus_proche_voisin(images, base)
    dr, _ = metriques.plus_proche_voisin(banc.rx, base)
    seuil = dr.quantile(0.01).item()
    ordre = dg.argsort()[:8]
    torch.save({"generees": images[ordre].cpu(), "voisines": base[ig[ordre]].cpu(),
                "classes": banc.y[ordre].cpu()}, RACINE / "results/exemples/voisins.pt")
    ecrire_json({"generees": dg.tolist(), "test": dr.tolist(), "seuil_1pct_test": seuil,
                 "mediane_generees": dg.median().item(), "mediane_test": dr.median().item(),
                 "min_generees": dg.min().item(), "min_test": dr.min().item(),
                 "part_sous_seuil": (dg < seuil).float().mean().item()}, TABLEAUX / "copie.json")
    # Conformité classe par classe
    pred = banc.juge.analyser(images)[1]
    reel = banc.juge.analyser(banc.rx)[1]
    ecrire_json([{"classe": CLASSES[c],
                  "generees": (pred[banc.y == c] == c).float().mean().item(),
                  "reelles": (reel[banc.ry == c] == c).float().mean().item(),
                  "confusion": torch.bincount(pred[banc.y == c], minlength=10).tolist()}
                 for c in range(10)], TABLEAUX / "par_classe.json")


ETAPES = {"essais": essais, "guidance": guidance, "methodes": methodes,
          "vitesse": vitesse, "copie": copie}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("quoi", nargs="+", choices=[*ETAPES, "tout"])
    p.add_argument("--compiler", action="store_true", help="torch.compile (utile sur processeur)")
    o = p.parse_args()
    for nom in (ETAPES if "tout" in o.quoi else o.quoi):
        debut = time.time()
        ETAPES[nom](o.compiler)
        print(f"== {nom} : {time.time() - debut:.0f} s", flush=True)
