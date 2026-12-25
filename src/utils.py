"""Petites fonctions communes : configuration, appareil, graine, mémoire."""
import json
import random
import resource
from pathlib import Path

import numpy as np
import torch
import yaml

RACINE = Path(__file__).resolve().parents[1]


def charger_config(nom):
    """Lit configs/<nom>.yaml (ou un chemin complet)."""
    chemin = Path(nom)
    if not chemin.exists():
        chemin = RACINE / "configs" / f"{nom}.yaml"
    return yaml.safe_load(chemin.read_text(encoding="utf-8"))


def appareil():
    """GPU si disponible, sinon processeur."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def fixer_graine(graine):
    random.seed(graine)
    np.random.seed(graine)
    torch.manual_seed(graine)


def precision_mixte(dev):
    """Calcul en 16 bits (bf16) sur le GPU et sur les processeurs récents."""
    dev = torch.device(dev)
    if dev.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.autocast("cuda", dtype=dtype)
    return torch.autocast("cpu", dtype=torch.bfloat16)


def attendre(dev):
    """Attend la fin des calculs GPU avant de lire le chronomètre."""
    if torch.device(dev).type == "cuda":
        torch.cuda.synchronize()


def memoire_max_mo(dev):
    """Pic de mémoire en Mo : VRAM sur GPU, mémoire du processus sinon."""
    if torch.device(dev).type == "cuda":
        return torch.cuda.max_memory_allocated() / 2**20
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def ecrire_json(objet, chemin):
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_text(json.dumps(objet, indent=2, ensure_ascii=False), encoding="utf-8")


def lire_json(chemin):
    return json.loads(Path(chemin).read_text(encoding="utf-8"))
