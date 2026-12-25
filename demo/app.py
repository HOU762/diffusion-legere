"""Démo : choisir une classe et un nombre d'étapes, voir l'image et le temps de génération.

Usage : python demo/app.py   (sur Colab : python demo/app.py --partage)
"""
import argparse
import sys
import time
from pathlib import Path

import gradio as gr
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.donnees import CLASSES
from src.entrainement import charger_diffusion
from src.utils import appareil, attendre

DEV = appareil()
MODELE, DIFF, _ = charger_diffusion("complet", DEV)
METHODES = {"DPM-Solver++ (rapide)": "dpm++", "DDIM": "ddim", "DDPM (origine)": "ddpm"}


def dessiner(images, colonnes):
    """Assemble les images en une planche agrandie."""
    x = 255 - ((images.cpu()[:, 0] + 1) * 127.5).round().numpy().astype(np.uint8)
    rangs = [np.hstack([np.pad(i, 2, constant_values=255) for i in x[k:k + colonnes]])
             for k in range(0, len(x), colonnes)]
    im = Image.fromarray(np.vstack(rangs))
    return im.resize((im.width * 6, im.height * 6), Image.NEAREST)


def lancer(classe, methode, etapes, guidance, graine):
    y = torch.full((8,), CLASSES.index(classe), device=DEV)
    g = torch.Generator(DEV).manual_seed(int(graine))
    attendre(DEV)
    debut = time.perf_counter()
    x = DIFF.generer(MODELE, y, int(etapes), METHODES[methode], float(guidance), g)
    attendre(DEV)
    return x, time.perf_counter() - debut


def generer(classe, methode, etapes, guidance, graine):
    x, s = lancer(classe, methode, etapes, guidance, graine)
    return dessiner(x, 4), f"{s:.2f} s pour 8 images".replace(".", ",")


def comparer(classe, etapes, guidance, graine):
    planches, temps = [], []
    for nom in METHODES:
        x, s = lancer(classe, nom, etapes, guidance, graine)
        planches.append((dessiner(x, 4), f"{nom} : {s:.2f} s".replace(".", ",")))
    return planches


with gr.Blocks(title="Diffusion légère") as demo:
    gr.Markdown("# Diffusion légère sur Fashion-MNIST\n"
                "Choisissez une classe et un nombre d'étapes. "
                "Les images affichées sont **synthétiques**.")
    with gr.Row():
        with gr.Column(scale=1):
            classe = gr.Dropdown(CLASSES, value="Basket", label="Classe")
            etapes = gr.Slider(2, 200, value=20, step=1, label="Nombre d'étapes")
            guidance = gr.Slider(1, 5, value=1.5, step=0.5,
                                 label="Guidance (1 = aucune, 5 = très forte)")
            graine = gr.Number(value=0, precision=0, label="Graine (même graine = même bruit)")
            methode = gr.Radio(list(METHODES), value="DPM-Solver++ (rapide)", label="Méthode")
        with gr.Column(scale=2):
            with gr.Tab("Générer"):
                bouton = gr.Button("Générer 8 images", variant="primary")
                image = gr.Image(label="Images synthétiques", format="png")
                duree = gr.Textbox(label="Temps de génération")
            with gr.Tab("Comparer les 3 méthodes"):
                bouton2 = gr.Button("Comparer", variant="primary")
                planches = gr.Gallery(label="Même bruit de départ", columns=3, format="png")
    bouton.click(generer, [classe, methode, etapes, guidance, graine], [image, duree])
    bouton2.click(comparer, [classe, etapes, guidance, graine], planches)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--partage", action="store_true", help="lien public temporaire (Colab)")
    demo.launch(share=p.parse_args().partage)
