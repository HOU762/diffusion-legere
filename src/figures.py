"""Figures du rapport et des notebooks, à partir des tableaux de results/.

Usage : python -m src.figures
"""
import matplotlib.pyplot as plt
import torch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from .diffusion import Diffusion
from .donnees import CLASSES, charger
from .entrainement import charger_baseline, charger_diffusion
from .utils import RACINE, lire_json

FIGURES, TABLEAUX = RACINE / "results/figures", RACINE / "results/tableaux"
ENCRE, GRIS, GRILLE = "#191919", "#666666", "#e4e4e4"
COULEURS = {"ddpm": "#257de0", "ddim": "#f47230", "dpm++": "#00b894"}
NOMS = {"ddpm": "DDPM", "ddim": "DDIM", "dpm++": "DPM-Solver++", "cvae": "CVAE", "reel": "Images réelles"}
MARQUES = {"ddpm": "o", "ddim": "s", "dpm++": "D"}
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRIS, "axes.labelcolor": GRIS, "text.color": ENCRE,
    "xtick.color": GRIS, "ytick.color": GRIS, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRILLE, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "lines.linewidth": 2, "lines.markersize": 7, "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight", "figure.dpi": 110})


def virgule(decimales):
    return FuncFormatter(lambda v, _: f"{v:.{decimales}f}".replace(".", ","))


def axe_etapes(ax, valeurs):
    ax.set_xscale("log")
    ax.set_xticks(valeurs, [f"{v}" for v in valeurs])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Nombre d'étapes (échelle log)")


def axe_fd(axe):
    """Axe logarithmique avec des repères lisibles."""
    axe.set_major_locator(FixedLocator([3, 5, 10, 20, 50, 100]))
    axe.set_minor_locator(NullLocator())
    axe.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def finir(fig, nom):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{nom}.png")
    return fig


def mosaique(ax, images, colonnes):
    """Affiche N x 1 x 28 x 28 images dans une grille, vêtement sombre sur fond blanc."""
    n = len(images)
    lignes = -(-n // colonnes)
    toile = torch.full((lignes * 30, colonnes * 30), -1.0)
    for i, im in enumerate(images.cpu()):
        l, c = divmod(i, colonnes)
        toile[l * 30 + 1:l * 30 + 29, c * 30 + 1:c * 30 + 29] = im[0]
    ax.imshow(toile, cmap="gray_r", vmin=-1, vmax=1, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


def donnees():
    x, y = charger("train")
    fig, ax = plt.subplots(figsize=(7.2, 5))
    mosaique(ax, torch.cat([x[y == c][:12] for c in range(10)]), 12)
    ax.set_yticks([15 + 30 * i for i in range(10)], CLASSES)
    ax.tick_params(length=0)
    return finir(fig, "donnees")


def bruitage():
    """Le calendrier de bruit : ce qui reste de l'image au fil du temps."""
    x, y = charger("test")
    x0 = x[y == 7][3:4]
    g = torch.Generator().manual_seed(3)
    bruit = torch.randn(x0.shape, generator=g)
    instants = [0, 100, 200, 400, 600, 800, 999]
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.7), width_ratios=[1, 1.35])
    for nom, titre, coul in (("lineaire", "linéaire", "#257de0"), ("cosinus", "cosinus", "#f47230")):
        axes[0].plot(Diffusion(1000, nom).abar, color=coul, label=titre)
    axes[0].legend()
    axes[0].yaxis.set_major_formatter(virgule(1))
    axes[0].set(title="Part de signal restante", xlabel="Instant t")
    images = torch.cat([Diffusion(1000, nom).bruiter(x0, torch.tensor([t]), bruit)[0]
                        for nom in ("lineaire", "cosinus") for t in instants])
    mosaique(axes[1], images, len(instants))
    axes[1].set_yticks([15, 45], ["linéaire", "cosinus"])
    axes[1].set_xticks([15 + 30 * i for i in range(7)], [f"t = {t}" for t in instants], fontsize=8)
    axes[1].tick_params(length=0)
    axes[1].set_title("La même image, de plus en plus bruitée")
    fig.tight_layout()
    return finir(fig, "bruitage")


def architecture():
    """Schéma du U-Net."""
    fig, ax = plt.subplots(figsize=(9, 3.3))
    ax.set(xlim=(0, 100), ylim=(0, 40))
    ax.axis("off")

    def boite(x, y, l, texte, coul):
        ax.add_patch(plt.matplotlib.patches.FancyBboxPatch(
            (x, y), l, 7, boxstyle="round,pad=0,rounding_size=1", fc=coul, ec="none"))
        ax.text(x + l / 2, y + 3.5, texte, ha="center", va="center", fontsize=8)

    def fleche(a, b, **k):
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=GRIS, lw=1.3,
                                             shrinkA=0, shrinkB=0, **k))
    clair, moyen, fonce = "#cce3fd", "#9dc8f7", "#6aabf1"
    boite(0, 30, 13, "Image bruitée\n28 x 28", "#efefef")
    boite(18, 30, 16, "1 bloc\n28 x 28, 32 canaux", clair)
    boite(26, 17, 16, "2 blocs\n14 x 14, 64 canaux", moyen)
    boite(39, 4, 22, "2 blocs + attention\n7 x 7, 128 canaux", fonce)
    boite(58, 17, 16, "2 blocs\n14 x 14, 64 canaux", moyen)
    boite(66, 30, 16, "1 bloc\n28 x 28, 32 canaux", clair)
    boite(87, 30, 13, "Vitesse v\n28 x 28", "#efefef")
    boite(0, 4, 24, "Instant t et classe\n(vers tous les blocs)", "#fde3d4")
    fleche((13, 33.5), (18, 33.5))
    fleche((82, 33.5), (87, 33.5))
    fleche((30, 30), (30, 24))
    fleche((41, 17), (41, 11))
    fleche((59, 11), (59, 17))
    fleche((70, 24), (70, 30))
    fleche((34, 33.5), (66, 33.5), ls="--")
    fleche((42, 20.5), (58, 20.5), ls="--")
    fleche((24, 7.5), (39, 7.5))
    ax.text(50, 35, "raccourci", ha="center", color=GRIS, fontsize=9)
    ax.text(50, 22, "raccourci", ha="center", color=GRIS, fontsize=9)
    return finir(fig, "architecture")


def essais():
    lignes = lire_json(TABLEAUX / "essais.json")
    modeles = list(dict.fromkeys(r["modele"] for r in lignes))
    titres = ["Linéaire,\nprédit le bruit", "Cosinus,\nprédit le bruit", "Cosinus,\nprédit la vitesse v"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), width_ratios=[1.15, 1])
    for d, (k, coul) in enumerate(((10, "#f47230"), (50, "#257de0"))):
        v = [next(r for r in lignes if r["modele"] == m and r["etapes"] == k) for m in modeles]
        b = axes[0].bar([i + (d - .5) * .38 for i in range(3)], [r["fd"] for r in v], .35,
                        yerr=[r["fd_ecart"] for r in v], color=coul, ecolor=GRIS, label=f"{k} étapes")
        axes[0].bar_label(b, [f"{r['fd']:.1f}".replace(".", ",") for r in v], padding=3, fontsize=9)
    axes[0].set_xticks(range(3), titres, fontsize=9)
    axes[0].grid(axis="x", visible=False)
    axes[0].legend()
    axes[0].margins(y=.15)
    axes[0].set_title("Distance de Fréchet (plus bas = mieux)")
    y = torch.tensor([0, 1, 3, 7, 8])
    images = []
    for m in modeles:
        r, diff, _ = charger_diffusion(m, "cpu")
        images.append(diff.generer(r, y, 10, "ddim", generateur=torch.Generator().manual_seed(5)))
    mosaique(axes[1], torch.cat(images), 5)
    axes[1].set_yticks([15, 45, 75], titres, fontsize=9)
    axes[1].tick_params(length=0)
    axes[1].set_title("Même bruit de départ, DDIM en 10 étapes")
    fig.tight_layout()
    return finir(fig, "essais")


def courbe_perte():
    fig, ax = plt.subplots(figsize=(5, 2.8))
    c = lire_json(TABLEAUX / "entrainement_complet.json")["courbe"]
    ax.plot(*zip(*c), color="#257de0")
    ax.yaxis.set_major_formatter(virgule(3))
    ax.set(title="Perte d'entraînement du modèle final", xlabel="Étape d'entraînement")
    return finir(fig, "perte")


def guidance():
    lignes = lire_json(TABLEAUX / "guidance.json")["lignes"]
    w = [r["guidance"] for r in lignes]
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.7))
    for ax, cle, titre, f in ((axes[0], "fd", "Distance de Fréchet\n(plus bas = mieux)", 1),
                              (axes[1], "conformite", "Conformité à la classe (%)\n(plus haut = mieux)", 100),
                              (axes[2], "rappel", "Rappel, ou diversité (%)\n(plus haut = mieux)", 100)):
        ax.plot(w, [f * r[cle] for r in lignes], color="#257de0", marker="o")
        ax.set_title(titre, fontsize=10)
        ax.set_xlabel("Force de guidance")
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.set_ylim(top=ax.get_ylim()[1])
    axes[0].set_ylim(bottom=0)
    fig.tight_layout()
    return finir(fig, "guidance")


def methodes():
    """Qualité, conformité et diversité selon le nombre d'étapes."""
    lignes = lire_json(TABLEAUX / "methodes.json")["lignes"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    for ax, cle, titre, f in ((axes[0], "fd", "Distance de Fréchet, échelle log\n(plus bas = mieux)", 1),
                              (axes[1], "conformite", "Conformité à la classe (%)\n(plus haut = mieux)", 100),
                              (axes[2], "rappel", "Rappel, ou diversité (%)\n(plus haut = mieux)", 100)):
        for m in COULEURS:
            s = [r for r in lignes if r["methode"] == m]
            ax.plot([r["etapes"] for r in s], [f * r[cle] for r in s], color=COULEURS[m],
                    marker=MARQUES[m], label=NOMS[m])
        axe_etapes(ax, [5, 10, 20, 50, 100, 1000])
        ax.set_title(titre, fontsize=10)
    axes[0].set_yscale("log")
    axe_fd(axes[0].yaxis)
    axes[1].yaxis.set_major_formatter(virgule(1))
    poignees, noms = axes[0].get_legend_handles_labels()
    fig.legend(poignees, noms, loc="lower center", ncols=3, bbox_to_anchor=(.5, -.07))
    fig.tight_layout()
    return finir(fig, "methodes")


def compromis():
    """Temps de génération contre qualité."""
    lignes = lire_json(TABLEAUX / "methodes.json")["lignes"]
    temps = {(r["methode"], r["etapes"]): r["secondes"] * 1000
             for r in lire_json(TABLEAUX / "vitesse.json")["lignes"] if r["lot"] == 1}
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for m in COULEURS:
        s = [r for r in lignes if r["methode"] == m]
        ax.plot([temps[m, r["etapes"]] for r in s], [r["fd"] for r in s], color=COULEURS[m],
                marker=MARQUES[m], label=NOMS[m])
    c = next(r for r in lignes if r["methode"] == "cvae")
    ax.plot([temps["cvae", 1]], [c["fd"]], "^", color=GRIS, label="CVAE (baseline)", ls="none")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", " ")))
    axe_fd(ax.yaxis)
    ax.set(xlabel="Temps pour une image, en ms (échelle log)", ylabel="Distance de Fréchet (log)",
           title="Vers le bas et la gauche : rapide et fidèle")
    ax.legend()
    return finir(fig, "compromis")


def galerie_methodes():
    """Même bruit de départ, mêmes classes : seule la méthode change."""
    modele, diff, _ = charger_diffusion("complet", "cpu")
    w = lire_json(TABLEAUX / "guidance.json")["choisie"]
    y = torch.tensor([3, 5, 7, 8, 9])
    etapes = [5, 10, 20, 50]
    fig, axes = plt.subplots(3, 4, figsize=(11, 2.3))
    for l, m in enumerate(COULEURS):
        for c, k in enumerate(etapes):
            x = diff.generer(modele, y, k, m, w, torch.Generator().manual_seed(11))
            mosaique(axes[l, c], x, 5)
            if l == 0:
                axes[l, c].set_title(f"{k} étapes", fontsize=10)
        axes[l, 0].set_ylabel(NOMS[m], color=ENCRE, rotation=0, ha="right", va="center")
    fig.tight_layout(h_pad=.3, w_pad=.6)
    return finir(fig, "galerie_methodes")


def galerie_finale():
    """Tirage non trié : 10 images par classe, plus la baseline."""
    modele, diff, _ = charger_diffusion("complet", "cpu")
    w = lire_json(TABLEAUX / "guidance.json")["choisie"]
    y = torch.arange(10).repeat_interleave(10)
    g = torch.Generator().manual_seed(2026)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    mosaique(axes[0], charger_baseline("cpu").generer(y, g), 10)
    mosaique(axes[1], diff.generer(modele, y, 20, "dpm++", w, g), 10)
    axes[0].set_yticks([15 + 30 * i for i in range(10)], CLASSES)
    axes[0].tick_params(length=0)
    axes[0].set_title("Baseline CVAE (1 passage)")
    axes[1].set_title("Diffusion, DPM-Solver++ en 20 étapes")
    fig.tight_layout()
    return finir(fig, "galerie_finale")


def film():
    """Le débruitage pas à pas."""
    modele, diff, _ = charger_diffusion("complet", "cpu")
    y = torch.tensor([3, 7, 8])
    _, images = diff.generer(modele, y, 50, "ddim", 1.5, torch.Generator().manual_seed(4), garder=9)
    fig, ax = plt.subplots(figsize=(8, 2.8))
    mosaique(ax, torch.stack(images, 1).flatten(0, 1).clamp(-1, 1), 9)
    ax.set_yticks([15, 45, 75], [CLASSES[c] for c in y])
    ax.tick_params(length=0)
    ax.set_title("Du bruit à l'image (DDIM, 50 étapes)")
    return finir(fig, "film")


def voisins():
    d = torch.load(RACINE / "results/exemples/voisins.pt", weights_only=True)
    fig, ax = plt.subplots(figsize=(7.5, 2.2))
    mosaique(ax, torch.cat([d["generees"], d["voisines"]]), 8)
    ax.set_yticks([15, 45], ["Générée", "Plus proche image\nd'entraînement"])
    ax.tick_params(length=0)
    return finir(fig, "voisins")


TOUTES = [donnees, bruitage, architecture, essais, courbe_perte, guidance, methodes, compromis,
          galerie_methodes, galerie_finale, film, voisins]

if __name__ == "__main__":
    for f in TOUTES:
        f()
        plt.close("all")
        print("figure :", f.__name__)
