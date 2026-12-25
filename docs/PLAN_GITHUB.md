# Publier le dépôt et répartir le travail

Le guide demande des commits réguliers, des issues et une contribution visible de **chaque membre**.
Chacun doit donc pousser sa partie depuis **son propre compte**, après l'avoir relue, exécutée et comprise.

## 1. Créer le dépôt (une seule personne)

1. Sur GitHub : *New repository*, nom `diffusion-legere`, sans README.
2. *Settings > Collaborators* : inviter les deux autres membres.
3. Dans le Terminal, depuis le dossier du projet :

```bash
git init -b main
git add README.md requirements.txt .gitignore configs data
git commit -m "Structure du dépôt, configurations et fiche des données"
git remote add origin https://github.com/HOU762/diffusion-legere.git
git push -u origin main
```

## 2. Issues proposées (à répartir entre vous)

| # | Issue | Fichiers |
|---|---|---|
| 1 | Données et exploration | `src/donnees.py`, `src/utils.py`, `notebooks/01_donnees.ipynb` |
| 2 | Baseline CVAE | `src/baseline.py`, `notebooks/02_baseline.ipynb` |
| 3 | U-Net et entraînement | `src/modele.py`, `src/diffusion.py`, `src/entrainement.py`, `notebooks/03_modele.ipynb` |
| 4 | Relancer l'entraînement sur Colab et noter la VRAM | `results/tableaux/entrainement_*.json` |
| 5 | Mesures et évaluation | `src/classifieur.py`, `src/metriques.py`, `src/evaluation.py`, `notebooks/04_evaluation.ipynb` |
| 6 | Figures et tests | `src/figures.py`, `tests/`, `results/` |
| 7 | Démo et vidéo | `demo/`, `notebooks/05_demo.ipynb` |
| 8 | Rapport, licences, fiche du modèle, éthique | `report/`, `docs/` |

Une répartition équilibrée : issues 1, 2 et 8 pour une personne ; 3 et 4 pour une autre ; 5, 6 et 7 pour la troisième.

## 3. Pour chaque issue

```bash
git pull
git add <fichiers de l'issue>
git commit -m "Ajoute la baseline CVAE (closes #2)"
git push
```
