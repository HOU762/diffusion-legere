# Comprendre et accélérer la diffusion

Projet 4, IA générative visuelle · EMSI, 5e année IA et Data
**Houcine Merkazi, Chams Eddin El Himdi, Hiba Ibnass**

Un petit modèle de diffusion entraîné de zéro sur Fashion-MNIST, puis accéléré : **20 étapes de DPM-Solver++ donnent une
qualité équivalente à 1 000 étapes de DDPM, 55 fois plus vite.**

![Images générées](results/figures/galerie_finale.png)

## Résultats principaux

1 000 images générées par réglage, guidance 1,5, temps mesuré sur un processeur à 2 cœurs.

| Méthode | Étapes | Temps par image | FD (bas = mieux) | Conformité | Rappel (diversité) |
|---|---|---|---|---|---|
| CVAE (baseline) | 1 | 0,8 ms | 100,0 | 81,3 % | 55,5 % |
| DDPM | 20 | 156 ms | 13,9 | 98,3 % | 80,6 % |
| DDIM | 20 | 155 ms | 7,3 | 97,9 % | 86,0 % |
| **DPM-Solver++** | **20** | **156 ms** | **5,4** | **97,7 %** | **88,2 %** |
| DDPM | 1 000 | 8 488 ms | 5,1 | 98,1 % | 88,6 % |

La FD est calculée avec notre propre classifieur : elle n'est **pas comparable** aux FID publiés.
À 100 et 1 000 étapes, une seule graine ; trois graines sinon.

**Sur un GPU T4 (Colab) :** l'entraînement final dure 37 min et utilise au plus **743 Mo de VRAM** (limite : 12 Go).
Le gain de vitesse est le même : 0,18 s en 20 étapes contre 9,7 s en 1 000, soit 54 fois plus vite.
Mesures : `entrainement_gpu_t4.json` et `vitesse_gpu_t4.json` dans `results/tableaux/`.

![Comparaison des méthodes](results/figures/methodes.png)

## Installation et lancement

```bash
pip install -r requirements.txt
python data/telecharger.py          # Fashion-MNIST, 30 Mo
python demo/app.py                  # démo sur http://127.0.0.1:7860
```

Les modèles entraînés sont fournis dans `modeles/` (quelques Mo) : la démo fonctionne tout de suite.

## Refaire les expériences

```bash
python -m src.entrainement juge                              # classifieur d'évaluation
python -m src.entrainement baseline                          # CVAE
python -m src.entrainement diffusion --config essai_cosinus_v
python -m src.entrainement diffusion --config complet        # modèle final
python -m src.evaluation tout                                # toutes les mesures
python -m src.figures                                        # toutes les figures
python -m pytest tests -q                                    # tests
```

Sur processeur, ajouter `--compiler` pour accélérer l'entraînement et les mesures.
Durée sur 2 cœurs : environ 1 h pour le modèle final et 1 h 45 pour toutes les mesures.
Sur Colab, choisir un GPU T4 et mettre `REENTRAINER = True` dans les notebooks 2 et 3.

## Organisation

| Dossier | Contenu |
|---|---|
| `notebooks/` | 01 données, 02 baseline, 03 modèle, 04 évaluation, 05 démo |
| `src/` | Code réutilisable |
| `configs/` | Paramètres des quatre entraînements |
| `data/` | Script de téléchargement et fiche des données |
| `modeles/` | Poids entraînés |
| `results/` | Figures, tableaux (JSON) et exemples |
| `demo/` | Application Gradio et courte vidéo (`demo.mp4`) |
| `report/` | Rapport final |
| `docs/` | Licences, fiche du modèle, éthique, plan GitHub |
| `tests/` | Tests automatiques |
