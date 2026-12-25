# Fiche des données : Fashion-MNIST

| Élément | Valeur |
|---|---|
| Source | https://github.com/zalandoresearch/fashion-mnist (Zalando Research) |
| Référence | Xiao, Rasul et Vollgraf, 2017, arXiv:1708.07747 |
| Licence | MIT |
| Contenu | Photos d'articles de mode, sans personne ni donnée personnelle |
| Taille | 60 000 images d'entraînement et 10 000 images de test, 30 Mo compressés |
| Format | Niveaux de gris, 28 × 28 pixels |
| Classes | 10, équilibrées : 6 000 images d'entraînement et 1 000 de test par classe |

## Utilisation dans le projet

1. **Essais** : 5 classes (T-shirt, Pantalon, Robe, Basket, Sac), 3 000 images par classe, soit 15 000 images.
2. **Modèle final** : les 10 classes et les 60 000 images d'entraînement.
3. **Test** : les 10 000 images de test ne servent qu'aux mesures, jamais à entraîner le modèle de diffusion.

Préparation : les pixels passent de 0-255 à l'intervalle -1 à 1. Aucune augmentation : les chaussures sont
toutes orientées dans le même sens, un retournement horizontal créerait des images absentes du jeu réel.

## Limites connues

- Certaines classes se ressemblent beaucoup (Chemise, T-shirt, Pull, Manteau), même pour un humain.
- Images très petites, centrées et sans arrière-plan : les résultats ne se généralisent pas à des photos réelles.

## Téléchargement

`python data/telecharger.py` : les fichiers sont vérifiés par somme MD5 et placés dans `data/brut/`, ignoré par Git.
