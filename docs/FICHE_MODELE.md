# Fiche du modèle : `complet.pt`

| Élément | Valeur |
|---|---|
| Type | U-Net de diffusion conditionné par la classe |
| Taille | 1 235 041 paramètres, poids enregistrés en 16 bits |
| Résolutions | 28 × 28, 14 × 14, 7 × 7 (attention à 7 × 7) |
| Données | Fashion-MNIST, 60 000 images d'entraînement, 10 classes |
| Entraînement | 6 000 étapes, lots de 128, AdamW, EMA 0,999, calendrier cosinus, prédiction de v |
| Durée | 58 min sur un processeur à 2 cœurs ; 37 min pour le même entraînement sur un GPU T4 |
| Mémoire | 743 Mo de VRAM au plus à l'entraînement, mesurés sur un GPU T4 |
| Réglage conseillé | DPM-Solver++, 20 étapes, guidance 1,5 |

## Usage prévu

Enseignement et démonstration : comprendre la diffusion et comparer des méthodes de génération.

## Usages déconseillés

Présenter les images comme de vraies photos de produits, ou tirer des conclusions sur des images plus grandes ou en couleur.

## Limites observées

- Certaines sandales ont des lanières interrompues.
- La classe Chemise est la moins bien respectée : 90 % des images sont reconnues (20 étapes, guidance 1,5).
- Moins de 10 étapes : la diversité baisse nettement.
- Une guidance supérieure à 2 donne des images trop semblables.

## Copie des données

Distance médiane à la plus proche image d'entraînement : 7,16 pour les images générées, 7,04 pour de vraies images de test.
Aucune copie presque exacte n'a été repérée parmi les 1 000 images contrôlées.
