"""Classifieur utilisé comme « juge » : il sert aux mesures, jamais à la génération."""
import torch
import torch.nn as nn


class Classifieur(nn.Module):
    def __init__(self, nb_classes=10):
        super().__init__()

        def bloc(e, s):
            return nn.Sequential(nn.Conv2d(e, s, 3, padding=1, bias=False), nn.BatchNorm2d(s),
                                 nn.ReLU(), nn.Conv2d(s, s, 3, padding=1, bias=False),
                                 nn.BatchNorm2d(s), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout(0.2))

        self.corps = nn.Sequential(bloc(1, 32), bloc(32, 64), bloc(64, 128), nn.Flatten(),
                                   nn.Linear(128 * 9, 64), nn.ReLU())
        self.tete = nn.Linear(64, nb_classes)

    def forward(self, x):
        return self.tete(self.corps(x))

    @torch.no_grad()
    def analyser(self, x, taille=500):
        """Renvoie (caractéristiques N x 64, classes prédites)."""
        self.eval()
        f = torch.cat([self.corps(p) for p in x.split(taille)])
        return f, self.tete(f).argmax(1)
