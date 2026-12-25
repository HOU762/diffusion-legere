# Réflexion éthique

**Images synthétiques signalées.** La démo indique que les images sont synthétiques. Si elles sont
réutilisées, cette mention doit les accompagner.

**Copie des données d'entraînement.** Un modèle génératif peut mémoriser ses exemples. Nous comparons donc
chaque image générée à sa plus proche voisine du jeu d'entraînement (`results/tableaux/copie.json`). Cette mesure
en pixels détecte les copies presque exactes, pas les ressemblances plus subtiles.

**Données personnelles.** Fashion-MNIST ne contient ni visage ni information personnelle. La même méthode
appliquée à des visages poserait des questions de consentement et de droit à l'image.

**Biais.** Le jeu reflète le catalogue d'un seul vendeur européen. Le modèle ne représente donc pas la diversité
des vêtements, par exemple les tenues marocaines traditionnelles.

**La guidance réduit la diversité.** Une guidance forte donne des images plus typiques : les cas rares
disparaissent. Le même effet sur des données sensibles renforcerait les stéréotypes.

**Coût de calcul.** Le modèle est volontairement petit et réduire le nombre d'étapes diminue d'autant l'énergie
nécessaire à chaque image.

**Usage de l'IA dans ce travail.** À compléter par l'équipe selon les règles de l'enseignant : ce projet a été
préparé avec l'aide d'un assistant IA (Claude).
