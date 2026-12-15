# JEPA-NOVA

Laboratoire expérimental de recherche sur les architectures prédictives à embeddings joints (JEPA), multimodales et sobres en calcul.

**État : prototype 0.1, aucune découverte revendiquée.** Première expérience : prédire la représentation d'une image future à partir d'une image courante et d'une commande discrète de déplacement. Les commandes catégorielles ne constituent pas encore un véritable modèle de langage.

## Démarrage CPU

Python 3.11 recommandé.

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m unittest discover -s tests -v
python experiment.py --steps 300 --seeds 0 1 2 --output results.json
```

Le rapport JSON compare trois conditions : modèle image+action, modèle sans action, modèle sans régularisation anti-effondrement. La prédiction se fait dans l'espace latent ; la précision est évaluée par recherche du plus proche voisin parmi les états possibles, sans entraîner de décodeur.

Voir [protocole](docs/RESEARCH.md) et [instructions permanentes](AGENTS.md). Aucun service payant ni GPU local requis. Licence à décider avant distribution sous licence libre ; dépôt public ne signifie pas automatiquement open source.
