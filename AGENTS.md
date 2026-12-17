# Instructions permanentes — JEPA-NOVA

## Mission
Explorer des architectures JEPA multimodales à faible coût, en privilégiant la rigueur scientifique, les expériences reproductibles et les innovations vérifiables.

## Contraintes
- CPU d'abord. Aucun GPU de l'utilisateur, API payante, achat, abonnement supplémentaire ou cloud facturable sans autorisation explicite.
- GitHub Actions uniquement pour les tests et expériences courtes directement liées au développement, dans les limites du service. Pas de calcul permanent, pas de contournement de quotas. Un seul job CPU simultané, timeout explicite, pas de cron initial.
- Python, dépendances minimales et gratuites ; vérifier licences et provenance. Ne jamais déposer de secrets, données personnelles ni poids volumineux.
- Ne pas présenter une hypothèse comme une découverte. Distinguer proposition, résultat mesuré, reproduction et validation indépendante.
- Ne pas attribuer une innovation à un article non vérifié. Documenter les sources (DOI/arXiv, date/version, licence) avant reproduction.
- Développement par petites modifications testables. Préserver les résultats négatifs. Pour les changements substantiels, utiliser une branche et une PR ; fusionner uniquement après contrôles et autorisation applicable.
- Ne pas modifier la visibilité du dépôt ni choisir une licence à la place du propriétaire.

## Méthode
1. Définir une hypothèse falsifiable, une référence et une métrique avant les essais.
2. Isoler les variables par ablations. Utiliser plusieurs graines, séparation apprentissage/test, tests de fuite et mesures de collapse.
3. Journaliser code/configuration, graines, dépendances, temps CPU, nombre de paramètres, résultats par graine et incertitude.
4. Ne pas optimiser sur le jeu de test ; réserver un jeu final indépendant avant toute revendication de généralisation. Les premières mesures sont exploratoires.
5. Favoriser des expériences minuscules puis augmenter l'échelle seulement si justifié.
6. Maintenir docs/RESEARCH.md et docs/EXPERIMENTS.md ; expliquer les limites et prochaines étapes.

## Mémoire scientifique et reprise
- Au début de chaque reprise, lire `docs/KNOWLEDGE.md` en complément de ce fichier, des protocoles, des dernières entrées du journal et des PR ouvertes. La synthèse ne remplace jamais les sources détaillées.
- Avant un nouvel essai, rechercher les expériences similaires et leurs résultats négatifs. Si une piste est déjà rejetée ou suspendue, expliciter la nouvelle hypothèse et respecter les conditions de réouverture ; ne pas ajuster sur les données de test déjà consultées.
- Après chaque série, mettre à jour `docs/KNOWLEDGE.md` si un acquis, une limite, une décision, un blocage ou une piste change ; actualiser la date et le dernier ID couvert. Garder les références vers le journal et les rapports, même pour les échecs. En cas de divergence, vérifier les sources primaires.
- Pour une reprise longue, privilégier les expériences discriminantes à faible coût et changer d'hypothèse si une série n'apporte plus d'information, sans modifier rétrospectivement ses critères.
