# Programme scientifique

## Question
Une architecture prédictive à représentations partagées peut-elle exploiter plusieurs modalités avec un coût CPU réduit, sans perdre les distinctions utiles entre états ?

## E0 — environnement contrôlé
Images 8×8 d'un point lumineux, quatre commandes catégorielles de mouvement, grille torique. Toutes les combinaisons position/action sont réparties en apprentissage et test, stratifiées par action. Les états eux-mêmes peuvent apparaître dans les deux ensembles : le test ne mesure que la généralisation à des transitions non entraînées, pas à de nouveaux objets.
- Encodeur partagé, cible stop-gradient, prédicteur conditionné par action.
- Régularisation expérimentale de variance et covariance sur les embeddings ; pas de revendication de reproduction exacte de VICReg, LeJEPA ou SADL.
- Comparaison avec suppression de l'action et suppression des régularisateurs, mêmes graines et budgets.
- Métriques : erreur latente, dispersion des embeddings, rang effectif, précision de recherche du plus proche état (en cas d'égalité, choix déterministe), paramètres et temps.
- Hypothèse : l'action doit améliorer la prédiction de transitions ; la régularisation doit préserver la diversité. Un faible MSE ne suffit pas.
- Références triviales : hasard uniforme 1/64, persistance de la position (0 sur cette tâche), oracle de transition (100 %, diagnostic du générateur).
- Critères exploratoires : vérifier le gain par graine, absence d'effondrement évident et écart à l'oracle. Aucun seuil ne constitue une preuve de généralité.

## Suite
E1 : variations d'apparence, objets multiples et positions entièrement réservées ; validation séparée et baselines de reconstruction.
E2 : commandes linguistiques avec paraphrases et appariement texte/image, modalités manquantes.
E3 : séries temporelles et sons synthétiques liés aux événements, apprentissage cross-modal.
E4 : prédiction multi-étapes, planification et estimation du coût.
E5 : comparer des mécanismes anti-collapse publiés après vérification des sources, puis proposer des variantes nouvelles.

Sources de départ à examiner : I-JEPA (arXiv:2301.08243), V-JEPA (arXiv:2404.08471), VICReg (arXiv:2105.04906). Les annonces récentes sur LeJEPA/SADL doivent être vérifiées séparément avant implémentation.
