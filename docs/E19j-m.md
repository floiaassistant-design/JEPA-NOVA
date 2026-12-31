# E19j–m • Localisation sans initialisation, 31 décembre 2026

Plan avant calcul. Développement sur les huit vues uniques [E19i](E19i.md), 20 centres. Images RGB 640×360 comparées à t−6. Même masque absolu 35 et mêmes régions que E19c. Les annotations servent uniquement aux mesures. Appariement injectif maximal à 12 px, sensibilité 8/16/24. Ce rappel est une borne haute, pas une association automatique.

**E19j.** E7l trouvait des translations nulles sur un autre échantillonnage lié à l'audio. Ici, sur des paires explicitement choisies pour le mouvement, minimiser l'écart absolu gris plafonné à 25 sur grille de pas 8 avec marge 12. Tester toutes translations entières ±12 px, départager par moindre norme. Vérification sur chaque référence translatée artificiellement de (+5,−3) et (−8,+6), objectif ≥15/16 à un pixel. Aligner la référence sans bouclage, ignorer les bords non recouverts. Comparer les erreurs sur grille décalée de quatre pixels et la fraction de pixels actifs à recouvrement égal. Gain de localisation si au moins trois centres de plus que la référence brute à 12 px à budget égal, en retenant par vue les n régions de plus grande masse, n = minimum des deux comptes. Un décalage global estimé peut inclure le mouvement des sujets. Contexte [Aharon et al., BoT-SORT, arXiv:2206.14651](https://arxiv.org/abs/2206.14651), sans reproduction de méthode ni de poids.

**E19k.** Sur les boîtes brutes E19c, compter les centres à l'intérieur puis le maximum en imposant une cible par boîte, et la fraction d'image couverte. Calculer le plafond à 12 px si l'abscisse est figée et la hauteur libre, puis le cas réciproque. Hypothèse d'erreur essentiellement verticale si libérer y permet ≥15/20 et au moins quatre de plus que libérer x. Rapporter la proportion de pixels actifs dans un carré de 48 autour des repères. Aucun seuil adapté aux mesures.

**E19l.** La projection en colonnes peut joindre des mouvements distincts. Comparer à des maxima de masse 2D (somme du masque dans un carré de 48, pas 8, exclusion euclidienne <48 entre centres, arrêt à masse nulle). Même nombre maximum de propositions que les régions brutes de chaque vue, pas de remplissage artificiel. Tester sur masque brut et aligné, témoin grille E19i au même plafond. Exiger pour chaque variante ≥5 centres supplémentaires face aux régions brutes et mieux que la grille. Contrôle secondaire à plafond fixe de huit propositions par vue avec grille de huit. Pas de sélection de signature.

**E19m.** Extrait Intel [face-demographics-walking-and-pause.gif](https://github.com/intel-iot-devkit/sample-videos/blob/master/preview/face-demographics-walking-and-pause.gif), [CC BY 4.0](https://github.com/intel-iot-devkit/sample-videos/blob/master/LICENSE), inspecté pour sélection mais jamais scoré ici. Centres de torses visibles, ordre x, trois vues corrélées, sujets plus grands et arrêt partiel. Même comparaison qu'en développement. Exiger ≥5/9 à 12 px et mieux que les régions brutes à leur budget pour chaque variante. Contrôle à huit identique à E19l. Aucun réglage entre lots.

| t | gauche | milieu | droite |
|---|---|---|---|
|8|127,271|300,257|455,292|
|20|105,271|296,249|488,293|
|32|102,270|292,250|483,296|

Les centres sont des estimations manuelles. Les boîtes de mouvement ne sont pas des boîtes de personnes. Aucun apprentissage ni média publié.
