# E19n–p • Apprendre un score de proposition sur CPU

Après E19m et avant apprentissage. Petit témoin supervisé de localisation, indépendant du futur noyau JEPA. Aucun nouveau réglage après les mesures. Pas de coordonnées dans les descripteurs. Cibles positives partielles, les personnes non annotées peuvent servir de faux négatifs.

**E19n.** Développement sur H, P, S et W d'E19j–m (11 vues, 29 centres). À chaque tour exclure une vidéo entière, normaliser et ajuster uniquement sur les trois autres. Chaque image donne 80×45 cellules de 8 px. Centres candidats de pas 8 aux milieux des cellules. Résumer des blocs 16×16 dans une grille de 5×5 autour du candidat avec prolongement du bord. Canaux : luminance, écarts absolus horizontaux et verticaux de luminance, étendue RGB, mouvement absolu 35 à t−6. Régression ridge, entrée centrée réduite, cible gaussienne de largeur σ=12 px autour du plus proche centre, poids 1 + 30 fois cette cible, pénalité 0,1 sur la moyenne pondérée des erreurs (objectif = erreur quadratique moyenne pondérée + 0,1 fois norme carrée, biais libre). 125 coefficients + biais. Maximum huit pics gloutons séparés de 48 px. Témoins grille de huit, pics de mouvement E19l et carte moyenne des positions d'entraînement. Évaluer par appariement injectif à 8/12/16/24 px. Succès si ≥8/29 à 12 px et au moins trois de mieux que le meilleur témoin. Publier les résultats par vidéo et le score en réapprentissage sur les mêmes vues pour mesurer le risque de mémorisation.

**E19o.** Ablation du mouvement seule modification (101 coefficients biais compris). Contrôle négatif du modèle complet en translatant circulairement toutes les annotations d'entraînement de 160 px en x et 88 en y. Un bénéfice du mouvement demande ≥3 succès supplémentaires à 12 px contre la variante statique et un avantage sur les annotations décalées. Les conditions partagent les mêmes vues. Pas de sélection de paramètres.

**E19p.** Ajuster les deux modèles sur H,P,S,W sans modification. Deux GIF Intel distincts consultés à des fins d'annotation uniquement, [classe](https://github.com/intel-iot-devkit/sample-videos/blob/master/preview/classroom.gif) et [duo](https://github.com/intel-iot-devkit/sample-videos/blob/master/preview/head-pose-face-detection-female-and-male.gif), [CC BY 4.0](https://github.com/intel-iot-devkit/sample-videos/blob/master/LICENSE). 640×360. Même protocole et témoins. Caméra presque fixe, sujets assis ou en gros plan. Exiger par modèle ≥6/18 à 12 px et un avantage strict sur le meilleur témoin dans les deux scènes. Épisodes très corrélés, sans revendication de généralité. Les centres des torses visibles sont approximatifs.

| GIF | t | Centres x,y |
|---|---:|---|
|classe|8|106,259 177,208 320,208 425,255|
|classe|24|106,257 177,208 320,209 424,256|
|classe|38|106,257 177,208 320,209 424,256|
|duo|8|161,286 463,286|
|duo|20|162,286 464,286|
|duo|32|162,286 463,286|

Le score ne permet pas de reconnaître ou de suivre une personne. Aucun poids, média ou extrait n'est archivé. Mesurer les temps CPU et le pic mémoire du banc, une seule tâche CPU à la fois.
