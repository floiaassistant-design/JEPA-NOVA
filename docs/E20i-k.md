# E20i–k • Contexte local et refus, 31 décembre 2026

[E20h](E20h.md) manque la disparition du chou-fleur. E18j–n montrait déjà les limites du contraste comme détecteur. Ici, isoler son apport comme vérificateur de la position proposée par le RVB large E20e (inchangé). Inspiration générale sur le contexte, [Mueller et al., CVPR 2017](https://doi.org/10.1109/CVPR.2017.152), sans reprise du filtre ou du code.

**E20i.** Sur les onze pistes E20a–h, mesurer le contraste signé RVB entre le carré central de côté 24 et huit voisins de même taille à décalages −48, 0, 48 sur chaque axe, centre exclu. Échantillonner tous les 4 pixels, ignorer les voisins incomplets. Soustraire la médiane des moyennes voisines. A = erreur absolue moyenne du gabarit E20e, D = distance absolue moyenne du contraste à sa valeur initiale. Amorce fragile si moyenne absolue du contraste initial < 10 niveaux. Compter aussi ses réussites, sans retirer de pistes.

Comparer A, D et max(A,D) en gardant les 75 % de points annotés de moindre score (arrondi inférieur, ordre des pistes puis temps en cas d'égalité). Exiger deux erreurs de moins à 12 px pour max contre A, sans dégrader le sous-ensemble hors tapis évalué séparément. Tri rétrospectif diagnostic, aucune décision en ligne sur ce rang.

**E20j.** Sorties causales, présence certaine ou absence certaine selon les annotations E20a–h, transitions non notées mais parcourues. Référence A de E20f, alerte après deux A >25,5. Même règle avec max. Troisième règle, déclarer absence probable uniquement après deux dépassements consécutifs du max et un passage du centre suivi à ≤48 px d'un bord dans l'image courante ou les trois précédentes. Si alerte sans bord ou amorce fragile sans absence, position incertaine. Sinon émettre la position. La proximité d'un bord seule (même mémoire) sert d'ablation. Position incertaine et absence suppriment la sortie, le suivi interne continue. Mesurer fausses absences, incertitudes, rappels, délais et bons/mauvais points émis. Exiger pour la troisième règle ≥80 % de rappel par sortie, ≤10 % de fausses absences par piste, au moins autant de bons points que A et moins de mauvaises positions émises. Vérifier aussi les absences non détectées avec position émise.

**E20k.** Transférer sans calibration sur trois pistes hors tapis exclues de i–j. Mêmes critères. [Intel, aperçus](https://github.com/intel-iot-devkit/sample-videos/tree/master/preview), [CC BY 4.0](https://github.com/intel-iot-devkit/sample-videos/blob/master/LICENSE), indices depuis zéro à 640×360. Annotations visuelles approximatives avant mesures. Les deux premières pistes sont nouvelles pour ces scores, la troisième reprend une scène connue. Aucune validation indépendante.

| Source et cible | Amorce | Contrôles xy | Présence | Absence |
|---|---|---|---|---|
| people-detection.gif, haut bleu sortant à gauche |0 (42,111)|pas 2 (33,111) (25,111) (16,111)|1–6|17–22|
| head-pose-face-detection-female.gif, coin du vêtement côté gauche de l'image |0 (209,248)|pas 4 (209,248) (209,248) (205,248) (205,248) (209,248)|1–20|aucune|
| store-aisle-detection.gif, bonnet jaune |0 (387,100)|pas 8 (387,100) (387,100) (388,100) (396,100) (410,100)|1–40|aucune|

L'absence du haut ne signifie pas la disparition de la personne. Le bord impose x ≥24, biais possible sur la dernière annotation. Aucun apprentissage ni graine. Deux exécutions, vérifier identité hors ressources et fidélité des trajectoires historiques. CPU et RSS séparés.
