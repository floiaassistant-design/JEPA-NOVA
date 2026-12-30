# E18b–c • Protocole avant mesures

Aperçus GIF [Intel IoT DevKit](https://github.com/intel-iot-devkit/sample-videos/tree/master/preview), [CC BY 4.0](https://github.com/intel-iot-devkit/sample-videos/blob/master/LICENSE). Décodage gris 480×270. Repères manuels approximatifs (x,y) depuis le coin supérieur gauche, indices à partir de zéro. Aucun média redistribué.

- worker-zone-detection, développement, images 4:54 pas 10 inclus, casque (250,152) (196,110) (158,93) (142,79) (124,70) (112,66)
- one-by-one-person-detection, contrôle, 4:29 pas 5, col (239,132) (272,75) (283,47) (299,46) (290,46) (287,46)
- store-aisle-detection, contrôle, 0:40 pas 8, haut des vestes brune (295,126) (295,126) (294,126) (295,126) (299,126) (305,126) et verte (382,149) (372,141) (367,134) (368,134) (368,134) (365,134). Occlusion partielle finale.

E18b. Hypothèse de défaut de localisation. Compter les repères après initialisation à ≤12 px euclidiens d'une sortie locate brute. Isoler ensuite l'association E18a sur les deux vestes, carrés annotés de 48 px réduits à 12, image initiale contre chacune des cinq suivantes, deux ordres, seuils 0,60 et marge 0,15. Comparer à l'ordre fixe. Deux ordres ne doublent pas l'effectif indépendant.

E18c. Un suivi local initialisé à la main bat-il la position initiale fixe en erreur moyenne et taux à 12 px ? Corrélation normalisée sur 48 px, un point sur quatre par axe, rayon 20 px par axe, pas 2, toutes les images intermédiaires. Comparer modèle initial figé et mise à jour 25 % par image. Même réglage partout, contrôles vus pour annotation uniquement avant fixation. Rapporter chaque piste, temps CPU et mémoire. Déterministe, aucun apprentissage sur les scores. Petit diagnostic descriptif, aucune conclusion populationnelle.
