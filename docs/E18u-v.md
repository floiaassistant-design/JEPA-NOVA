# E18u–v • Plan avant scores

## E18u • Transfert de la hauteur

Intel IoT DevKit, [boulon](https://github.com/intel-iot-devkit/sample-videos/blob/master/preview/bolt-multi-size-detection.gif) et [voitures](https://github.com/intel-iot-devkit/sample-videos/blob/master/preview/car-detection.gif), [CC BY 4.0](https://github.com/intel-iot-devkit/sample-videos/blob/master/LICENSE). Première scène nouvelle dans cette série, seconde contrôle de la scène E18e sous encodage GIF. FFmpeg 384×216 RGB. Références vides vérifiées 0 et 61 respectivement, seconde hors ligne. Annotations visuelles approximatives avant mesure, milieu de la silhouette visible hors ombre, ordre x. Les voitures touchent parfois le bord.

| Boulon | x,y | Voitures | Claire | Rouge |
|---|---|---|---|---|
|7|104,107|28|86,107|200,144|
|8|123,107|29|85,113|199,139|
|9|142,107|30|84,124|199,130|
|10|160,107|31|83,132|198,125|
|11|178,107|32|81,137|197,115|
|12|196,107|33|80,140|196,109|

Masque absolu 35 et trois estimateurs E18t sans ajustement. Une vue réussit si nombre exact et chaque centre à ≤12 px. Rapporter aussi 8 et 16, erreur verticale absolue par objet sur vues complètes. Prévision par vitesse constante contre maintien sur les quatre triplets glissants par scène, sans exiger la détection future. Pour préférer la moyenne à la mi-hauteur, exiger sur chaque scène au moins autant de vues réussies, ≥5/6 complètes, erreur verticale globale strictement réduite sans hausse par objet >2 px, quatre prévisions complètes, erreur euclidienne moyenne prédite au plus égale à la mi-hauteur et inférieure au maintien. Même critère pour la médiane. Aucun score conditionnel ne remplace les absences.

## E18v • Dissocier bruit et angle

Graines 781–785, 12 paires par graine, côtés 36/60/78 équilibrés ainsi que la permutation. Générateur de vagues E18q, mêmes paramètres pour 0/15/30/45/90°, avec et sans bruit uniforme entier ±8, bruit couplé entre angles, indépendant entre vues. Recadrage E18p, miroir et D4, seuils 0,60 et 0,15 gelés. Hypothèse pour D4 : à 30° et 45°, la perte de bonnes réponses sans bruit face à 0° est ≥30 sur 60 et supérieure à l'écart absolu dû au bruit au même angle. Publier erreurs, abstentions, pertes, résultats par graine. Ne pas ajuster sur ce lot.
