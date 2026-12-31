# E19u–x • Suivre après une annotation, plan du 31 décembre 2026

E19t a réussi 8/12 au premier pic sans comparaison directe. E19d et h ont documenté la dérive des gabarits en foule. Comparer les méthodes sur le même flux plutôt que modifier les signatures. Contexte sur le suivi discriminant léger, [Danelljan et al., ECO, CVPR 2017](https://openaccess.thecvf.com/content_cvpr_2017/papers/Danelljan_ECO_Efficient_Convolution_Operators_for_Tracking_Danelljan_CVPR_2017_paper.pdf), aucune reproduction de modèle ou de code tiers.

Deux reprises A et B [E19t](E19t.md), puis trois trajectoires réservées avant scores. Gilet gris et sac à motifs dans [palace](E19a-d.md) sur un passage antérieur non évalué en E19, et voiture grise en virage du [parking Intel](https://github.com/intel-iot-devkit/sample-videos/blob/master/preview/person-bicycle-car-detection.gif), [CC BY 4.0](https://github.com/intel-iot-devkit/sample-videos/blob/master/LICENSE). Sources déjà connues, deux pistes partagent les mêmes images. Points xy à 640×360 estimés visuellement sur le vêtement, le sac ou le centre de la voiture visible. Amorce puis six mesures espacées de quatre images, numérotation depuis zéro.

| Piste | Début | Amorce | +4 | +8 | +12 | +16 | +20 | +24 |
|---|---:|---|---|---|---|---|---|---|
| Gilet |10|136,188|135,181|128,180|126,179|124,173|122,171|123,170|
| Sac |10|234,179|236,176|234,175|238,171|239,167|241,164|241,162|
| Voiture |8|169,242|175,209|177,177|174,153|156,127|134,111|104,99|

Le sac est celui du vêtement noir à droite du gilet, près de x=234.

**E19u.** Flux causal depuis six images avant amorce, une seule annotation à l'amorce. Toutes les images suivantes disponibles. Maintien initial, LocalTrack gris fixe et adaptatif (0,25), premier pic global E19t (126 coefficients, aucun réapprentissage). Ajouter le même score ridge limité à ±20 px du dernier point, et deux gabarits normalisés 48×48 à pas interne 4, fixes et adaptatifs, sur les mêmes candidats de cette recherche locale (grille E19t de pas 8, prolongement aux bords). Même horizon et nombre de sorties, mesurer les coûts réels distincts. Succès à 12 px, sensibilité 8/16/24, erreur euclidienne moyenne, dérive finale et erreurs >48 px. Pour privilégier la ridge globale sur le lot réservé, exiger ≥12/18, deux bonnes localisations de plus que le meilleur gabarit et une erreur moyenne moindre. Rapporter séparément chaque piste. Sur A et B vérifier les coordonnées E19t.

**E19v.** Sur cinq prédictions par piste, comparer à +4 images le maintien du dernier centre et l'extrapolation du déplacement des quatre dernières images, sans connaissance de la suite. Exiger une erreur moyenne inférieure au maintien propre et à celle du meilleur gabarit extrapolé sur les trois pistes réservées. Inclure toutes les erreurs.

**E19w.** Interrompre le flux après +8, sauter les images +9 à +15 puis reprendre à +16 sans réinitialisation. Si t−6 manque utiliser le dernier passé disponible avant cette date, pour tous les calculs concernés. Comparer succès à +16, +20, +24 contre flux continu. La ridge globale devrait mieux récupérer que le meilleur gabarit sur les neuf retours réservés sans perdre plus d'un succès contre elle-même. Coupure simulée, aucune occlusion naturelle postulée.

**E19x.** À partir de +1, remplacer le tiers droit (x ≥ 432) par une zone animée d'une autre vidéo (parking pour A,B,P, atelier pour voiture, même temps relatif, partie gauche du donneur). Toutes les cibles restent dans la zone intacte. Aucune annotation future utilisée par le suivi. Contrôle artificiel de distracteur lointain, sans modification du contexte immédiat. Exiger zéro changement de position du pic global sur les 18 vues réservées. Comparer aussi les méthodes locales. Aucune promotion sur un test isolé.
