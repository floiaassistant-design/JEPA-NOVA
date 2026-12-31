# E19e–g • Transfert et recherche après interruption

Après les mesures E19a–d, avant calcul sur le passage réservé. [Aperçu Intel magasin](https://github.com/intel-iot-devkit/sample-videos/blob/master/preview/store-aisle-detection.gif), [CC BY 4.0](https://github.com/intel-iot-devkit/sample-videos/blob/master/LICENSE). Source déjà utilisée en E18b pour deux pistes, nouvel épisode avec troisième vêtement et inversion partielle. Annotations avant scores à 640×360, même convention que [E19a](E19a-d.md). Images 29,35,60,66.

| Vêtement | Amorce | Départ | Retour | Futur |
|---|---|---|---|---|
| Turquoise |494,190|492,178|509,201|497,202|
| Rouille |518,326|515,302|452,246|435,246|
| Olive |392,184|398,183|390,167|375,165|

C3 turquoise–rouille, T3 olive–rouille. Le premier est partiellement caché, le dernier ressemble davantage au rouille. Les deux épisodes partagent une trajectoire et les mêmes images. Le pas de prévision reste six images.

**E19e.** Répliquer E19a–d sur ces deux paires. Pour confirmer la robustesse couleur sur cet extrait, exiger 2/2 manuels et ≥54/60 par paire sous décalage. Ne pas modifier les seuils en cas d'échec.

**E19f.** La couleur peut simplement mesurer la clarté du tissu. Comparer les distances de médianes RGB à la luminance de ces mêmes médianes (BT.601) et aux proportions RGB (division par somme, minimum 1). Mêmes décalages et choix forcés. Exiger au moins cinq erreurs de moins pour RGB que la luminance sur les 120 essais réservés. Publier séparément les quatre épisodes exploratoires.

**E19g.** À partir de deux points manuels au départ et à l'amorce, rechercher les deux vêtements dans l'image de retour entière sans accès aux positions finales, ni aux images intermédiaires. Carrés de 48, centres tous les 8 px, médiane RGB approchée sur 6×6 échantillons, même échantillonnage au départ. Coût par piste = distance RGB en niveaux, ou distance géométrique à la vitesse extrapolée en pixels, ou somme brute des deux. Minimum conjoint, centres distincts, chevauchement autorisé. Témoins supplémentaires : maintien exact et vitesse non bornée. Succès si les deux centres ordonnés sont chacun à ≤12 px, publier aussi chaque distance. Hypothèse de gain de la somme si elle dépasse les deux termes seuls sur les quatre épisodes exploratoires et réussit au moins une des deux paires du magasin sans régression de compte sur ce lot. Ne pas ajuster les poids. Usage conditionné à l'initialisation manuelle, différent de la détection autonome.
