# Phase 1 · Retrouver deux objets après une disparition

[Protocole](PHASE1.md) · [Localisation](../reports/e17n_local_summary.json) · [Comparaison](../reports/e18a_local_summary.json) · [Journal](EXPERIMENTS.md)

Le [prototype](../nova_visual.py) reçoit des images grises une par une.
Il conserve les positions des deux dernières observations complètes
et une signature de 36 valeurs par objet. Après un intervalle sans
paire complète, il propose une association, peut s'abstenir et
extrapole les positions d'un pas. Aucun entraînement, réseau ou GPU.
Ce module analytique est un témoin pour une future JEPA.

## Démonstration CPU

Depuis la racine du dépôt, avec Python et NumPy, utiliser un nom
de sortie libre pour la séquence de démonstration.

```bash
python nova_bench18.py --demo exemple.npy
python nova_visual.py exemple.npy
python nova_visual.py exemple.npy --mode combined
```

La démonstration utilise une graine séparée (42). Deux carrés
arrivent en sens opposés, disparaissent sept images et échangent
leurs côtés. Sur la dernière ligne, le mode par défaut affiche
`matched`, `forced_swap=1` et les prochaines positions proposées
[11, 70] et [11, 10] en coordonnées (ligne, colonne).
Les identités de référence sont gauche puis droite juste avant le trou.

Pour un flux, instancier `Tracker()` et appeler `step(image)`
sur chaque matrice uint8 2D. La CLI accepte un fichier NumPy
de forme (temps, hauteur, largeur). Les états sont :

- `observing` : observation de deux régions.
- `missing` : paire incomplète. Après 16 images manquantes
  consécutives, la mémoire expire au pas suivant (`expired`).
- `matched` : les positions ordonnées et la prévision sont acceptées.
- `abstain` : les champs `forced_*` ne sont que l'hypothèse
  forcée utilisée pour l'évaluation. Ne pas l'utiliser comme décision.

Le suivi est réinitialisé après une réassociation ou une abstention.
Un épisode demande deux vues séparées avant disparition pour utiliser
la vitesse. Aucun maintien d'identité sur plusieurs disparitions.
La signature miroir compare les deux affectations possibles. Le mode
`combined` donne un bonus fixe au choix du mouvement. Les modes
`position` et `motion` sont des témoins sans abstention volontaire.
La prévision prolonge le déplacement moyen pendant le trou.

## Résultat réservé

Bonnes associations des deux objets, y compris les échecs de
détection au dénominateur. Chaque lot comprend 640 séquences,
dont 40 avec un objet volontairement absent au retour.

| Règle forcée | Mouvement informatif | Mouvement sans avantage |
|---|---:|---:|
| Même côté | 297 | 299 |
| Vitesse constante | 449 | 301 |
| Apparence miroir | 516 | 528 |
| Combinaison | 532 | 464 |

La **combinaison échoue au critère de transfert**. Le mode par
défaut utilise l'apparence avec abstention. Il accepte 270 et 274
associations, toutes correctes sur ces deux lots. Soit 544 bonnes
réponses pour 1 280 séquences, 656 abstentions et 80 retours incomplets.
Sur les mêmes lots, la combinaison sélective accepte 371 et 351 cas
dont 355 et 323 corrects. Le meilleur compromis dépend du coût des
erreurs. Aucun taux de fiabilité réel n'est déduit de ces essais.

## Limites et reproduction

Deux carrés clairs de taille connue, sans chevauchement aux instants
observés, sur fond sombre. Le détecteur recherche des groupes de
colonnes lumineuses. Un objet caché et une détection manquée ne sont
pas distingués par le prototype. Les textures synthétiques suivent
la grille du descripteur. Le mouvement après retour est favorable à
l'extrapolation. Il reste à tester des régions réelles annotées avant
toute généralisation. Les temps incluent le décodage zlib en mémoire,
sans capture caméra, décodage vidéo usuel ni dépense électrique mesurée.

```bash
export OPENBLAS_NUM_THREADS=1
python nova_window17.py
python nova_bench18.py
python -m unittest discover -s tests
```

Les deux premières commandes émettent les rapports JSON sur la sortie
standard. Les temps et la mémoire dépendent de la machine.


## Suivi initialisé sur vidéo réelle • E18b à E18d

Télécharger les trois GIF du [protocole](E18b-c.md) dans le répertoire
courant en conservant leurs noms et l'extension .gif. Le script vérifie
les empreintes SHA-256 et lit les images successivement. Sous Linux
avec FFmpeg sur le PATH et NumPy installé, exécuter

```bash
OPENBLAS_NUM_THREADS=1 python nova_real18.py > replay18b.json
```

LocalTrack prend une image grise et un point (x,y) à 24 pixels au moins
du bord. Appeler step à chaque image de même taille. alpha=0 fige le
gabarit, alpha=0.25 adapte la signature normalisée. Recherche sur 441
positions au maximum. Le modèle occupe 576 octets par piste hors
coordonnées, objets Python et tableaux temporaires. Le banc associe
ensuite les régions avec describe et mirror_scores de nova_visual.
Les coordonnées de nova_visual sont en ordre inverse (y,x).

[Résultats et limites](EXPERIMENTS.md) · [Contrôle de cadrage](E18d.md).
Le module expérimental ne modifie pas Tracker. Il ne valide ni une
détection autonome ni la reprise d'identité après disparition.


## Croisement de voitures • E18e–i

Placer [car-detection.mp4](https://github.com/intel-iot-devkit/sample-videos/blob/master/car-detection.mp4)
à la racine (Intel IoT DevKit, CC BY 4.0). Même environnement Linux que
pour E18b. Le script contrôle le SHA-256 et charge onze images RGB.

```bash
OPENBLAS_NUM_THREADS=1 python nova_cross18.py > replay18e.json
```

Pour une caméra fixe et un fond vide connu, la fonction
`regions(foreground(rgb, empty, positive=True))` extrait des points
(x,y) sans les annotations. Les seuils en pixels ciblent ce cadrage
384×216. Les annotations servent à évaluer, au contrôle manuel et à
l'initialisation du test d'interruption. L'association automatique
peut s'abstenir même avec deux centres corrects.
[Protocole](E18e-g.md) · [Résultats](EXPERIMENTS.md).

## Transfert et réassociation • E18j–n

Placer [bottle-detection.gif](https://github.com/intel-iot-devkit/sample-videos/blob/master/preview/bottle-detection.gif) à la racine (Intel IoT DevKit, CC BY 4.0). Linux, FFmpeg et NumPy comme ci-dessus. Le banc vérifie l'empreinte et n'écrit aucun média.

```bash
OPENBLAS_NUM_THREADS=1 python nova_transfer18.py > replay18j.json
python -m unittest discover -s tests -p test_transfer18.py
```

[Rapport](../reports/e18j_local_summary.json) · [Protocole](E18j-m.md) · [Rotation](E18n.md).
Dans les compteurs d'association, une catégorie absente vaut zéro. hold et predict sont des moyennes par décision acceptée en pixels, absentes si aucune décision. Pondérer par correct + wrong. empty_bridge compte les régions parasites. Le banc utilise des carrés éloignés des bords et un calendrier imposé. Il conserve les images pour comparaison hors ligne. La fenêtre locale suppose 30 px de marge et des canaux identiques. Elle n'est pas activée dans Tracker.
En E18m, success vaut null aux images 30 et 33 après correction des annotations (bouteilles en cours de retrait). Voir journal.

## Orientation et tapis roulant • E18o–t

Placer [fruit-and-vegetable-detection.gif](https://github.com/intel-iot-devkit/sample-videos/blob/master/preview/fruit-and-vegetable-detection.gif) à la racine (Intel IoT DevKit, CC BY 4.0). Même environnement Linux, vérification SHA-256 intégrée.

```bash
export OPENBLAS_NUM_THREADS=1
python nova_orientation18.py > replay18o.json
python nova_height18.py > replay18t.json
python -m unittest discover -s tests -p test_orientation18.py
```

[Rapport o–s](../reports/e18o_local_summary.json) · [Rapport t](../reports/e18t_local_summary.json).
fixed = fenêtre 60, crop = masque et miroir, d4 = masque et huit symétries. Compteur absent = zéro. Dans choices, 0 garde l'ordre, 1 permute, null signifie abstention et missing perte. Les deux régions doivent être séparées en x. Le recadrage inclut les pixels parasites de chaque moitié et reste expérimental. Les scripts ne modifient pas Tracker.

## Transfert et symétries • E18u–z

Placer à la racine les GIF Intel IoT DevKit [bolt-multi-size-detection.gif](https://github.com/intel-iot-devkit/sample-videos/blob/master/preview/bolt-multi-size-detection.gif), [car-detection.gif](https://github.com/intel-iot-devkit/sample-videos/blob/master/preview/car-detection.gif) et [fruit-and-vegetable-detection.gif](https://github.com/intel-iot-devkit/sample-videos/blob/master/preview/fruit-and-vegetable-detection.gif), [CC BY 4.0](https://github.com/intel-iot-devkit/sample-videos/blob/master/LICENSE). Linux, FFmpeg et NumPy comme précédemment. Empreintes contrôlées. Le banc polaire synthétique peut être exécuté seul sans GIF.

```bash
export OPENBLAS_NUM_THREADS=1
python nova_ablation18.py > replay18u.json
python nova_polar18.py > replay18w.json
python nova_texture18.py > replay18y.json
python -m unittest discover -s tests -p test_polar18.py
```

[Rapport u–v](../reports/e18u_local_summary.json) · [w–x](../reports/e18w_local_summary.json) · [y–z](../reports/e18y_local_summary.json). Compteur absent = zéro. En w–x les graines 881–885 désignent w et 981–985 x. Les durées de timings sont en ns, views et pairs sont des comptes. En z, 0 garde l'ordre x, 1 inverse, null indique une abstention. Aucun changement du Tracker.

## Croisements réels • E19a–h

Linux, Python, NumPy et FFmpeg comme précédemment. Placer les sources publiques à la racine en conservant les noms et extensions. Les scripts contrôlent les SHA-256 avant décodage. Aucun média inclus.

- [palace.mp4](https://github.com/FoundationVision/ByteTrack/blob/main/videos/palace.mp4), démonstration ByteTrack, voir [provenance et limites](E19a-d.md).
- [face-demographics-walking.gif](https://github.com/intel-iot-devkit/sample-videos/blob/master/preview/face-demographics-walking.gif) et [store-aisle-detection.gif](https://github.com/intel-iot-devkit/sample-videos/blob/master/preview/store-aisle-detection.gif), Intel IoT DevKit, CC BY 4.0.

```bash
export OPENBLAS_NUM_THREADS=1
python nova_cross19.py > replay19a.json
python nova_search19.py > replay19e.json
python nova_follow19.py > replay19h.json
python -m unittest discover -s tests -p test_cross19.py
```

[Rapport a](../reports/e19a_local_summary.json) · [e](../reports/e19e_local_summary.json) · [h](../reports/e19h_local_summary.json). Le deuxième banc reprend les quatre épisodes initiaux et ajoute le magasin. Dans manual, 1 inverse l'ordre x, 0 le conserve et null signifie abstention. Dans automatic, une association n'est évaluée que si les deux vues passent le contrôle de localisation. Dans search et tracking les distances sont en pixels dans l'ordre des pistes au départ. Les coordonnées de référence ne sont jamais fournies au suivi après l'amorce. Les tests unitaires n'ont pas besoin des vidéos.

Pour [E19i](E19i.md), exécuter `python nova_recall19.py` depuis la racine. Le calcul relit directement le rapport E19e sans décoder de vidéo. Le maximum utilise les annotations et ne constitue pas un détecteur.

## Localisation et adaptation supervisée • E19j–t

Préparer les trois médias E19a–h et les cinq GIF Intel IoT DevKit supplémentaires [pause](https://github.com/intel-iot-devkit/sample-videos/blob/master/preview/face-demographics-walking-and-pause.gif), [classe](https://github.com/intel-iot-devkit/sample-videos/blob/master/preview/classroom.gif), [duo](https://github.com/intel-iot-devkit/sample-videos/blob/master/preview/head-pose-face-detection-female-and-male.gif), [atelier](https://github.com/intel-iot-devkit/sample-videos/blob/master/preview/worker-zone-detection.gif) et [table](https://github.com/intel-iot-devkit/sample-videos/blob/master/preview/one-by-one-person-detection.gif), [CC BY 4.0](https://github.com/intel-iot-devkit/sample-videos/blob/master/LICENSE). Conserver noms et extensions. Aucun média requis pour les tests unitaires. Les bancs relisent les rapports versionnés nécessaires sans écraser les résultats.

```bash
export OPENBLAS_NUM_THREADS=1
python nova_localize19.py > replay19j.json
python nova_propose19.py > replay19n.json
python nova_adapt19.py > replay19q.json
python nova_union19.py > replay19s.json
python nova_mobile19.py > replay19t.json
python -m unittest discover -s tests -p test_localize19.py
```

[Rapports j](../reports/e19j_local_summary.json) · [n](../reports/e19n_local_summary.json) · [q](../reports/e19q_local_summary.json) · [s](../reports/e19s_local_summary.json) · [t](../reports/e19t_local_summary.json). Les compteurs hits sont des nombres de centres couverts par appariement optimal. Seul top de E19t sélectionne le premier pic unique. refit de E19n est un diagnostic sur les données vues. Les scripts sont des bancs expérimentaux, sans ajout au Tracker.

## Suivi initialisé et prévision • E19u–z

Utiliser palace.mp4, worker-zone-detection.gif et one-by-one-person-detection.gif des séries précédentes, plus [person-bicycle-car-detection.gif](https://github.com/intel-iot-devkit/sample-videos/blob/master/preview/person-bicycle-car-detection.gif) (Intel IoT DevKit, CC BY 4.0). Même environnement Linux et empreintes contrôlées. Les rapports publiés ne sont pas écrasés.

```bash
export OPENBLAS_NUM_THREADS=1
python nova_track19.py > replay19u.json
python nova_fast19.py > replay19y.json
python -m unittest discover -s tests -p test_track19.py
```

[Rapport u–x](../reports/e19u_local_summary.json) · [Rapport y–z](../reports/e19y_local_summary.json). Dans les deux bancs, temps 0 = point initial. clean = flux continu, gap = interruption et panel = distracteur ajouté. Dans le premier, ridge cherche sur toute l'image et local sur les voisins. Dans le second, fast calcule uniquement les caractéristiques nécessaires au modèle local. Les dictionnaires future et forecast sont indexés par instant prédit. Le banc simule un accès causal aux images stockées. Le Tracker principal reste inchangé.

## E20a–h • Alerte de perte, suivi et prédiction

Placer à la racine les quatre GIF de [E20a–d](E20a-d.md), worker-zone-detection.gif et one-by-one-person-detection.gif. Pour le transfert [E20h](E20h.md), fournir fruit-and-vegetable-detection.gif, person-bicycle-car-detection.gif et palace.mp4 selon [E19u](E19u-x.md). Empreintes contrôlées dans nova_cross19.py, FFmpeg 7.1.6 pour la mesure. Lancer séparément depuis la racine.

```bash
export OPENBLAS_NUM_THREADS=1
python nova_loss20.py > /tmp/e20a.json
python nova_range20.py > /tmp/e20e.json
python nova_range20.py --transfer > /tmp/e20h.json
```

[Rapport a–d](../reports/e20a_local_summary.json) · [e–g](../reports/e20e_local_summary.json) · [h](../reports/e20h_local_summary.json). Comparer cases hors temps et mémoire. L, F, R, C désignent vis, pomme, bouteille, voiture rouge. A et B sont les témoins E19t. Trace par image après amorce, ordre t, x, y puis deux cosinus (adaptatif, initial) pour a–d ou erreur absolue moyenne pour e–h (null pour la référence adaptative). Le suffixe 2 du premier banc indique la confirmation sur deux images, celui des variantes gray et rgb indique le pas spatial dans le second banc. track conserve toutes les positions, gate applique le filtre. delay vaut null si aucune absence signalée pendant une absence ou si présence continue. hold_velocity_px donne les erreurs moyennes des deux prévisions, maintien puis vitesse. Pondérer par points pour agréger. Le suivi interne continue pendant chaque abstention. Aucun média requis pour les tests unitaires.

## E20i–o • Vérification de position et sortie du champ

Utiliser les sources E20a–h et les trois GIF de [E20k](E20i-k.md). Même décodage, indices depuis zéro. U désigne le haut bleu, J le coin d'un vêtement et S le bonnet. À la racine, comparer chaque clé cases au rapport publié. Les analyses en aval lisent les rapports publiés pour figer les trajectoires.

```bash
export OPENBLAS_NUM_THREADS=1
python nova_context20.py > /tmp/e20i.json
python nova_exit20.py > /tmp/e20l.json
python nova_confirm20.py > /tmp/e20n.json
python nova_audit20.py > /tmp/e20o.json
```

[Rapport i](../reports/e20i_local_summary.json) · [l](../reports/e20l_local_summary.json) · [n](../reports/e20n_local_summary.json) · [o](../reports/e20o_local_summary.json). i enregistre t, x, y, A, D et état. Compteurs omis si nuls, delay null sans détection en absence. l lit i et redécode les préfixes des témoins, n lit i et l et décode les paires de vérification. Dans n, null indique aucune prévision, side 0 à 3 correspond à gauche, droite, haut, bas. moves donne le déplacement normal estimé sans puis avec recherche tangentielle. o lit n, late_stop_alerts null pour la bouteille déjà absente. Aucune vidéo nécessaire aux tests unitaires. Les bancs expérimentaux laissent le suivi du prototype inchangé.

## E20p–w • Visibilité et retour

Reprendre les sources E20i–o, ajouter [le témoin Intel M](E20s-u.md). Les médias sont vérifiés par empreinte. Exécuter depuis la racine sans écraser les références. Chaque banc lit les rapports publiés des étapes antérieures. Comparer les clés cases, hors ressources.

```bash
export OPENBLAS_NUM_THREADS=1
python nova_border20.py > /tmp/e20p.json
python nova_return20.py > /tmp/e20s.json
python nova_entry20.py > /tmp/e20v.json
python nova_motion20.py > /tmp/e20w.json
```

[Rapport p](../reports/e20p_local_summary.json) · [s](../reports/e20s_local_summary.json) · [v](../reports/e20v_local_summary.json) · [w](../reports/e20w_local_summary.json). p recalcule les prévisions en flux, vérifie n, enregistre t et fractions changement, couleur, intersection avec repli. La relecture des images antérieures au déclenchement sert aux montages uniquement. s exploite p, n et i. Les blocs de zone donnent les réponses positives dans l'ordre toujours visible, erreur moyenne et fraction de couleur, région cible puis témoin. v relit n et i. w relit p, n, s et v. Les lignes de coûts sont dans l'ordre image initiale, suivante, erreur sans déplacement, erreur avec déplacement. Une ligne en ordre temporel décroissant concerne le retour simulé. Ces audits stockent des mesures intermédiaires pour tester plusieurs scénarios, leur RSS inclut le décodage et les caches. Les tests unitaires ne nécessitent aucun média.

## E20x–z et E21a–b • Une rentrée naturelle en flux continu

Placer à la racine dans bedroom/ les JPEG 00114.jpg à 00169.jpg du [répertoire public de la séquence](https://github.com/facebookresearch/sam2/tree/main/notebooks/videos/bedroom). Empreinte globale et annotations dans [le protocole](E20x-z.md). Aucun modèle SAM ni poids requis. Pour le contrôle de concordance du premier banc, garder les six extraits de sortie E20p (GIF Intel de la vis, des fruits, de la bouteille, de la voiture et du haut bleu, deux sorties sur les fruits) et le rapport w du dépôt. Le second banc ne lit que les JPEG. Aucune image nécessaire aux tests unitaires.

```bash
export OPENBLAS_NUM_THREADS=1
python nova_natural20.py > /tmp/e20x.json
python nova_rank21.py > /tmp/e21a.json
```

[Rapport x](../reports/e20x_local_summary.json) · [rapport a](../reports/e21a_local_summary.json). Comparer scene et, le cas échéant, regression hors ressources. LiveExit reçoit un point initial, puis des images RVB consécutives 640×360 non modifiées par l'appelant. Chaque pas renvoie les alertes et le candidat éventuel. hits conserve les premières décisions, verified désigne la règle E20w. Le candidat brut ne suffit pas à établir un retour. Les deux recherches de diagnostic y reçoivent le bord et une date d'absence, indépendamment de LiveExit. Elles ne pilotent jamais ses sorties. Les distances après rentrée sont dans l'ordre cible puis leurre. Dans E21a, narrow et wide désignent les grilles limitée et étendue, rival le meilleur coût à au moins 48 pixels du minimum. Les deux bancs restent expérimentaux.
