# JEPA-NOVA

**[Phase 1 · Prototype visuel exécutable](docs/VISUAL.md)** · Réassociation et prévision à un pas sur scènes simulées, E17n et E18a.

**[Bilan scientifique au 30 décembre 2026](docs/BILAN-E17m.md)** · Résultats jusqu’à E17m, limites et prochain prototype visuel.

Laboratoire expérimental de recherche sur les architectures prédictives à embeddings joints (JEPA), multimodales et sobres en calcul.

**État : prototype 0.1, aucune découverte revendiquée.** Première expérience : prédire la représentation d'une image future à partir d'une image courante et d'une commande discrète de déplacement. Les commandes catégorielles ne constituent pas encore un véritable modèle de langage.

## Démarrage CPU

Mesures locales sur Python 3.12.16. La CI teste aussi Python 3.11 avec PyTorch 2.7.1.

```bash
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m unittest discover -s tests -v
python experiment.py --steps 300 --seeds 0 1 2 --output results.json
```

Le rapport JSON compare cinq conditions : modèle image+action, modèle sans action, modèle sans régularisation anti-effondrement, matrices libres et matrices partagées par paire inverse. La prédiction se fait dans l'espace latent ; la précision est évaluée par recherche du plus proche voisin parmi les états possibles, sans entraîner de décodeur.

Voir [protocole](docs/RESEARCH.md) et [instructions permanentes](AGENTS.md). Aucun service payant ni GPU local requis. Licence à décider avant distribution sous licence libre ; dépôt public ne signifie pas automatiquement open source.

[Journal scientifique](docs/EXPERIMENTS.md) · [Mesures par graine](reports/e0b.json)

Sur cette grille, la meilleure moyenne dépend fortement des trajets inverses déjà observés. E0c réserve désormais les deux sens ensemble.

## E0c — image et action

Exécuter `python grouped.py > results-e0c.json` pour comparer six variantes
sur cinq graines avec des allers-retours entièrement réservés.
[Résultats détaillés](reports/e0c.json). L'encodage périodique fournit au
modèle la géométrie de la grille. Les commandes restent catégorielles.

## E1 — positions réservées et deux objets

- `python positions.py > results-e1a.json` compare cinq modèles sur un rectangle absent de l'apprentissage et une forme inédite. [Mesures E1a](reports/e1a.json).
- `python pairs.py` énumère les ambiguïtés de deux représentations spatiales avant apprentissage. [Diagnostic E1b](reports/e1b.json).

La décomposition en lignes et colonnes est fournie au modèle. Il apprend les codes associés et la dynamique des commandes.

## E1c — deux objets en mouvement

`python motion.py > results-e1c.json` compare quatre représentations
sur des écarts entre points réservés au test. La diagonale distingue les
2016 scènes et améliore le premier pas. Son avantage disparaît à quatre
pas sans nouvelle observation. [Mesures E1c](reports/e1c.json).

## E1d — anticiper plusieurs commandes

`python horizon.py > results-e1d.json` compare l'entraînement à un pas,
à deux horizons et avec une pénalité de retour. [Mesures E1d](reports/e1d.json).
Le modèle mixte atteint 93,93 % à quatre pas sur les graines 40 à 44.
Le témoin à coût voisin reste meilleur sur trois des cinq graines.
Voir le journal pour les virages, les limites et la seconde série.

## E2 — consignes en français

`python language.py > results-e2.json` entraîne le modèle de mouvement puis
trois lecteurs de consignes synthétiques. Exemple réservé au test :
« choisis droite puis ignore gauche ». Deux points se déplacent ensemble.
La scène est fournie sous forme de positions exactes. Le lecteur sélectionne
une des quatre commandes apprises. Les verbes inconnus restent une limite.
[Résultats E2](reports/e2.json) et [journal](docs/EXPERIMENTS.md).

## E2c et E2d — consignes avec des directions parasites

- `python context.py > results-e2c.json` compare six lecteurs sur les graines 70 à 74. [Résultats E2c](reports/e2c.json).
- `python context.py --extension > results-e2d.json` compare deux mémoires sur les graines 80 à 84. [Résultats E2d](reports/e2d.json).

Les deux scores par condition indiquent la direction choisie et l'état
futur prédit. Le lecteur élargi utilise les mots autour d'une direction.
Lorsque tous les indices de l'incise changent, il perd son avantage.

## E2e et E2f — indices lexicaux et masquage

- `python transfer.py > results-e2e.json` remplace séparément les trois mots qui introduisent une direction parasite. [Mesures E2e](reports/e2e.json).
- `python transfer.py --mask > results-e2f.json` compare le même lecteur avec et sans masquage de mots à l'entraînement. [Mesures E2f](reports/e2f.json).

Les rapports distinguent le choix de la direction et la prédiction du
mouvement. Les deux positions de l'incise sont évaluées séparément.

## E2g — longueur des consignes et stabilité du mouvement

- `python stability.py > results-e2g.json` compare deux répartitions des longueurs avec le même vocabulaire. [Langage](reports/e2g.json).
- `python stability.py --dynamics > results-world.json` introduit progressivement la prédiction à quatre pas. [Dynamique](reports/e2g-world.json).
- `python stability.py --refocus > results-refocus.json` renforce ensuite la prédiction immédiate sur dix autres graines. [Seconde série](reports/e2g-refocus.json).

## E2h — ordre des mots et stabilité

- `python crossed.py > results-e2h.json` compare une lecture avant et une moyenne des deux sens à poids partagés. [Langage](reports/e2h.json).
- `python crossed.py --compact > results-compact.json` remplace les suites de mots inconnus par un seul repère ou les retire. [Contrôles](reports/e2h-compact.json).
- `python crossed.py --world > results-crossed.json` croise quatre initialisations et quatre partitions. [Mouvement](reports/e2h-world.json).

Dans les rapports linguistiques, B signifie avant et A après. La première
lettre concerne la direction à suivre et la seconde la direction à ignorer.

## E2i — consignes impossibles à distinguer

- `python collisions.py > results-collisions.json` énumère les collisions et les plafonds de précision. [Audit](reports/e2i.json).
- `python crossed.py --paired > results-paired.json` compare un et deux repères pour les mots inconnus. [Mesures](reports/e2i-paired.json).
- `python batch_effects.py > results-batches.json` sépare les tirages de lots des changements de direction. [Dynamique](reports/e2i-world.json).

Un plafond de 100 % signifie seulement que les codes permettent de distinguer les cibles sur le jeu énuméré.

## E2j — rôle de deux verbes par démonstration

`python grounding.py > results-e2j.json` compare deux dictionnaires
possibles pour deux verbes inconnus. Le modèle observe un déplacement
sur un axe, puis interprète des consignes sur l'autre. Un deuxième essai
sépare les effets des exemples avec repères et du masquage des incises.
[Résultats E2j](reports/e2j.json) et [journal scientifique](docs/EXPERIMENTS.md).

## E2k — déduire une commande manquante

- `python uncertainty.py > results-e2k.json` compare le modèle latent à une référence géométrique sur 24 dictionnaires et teste le mélange des exemples de repères. [Résultats E2k](reports/e2k.json).
- `python uncertainty.py --verify > results-verify.json` simule une vérification sélective en présence d'erreurs. [Résultats de vérification](reports/e2k-verify.json).

Les quatre pseudo-verbes sont des identifiants. Le modèle reçoit la règle
selon laquelle chacun correspond à une direction différente. Une erreur
systématique compatible avec cette règle peut rester indétectable.

## E2l — sources corrélées et synonymes

`python sources.py > results-e2l.json` compare des sources simulées qui
partagent plus ou moins leurs erreurs et teste les dictionnaires avec
deux mots pour une direction. [Mesures E2l](reports/e2l.json).
Une démonstration directe du mot cible suffit à reproduire les décisions
du système de vérification sur cette grille. Voir le journal pour les
taux d'abstention et les limites.

## E2m — fiabilité des sources et démonstrations bruitées

- `python reliability.py > results-e2m.json` compare trois répartitions des vérifications et des exemples de mouvement erronés. [Mesures E2m](reports/e2m.json).
- `python reliability.py --drift > results-drift.json` teste une inversion des contextes et le changement isolé d'une source. [Mesures complémentaires](reports/e2m-drift.json).

Les sources et leurs changements sont simulés. Le détecteur ne surveille que les désaccords de A et B.

## E2n — surveillance de trois sources

- `python monitoring.py > results-e2n.json` compare une paire fixe et deux budgets de rotation. [Résultats E2n](reports/e2n.json).
- `python monitoring.py --reference > results-reference.json` évalue sur cinq autres graines un contrôle de 24 réponses connues par bloc. [Résultats complémentaires](reports/e2n-reference.json).

Une erreur commune peut passer inaperçue quand les sources restent d'accord.
Les références fiables sont fournies par le simulateur et servent à donner
l'alerte uniquement.

## E2o et E3a — références imparfaites et premier test audio

- `python references.py > results-e2o.json` mesure les alertes et l'abstention avec des références bruitées ou dépendantes. [Mesures E2o](reports/e2o.json).
- `python acoustic.py > results-e3a.json` entraîne quatre variantes sur une grille 10×6 à bords bloquants. [Mesures E3a](reports/e3a.json).

L'image indique le point de départ, un mot catégoriel donne l'axe et
deux notes successives indiquent le sens. Les notes sont synthétiques.
Le lecteur de hauteur utilise un descripteur spectral fourni.

## E3b à E3d — comparer les notes hors du registre appris

- `python intervals.py` compare le spectre, le centre spectral et leur variante à écart explicite. [E3b](reports/e3b.json).
- `python intervals.py --peak` teste le pic sur des notes espacées et proches. [E3c](reports/e3c.json).
- `python intervals.py --fine` affine la grille du pic à durée constante. [E3d](reports/e3d.json).

Les scores mesurent la destination du point. Chaque commande imprime un
rapport JSON, les mesures de temps varient selon le processeur.

## E3e à E3g — distinguer les erreurs de lecture et de déplacement

- `python routing.py` compare l'écart mesuré et un écart fixe de même signe, à poids identiques, sur les notes E3d puis sur des fréquences continues. [E3e et E3f](reports/e3ef.json).
- `python harmonics.py` cherche une fondamentale autour de la moitié du pic dominant. [E3g](reports/e3g.json).

Ces interventions sont codées explicitement. Les limites sur le bruit
et sur la troisième harmonique figurent dans le [journal](docs/EXPERIMENTS.md).

## E3h à E3j — plusieurs harmoniques simultanées

- `python period.py` compare l'autocorrélation et les lecteurs spectraux sur un même registre. [E3h](reports/e3h.json).
- `python agreement.py` compare deux tailles de FFT pour repérer les pics compatibles. [E3i](reports/e3i.json).
- `python agreement.py --infer` estime la fondamentale par division du pic dominant. [E3j](reports/e3j.json).

Chaque commande produit du JSON. Dans les rapports, `[2, 3]` inclut
la fondamentale et `[0, 2, 3]` indique qu'elle a été supprimée.
Les tests utilisent des signaux synthétiques. Voir le [journal](docs/EXPERIMENTS.md)
pour les mesures de temps et les limites.

## E3k à E3n — hypothèses de hauteur et composantes faibles

- `python hypotheses.py` compare neuf couples de hauteurs sur petits écarts, grands sauts et changements de timbre. [E3k](reports/e3k.json).
- `python residual.py` teste le retrait du son dominant. [E3l](reports/e3l.json).
- `python transfer_audio.py` expose les limites du seuil initial sur sons purs. [E3m](reports/e3m.json).
- `python transfer_audio.py --corrected` compare deux seuils et ajoute une quatrième hypothèse. [E3n](reports/e3n.json).

Les rapports distinguent le déplacement correct (`accuracy`) de la
restitution des deux hauteurs à 5 % près (`both`). Voir le [journal](docs/EXPERIMENTS.md)
pour les compromis sous bruit et les coûts CPU.

## E3o à E3q — durée d'écoute et distance variable

- `python listening.py` compare l'écoute sélective à des durées fixes et à une sélection aléatoire. [E3o](reports/e3o.json).
- `python distance.py` applique une ou deux fois le prédicteur entraîné sur un pas. [E3p](reports/e3p.json).
- `python distance.py --compare` évalue deux seuils de détection sur les mêmes sons. [E3q](reports/e3q.json).

La distance est codée par une règle explicite. Le [journal](docs/EXPERIMENTS.md)
détaille la consommation CPU et les échecs sous bruit.

## E3r et E4 — commandes successives et premiers trajets vers une cible

- `python sequences.py` enchaîne quatre commandes sur deux axes et compare seize écarts sonores candidats. [E3r](reports/e3r.json).
- `python planning.py` choisit des boutons pour atteindre une cible en cherchant dans le graphe prédit. [E4a](reports/e4a.json).
- `python planning.py --compare` teste une affectation commune des boutons avec et sans doublons. [E4b](reports/e4b.json).

Le prédicteur apprend les transitions à un pas. La recherche de trajet
est programmée et utilise la galerie complète des images de la grille.
Le [journal](docs/EXPERIMENTS.md) distingue succès final, trajet optimal
en nombre de commandes et limites du décodage sonore.

## E4c et E4d — corriger une erreur en cours de trajet

- `python feedback.py` compare le recalcul seul, la correction locale et la révision du bouton sur toute la grille. [E4c](reports/e4c.json).
- `python feedback.py --explore` compare deux stratégies pour sortir d'une impasse prédite. [E4d](reports/e4d.json).

Le simulateur fournit la case exacte après chaque commande. La mémoire
est limitée au trajet courant. Le [journal](docs/EXPERIMENTS.md) détaille
les détours, le coût et les limites de ces essais.

## E4e à E4g — quand la position observée est fausse

- `python observation.py` teste une première position fausse et la révocation d'une correction. [E4e](reports/e4e.json).
- `python observation.py --check` compare relectures systématiques et sélectives. [E4f](reports/e4f.json).
- `python observation.py --spaced` teste la persistance des erreurs, l'espacement et l'arrêt anticipé. [E4g](reports/e4g.json).

La position réelle reste côté simulateur. Les lectures supplémentaires
ne déplacent pas le point. Le [journal](docs/EXPERIMENTS.md) distingue
le coût des mouvements, des observations et de l'attente simulée.

## E4h et E4i — coût de l'attente

- `python budget.py` compare l'action immédiate aux contrôles des arrivées et des surprises. [E4h](reports/e4h.json).
- `python budget.py --compare` teste une relecture limitée aux arrivées imprévues, avec ou sans déplacement pendant l'attente. [E4i](reports/e4i.json).

Le budget simulé inclut chaque commande et chaque intervalle attendu.
Les coûts CPU sont mesurés séparément dans le [journal](docs/EXPERIMENTS.md).

## E4j à E4l — dérive en mouvement et obstacles inconnus

- `python budget.py --moving` compare les déclencheurs d'une relecture unique avec dérive après chaque commande. [E4j](reports/e4j.json).
- `python obstacles.py` teste des cases bloquées sur des cartes inédites. [E4k](reports/e4k.json).
- `python obstacles.py --compare` distingue les cases inaccessibles des passages fermés. [E4l](reports/e4l.json).

Les tests d'obstacles utilisent des commandes et des positions exactes.
Les cartes sont absentes de l'entraînement. Le [journal](docs/EXPERIMENTS.md)
précise le coût et la part de trajets optimaux.

## E4m et E4n — passages qui rouvrent

- `python reopening.py` compare mémoire permanente, expiration et observation locale sur cartes mixtes. [E4m](reports/e4m.json).
- `python reopening.py --noisy` teste les confirmations indépendantes ou répétées avec 10 % d'erreurs. [E4n](reports/e4n.json).

La position et les commandes restent exactes. Seuls les contrôles locaux
des passages mémorisés peuvent être faux. Le [journal](docs/EXPERIMENTS.md)
précise le coût des observations et les limites du protocole.

## E1e à E1g — premiers dessins manuscrits réels

Ces expériences utilisent la dépendance facultative scikit-learn
1.8.0 (`python -m pip install scikit-learn==1.8.0`) et PyTorch CPU.
Les tests unitaires restent exécutables avec PyTorch seul.

- `python handwriting.py` prédit le code d'un dessin déplacé à partir d'une commande. [E1e](reports/e1e.json).
- `python clips.py` déduit le mouvement entre deux images et cherche la troisième parmi huit candidats. [E1f](reports/e1f.json).
- `python smoothing.py` compare un lissage fixe et un seuillage. [E1g](reports/e1g.json).
- `python scenes.py` suit un dessin parmi deux sur fond texturé. [E1h](reports/e1h.json).
- `python stillness.py` teste les scènes immobiles sans galerie. [E1i](reports/e1i.json).
- `python contrast.py` compare deux détecteurs sur les mêmes paires. [E1j](reports/e1j.json).
- `python damping.py` compare atténuation globale et locale. [E1k et E1l](reports/e1kl.json).
- `python speed.py` teste le transfert à des vitesses inconnues. [E1m](reports/e1m.json).

Source : E. Alpaydin et C. Kaynak (1998), [Optical Recognition of
Handwritten Digits](https://doi.org/10.24432/C50P49), UCI, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Les dessins sont normalisés, déplacés et bruités. Aucun fichier de
données ni poids ajouté. Le mouvement est simulé. Voir le [journal](docs/EXPERIMENTS.md).

### Deux vidéos filmées

[E1v](reports/e1v.json) et [contrôles E1v-b](reports/e1vb.json).
Prévoir FFmpeg avec ffprobe et les dépendances E1e. Depuis la racine
du dépôt, avec un dossier temporaire vide, sous Linux ou macOS :

```bash
d=$(mktemp -d)
python -m pip download --only-binary=:all: --no-deps scikit-video==1.1.11 -d "$d"
unzip -j "$d"/scikit_video-1.1.11-*.whl '*/data/bikes.mp4' '*/data/carphone_pristine.mp4' -d "$d"
python filmed.py "$d"
python filmed.py "$d" --controls
```

Le script compare les codes visuels prédits aux codes réels. Aucun
son traité. Les deux séquences de test restent hors du dépôt.
Les rapports contiennent les empreintes des fichiers et images décodées.

### Combinaison causale sur quatre vidéos

Pour [E1v-c](reports/e1vc.json), conserver les deux fichiers précédents
dans le même dossier temporaire et ajouter les deux séquences de test.

```bash
curl -fL https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi -o "$d/vtest.avi"
curl -fL https://raw.githubusercontent.com/imageio/imageio-binaries/master/images/cockatoo.mp4 -o "$d/cockatoo.mp4"
python blend_video.py "$d"
```

Comparer les SHA-256 du rapport avant de comparer les scores. La méthode
ajuste deux coefficients à partir des seules prévisions passées dont
le résultat est visible. Voir le [journal](docs/EXPERIMENTS.md).

### Mémoire après un changement de plan

Pour [E1v-d](reports/e1vd.json), reprendre les quatre vidéos E1v-c
et compléter le même dossier temporaire.

```bash
curl -fL https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/tree.avi -o "$d/tree.avi"
curl -fL https://raw.githubusercontent.com/opencv/opencv_extra/4.x/testdata/cv/tracking/david/data/david.webm -o "$d/david.webm"
python video_memory.py "$d"
```

Le script compare les films intacts et des raccords construits en mémoire.
Les positions des raccords servent uniquement au calcul des scores.

Pour isoler l'effet de la copie ponctuelle à la coupe, exécuter
`python video_memory.py "$d" --controls`. [Résultats E1v-e](reports/e1ve.json).

### Double mémoire vidéo

Ajouter ces deux vidéos au dossier temporaire des six films E1v-d.
Les mesures par graine sont dans [E1v-f](reports/e1vf.json) et
[E1v-g](reports/e1vg.json). Comparer les empreintes des fichiers
d'entrée avant de comparer les scores.

```bash
for k in dudek faceocc2
do
  curl -fL "https://raw.githubusercontent.com/opencv/opencv_extra/4.x/testdata/cv/tracking/$k/data/$k.webm" -o "$d/$k.webm"
done
python dual_memory.py "$d"
python dual_memory.py "$d" --controls
```

### Détection des changements de plan

Pour [E1v-h](reports/e1vh.json), garder bikes.mp4, dudek.webm et
faceocc2.webm dans le dossier temporaire. Ajouter les deux ressources
de test PySceneDetect et vérifier les empreintes des fichiers du rapport.

```bash
for k in goldeneye testvideo
do
  curl -fL "https://raw.githubusercontent.com/Breakthrough/PySceneDetect/resources/tests/resources/$k.mp4" -o "$d/$k.mp4"
done
python cut_history.py "$d"
```

Les indices du rapport commencent à zéro et sont relatifs à l'extrait
pour goldeneye.mp4. Ajouter 1199 pour retrouver l'image du fichier.

Pour [E1v-i](reports/e1vi.json), utiliser `python cut_history.py "$d" --spatial`.
La clé `second` désigne la partie précédente du même film, décalage 850.
Les deux tests utilisent uniquement la luminance.

Pour [E1v-j](reports/e1vj.json), exécuter `python cut_similarity.py "$d"`.
Les indices sont comparables aux annotations du rapport E1v-i.
Ce diagnostic de détection ne nécessite aucun entraînement.

### Apprentissage continu sur vidéo

Les [expériences E6a et E6b](reports/e6ab.json) entraînent un prédicteur
en ligne et mesurent l'effet d'un second film sur le premier.
[E6c](reports/e6c.json) et [E6d](reports/e6d.json) comparent la sélection
de deux puis six mémoires. Utiliser les six vidéos des sections précédentes
bikes.mp4, vtest.avi, cockatoo.mp4, david.webm, dudek.webm et faceocc2.webm
dans le même dossier temporaire. Prévoir PyTorch, scikit-learn et FFmpeg.

```bash
python continual.py "$d"
python recall_video.py "$d"
python six_memories.py "$d"
```

Le prédicteur adapte dix coefficients à partir des images successives.
Les essais ont une durée limitée et ne lancent aucun service en arrière-plan.

### Apprentissage sans indication des changements de film

Avec le même dossier temporaire de six vidéos que pour E6a, exécuter
`python memory_stream.py "$d"` puis `python memory_rates.py "$d"`.
Les [résultats E6e](reports/e6e.json) et [E6f](reports/e6f.json)
comparent deux mémoires à plusieurs témoins dans un flux assemblé.
Le protocole donne les frontières au calcul des scores uniquement.

### Transfert et apprentissage audiovisuel

Créer un dossier temporaire avec les quatre extraits sonores et le
témoin visuel de [E6g](reports/e6g.json). Prérequis identiques à E6a.

```bash
d=$(mktemp -d)
for k in R6llTwEh07w SOX5yA1l24A WUzgd7C1pWA
do
  curl -fL "https://raw.githubusercontent.com/pytorch/vision/main/test/assets/videos/$k.mp4" -o "$d/$k.mp4"
done
curl -fL https://raw.githubusercontent.com/pytorch/vision/main/gallery/assets/basketball.mp4 -o "$d/basketball.mp4"
curl -fL https://raw.githubusercontent.com/pytorch/audio/main/test/torchaudio_unittest/assets/nasa_13013.mp4 -o "$d/nasa_13013.mp4"
python transfer_memory.py "$d"
python sound_motion.py "$d"
python sound_holdout.py "$d"
```

Comparer les SHA-256 aux rapports. [E7a](reports/e7a.json) évalue
l'apport des variations de volume pendant la lecture. [E7b](reports/e7b.json)
fige les coefficients et évalue la suite de chaque clip.

Pour [E7c](reports/e7c.json), lancer `python sound_rates.py "$d"`
avec les mêmes extraits. Ce contrôle compare les deux mémoires avec
et sans détection de coupe, en présence ou en absence de son.

Pour [E7d](reports/e7d.json), `python sound_manual.py "$d"` injecte
une alerte manuelle sur NASA à des fins de diagnostic uniquement.

### Les impacts filmés et leur son

[E7e](reports/e7e.json) utilise six extraits débruités de
[Greatest Hits](https://andrewowens.com/vis/hits.html). Les temps
d'impact de [hit_times.json](hit_times.json) sont extraits des annotations
d'A. Owens, P. Isola, J. McDermott, A. Torralba, E. H. Adelson et
W. T. Freeman, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Voir [protocole et transformations](docs/RESEARCH.md). Utiliser
PyTorch CPU, scikit-learn et FFmpeg comme pour E6. Le script de mesure
n'effectue aucun téléchargement.

```bash
d=$(mktemp -d)
for id in 2015-02-16-16-49-06 2015-03-25-00-46-20 2015-03-27-23-30-55 2015-03-29-17-49-17 2015-10-03-13-39-43-132 2015-10-03-14-17-02-347
do
  curl -fL "https://andrewowens.com/vis/vis-data/${id}_denoised_thumb.mp4" -o "$d/$id.mp4"
done
python impacts.py "$d"
```

Le rapport fournit les empreintes des fichiers. Les rubriques du site
désignent des exemples, plusieurs matériaux peuvent figurer dans
une même vidéo. Seuls les temps annotés comme impacts sont évalués
dans le score par événement.

Avec les mêmes fichiers, lancer `python impact_detection.py "$d"`
pour [E7f](reports/e7f.json) puis `python impact_stream.py "$d"`
pour [E7g](reports/e7g.json). E7f compare des fenêtres proposées.
E7g prend une décision à chaque image sur le film exclu de l'entraînement.
Les deux classifieurs utilisent les annotations des cinq autres films.

[other_times.json](other_times.json) reprend les temps des annotations
scratch et None de la même source Greatest Hits, CC BY 4.0, auteurs
cités ci-dessus. Ces données servent uniquement au diagnostic des alertes.

### Différencier frappes et frottements

Pour [E7h](reports/e7h.json), conserver les six extraits E7e dans
le dossier temporaire et ajouter les neuf films de validation et de test.
[contact_times.json](contact_times.json) reprend les temps et types
d'événements extraits des annotations de Greatest Hits, CC BY 4.0,
auteurs et transformations détaillés dans le [protocole](docs/RESEARCH.md).

```bash
for id in 2015-09-28-00-28-26-247 2015-03-13-22-11-58 2015-10-02-11-36-15-310 2015-10-02-11-46-40-541 2015-03-20-02-27-12 2015-03-20-02-51-49 2015-03-13-22-50-13 2015-02-16-17-03-55 2015-09-24-15-32-09-569
do
  curl -fL "https://andrewowens.com/vis/vis-data/${id}_denoised_thumb.mp4" -o "$d/$id.mp4"
done
python contacts.py "$d"
```

Le choix du seuil repose uniquement sur les trois vidéos de validation.
Les six autres vidéos restent à l'écart de l'entraînement et du réglage.

Pour [E7i](reports/e7i.json), ajouter les quatre extraits ci-dessous au
même dossier. [confirmation_times.json](confirmation_times.json) reprend
les annotations de ces extraits, source Greatest Hits, CC BY 4.0,
selon la même transformation que pour E7h.

```bash
for id in 2015-09-29-15-02-39-1 2015-09-23-16-13-51-446 2015-03-29-17-06-18 2015-09-24-14-41-06-79
do
  curl -fL "https://andrewowens.com/vis/vis-data/${id}_denoised_thumb.mp4" -o "$d/$id.mp4"
done
python confirmation.py "$d"
```


### Confirmation avec attente bornée (E7j)

Avec les six films d'entraînement, trois de validation et quatre
films E7i, exécuter `python delayed_confirmation.py "$d" > results-e7j.json`.
Diagnostic sur les films E7i déjà examinés, pas de validation nouvelle.
Pour des enregistrements indépendants annotés au même format, utiliser
`python delayed_confirmation.py "$d" --independent-annotations /chemin/annotations.json`.
Voir le protocole E7j et le journal scientifique. Aucun média inclus.

[Résultats E7j](reports/e7j.json): diagnostic exploratoire sur 13
vidéos (quatre films E7i réutilisés au test), rapport intégral issu
de GitHub Actions. Aucun des modèles bornés n'atteint tous les
critères annoncés. Voir le journal pour les limites et la suite.


### Transfert à réglages gelés (E7k)

[Rapport E7k](reports/e7k.json) et [annotations](e7k_times.json)
(Greatest Hits, CC BY 4.0; voir RESEARCH.md pour attribution).
Télécharger les six films d'entraînement E7e et les six nouveaux
identifiants du rapport selon la même URL de médias E7e. Exécuter
`python frozen_transfer.py "$d" e7k_times.json > results-e7k.json`.
Aucune recalibration. Le gain d'E7j ne se confirme pas sur les six
nouveaux films; la fusion audiovisuelle est inférieure au son seul.


### Mouvement local et synchronie (E7l)

[Rapport E7l](reports/e7l.json). Avec les douze films du rapport E7k,
exécuter `python local_motion.py "$d" > results-e7l.json`.
Le traitement compare blocs bruts et compensés, et retarde le
visuel de 1 s à poids constants. Diagnostic sur les mêmes films
E7k: la fusion ne surpasse pas le profil sonore; aucun déplacement
global non nul choisi. Voir le journal et le protocole.


### Correction visuelle résiduelle (E7m)

[Rapport E7m](reports/e7m.json), [annotations](e7m_times.json)
(Greatest Hits, CC BY 4.0; attribution dans RESEARCH.md).
Avec les quinze films du rapport (même URL de médias qu'E7e),
exécuter `python residual_fusion.py "$d" e7m_times.json > results-e7m.json`.
La validation choisit une correction nulle; le son seul conserve
76,2 % de rappel sur les nouveaux fichiers. Aucune preuve de gain
visuel ou d'indépendance des sessions. Voir le journal.


### Prévision audiovisuelle sans annotations (E8a)

[Rapport E8a](reports/e8a.json) et [manifeste](e8a_manifest.json).
Télécharger les douze médias du manifeste selon la même URL
qu'E7e, puis lancer
`python crossmodal_forecast.py "$d" e8a_manifest.json > results-e8a.json`.
Cible spectrale fixe, prévision à 100 et 300 ms, sans annotations
d'impacts. Les six dates de test sont nouvelles et distinctes
de l'entraînement; la fusion ne surpasse pas l'audio seul.
Ce prototype n'est pas encore une JEPA à encodeurs appris.


### Dynamique spectrale relative (E8b)

[Rapport E8b](reports/e8b.json), [manifeste](e8b_manifest.json).
Télécharger les douze médias du manifeste selon la même URL
qu'E7e, puis lancer
`python relative_dynamics.py "$d" e8b_manifest.json > results-e8b.json`.
Six dates de test inédites. Les caractéristiques relatives et
la fusion dynamique ne surpassent pas le prédicteur audio
absolu sur la même cible de variation. L'ablation confirme
l'équivalence affine sans régularisation. Voir le journal.


### Encodeur visuel appris (E8c)

[Rapport E8c](reports/e8c.json). Lancer `python learned_vision.py`
pour reproduire le contrôle synthétique à trois graines.
Le contrôle positif passe, mais la position finale permet
un raccourci statique; aucune preuve d'apprentissage de l'ordre.
L'évaluation réelle a été bloquée par un délai réseau. Pour la
reprendre, utiliser `python learned_samples.py "$d"` puis
`python learned_vision.py --directory "$d" --manifest "$d/manifest.json"`.
Voir le journal pour les limites et le protocole.


### Ordre temporel strict (E8d)

[Rapport E8d](reports/e8d.json). Lancer `python temporal_order.py`
pour reproduire trois essais CPU. Les images isolées et leur
moyenne ne révèlent pas la direction; les deux réseaux temporels
passent les critères. Le réseau relationnel antisymétrique de
936 paramètres obtient une MSE de 0.0100
contre 0.0128 pour le MLP à 2501 paramètres.
Résultat synthétique uniquement, géométrie partagée, cible fixe.
Voir le journal pour les limites.


### Double parité temporelle (E8e)

[Rapport E8e](reports/e8e.json). Lancer `python dual_parity.py`.
Le modèle respecte la parité temporelle mais échoue aux critères
de transfert sur positions centrales réservées, et à vitesse
inconnue. La relation antisymétrique E8d reste la référence
directionnelle. Résultat synthétique, voir journal et limites.

### Corrélation circulaire E8f

`python spatial_correlation.py` reproduit le [bilan CPU](reports/e8f.json).
La translation est bien neutralisée mais le critère prédictif échoue
sur les trois graines. Voir les limites dans docs/EXPERIMENTS.md.

### E8g à E8i et reprise audiovisuelle

Les [protocoles](docs/RESEARCH.md) et le [journal](docs/EXPERIMENTS.md)
distinguent les expériences synthétiques des vidéos. Depuis la racine
avec PyTorch CPU, lancer `python centered_correlation.py` pour
[E8g](reports/e8g.json) et `python displacement_moments.py` pour
[E8i](reports/e8i.json). Pour [E8h](reports/e8h.json), suivre les
commandes E1v-c ci-dessus pour obtenir les quatre fichiers et lancer
`python motion_probe.py "$d"` avec FFmpeg et ffprobe.

[E8c réel](reports/e8c-real.json) a abouti après mutualisation du
budget de téléchargement. Les commandes E8c ci-dessus refont la
sélection sur la page en ligne. Pour rejouer exactement le même lot,
utiliser le champ manifest du rapport et vérifier les empreintes des
douze sources. La correction visuelle dégrade la prédiction audio en
moyenne sur chaque graine. Aucune validation d'une JEPA jointe.

### E8j à E8l

- `python moment_transfer.py` teste [les vitesses 2 et 3](reports/e8j.json) sur deux largeurs. Les critères d'erreur passent mais le rang reste insuffisant.
- `python visual_weight.py` rejoue [les douze films E8c](reports/e8k.json) avec FFmpeg, ffprobe et accès réseau (240 Mo maximum de médias temporaires). La calibration par date ne bat pas systématiquement l'audio.
- `python paired_motion.py` mesure [les interventions et le cache](reports/e8l.json). Gains CPU limités à l'entraînement synthétique à encodeur gelé.

Protocoles dans docs/RESEARCH.md, résultats et limites dans docs/EXPERIMENTS.md.

### E8m à E8p

Depuis la racine, avec PyTorch CPU, consulter les [protocoles](docs/RESEARCH.md)
et le [journal des résultats](docs/EXPERIMENTS.md).

- `python distractor_probe.py` reproduit le test [E8m](reports/e8m.json) avec deux objets mobiles sur des lignes distinctes.
- `python conditional_vision.py` évalue [E8n](reports/e8n.json) par date sur les six vidéos d'apprentissage E8c. Prévoir FFmpeg, ffprobe et le réseau pour les médias temporaires (120 Mo maximum).
- `python anchor_stress.py` reproduit [E8o et E8p](reports/e8op.json) sur l'inversion de luminosité et la concentration du latent.

### E8q à E8t

- `python identity_crossing.py` teste [les croisements 2D](reports/e8q.json) avec deux positions initiales fournies.
- `python local_audio_probe.py` évalue [le mouvement local](reports/e8r.json) sur les six vidéos train E8c avec FFmpeg et ffprobe (réseau, médias temporaires, 120 Mo maximum).
- `python pixel_association.py` mesure [l'association de points](reports/e8s.json) sur images synthétiques avec abstention pour les détections fusionnées.
- `python linear_crossing_probe.py` compare [la projection linéaire et le réseau](reports/e8t.json) en coordonnées et en pixels.

Consulter les [protocoles](docs/RESEARCH.md) et le [journal](docs/EXPERIMENTS.md) pour les seuils et limites.

### E8u à E8x

- `python acceleration_crossing.py` reproduit [E8u](reports/e8u.json) sur les accélérations et les chocs appariés.
- `python audio_innovation_probe.py` mesure [E8v](reports/e8v.json) sur les six vidéos train E8c (FFmpeg, ffprobe et réseau, 120 Mo maximum de médias temporaires).
- `python crossing_sets.py` teste [E8w](reports/e8w.json) sur la proposition de deux identités après détection.
- `python quantized_crossing.py` compare [E8x](reports/e8x.json) sur les effets de l'arrondi et les erreurs d'association.

Consulter les [protocoles](docs/RESEARCH.md) et le [journal](docs/EXPERIMENTS.md) pour les seuils et limites.

### E10c et E10d — trajectoires accélérées

- `python curved_memory.py` reproduit [E10c](reports/e10c.json).
- `python ranked_memory.py` reproduit [E10d](reports/e10d.json).

À couleur bornée sur quatre images, la vitesse constante garde
l'avantage sur le réseau. La supervision des chemins ne suffit
pas à combler cet écart. Résultats et limites dans le [journal](docs/EXPERIMENTS.md).

### E10e à E10g — précision et prédiction résiduelle

- `python grid_precision.py` reproduit [E10e](reports/e10e.json).
- `python velocity_residual.py` reproduit [E10f](reports/e10f.json).
- `python residual_shock.py` reproduit [E10g](reports/e10g.json).

Sur les points synthétiques à 192 pixels de côté, apprendre une
correction de vitesse améliore le réseau direct. La régression
linéaire atteint le même taux moyen sur E10g. Voir le [journal](docs/EXPERIMENTS.md).

### E10h à E10j — freinage non linéaire

- `python drag_memory.py` reproduit [E10h–i](reports/e10hi.json).
- `python drag_transfer.py` reproduit [E10j](reports/e10j.json).

Sur freinage synthétique, quatre coefficients avec normes des
déplacements améliorent l'interpolation face au réseau corrigé.
Le gain diminue en extrapolation. Coûts et limites dans le [journal](docs/EXPERIMENTS.md).

### E10k à E10m — freinage individuel

- `python individual_drag.py` reproduit [E10k–l](reports/e10kl.json).
- `python cross_speed.py` reproduit [E10m](reports/e10m.json).

L'estimation stabilisée améliore la mesure du freinage à 192 pixels.
La correction physique et le modèle à six coefficients ne passent
pas tous leurs seuils. Voir le [journal](docs/EXPERIMENTS.md).

### E10n à E10p — virages et freinage individuel

- `python turn_memory.py` reproduit [E10n–o](reports/e10no.json).
- `python soft_turn.py` reproduit [E10p](reports/e10p.json).

La rotation estimée améliore le suivi des virages synthétiques à
25° et 192 pixels. Le seuil et la pondération continue restent
insuffisants en ligne droite. Coûts et limites dans le [journal](docs/EXPERIMENTS.md).

### E10q à E10s — courbure et futurs ambigus

- `python compact_turn.py` reproduit [E10q–r](reports/e10qr.json).
- `python dual_turn.py` reproduit [E10s](reports/e10s.json).

Huit coefficients réduisent l'erreur en virage continu. Pour une
interruption imprévisible, deux destinations améliorent le score
d'énergie sur les paires simulées. Les poids des deux hypothèses
restent fixes. Voir le [journal](docs/EXPERIMENTS.md).

### E10t et E10u — un seul futur observé

- `python single_future.py` reproduit [E10t](reports/e10t.json) et émet les poids appris.
- `python forecast_axis.py` recharge les poids archivés et reproduit [E10u](reports/e10u.json).

Deux sorties apprises sans étiquette de branche se séparent sur
les virages. La qualité de leur orientation dépend de la résolution.
Les probabilités restent fixées. Voir le [journal](docs/EXPERIMENTS.md).

### E10v à E10x — scénarios rares

- `python rare_future.py` reproduit [E10v–w](reports/e10vw.json) avec les coefficients E10t.
- `python joint_future.py` reproduit [E10x](reports/e10x.json).

L'effet de la fréquence dépend du scénario rare. Les scores globaux
peuvent masquer une dégradation sur ce scénario. Voir le [journal](docs/EXPERIMENTS.md).

### E10y et E10z — fréquence et adaptation temporelle

- `python frequency_noise.py` reproduit [E10y](reports/e10y.json).
- `python online_mass.py` réutilise les coefficients E10y pour [E10z](reports/e10z.json).

Une mise à jour causale sur 64 observations réduit le score global
en régime variable mais pénalise le scénario rare. Voir le [journal](docs/EXPERIMENTS.md).

### E11a et E11b — protéger le futur rare

`python risk_mass.py` reproduit les [mesures](reports/e11ab.json).
La calibration dépasse parfois le budget de risque et la borne
ponctuelle réduit le gain moyen. Les deux restent expérimentales.
Voir le [journal](docs/EXPERIMENTS.md).

### E11c — fréquence connue

`python oracle_mass.py` reproduit le [diagnostic](reports/e11c.json).
La marge moyenne de 9 % fonctionne sur ces flux avec fréquence fournie.
Le test causal reste à faire. Voir le [journal](docs/EXPERIMENTS.md).

### E11d — adaptation en ligne

`python rolling_mass.py` reproduit les [essais](reports/e11d.json).
Sans taux fourni, la fenêtre courte réagit plus vite et la longue
passe davantage de scénarios. Aucune ne passe tous les seuils.
Voir le [journal](docs/EXPERIMENTS.md).

### E11e — mémoire adaptative

`python adaptive_mass.py` reproduit les [essais](reports/e11e.json).
Faible gain moyen supplémentaire et fausses alertes en régime stable.
Voir le [journal](docs/EXPERIMENTS.md) et la [comparaison vidéo
proposée](docs/RESEARCH.md).

### E12a–b — anticipation vidéo réelle à 200 ms

Installer la dépendance facultative avec `python -m pip install av==16.1.0`.
Avec accès réseau, `python anticipate.py` reproduit le [test léger](reports/e12a.json)
sur douze films temporaires (240 Mo maximum). `python video_preflight.py`
[contrôle un extrait RGB et les métadonnées](reports/e12b.json) sans
télécharger les poids. Aucun score de V-JEPA à ce stade. Voir le
[journal](docs/EXPERIMENTS.md).

### E12c — faisabilité de V-JEPA 2.1 sur CPU

Sur Linux avec PyAV 16.1.0, `python video_probe.py` reproduit le
[contrôle](reports/e12c.json) sur huit images d'entraînement.
Prévoir un téléchargement temporaire de 1,66 Go de poids Meta.
Le test ordinaire ne les télécharge pas. [Pilote E12d](docs/RESEARCH.md)
réalisé ci-dessous.

### E12d — classement de paires sur vidéos réelles

`python video_pairs.py` reproduit le [pilote](reports/e12d.json) avec
les mêmes dépendances et poids que E12c et les douze vidéos E12a.
V-JEPA classe correctement 3 paires de test sur 4, avec un biais
chronologique important. Voir le [journal](docs/EXPERIMENTS.md).

### E12e–f — ordre équilibré sur six autres films

Avec PyAV 16.1.0, `python symmetric_hits.py` refait la sélection et les
[témoins légers](reports/e12e.json) depuis les sources publiques.
`python symmetric_encoder.py` rejoue les mêmes coupures figées avec
[V-JEPA 2.1](reports/e12f.json), poids temporaires de 1,66 Go en plus
des vidéos. Égalité à 8/12 avec le mouvement local. Voir les limites
et les coûts dans le [journal](docs/EXPERIMENTS.md).

### E12g — anticipation continue et témoins proches

Avec PyAV 16.1.0, `python close_hits.py` reproduit les
[mesures](reports/e12g.json) sur les vidéos publiques temporaires.
Le mouvement local échoue à conserver son avantage. Voir le
[journal](docs/EXPERIMENTS.md) pour les fausses alertes et les limites.

### E12h — comparaison à centres fixes

`python control_distance.py` avec PyAV 16.1.0 reproduit les
[mesures](reports/e12h.json) sur les six films E12g et cinq films
d'ajustement temporaires. Éloigner les témoins ne procure pas de
gain robuste. Voir le [journal](docs/EXPERIMENTS.md).

### E12i — rythme et anticipation sonore

Avec PyAV 16.1.0, `python rhythm_hits.py` reproduit le
[diagnostic](reports/e12i.json) sur les vidéos publiques temporaires.
Le rythme améliore le classement mais le rappel reste insuffisant.
Voir le [journal](docs/EXPERIMENTS.md).

### E12j — phase et rappel par frappe

Avec PyAV 16.1.0, `python phase_hits.py` reproduit le
[test sur films réservés](reports/e12j.json). La phase ajoute deux
frappes anticipées à nombre égal de fausses alertes face aux seules
statistiques d'intervalles ajoutées au délai. Gain insuffisant selon
le [critère fixé](docs/EXPERIMENTS.md).

### E12k–l — adaptation au volume

Avec PyAV 16.1.0 et accès aux films temporaires, `python gain_transfer.py`
reproduit [E12k](reports/e12k.json). Pour [E12l](reports/e12l.json),
lancer `python -c "from gain_transfer import run; print(run(ablation=True))"`.
La normalisation stabilise les décomptes mais pénalise le rappel.
Voir le [journal](docs/EXPERIMENTS.md).

### E12m–n — plafonds de fausses alertes

Avec PyAV 16.1.0, `python alarm_budget.py` reproduit le
[développement](reports/e12m.json). Pour la [confirmation partielle](reports/e12n.json),
lancer `python -c "from alarm_budget import run; print(run(confirm=True))"`.
Le plafond par date entraîne beaucoup de silence. Deux films admissibles
seulement pour la confirmation. Voir le [journal](docs/EXPERIMENTS.md).

### E12o–p — archive sélective et trois horizons

`python hits_archive.py` reproduit le [manifeste](reports/e12o.json)
sans télécharger le ZIP complet. Avec PyAV 16.1.0 et accès réseau,
`python archive_horizons.py` reproduit les [scores](reports/e12p.json).
Le classement rythmique progresse, mais les seuils absolus échouent
sur les six films de confirmation. Voir le [journal](docs/EXPERIMENTS.md).

### E12q–r — rang du score parmi les cinq dernières secondes

Avec PyAV 16.1.0 et le réseau, `python rank_alerts.py` reproduit le
[développement](reports/e12q.json). Pour la [confirmation](reports/e12r.json),
lancer `python -c "from rank_alerts import run; print(run(confirm=True))"`.
Le rang retrouve des frappes mais génère encore de nombreuses fausses
alertes. Voir le [journal](docs/EXPERIMENTS.md).


### E13c–d — délai des alertes synthétiques

Sur Linux CPU, lancer `python timing_fusion.py` pour la
[comparaison avec recalibration](reports/e13c.json), puis
`python fixed_delay.py` pour le [rejeu à seuil fixe](reports/e13d.json).
Le rejeu utilise le seuil et vérifie les comptes de référence du rapport
E13c versionné. À seuil égal, attendre 100 ms fait passer les détections
de 45 à 15 sur 288 contacts en condition dégradée. Aucun délai activé.
[Protocole](docs/RESEARCH.md) et [journal](docs/EXPERIMENTS.md).
