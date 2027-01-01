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

## E0b — protocole exploratoire du 15 décembre 2026

Après E0, tester si le partage des paramètres entre mouvements inverses
améliore la précision hors apprentissage et réduit le nombre de paramètres.
Garder encodeur, régularisation, AdamW, 300 pas et partitions E0 (0, 1, 2).
Comparer le MLP à quatre matrices 16×16 apprises indépendamment, puis
à deux matrices dont les transposées servent pour les retours. Même
initialisation par paire dans les deux variantes. Une transposée ne
garantit l'inversion que pour une matrice orthogonale. L'ordre des commandes
fournit donc une connaissance a priori, sans fournir le déplacement numérique.
Critère principal fixé avant E0b : gain de précision test du partage sur
les matrices libres pour chacune des trois graines. Mesurer aussi la précision
train, la diversité latente, le temps CPU et le nombre de paramètres.
Les partitions déjà consultées restent exploratoires.

### Diagnostic après E0b

Hypothèse complémentaire : le modèle partagé réussit mieux quand le
trajet inverse figure dans l'apprentissage. Ventiler les mêmes 64 tests par
présence du retour (q, action opposée, p) dans les 192 exemples appris.
Comparaison descriptive aux matrices libres, sans réentraînement supplémentaire
dans une exécution. Cette partition a posteriori ne démontre pas de causalité.

## E0c — 15 décembre 2026, critères fixés avant exécution

Réserver 16 arêtes par axe avec leur retour (64 tests, 192 exemples appris).
Graines nouvelles 10 à 14, AdamW 0,003, 300 pas comme E0b. Comparaisons
appariées par graine, critère descriptif de gain strict sur chaque graine.

1. Les matrices liées battent-elles les libres et un appariement incorrect
   (droite avec bas au lieu de gauche) avec l'encodeur MLP ?
2. Un encodeur spatial périodique suivi d'une projection apprise bat-il le
   MLP lié et le même encodeur avec ses pixels mélangés une fois pour toutes ?
   Huit fréquences fixées sur la grille torique, aucune cible utilisée.
3. Pour chaque modèle, remplacer séparément toutes les commandes par les
   commandes opposées ou déplacer le point d'une demi-largeur, en gardant
   les cibles initiales. Une baisse de précision indique une dépendance à
   l'entrée perturbée. Ce diagnostic ne mesure pas la robustesse au bruit.

Évaluation exploratoire, positions potentiellement connues. Réserver un
autre environnement pour la validation finale. Pas de réglage sur ces tests.

### E0c, contrôle supplémentaire après observation des cinq variantes

Tester si la projection apprise est nécessaire. Remplacer la projection
par l'identité fixe, conserver la base périodique, les matrices liées et le
budget. Comparer aux scores initiaux avant apprentissage des matrices.
Hypothèse de suffisance pratique sur ce banc si la base fixe atteint au
moins 95 % sur chaque graine. Ce contrôle modifie aussi l'initialisation
de la projection. La pénalité de variance est constante pour la base fixe.

## E1a — protocole avant mesure, 15 décembre 2026

Sur la grille E0, retirer tout trajet touchant un rectangle 4×2 translaté
aléatoirement avec bouclage (graines 20 à 24). Évaluer séparément entrée,
sortie et mouvement interne au rectangle. Huit centres absents des deux
côtés de l'entraînement. Les lignes et colonnes restent connues.
Points d'intensité 0,6 et 1 à l'entraînement, point 0,8 et croix inédite
(centre 0,8, quatre voisins 0,2) au test. Normaliser chaque image par sa
somme. Les candidats sont toujours les 64 points simples, même pour la
croix. Aucune croix à l'entraînement. AdamW 0,003, 300 pas, lot entier.

Hypothèse principale : remplacer le MLP par une somme de codes de ligne
et de colonne appris, sans fréquence ni ordre cyclique imposés, augmente
la précision sur points à chaque graine. Comparer aux matrices liées E0c
avec MLP et base périodique apprise, et à la prédiction directe des pixels
par matrices liées (identité sans pénalité). Contrôle supplémentaire :
mélanger la correspondance pixels/cases avant la factorisation. Mesurer
le transfert aux croix et l'effet d'une commande opposée. Analyse exploratoire,
aucun ajustement sur ces mesures. Réserver un autre monde pour validation.

## E1b — diagnostic structurel décidé après E1a

Deux points identiques peuvent échanger leurs colonnes sans modifier les
sommes de lignes et de colonnes. Hypothèse : ajouter une diagonale cyclique
(x+y modulo 8) distingue davantage de scènes, voire les 2016 paires de
cases distinctes. Énumérer toutes les paires non ordonnées. Comparer les
signatures entières avant projection et la borne de reconnaissance exacte
sous loi uniforme (nombre de signatures / 2016). Test déterministe exhaustif,
sans apprentissage. Aucune conclusion directe sur la prédiction temporelle.

## E1c — protocole fixé avant exécution, 15 décembre 2026

Deux points indiscernables se déplacent ensemble d'un pas sur le tore
8×8. Les 2016 scènes ont quatre successeurs. Grouper par décalage entre
points, au signe près. Réserver huit groupes de 64 scènes tirés sans remise
par graine (30 à 34). Les trois petits groupes de 32 restent en apprentissage.
Aucune scène réservée, même en cible ou en trajet inverse, pendant
l'apprentissage. Test exhaustif de 2048 trajets par graine, galerie des
2016 scènes. Validation finale sur un autre environnement à conserver.

Comparer les marges x,y seules à x,y,x+y modulo 8, à x,y,x (capacité
identique) et à x,y avec une troisième répartition aléatoire équilibrée
et fixe des pixels. Projection apprise vers 16 dimensions et matrices
liées d'E0b. Même initialisation des matrices et mêmes lots par graine.
AdamW 0,003, 500 pas de 256 exemples avec remise, perte E0 régularisée.

Hypothèses par graine : la diagonale conserve 2016 vecteurs distincts
après apprentissage et bat les trois témoins en prédiction exacte.
Distinguer le nombre de vecteurs distincts, la reconnaissance de la
scène elle-même et la prédiction du futur. En cas d'égalité de distance
à 1e-8 près, partager le crédit uniformément. Vérifier la dépendance
à l'action en donnant la commande inverse. Mesures exploratoires.

### E1c — diagnostic temporel ajouté après le test à un pas

Sans modifier l'apprentissage, réinjecter la prédiction latente sans
décodage intermédiaire pour 2, 4 et 8 répétitions de la même commande.
Évaluer les mêmes 2048 départs, galerie et règle d'égalité inchangées.
Hypothèse descriptive : la diagonale reste devant les trois témoins
à quatre pas pour chaque graine. À huit pas, la cible est le départ,
donc la persistance atteint 100 %. Ce dernier score mesure la fermeture
du cycle, pas une capacité de planification.

## E1d — protocole avant essais, 15 décembre 2026

Conserver le modèle diagonal E1c, 896 paramètres, séparation par écart,
AdamW, lot, graines nouvelles 40 à 44. Comparer 500 mises à jour à un pas
à 500 mises à jour supervisées dans le latent à un et quatre pas. Perte
prédictive moyenne des deux horizons, régularisation inchangée. À quatre
pas, répéter la commande A (AAAA) ou choisir à parts égales en espérance
AAAA et AABB, B étant l'une des deux directions perpendiculaires. Cibles
calculées uniquement dans les transitions d'apprentissage. Calibrer un
témoin à un pas plus long avant lecture des scores par temps CPU sur la
graine 39, arrondi à 25 mises à jour. Viser ±15 % du coût moyen.

Critère principal : la perte mixte dépasse les deux témoins à quatre pas
en ligne droite sur chacune des cinq graines sans perdre plus de deux
points en moyenne à un pas face au témoin à coût voisin. Mesurer aussi
AAAB et ABAB, suites absentes de l'apprentissage explicite, pour les deux
sens de virage. ABAB atteint la même destination que AABB. AAAB teste
un déplacement net différent. Pas de nouvelle observation ni de décodage
intermédiaire. Conserver les diagnostics de diversité et de boucle E1c.
Ces graines ne constituent pas une validation finale indépendante.

Calibrage après 30 pas de chauffe, graine 39, 500 mises à jour :
0,384 s à un pas, 1,122 s en ligne droite, 1,178 s en mixte.
Témoin fixé à 1500 mises à jour d'après la moyenne des deux coûts longs.

## E1d bis — variante structurelle après les résultats E1d

Tester sur les graines 50 à 54 une pénalité de retour dans l'espace
latent. Pour chaque matrice W, minimiser la moyenne par dimension de
la norme de Frobenius au carré de WWᵀ − I. La commande inverse utilise
déjà Wᵀ. Addition à la perte initiale avec poids 1. Le but est de
limiter les déformations répétées sans calculer quatre états par exemple.
Cette contrainte impose une dynamique isométrique adaptée aux translations,
sans garantie qu'elle convienne à des actions irréversibles.

Comparer à un pas et au mixte sur 500 mises à jour chacun. Critère :
dépasser le témoin simple à quatre pas sur chaque graine et approcher
le mixte à deux points près ou mieux en moyenne avec moins de CPU.
Même protocole, pas d'ajustement après mesure.

## E2a — protocole fixé avant résultats, 15 décembre 2026

Geler le modèle diagonal mixte E1d après 500 mises à jour (graines 60–64).
Apprendre ensuite à sélectionner ses quatre opérateurs à partir de phrases
françaises synthétiques. Chaque phrase indique une direction à choisir et
une autre à éviter. Les deux ordres des propositions et toutes les paires
ordonnées de directions différentes sont équilibrés. Réserver les combinaisons
de verbes et connecteurs définies dans language.py, avec vocabulaire connu.
Conserver la séparation par écarts E1c. Modèle linéaire sans biais sur
comptages de mots ou de couples de mots consécutifs (bigrammes), poids
initiaux nuls. Adam 0,05, 300 lots de 256. Cible : état futur encodé,
erreur quadratique du mélange des quatre prédictions. Aucun indice de
direction cible dans la perte linguistique. Le modèle du monde a toutefois
appris au préalable avec les commandes catégorielles.

À l'évaluation, sélectionner l'opérateur au score maximal, crédit moyen
en cas d'égalité. Croiser toutes les consignes et les 512 scènes réservées.
Comparer la direction sélectionnée et l'état prédit à un pas à la référence
catégorielle, avec phrases apprises, inédites, mots mélangés, commande
absente et inversion des deux directions à cible initiale constante.
Contrôle hors vocabulaire avec verbes inconnus. Hypothèse : sur chaque
graine en double réserve, les bigrammes dépassent les mots isolés et
restent à moins de 5 points du score catégoriel sur l'état futur. Mesurer
aussi les phrases inédites sur les scènes apprises. Exploration limitée à
une grammaire fermée et à des positions exactes, sans validation externe.

### E2b — après observation d'E2a

Les nouveaux patrons E2a conservent les couples verbe-direction.
Intercaler après chacun des deux verbes zéro, un (« maintenant »),
deux (« dès maintenant ») ou trois mots (« à cet instant »).
Comparer les bigrammes à des couples ordonnés espacés de 1 à 3 positions,
avec le même dictionnaire des bigrammes d'entraînement et les mêmes
112 poids. Compter une paire quelle que soit sa distance dans la fenêtre.
Critère par graine : dépasser les bigrammes avec deux mots intercalés
sans perdre plus de 5 points sans insertion, sur la prédiction de l'état.
Trois mots dépassent la fenêtre. Aucune insertion vue à l'entraînement.
Test de sensibilité syntaxique artificiel, mêmes graines exploratoires.

## E2c — mémoire face aux incises, protocole avant essais, 15 décembre 2026

Graines 70 à 74, modèle mixte E1d figé (500 mises à jour), séparation par
écarts, lecteurs entraînés sur les mêmes lots de 256 transitions durant
300 pas Adam 0,05. Même perte latente qu'E2a. Mélanger en proportions
égales les formulations TRAIN simples et deux variantes avec une direction
parasite après « panneau », avant ou après la direction utile de chaque
proposition. Les deux directions restantes sont réparties entre les deux
incises sans répétition, dans les deux ordres. Au test, formulations TEST
et scènes réservées, incises allongées. Tester aussi des mots neutres
seuls, un indice nouveau (« signal »), les verbes inconnus et le texte absent.

Comparer mots seuls, fenêtre E2b, fenêtre après suppression des mots
absents du vocabulaire E2a, dernier verbe associé à la dernière direction,
dernier verbe associé à toutes les directions, puis cette dernière mémoire
avec pondération sigmoïde apprise du mot précédant chaque direction.
Les rôles verbe et direction et la remise à zéro sur un connecteur sont
fournis par la grammaire. Le signe du verbe et le poids des indices sont
appris. Aucun verbe inconnu ajouté au lexique. Les témoins E2 gardent
leur dictionnaire initial. Les trois mémoires ont les mêmes 16 paires.

Hypothèse principale : pour chaque graine, sur la moyenne des deux
positions du distracteur connu, la mémoire pondérée dépasse la fenêtre
et la mémoire sans pondération, à moins de 5 points du score catégoriel
sur l'état futur. Mesurer séparément le transfert à un nouvel indice
et l'effet du filtrage sur les mots neutres. Les phrases restent
synthétiques et ne valent pas validation linguistique indépendante.

## E2d — après E2c, tester un contexte plus long

E2c perd en précision quand « signal » remplace « panneau ». Sur les
graines 80 à 84, comparer sa pondération au mot précédent à une somme
de coefficients depuis le dernier verbe ou la dernière direction, avec
remise à zéro après chaque direction. Le verbe reste actif dans sa
proposition. Lexique et coefficients tirés uniquement de TRAIN avec les
incises courtes E2c. Somme vide de coefficients connus = logit nul.
Critère : sur chaque graine, dépasser E2c pour « signal » sur la moyenne
avant/après sans perdre plus de deux points sur « panneau ». Contrôle
négatif : remplacer toute l'incise par « nonobstant ce signal D visible
ici » sans mot indicateur appris. Sinon protocole identique à E2c.

## E2e — protocole avant essais, 15 décembre 2026

Graines 90 à 94, même monde figé et perte qu'E2c. Réserver les patrons
TEST et les écarts de scènes. Entraîner sur les phrases simples et les
incises « malgré le panneau » ou « après un repère », avant et après
chaque direction utile. Conserver les proportions E2c. Comparer la mémoire
par segment E2d et la fenêtre filtrée E2c à un lecteur neuronal sans liste
de rôles. Celui-ci apprend sur six mots consécutifs (quatre dimensions
par mot, huit unités tanh, somme des scores locaux). Le vocabulaire est
extrait des seules phrases d'apprentissage. Les inconnus occupent une
place mais ont un vecteur nul. Même Adam 0,05, 300 lots de 256 exemples.

Croiser les huit combinaisons de malgré/nonobstant, le/ce, panneau/signal
avec les deux positions de l'incise. Les trois seconds mots sont réservés.
Hypothèse principale : avec les trois mots inconnus, le lecteur neuronal
bat les deux témoins sur chaque graine en prédiction d'état (moyenne
avant/après) et reste à moins de 5 points du score catégoriel avec les
trois mots connus. Contrôler le raccourci de longueur en remplaçant trois
mots inconnus par quatre (« nonobstant ce nouveau signal »). Mesurer en
plus l'effet de chaque remplacement sur le lecteur E2d, les autres facteurs
équilibrés. Les effets concernent ces mots et cette syntaxe uniquement.

## E2f — après l'échec du lecteur local E2e

Sur les graines 100 à 104, comparer à initialisation et lots identiques
le lecteur local avec ou sans masquage de types lexicaux. Tirer à chaque
mise à jour un masque partagé par tout le lot, probabilité 0,25 par mot,
sans aucune liste de rôles. Remplacer les types masqués par le vecteur nul
des mots inconnus. La perte et les cibles restent inchangées. Évaluer sans
masquage. Critère : gain strict sur chaque graine sur les trois mots inconnus
et perte moyenne sous 5 points sur les mots connus. Contrôles de longueur
sans indice connu à 2, 4 et 5 mots. Un gain limité à la longueur apprise
indiquerait un raccourci de position. Étude exploratoire distincte.

## E2g — protocole avant essais, 15 décembre 2026

Deux comparaisons appariées, indépendantes dans leur interprétation.

1. Langage, graines 110 à 114. Figer le monde mixte E1d standard.
   Lecteur local E2f masqué, 300 lots de 256. Comparer les incises fixes
   de trois mots et variables de deux ou quatre mots. Déplacer « grand »
   et « petit » entre familles pour conserver le lexique, les fréquences
   globales, le nombre de phrases et la longueur moyenne. Équilibrer
   positions avant/après et directions parasites. Patrons TEST et écarts
   réservés. Indices inconnus de 1, 3, 5 ou 7 mots, représentés par des
   zéros. Critère : gain strict de direction à chaque graine sur la
   moyenne des longueurs 1, 5 et 7 inédites pour les deux lecteurs.
   Rapporter aussi l'état futur et l'écart avant/après. La longueur 3
   est déjà vue par le témoin. Les phrases restent synthétiques.
2. Dynamique, graines 110 à 119. Comparer la perte mixte E1d immédiate
   à une montée linéaire du poids de la perte à quatre pas de 0 à 0,5
   sur les 150 premières mises à jour, puis poids identique. Même suite
   de commandes, mêmes 500 lots et initialisations. Critère de stabilité :
   écart-type à un pas réduit, minimum amélioré et perte moyenne à quatre
   pas inférieure à deux points. Mesurer aussi la graine 100 déjà observée
   hors agrégats. Pas de sélection sur le test. Réserver une géométrie
   indépendante pour la validation finale.

### E2g bis — après le diagnostic de stabilité

Sur les graines 120 à 129, comparer au témoin E1d un poids à quatre
pas qui monte comme précédemment puis redescend de 0,5 à 0,1 sur les
100 derniers lots. Hypothèse : aider la précision immédiate en fin de
parcours. Même critère de stabilité que pour E2g. Ne pas agréger les
deux séries. La comparaison porte sur le programme complet et ne permet
pas d'attribuer un effet à la seule descente.

## E2h — protocole avant essais, 15 décembre 2026

Langage, graines 130 à 134. Croiser indépendamment la position de la
direction parasite dans la proposition à suivre et celle à ignorer.
Quatre configurations équiprobables en entraînement et au test. Garder
les incises variables E2g, le masquage, les scènes réservées et les lots
appariés. Comparer le lecteur avant à 300 pas au même lecteur moyenné
sur la phrase et son inverse après masquage partagé, 300 pas. Ajouter
un témoin avant à 600 pas pour comparer le nombre de lectures de phrases.
Critère : sur chaque graine améliorer la direction quand le parasite
précède la cible et réduire l'écart absolu avant/après, sans perdre plus
de deux points en moyenne globale face au témoin à 300 pas. Moyenne des
longueurs 1, 5 et 7. Mesurer aussi la longueur 3, les phrases simples,
la précision d'état et le coût CPU. La moyenne symétrique peut effacer
des distinctions liées au sens de lecture.

Dynamique : croiser les graines 100, 140, 141 et 142 pour la partition
et l'initialisation. Conserver la graine 100 pour les indices de lots
et les virages, afin de reproduire la cellule difficile. Même monde
diagonal mixte à 500 mises à jour. Comparer la dispersion des moyennes
par initialisation et par partition à un et quatre pas. Décomposer la
variance descriptive en effets de lignes, colonnes et résidu d'interaction.
Une seule réalisation des lots, aucune conclusion causale générale.

### E2h bis — après échec de la moyenne symétrique

Graines 150 à 154. Tester si ramener chaque suite de mots masqués ou
inconnus à un seul zéro améliore la précision de direction sur les
longueurs 1, 5, 7 quand la direction parasite précède la cible, sur
chaque graine par rapport au lecteur avant court. Témoin supplémentaire
qui retire tous les zéros. Même traitement à l'entraînement après masquage
et au test, 300 pas. Le marqueur peut révéler l'emplacement de l'incise.
Contrôle : insérer également un mot inconnu devant la direction principale
de chaque proposition, de sorte que les deux directions soient précédées
d'inconnus. Pas de modification des cibles.

## E2i — protocole avant essais, 15 décembre 2026

Énumérer les quatre placements E2h pour chaque longueur, y compris le
contrôle à sept mots avec « maintenant ». Ajouter des consignes jumelles
qui permutent seulement deux verbes de sens inverse, sur les quatre
directions et leur opposée. Comparer verbes connus et réservés.
Hypothèse : fusionner tous les mots inconnus détruit au moins un bit de
direction sur les jumelles inédites. Un identifiant distinct par type
conserve les contrastes. Examiner séparément suppression, compression,
multiensemble des fenêtres causales de six mots et lecture symétrique.
Les signatures locales supposent une somme exacte, hors arrondi flottant.

Pour chaque jeu uniforme, compter les étiquettes par signature. La somme
des effectifs majoritaires divisée par N est la meilleure précision d'une
table de décision sur ce jeu. Quantifier aussi H(direction | signature)
en bits. La borne concerne la direction, les mêmes scènes étant croisées
avec toutes les consignes. Aucune mise à jour des poids. Pas de conclusion
sur la capacité à apprendre le sens des identifiants.

Dynamique : partition 100, initialisations 100 et 140, croiser les graines
100, 160, 161 des tirages de lots et des virages. Même modèle mixte et
500 pas. Hypothèse : la cellule initialisée à 100 reste sous 90 % à un
pas dans la majorité des neuf essais. Comparer aussi les scores à quatre
pas. Rapporter séparément les deux cellules déjà connues. Diagnostic
ciblé, sans extrapolation aux autres partitions.

### E2i bis — après l'audit des collisions

Sur le contrôle E2h avec « maintenant », comparer la compression à un
zéro à une limite de deux zéros consécutifs. Vérifier la borne avant
apprentissage puis, sur les graines 170 à 174, tester si le gain de
direction est strict sur chaque graine sur ce contrôle et si la perte
moyenne sur les cas ordinaires à 1, 5 et 7 mots reste sous cinq points.
Même protocole E2h, masquage avant compression, 300 lots. Ajouter le cas
où les deux suites ont une longueur de deux ou plus (« dès maintenant »
devant la direction utile). Diagnostic de collision uniquement pour ce
dernier cas. Aucune hypothèse de compréhension des mots inconnus.

## E2j — protocole avant essais, 15 décembre 2026

**Verbes.** Graines 180 à 184, monde mixte E1d figé (500 pas), lecteur
de bigrammes E2a entraîné 300 pas sur TRAIN puis figé. Pour deux nouveaux
verbes, tester les deux correspondances possibles avec « choisis » et
« évite ». Choisir celle dont les prédictions d'état latent sont les plus
proches des mouvements observés en erreur quadratique, sans action cible
dans le calcul du choix. Chaque démonstration montre les deux verbes.
Équilibrer les deux dictionnaires, y compris le sens inversé, et les ordres
de propositions. Démontrer horizontalement puis tester verticalement et
réciproquement, « et » en démonstration et « puis » au test. Les scènes
du test sont réservées par écart. Comparer 0, 1 et 3 exemples, identifiants
fusionnés, démonstration de mouvement opposé et dictionnaire oracle.
Pour chaque axe et dictionnaire, chacun des 1504 départs d'apprentissage
sert une fois de premier exemple, les deux autres proviennent de deux
départs distincts dans une permutation circulaire. Les essais se recouvrent.
Critère : sur chaque graine, un exemple dépasse 90 % de directions
correctes et reste à moins de 5 points de l'oracle sur l'état futur.
La syntaxe et les deux rôles candidats sont fournis, sans apprentissage
libre du vocabulaire. Conserver un monde indépendant pour validation.

**Repères.** Sur les mêmes mondes, comparer les deux lecteurs E2i, avec
et sans exemples comportant un marqueur inconnu avant la direction utile.
Même nombre de lots et même lexique. Pour chaque incise d'entraînement,
une copie sur deux reçoit ce marqueur et des mots masqués à la place des
indices. Longueurs d'apprentissage 2 et 4, test 7 et mot « maintenant »
réservé. Critère : gain strict de direction à chaque graine pour le lecteur
à deux repères sur le contrôle E2i, perte moyenne sous cinq points sur
les cas ordinaires 1, 5 et 7. Le plafond de direction est 50 % pour un
repère et 100 % pour deux sur le contrôle.

### E2j bis — après le gain sur les repères

L'augmentation modifie simultanément la visibilité de l'incise et la
présence d'un mot masqué devant la cible. Compléter le plan factoriel
sur les mêmes graines, sans changement de réglage, pour le lecteur à
deux repères. Comparer les quatre combinaisons par graine. Hypothèse
exploratoire : les deux changements ensemble battent chacun isolément
sur le contrôle « maintenant ». Conserver aussi le score ordinaire.

## E2k — protocole avant essais, 15 décembre 2026

Quatre pseudo-verbes distincts désignent chacun une translation différente.
On fournit cette contrainte de bijection et les quatre actions apprises,
sans fournir le dictionnaire. Tester les 24 permutations, les quatre choix
du verbe demandé et 64 départs aléatoires par combinaison, graines 190 à
194. Chaque exemple montre un seul verbe et les états avant/après dans
l'ensemble d'apprentissage E1d. La requête porte toujours sur un verbe
jamais démontré dans l'épisode, sur les 512 scènes réservées. Dictionnaire
réinitialisé entre épisodes. Comparer zéro, un, deux et trois autres verbes
observés. Contradiction : pour le premier verbe, présenter depuis la même
scène le mouvement correct et celui du verbe demandé, plus deux exemples
corrects pour les deux autres verbes. Erreur silencieuse : conserver le
mouvement erroné seul pour le premier, les deux autres étant corrects.

Comparer la translation de distance quadratique latente minimale au calcul
géométrique direct sur les deux coordonnées. Inférence commune : prior
uniforme, vraisemblance fixée de 0,97 par correspondance, 0,01 par autre
direction. Marginaliser sur les 24 hypothèses. Mesurer précision avec
égalités partagées, confiance maximale, entropie en bits, Brier multiclasse
(somme des quatre carrés) et précision d'état via le même prédicteur E1d.
Mesurer aussi l'abstention sous 80 % de confiance. Hypothèse par graine :
trois exemples cohérents donnent plus de 90 % de directions correctes à
moins de cinq points de la géométrie, et la confiance moyenne descend
sous 60 % en contradiction. La confiance dépend du modèle de bruit choisi.

Repères E2j : sur les mêmes graines, comparer incise masquée seule,
incise masquée avec marqueur, et mélange moitié-moitié dans les exemples
augmentés. Même budget de 300 lots, deux repères maximum. Hypothèse :
sur chaque graine le mélange améliore le pire des deux scores de direction
(ordinaire et difficile) par rapport à chacune des deux recettes seules.

### E2k bis — vérification sélective après observation de l'erreur silencieuse

Graines 200 à 204. Sur les mêmes 6144 épisodes par graine, générer trois
démonstrations par verbe, avec une probabilité indépendante de 10 % de
substituer une des trois directions incorrectes équiprobables. Comparer
1, 2 et 3 exemples par verbe à 2 puis un troisième uniquement pour les
verbes dont les deux votes divergent. Même suite simulée pour tous.
Utiliser les vraisemblances 0,9 et 0,1/3 dans tous ces essais.
Critère : moins de sept démonstrations en moyenne par épisode, précision
à moins de deux points de neuf démonstrations et moins d'erreurs à haute
confiance (≥ 80 %, rapportées à tous les épisodes) qu'avec trois, pour
chaque graine. Contrôle : répéter systématiquement la même substitution
du premier verbe par la direction demandée. Ce sont des requêtes simulées,
pas une évaluation d'interaction avec des personnes.

## E2l — protocole avant essais, 15 décembre 2026

Monde E1d mixte figé, 500 pas, graines 210 à 214, séparation par écart.
Chaque source simulée conserve son dictionnaire pendant un épisode.
A et B substituent la direction du mot demandé à celle du premier mot
démontré avec probabilité marginale 20 %. B copie l'indicateur d'erreur
de A avec probabilité ρ, sinon le retire indépendamment (ρ = 0, 0,5, 1).
C est indépendant à 20 %. Chaque source montre les trois autres verbes
sur de nouvelles scènes tirées avec remise. Comparer A seul, seconde
consultation de A, consultation de B et arbitrage de C seulement si les
directions proposées par A et B divergent. Une absence de majorité entraîne
l'abstention. Critère sur chaque graine : à ρ nul, B réduit de moitié
les erreurs acceptées par épisode face à A répété. L'arbitrage doit
alors augmenter la couverture tout en restant sous le taux d'erreurs
par épisode de A répété. Rapporter aussi les erreurs parmi les réponses,
les requêtes et le cas corrélé. Vérification analytique sur votes parfaits.

Synonymes : énumérer les 24 bijections et les 144 dictionnaires ayant
exactement une paire synonyme et trois directions distinctes. Sur chaque
famille, tester les quatre mots à tour de rôle, 8 tirages par cas. Un
exemple par autre mot. Comparer bijection imposée, famille connue et
mélange des deux familles (masse a priori égale par famille, uniforme
en son sein). Vraisemblances E2k. Si confiance sous 80 %, demander
une démonstration du mot cible sur une scène d'apprentissage et mettre
à jour le mélange avant test sur les scènes réservées. Critère par graine :
sur les synonymes, le mélange réduit le Brier face à la bijection imposée
et la vérification ciblée dépasse 90 % de directions correctes. Contrôler
le coût sur les vraies bijections. Aucune validation sur langue naturelle.

### E2l bis — coût du contrôle direct

Le seuil initial déclenche une requête dans tous les cas simulés. Ajouter
au même protocole un témoin qui voit seulement la même démonstration du
mot demandé et choisit la direction de distance latente minimale. Comparer
les directions et l'état futur, puis mettre en évidence les changements
de décision. Hypothèse : moins de 0,5 point d'écart moyen de direction.
Le témoin reçoit une seule observation au lieu de quatre. Même données,
analyse descriptive ajoutée après lecture des résultats.

## E2m — protocole avant essais, 15 décembre 2026

Graines 220 à 224, monde mixte E1d standard figé après 500 pas.
Deux contextes observables simulés en proportions égales. Dans le
premier, A et B ont 10 % d'erreurs indépendantes et C 30 %. Dans le
second, A et B ont 30 % d'erreurs et B copie l'indicateur d'erreur de A
avec probabilité 0,85, C fait 10 % d'erreurs indépendantes. Substitution
persistante E2l. Estimer sur les scènes d'apprentissage (1536 épisodes
étiquetés) les taux de succès de A, B, C par contexte et accord A/B.
Sans C, choisir A ou B selon ces taux. Avec C, choisir la meilleure des
trois selon ces mêmes taux, sans consulter l'étiquette test. Évaluer
6144 épisodes sur les scènes réservées avec tirages distincts.
Budget identique de 25 % de consultations de C en plus de A et B.
Comparer hasard, désaccord prioritaire et gain estimé de consulter C,
avec départage aléatoire commun. Inclure les témoins A, B, C seuls
et A/B sans C. Critère : le gain estimé bat les deux allocations concurrentes
sur chaque graine en régime stable. Inverser les contextes au test pour
mesurer la fragilité des taux figés. Aucun coût de calibrage compris
dans le budget test. Les consultations sont simulées, pas des appels réels.

Sur les 24 bijections et les 144 dictionnaires à une paire synonyme,
bruit indépendant de substitution uniforme à 20 % sur chaque observation.
Comparer une observation directe, quatre directes, et trois observations
des autres mots plus une directe. Croyance initiale moitié par famille,
vraisemblances de 0,8 et 0,2/3. Contrôle avec trois observations indirectes
non corrompues (bruit supposé 3 % comme E2l). Critère : le mélange bruité
bat l'observation unique sur chaque famille et chaque graine. Comparer
aussi à budget égal avec quatre directes. Huit répétitions par dictionnaire
et requête, mouvements observés en apprentissage, états prédits en test.
Conserver un environnement indépendant pour une validation générale.

### E2m bis — après la baisse observée en régime inversé

Graines 230 à 234. Réutiliser la calibration séparée. Estimer l'identité
ou la permutation des deux contextes par distance quadratique des taux
de désaccord A/B sur les 256 premiers épisodes non étiquetés. Geler cette
décision et mesurer sur les 5888 suivants. Même budget de C (1472).
Ajouter le choix direct de la meilleure source selon le contexte seul
(taux calculés à partir du calibrage initial, une consultation par essai
après les 512 consultations de surveillance). Contrôles : stabilité,
inversion, et inversion de la fiabilité de C seule, invisible dans A/B.
Critère exploratoire : sur chaque graine la correction améliore le score
estimé en inversion complète et ne perd pas plus d'un point en régime
stable. Le mode de changement possible est explicitement fourni.

## E2n — protocole avant essais, 15 décembre 2026

Graines 240 à 244, monde E1d mixte figé, 500 pas. Reprendre les
substitutions E2l mais isoler la surveillance sur trois sources initialement
indépendantes à 10 % d'erreurs chacune. Calibrer leurs trois désaccords
sur 1536 épisodes d'apprentissage (4608 consultations). Mélanger les
6144 épisodes réservés et former huit blocs de 768. Dans chaque bloc,
384 épisodes de surveillance sans étiquettes puis 384 requêtes distinctes
avec une réponse par requête. Pas d'utilisation des résultats futurs.

Comparer AB seule, rotation AB/AC/BC (384 paires chacune des deux
politiques par bloc), rotation réduite (192 paires). Alerte si la hausse
maximale du désaccord dépasse 10 points. En rotation isoler la source
commune aux deux paires ayant le plus augmenté et consulter les deux
autres à tour de rôle. Avec AB seule, basculer sur C lors d'une alerte
puisque A et B restent indissociables. Sans alerte, tourner entre les
trois sources. Recalcul à chaque bloc sans mémoire. Mesurer aussi la
précision sans surveillance.

Deux blocs stables, puis dégrader A, B ou C de 10 à 40 % d'erreurs,
brusquement ou par incréments de cinq points. Témoins : stabilité
et choc partagé à partir du bloc 3 (30 % de substitutions communes
aux trois sources, sinon erreurs indépendantes habituelles). Critère :
en moyenne sur les six dégradations isolées et les six blocs affectés,
la rotation complète doit dépasser AB en précision de réponse sur
chaque graine, avec au plus 5 % de fausses alertes sur les blocs du
témoin stable. Comparer détection, identification et budget réduit.
Les observations simulées sont préproduites pour apparier les stratégies.

### E2n bis — après l'échec sur les erreurs communes

Graines 245 à 249. Refaire la comparaison et vérifier si la rotation
réduite reste à moins d'un point de la rotation complète en moyenne sur
les dégradations isolées. Ajouter un diagnostic de référence au budget
réduit : vérifier les 24 premières réponses individuelles des 192 paires
(une par paire, sources équilibrées) à partir des cibles du simulateur,
sans consulter les requêtes à évaluer. Seuil fixé à 6 erreurs sur 24.
Comparer au signal de hausse des désaccords seul sur le choc partagé et
le témoin stable. Critère : au moins 80 % des blocs affectés signalés et
au plus 10 % de fausses alertes stables sur les cinq graines cumulées.
Diagnostic uniquement, aucune correction de réponse. Les cibles supposées
fiables ont un coût distinct. Pas de généralisation hors simulateur.

## E2o — clôture de la surveillance, avant mesures, 15 décembre 2026

Graines 250 à 254, monde mixte E1d, rotation réduite E2n. Même témoin
stable et choc partagé, huit blocs dont les six derniers sont affectés.
Comparer 12 et 24 références par bloc avant les 384 réponses. Références
exactes ou 10 % de substitutions indépendantes uniformes parmi les trois
autres directions. Contrôle de dépendance : recopier la réponse contrôlée
une fois sur deux, sinon utiliser la référence bruitée. Alerte dès 25 %
de désaccords pour les références exactes et 35 % sinon (arrondi supérieur).
Comparer réponse systématique et abstention sur tout bloc signalé.
Critère descriptif pour 24 références à bruit indépendant : détecter au
moins 70 % des 30 blocs touchés avec au plus 10 % d'alertes sur les
40 blocs stables. Rapporter couverture et risque conditionnel.

## E3a — premier son temporel, avant mesures, 15 décembre 2026

Graines 260 à 264. Grille rectangulaire 10×6 à bords bloquants, image
d'un point. Réserver huit positions intérieures, retirer de l'entraînement
tout trajet qui les touche et tester les quatre départs par position.
L'axe est le mot catégoriel « horizontal » ou « vertical ». Le sens est
indiqué par deux tons successifs (500 et 1250 Hz, 8 kHz, deux fenêtres
de 64 échantillons, amplitude et phase aléatoires, bruit gaussien 0,1).
Les deux sens échangent exactement les mêmes fenêtres. Les sons sont
générés avant déplacement et indépendamment des cibles visuelles.

Encodeur appris des marges de l'image vers 16 dimensions. Un lecteur
linéaire par modalité (mot, spectres) sélectionne conjointement quatre
matrices latentes. Cible future sans gradient, perte E0 avec régularisation.
AdamW 0,003, 500 lots de 128. Comparer spectres ordonnés et moyenne
répétée des spectres à paramètres et lots identiques, commande complète
fournie comme témoin. Aucune étiquette de direction dans la perte.
Évaluer 16 paires sonores inédites par position et axe. Contrôles sur
le modèle ordonné : inverser les tons, changer l'axe ou enlever l'image.
Critère : sur chaque graine dépasser le témoin sans ordre de 20 points
et perdre au moins 20 points en inversant les tons. Mesurer aussi la
précision sur les cibles inversées. Réserver un autre monde pour validation.

### E3a bis — transposition après le premier essai

Sur les mêmes poids, réévaluer avec 750 et 1500 Hz. Rythme, amplitude,
phase, tirages de bruit et scènes inchangés. Tester si le lecteur ordonné
reste au-dessus de 90 % sur chaque graine. Comparer à un second lecteur
entraîné sur les sons initiaux avec le centre de gravité du spectre de
puissance par fenêtre comme seul descripteur sonore. Cette caractéristique
fournit une notion de hauteur. Hypothèse : il dépasse le premier lecteur
sur les sons transposés sur chaque graine. Garder les scores initiaux.

### E3b — registre, intervalle et bruit

Hypothèse exploratoire fixée avant mesure : centrer les deux centres
spectraux par leur moyenne (écart signé ± demi-intervalle) améliore le
taux de destinations correctes face au lecteur E3a brut sur chacune des
cinq graines 265–269 en moyenne équilibrée sur les conditions. Critère
supplémentaire de robustesse : au moins 90 % dans chaque condition sur
chaque graine. Conserver l'entraînement E3a (500 et 1250 Hz, 500 pas).
Comparer aussi les spectres ordonnés. Tester 125/375, 125/250,
1750/2000 et 1750/1875 Hz, bruit gaussien d'écart type 0,1 ou 0,4.
Même scène, phases, amplitudes et réalisations de bruit avant mise à
l'échelle. Mesurer aussi la fraction de paires dont le centre spectral
respecte l'ordre physique. Le seuil fixe entre les fréquences apprises
ne distingue aucun des deux ordres hors registre (50 % en choix équilibré).
Conserver un environnement indépendant pour une validation ultérieure.

### E3c — remplacer le centre par le pic

Après E3b, hypothèse : sous bruit 0,4 le pic spectral centré gagne au
moins dix points en moyenne sur les quatre paires E3b par rapport au
centre spectral centré, sur chaque nouvelle graine 270–274. Garder les
deux variantes à budget identique. Tester séparément le risque lié à
la résolution de 125 Hz : 225/275 et 1725/1775 Hz partagent un même
indice de pic idéal par paire. Hypothèse secondaire : le pic y reste
sous 60 % en moyenne à bruit faible. Mesurer les égalités. Aucun ajustement
des poids pendant les évaluations.

### E3d — pic sur une grille plus fine

Après les égalités observées en E3c, comparer deux grilles de calcul du
pic (64 et 512 points, toujours 64 échantillons mesurés, complément par
zéros). Diviser les indices par le facteur de suréchantillonnage pour
garder les unités E3a. Même entraînement et mêmes conditions que E3c,
graines 275–279. Hypothèse : dépasser 90 % sur la moyenne des deux
paires proches à bruit faible sur chaque graine et maintenir au moins
95 % en moyenne sur les quatre paires espacées à bruit fort. Quantifier
le coût CPU et le taux d'égalité. Exploration sur les mêmes fréquences.

### E3e — intervention sur les poids gelés d'E3d

Rejouer les graines 275–279, vérifier les douze scores E3d par graine.
Sur les mêmes poids, remplacer uniquement à l'inférence le demi-écart
centré par 3 fois son signe (750 Hz / 2 / 125 Hz, zéro conservé).
Hypothèse : ramener sous 1 % les erreurs de destination conditionnelles
à un ordre strict correct sur chaque graine, dépasser 95 % sur les
paires proches à faible bruit et perdre au plus un point sur les paires
espacées à bruit fort. Quantifier la probabilité maximale du routeur
sonore, sans l'interpréter comme une probabilité de réussite.

### E3f — intervalles continus et timbre variable

Graines 280–284, même entraînement. Tirer 128 paires par graine,
fondamentale basse uniforme entre 300 et 1400 Hz, écart uniforme entre
20 et 180 Hz. Comparer sinusoïdes et mélange de fondamentale et
deuxième harmonique, coefficient indépendant par note entre 0 et 2,
énergie nominale conservée. Bruits 0,1 et 0,4. Phases et tirages
appariés. Hypothèses : moins de 1 % d'erreurs conditionnelles pour
l'écart fixe par graine et par timbre, mais perte de plus de 10 points
d'exactitude globale en moyenne avec les harmoniques à bruit faible.
Contrôle par oracle de sens sur les mêmes images. Garder un autre
monde et de nouveaux sons pour toute validation finale.

### E3g — vérifier la présence d'une fondamentale sous le pic

Après E3f, tester sur les graines 285–289 une correction déterministe.
Autour de la moitié de l'indice du pic maximal (arrondi au plus proche,
±2 cases sur 512 points), retenir le maximum local de cette bande si
son amplitude atteint 40 % du pic. Ce seuil est inférieur au rapport
minimal nominal de 1/2 du simulateur. Garder la magnitude fixe. Comparer
sur les mêmes poids à E3f. Hypothèse : gagner au moins 10 points sur
chaque graine avec harmonique 2 à faible bruit, perdre au plus 2 points
sur chaque graine sur les sons purs à chaque niveau de bruit. Contrôle
négatif : remplacer l'harmonique 2 par l'harmonique 3 avec les mêmes
rapports et conserver seulement des fondamentales sous 1300 Hz pour
éviter le repliement. Garder aussi la distribution E3f exacte pour les
deux conditions principales. Mesurer l'erreur absolue de fréquence.

### E3h — période et harmoniques simultanées

Graines 290–294. Comparer à poids gelés le pic dominant, sa correction
E3g et la première crête d'autocorrélation normalisée atteignant 90 %
du maximum entre 6 et 28 échantillons, avec interpolation parabolique.
Même registre pour tous les timbres (note basse 300–1100 Hz, écart
20–180 Hz, fondamentale seule, avec H2, H3 ou les deux, coefficients
indépendants uniformes de 0 à 2, énergie nominale normalisée). Bruit
gaussien 0,1 ou 0,4. Conserver les amplitudes 0,5–1,5 et isoler les
paires dont la note la plus faible est sous 0,75. Hypothèse : gagner
au moins 10 points de destination sur E3g avec H2+H3 au bruit faible
sur chaque graine, perdre au plus 2 points sur sons purs par graine
et niveau de bruit. Mesurer aussi erreur absolue en Hz, confusions
d'une octave (±0,1 octave autour du double ou de la moitié), temps
CPU par note et dispersion. Réserver d'autres timbres et graines.

### E3i — accord entre pics spectraux

Après les échecs E3h, proposer trois fondamentales candidates à partir
du maximum spectral divisé par 1, 2 et 3. Exiger une fondamentale
observable (amplitude ≥ 40 % du maximum), chercher ses deux premiers
multiples et additionner les puissances des pics soutenus. Garder la
fréquence candidate de score maximal avec priorité au pic dominant
en cas d'égalité. Comparer les FFT de 256 et 512 points aux lecteurs
E3g et E3h sur les graines 295–299, protocole sonore identique.
Hypothèses pour 256 points : gagner au moins 10 points sur E3g par
graine avec H2+H3 au bruit faible, atteindre 90 % en moyenne sur ce
mélange au bruit fort, rester à moins de 2 points de perte sur sons
purs par niveau de bruit en moyenne et coûter moins de CPU que E3g.
Inclure un contrôle négatif avec fondamentale absente, H2 et H3
seules aux mêmes fréquences. Réserver les timbres naturels.

### E3j — estimer la fréquence à partir du pic dominant

Le test unitaire de 500 Hz avec H2 à 1,8 fois la pleine
amplitude donne 468,75 Hz en E3i compact. Tester sur 300–304 une
variante à 256 points qui évalue les multiples directement depuis le
pic dominant divisé, sans déplacer l'ancre vers le pic faible. Autoriser
une fondamentale absente quand H2 et H3 forment deux maxima locaux
distincts soutenus (au moins 40 % de l'amplitude dominante). Comparer
à E3i compact et complet. Hypothèses : sur le contrôle sans fondamentale
à bruit faible, gagner 10 points en moyenne face au compact et réduire
d'au moins 25 % l'erreur absolue moyenne. Avec fondamentale et H2+H3
à faible bruit, réduire l'erreur de fréquence et perdre au plus 2 points
de destination en moyenne. Ne pas modifier le résultat E3i.

### E3k — décision commune aux deux notes

Graines 305–309, entraînement E3d fin et routage E3e fixe. Comparer
E3j à deux décisions sur les neuf combinaisons de ses trois candidats
par note. Normaliser les scores par la puissance dominante et retirer
0,04 par division non triviale pour préférer une explication directe
à soutien égal. Contrôle indépendant avec la même pénalité. Première
variante : pénaliser de 0,25 par octave l'écart entre candidats.
Deuxième variante : pénaliser de 0,15 chaque désaccord sur la présence
d'une composante parmi H1, H2 et H3, sans utiliser la distance en Hz.
En cas de maxima ex æquo, moyenner les fréquences des couples gagnants
pour respecter l'inversion. Vérifier les deux ordres par calcul direct.

Hypothèse : sans fondamentale, la comparaison de timbres gagne sur E3j
au moins 5 points de destination en moyenne au bruit 0,1 sur les petits
écarts, sans perte moyenne supérieure à 2 points par régime sur les
grands sauts ou lors d'un changement de timbre (bruits équilibrés).
Même générateur E3h pour petits écarts. Grands sauts : basse 300–500 Hz
et rapport 2,05–2,55. Fondamentale présente sur les deux notes, absente
sur les deux, ou absente sur une seule note tirée au hasard avec
probabilité égale. H2 et H3 toujours proposées. Mesurer aussi la part
de paires où les deux hauteurs sont à 5 % près et le coût par note.
Conserver des graines et des timbres indépendants pour la suite.

### E3l — écouter les composantes faibles après retrait du pic

Graines 310–314, mêmes douze conditions. Estimer la fréquence du pic
dominant par interpolation parabolique sur la FFT de 256 points.
Soustraire la projection sur son sinus et son cosinus, puis mesurer
la puissance résiduelle aux multiples des trois candidats. Accepter
une composante résiduelle si elle dépasse 12 fois la puissance moyenne
par échantillon du résidu (FFT non normalisée). Choisir le candidat
expliquant le plus d'énergie soutenue, priorité au diviseur 1 à égalité.
Ablation : même estimation du pic et mêmes bandes sur le signal initial,
avec le seuil calculé sur l'énergie totale. Comparer à E3j et à la
proximité E3k. Hypothèses : en l'absence de fondamentale avec peu de
bruit et petit écart, améliorer le taux des deux hauteurs correctes de
20 points et la destination de 10 points face à E3j en moyenne.
Sur les grands sauts et changements de timbre, perdre au plus 2 points
de destination par régime en moyenne sur les deux bruits. Comparer aussi
le coût et la dégradation au bruit fort. Rejouer E3k après exclusion
explicite des divisions invalides avant la comparaison des couples.

### E3m — contrôle de transfert sans ajustement

Après E3l, geler les lecteurs E3j, E3l sans et avec retrait du pic.
Graines 315–319. Basse 300–750 Hz, écart 20–180 Hz. Comparer les sons
purs, H2+H3 seules, H2+H3 seules avec désaccord indépendant de ±2 %
par composante et H2+H3+H4 seules. Même tirage de phases et de bruit
entre conditions. Conserver la fréquence nominale comme cible même
avec désaccord. Hypothèses : en moyenne par niveau de bruit, le retrait
dépasse 90 % sur H2+H3 exactes et perd moins de deux points sur sons
purs face à E3j. Anticiper une baisse d'au moins dix points à faible
bruit en ajoutant H4 par rapport à H2+H3 exactes. Mesurer aussi la
variante légère et la fraction de paires correctement estimées.

### E3n — cohérence du seuil et quatrième composante

Après E3m, sur les graines 320–324, reprendre les huit conditions E3m.
Le seuil E3l correspond à 12/64 fois l'énergie totale. Pour un bruit
blanc centré de variance v, l'espérance du module au carré d'un
coefficient de FFT non normalisée sur 64 échantillons vaut 64v.
Tester un seuil heuristique de six fois l'énergie totale résiduelle
et, séparément, étendre les diviseurs et multiples de 1–3 à 1–4.
Comparer à E3j et E3l. Hypothèses : à faible bruit, dépasser 95 %
sur sons purs et 90 % sur H2+H3 sans fondamentale avec le seuil
corrigé. Gagner au moins 10 points sur H2+H3+H4 avec quatre candidats
par rapport à trois, à faible bruit. Vérifier la perte au bruit fort.

### E3o — seconde observation sélective à budget fixé

Graines 325–329, E3d fin gelé, signe E3e. Notes synthétiques continues
de 128 échantillons, fréquence basse 300–750 Hz, écart 20–180 Hz.
Sons purs, H2+H3 seules, H2+H3+H4 seules, et H1 manquante sur une
note tirée au hasard avec H2+H3. Bruit 0,1 ou 0,4. Même phase et même
réalisation du bruit entre préfixes. Référence E3n à quatre candidats
sur 64 échantillons. Remplacer son seuil par six fois la médiane des
puissances résiduelles hors extrémités divisée par ln(2), estimation
robuste au petit nombre de pics forts.

Comparer 64, 80 et 128 échantillons par note. Par lot de 128 paires,
relire les deux notes sur 128 échantillons pour les 32 paires les plus
ambiguës d'après les 64 premiers. Priorité aux scores proches du seuil
ou à deux candidats presque à égalité. Contrôle aléatoire de même
taille. Les deux politiques consomment 80 échantillons distincts en
moyenne par note. Hypothèses : en moyenne équilibrée gagner au moins
un point de destination sur le tirage aléatoire et dépasser 80 fixes,
avec moins de temps CPU que 128 fixes. Mesurer aussi la fraction
des erreurs initiales ciblée, les deux hauteurs à 5 % et le coût de
recalcul. Aucun accès à la fin du signal pour la sélection.

### E3p — distance variable par composition sans réentraînement

Graines 330–334. Garder l'entraînement E3d fin à un pas et ses huit
départs réservés. Évaluer uniquement les couples départ-direction
réservés permettant deux pas sans toucher la limite avant le second.
Deux distances équilibrées. La convention fournie est un pas pour
200 Hz d'écart et deux pour 400 Hz, seuil à 300 Hz. Fréquence basse
300–750 Hz, tons purs ou H2+H3 seules. Bruit 0,1 ou 0,4. Lecture
fixe E3o à 80 échantillons, signe E3e, axe catégoriel. Comparer un pas,
la répétition de l'opérateur dans l'espace latent et la projection
du premier résultat sur le code visuel le plus proche avant répétition.
Mesurer aussi la composition avec distance et direction exactes.
Hypothèses : en sons purs à bruit faible dépasser 90 % de destination
sur deux pas en moyenne par composition latente et perdre au plus
deux points sur un pas. Tester si la projection améliore d'au moins
deux points les deux pas avec indications exactes. La règle de distance
est imposée, aucune revendication d'apprentissage du nombre de pas.

### E3q — limiter les faux multiples

Après E3p, nouvelles graines 335–339. Comparaison sur les mêmes poids
de la médiane E3o et d'un seuil de dix fois la médiane divisée par
ln(2), au lieu de six. Même préfixe de 80 échantillons. Conserver
la projection après le premier pas pour la mesure principale.
Hypothèses : en sons purs au bruit faible gagner au moins quatre points
sur un pas et maintenir plus de 90 % sur deux pas. En H2+H3 au bruit
fort perdre au plus deux points en moyenne sur les deux distances.
Comparer les deux seuils sans utiliser les cibles pour les choisir.

### E3r — quatre commandes et seize écarts plausibles

Graines 340–344. Sur chaque grille E3d, 256 séquences depuis les huit
départs réservés. Quatre commandes d'axes alternés, premier axe,
sens et distance tirés à pile ou face. Conserver les blocages contre
les bords. Écoute fixe de 80 échantillons, écarts de 200/400 ou
290/310 Hz autour du seuil de 300 Hz, sons purs ou H2+H3 seules,
bruit 0,1 ou 0,4. Aucune correction par la position réelle en route.

Comparer E3q facteurs 6 et 10 à un vote sur les 16 différences issues
des quatre candidats de chaque note. Poids par note proportionnel à
exp(score E3o moins maximum), pénalité de 2 en log pour un diviseur
supérieur à un. Pondérer les couples par une préférence explicite pour
les écarts de 150 à 450 Hz avec décroissance exponentielle sur 50 Hz
hors de cette plage. Ablation sans cette préférence. Affecter chaque
vote à l'une des quatre commandes signées. Mesurer sens, distance,
destination après chaque commande et trajet exact aux quatre étapes.
Comparer la projection dans la galerie complète au déroulement latent
avec commandes exactes. Hypothèses : en H2+H3, gagner au moins 5 points
de destination finale face au facteur 6 en moyenne et perdre au plus
2 points face au facteur 10 sur sons purs. Tester le rôle des bords
en distinguant commande comprise et destination atteinte.

### E4a — recherche d'un trajet à partir des transitions prédites

Graines 345–349, galerie complète des 60 images sans coordonnées
fournies au planificateur. Huit boutons mélangés, chacun associé à
un axe catégoriel et deux notes (200 ou 400 Hz d'écart). Coût unitaire
par commande de un ou deux pas. Prévoir les transitions avec E3r
(vote borné), projeter après chaque pas et chercher un trajet par
parcours en largeur. Comparer à un choix glouton du voisin prédit
le plus proche du but en distance latente. Arrêt sur boucle ou cible
inaccessible. Exécuter le plan complet sans observation intermédiaire
dans le simulateur, seul évaluateur des transitions réelles.

56 couples ordonnés entre les huit départs et buts réservés. Huit
jeux de boutons par graine et condition, partagés entre les couples.
Contrôle avec commandes décodées exactement, sons purs ou H2+H3 seules,
bruits 0,1 et 0,4. Mesurer succès final, absence de plan, succès avec
nombre minimal de commandes selon le graphe réel, précision des arcs
et temps CPU. Hypothèses : en sons purs à faible bruit, dépasser 85 %
de succès optimal et gagner au moins 20 points de succès face au
glouton en moyenne. Tester si le succès optimal reste supérieur à 70 %
sur H2+H3 au bruit fort. Le parcours en largeur est fourni.

### E4b — affectation commune des boutons

Graines 350–354. Comparer à E4a sur les mêmes boutons un décodeur
qui suppose que chaque axe offre une fois chacun des quatre mouvements
signés. Maximiser la somme des logarithmes des votes bornés sur les 24
permutations par axe. Cette contrainte est fournie au décodeur.
Contrôle négatif : dupliquer une commande par axe à la place d'une
autre, en conservant les deux sens et une commande de longueur un dans
chaque sens. Comparer sur les mêmes 56 couples et huit jeux par graine.
Critères : sur les jeux complets sans fondamentale à bruit fort, gagner
au moins dix points de succès optimal en moyenne et ne pas perdre plus
de deux points de succès sur sons purs à faible bruit. Anticiper une
perte de succès sur jeux incomplets à faible bruit. Conserver les
coûts et vérifier la dépendance au catalogue.

### E4c — correction pendant le trajet

Graines 355–359. Référence E4a avec vote borné individuel. Huit jeux
mélangés, complets ou avec doublons E4b, 56 couples réservés chacun.
Sons purs à bruit 0,1 et H2+H3 seules à bruit 0,4. Limite de 12
commandes, arrêt sur but ou absence de chemin. Après chaque commande,
observer exactement la case atteinte. Comparer le recalcul seul à
la mémorisation de la transition locale et à l'élimination des sens
et distances incompatibles avec les observations du bouton. Ne
transférer à toute la grille qu'une hypothèse unique, en conservant
les observations locales. Aucun partage entre trajets. Hypothèse :
sur H2+H3 gagner au moins 10 points de succès face au recalcul et
3 points face à la mémoire locale dans chaque type de jeu, sans
perdre plus de deux points sur sons purs. Mesurer aussi succès optimal,
détours parmi les succès, échecs par plafond et absence de chemin.

### E4d — impasse prédite et exploration

Graines 360–364, mêmes conditions et plafond E4c. Après une impasse
prédite, autoriser une recherche sur toutes les transitions encore
compatibles, en respectant les observations déjà faites. Exécuter
seulement le premier bouton puis recalculer. Comparer au transfert
E4c et à l'essai aléatoire d'un bouton encore inconnu sur la case.
Hypothèse : sur H2+H3 dans chacun des deux jeux, gagner au moins deux
points de réussite face au transfert et dépasser le hasard. Mesurer
le nombre de recours, les détours et les échecs au plafond. Aucun
accès aux transitions simulées avant d'agir.

### E4e — observation temporairement fausse

Graines 365–369, huit jeux complets mélangés, 56 couples réservés,
sons purs à bruit 0,1 ou H2+H3 seules à bruit 0,4. Remplacer la
première observation par une case voisine tirée hors de la vraie
case. Comparer à l'observation exacte sur les mêmes trajets. Le
simulateur reste seul détenteur de la position réelle et le succès
exige un arrêt sur le vrai but. Plafond de 12 commandes. Comme en
E4c, arrêt si aucun chemin prédit. Comparer la mise à jour immédiate,
deux observations compatibles avant transfert global (correction locale
immédiate) et la révocation de la dernière transition si la suivante
est incompatible avec les quatre effets possibles du bouton. Dans ce
cas ignorer aussi la transition qui signale le conflit. Hypothèses :
sur H2+H3, gagner au moins trois points de succès par révocation et
réduire de moitié la fréquence des trajets dont le graphe final
contient une erreur nouvelle face à l'immédiat. Mesurer les fausses
arrivées, les commandes perdues et les détours. Ne jamais partager
la mémoire entre trajets.

### E4f — relire la position en cas de surprise ou d'arrivée

Graines 370–374, protocole E4e. À chaque commande, probabilité de
15 % d'indiquer une case voisine. Comparer erreurs indépendantes et
erreur identique sur les deux premières lectures, troisième indépendante.
Préparer les tirages par numéro de commande et de lecture pour apparier
les politiques. Comparer immédiat, révocation E4e, deux relectures
systématiques et deux relectures seulement si la position diffère de
la prévision ou indique le but. Majorité des trois, première lecture
si toutes différentes. Les relectures ne déplacent pas le point.
Hypothèses sur H2+H3 en bruit indépendant : gagner au moins cinq points
face à l'immédiat, rester à deux points du systématique et économiser
au moins 25 % des lectures totales par trajet. Si l'erreur se répète,
anticiper la disparition du gain. Garder le plafond de 12 mouvements.

### E4g — espacer les observations corrélées

Graines 375–379, même navigation. Chaque commande ouvre une série
de sept instants à position fixe. Première lecture erronée avec
probabilité 0,15. À chaque instant suivant, conserver le rapport
précédent avec probabilité 0,65 ou 0,9 selon la condition, sinon
tirer une lecture indépendante de même loi. Vérification sélective
par majorité aux instants 0,1,2 ou 0,3,6. Comparer à l'immédiat et
à un arrêt anticipé si les deux premières lectures espacées concordent.
Compter séparément lectures et intervalles d'attente. Hypothèses sur
H2+H3 : gagner deux points en espaçant à persistance 0,65, gain
moindre à 0,9. L'arrêt anticipé doit conserver les mêmes décisions
et économiser au moins 15 % des lectures totales à 0,65.

### E4h — mouvements et attente sous plafond commun

Graines 380–384. Huit jeux complets, 56 couples réservés, H2+H3 au
bruit 0,4. Une commande et un intervalle attendu coûtent chacun une
unité. Plafonds 12 et 24. Comparer décision immédiate, contrôle des
arrivées seules, et contrôle des arrivées et surprises. Majorité aux
instants 0,3,6 avec arrêt anticipé, seulement si six unités restent.
Première erreur à 15 %, persistance 0,65. À chaque intervalle attendu,
probabilité 0 ou 0,1 de dérive vers une voisine. L'ancien rapport peut
persister après dérive. Hypothèses : à budget 12 sans dérive, contrôler
seulement les arrivées gagne deux points face aux surprises incluses.
À budget 24 sans dérive, les surprises incluses dépassent l'immédiat.
Avec dérive à budget 24, perte d'au moins cinq points pour cette
dernière politique. Mesurer aussi faux arrêts, lectures et coût total.

### E4i — arrivée inattendue et fraîcheur du rapport

Après E4h, graines 385–389, mêmes budgets et régimes. Comparer à
l'immédiat et au contrôle de toutes les arrivées une seule relecture
après un intervalle, seulement si le but est rapporté sans être prévu.
Retenir la dernière observation et ignorer la mise à jour du bouton
si les deux rapports divergent. Ablation avec trois intervalles.
Hypothèses : à budget 12 sans dérive, diminuer les faux arrêts
d'au moins 20 % relativement à l'immédiat en perdant moins d'un point
de succès. Avec dérive, rester à moins de deux points de l'immédiat
et dépasser le contrôle des arrivées de cinq points aux deux budgets.

### E4j — dérive à chaque commande

Graines 390–394. Reprendre E4i à bruit fort, budgets 12 et 24, avec
dérive de 10 % par intervalle attendu. Ajouter ou non une dérive de
10 % après chaque commande avant l'observation. Tirages de dérive en
mouvement indépendants et appariés par numéro de commande. Comparer
immédiat, relecture unique à toute arrivée ou seulement si imprévue,
délai identique d'une unité, dernier rapport retenu. Hypothèses aux
deux budgets : la dérive en mouvement fait perdre au moins trois points
à l'immédiat. Sous double dérive, la relecture ciblée gagne au moins
trois points face à toutes les arrivées et perd au plus deux points
face à l'immédiat. Compter aussi faux arrêts et unités consommées.

### E4k — obstacles invisibles sur une grille connue

Graines 395–399. Huit cartes par graine, dix cases bloquées tirées
hors des huit positions réservées, rejet des cartes non connexes.
56 couples réservés par carte. Aucun obstacle à l'entraînement.
Commandes exactes de un ou deux pas, position exacte, sans dérive,
12 commandes. Arrêt devant un obstacle même au premier des deux pas.
Comparer recalcul sans mémoire, correction locale, inférence de
la première case bloquée sur le trajet prédit et contrôle avec masque
fourni. Ne fournir le masque qu'au contrôle. Effacer la mémoire après
chaque trajet. Mesurer arrivée, optimalité, blocages et fausses cases
inférées. Hypothèses : gagner au moins 20 points sur le recalcul,
réduire de moitié les commandes bloquées face à la correction locale
et atteindre 95 % avec masque. Réserver des cartes structurées et
des observations imparfaites pour d'autres essais.

### E4l — distinguer une case et un passage bloqués

Graines 400–404. Huit cartes de chaque type par graine. Contrôle
E4k à dix cases et nouvelle famille à 16 passages orthogonaux fermés
dans les deux sens, tirés uniformément sous contrainte de connexité.
Tester la correction locale, l'inférence de case et la mémorisation
du seul passage bloqué dans les deux sens. Aucun type fourni à ces
trois méthodes. Limite de 12 commandes. Hypothèses : sur passages,
gagner au moins cinq points de réussite face à l'inférence de case
et réduire les blocages face au local. Sur cases, perdre au plus cinq
points face à l'inférence de case. Rapporter les faux blocages inférés.

### E4m — cartes mixtes et réouverture

Graines 405–409. Huit cartes par graine, cinq cases bloquées hors
départs et buts, six passages fermés et douze autres fermés soit
durablement soit pendant les deux premières commandes. Connexité
exigée même avant réouverture. Même plafond E4k de douze commandes
et positions et commandes exactes. Comparer mémoire permanente,
oubli après deux commandes supplémentaires, et vérification exacte
des seuls passages mémorisés adjacents avant chaque décision. Cette
dernière reçoit un signal local supplémentaire, mesurer son usage.
Hypothèses sur cartes dynamiques : gagner au moins deux points de
réussite et réduire de moitié les décisions sous-optimales après
réouverture face à la mémoire permanente. Sur cartes statiques,
tester si l'oubli augmente les blocages. Mesurer aussi les décisions
sous-optimales avec souvenir périmé et les temps de calcul.

### E4n — fausses réouvertures

Après E4m, graines 410–414. Même protocole mixte, rapport local inversé
avec probabilité 0,1. Comparer mémoire permanente, lecture unique et
deux confirmations positives successives au même instant (seconde
lecture seulement après réponse positive). Tirages indépendants indexés
par carte, trajet, commande, passage et lecture. Contrôle avec deuxième
lecture identique à la première. Hypothèses : en statique la double
confirmation indépendante récupère au moins la moitié des succès perdus
par la lecture unique face à la mémoire permanente. En dynamique elle
réduit le nombre moyen de commandes d'au moins 5 % face à la mémoire
permanente sans perdre plus d'un point de succès. Mesurer aussi les
fausses réouvertures et le coût des lectures.

### E1e — silhouettes manuscrites et mouvement simulé

En parallèle de la piste E4o, reprendre la perception. Graines 415–419.
Données d'E. Alpaydin et C. Kaynak (1998), Optical Recognition of
Handwritten Digits, UCI, [DOI](https://doi.org/10.24432/C50P49),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Copie
load_digits de scikit-learn, valeurs divisées par 16, translation dans
24×24 et bruit gaussien indépendant. Former nos propres partitions
dans cette copie du test UCI. Classes 0 à 7 pour apprendre et 8 et 9
pour évaluer. Aucun résultat comparable à la classification UCI.

Prédire le code futur à partir d'une image et d'une action parmi
quatre, déplacements de trois pixels. 250 mises à jour de 32 paires,
bruit 0,05. Comparer un code dense de 32 valeurs, un code spatial
appris par convolution et un code spatial à pixels fixes. Noyaux
locaux de prédiction 7×7 appris, aucune translation codée à la main
dans le réseau. Cible détachée, codes normalisés. 256 requêtes par
graine et niveau de bruit (0,05 et 0,20), huit candidats mélangés :
deux dessins différents de la même classe à chacune des quatre
positions. Mesurer dessin, direction et les deux, ablation de l'action
par permutation cyclique, dispersion, calcul et taille. Hypothèses :
à bruit faible le spatial appris dépasse 90 % et gagne dix points
sur le dense. À bruit fort il gagne cinq points sur les pixels fixes.
Réserver d'autres sources pour validation.

### E1f — deux images, direction masquée

Graines 420–424, mêmes partitions que E1e, nouveaux tirages. Reprendre
l'entraînement à une transition. À l'évaluation, fournir les deux
premières images, choisir l'opérateur qui prédit le mieux la deuxième
puis le réutiliser pour prédire la troisième. Comparer à une translation
exacte des pixels dans les quatre directions, au lecteur pixels E1e
et à l'action véritable. Contrôle négatif : changer de direction de
90 degrés au dernier instant sans indice. Bruits 0,05, 0,20 et 0,35.
Hypothèses en mouvement uniforme à bruit 0,20 : dépasser 90 % de succès
conjoint et gagner cinq points face à la translation exacte des pixels.
À bruit 0,35, tester une fusion à poids égaux du code observé et du code
prédit de la deuxième image pour gagner au moins deux points sur le
spatial seul. Pas de nouvelle population de scripteurs.

### E1g — contrôle classique après E1f

Comparaison exploratoire sur les mêmes séquences E1f. Lisser chaque
image avant la translation exacte avec le noyau fixe [1,2,1] produit
extérieur normalisé, avec ou sans soustraction du bruit de fond par
seuil fixe 0,15 suivi de ReLU. Aucun ajustement sur les scores.
Hypothèse : le lissage seul réduit de moitié l'écart de succès conjoint
avec le spatial appris à bruit 0,20. Comparer les coûts en évaluation.

### E1h — deux dessins et un fond structuré

Graines 425–429. Reprendre le spatial E1e sans réentraînement sur
les scènes composées. Deux dessins de la même classe réservée, dont
un immobile. Deux images observées et huit suites mélangées (lequel
des deux bouge, dans quelle direction). Bruits 0,05 et 0,20, fond
nul ou texture fixe, 256 séquences par condition. Comparer translation
globale E1f, conservation de la deuxième image et extrapolation locale.
Estimer la direction par le gain d'alignement positif sur les zones qui
changent. Prédire la prochaine différence en déplaçant la précédente.
Comparer opérateurs appris et translation exacte après lissage E1g.
Mesurer aussi l'erreur quadratique sur la variation réelle et sur
les pixels statiques. Hypothèses : en texture à 0,20, le spatial local
gagne 20 points sur la translation globale et dépasse 75 % de succès.
Le lissage local doit réduire de moitié l'erreur statique face au global.
Réserver les films naturels. Source et licence identiques à E1e.

### E1i — faut-il extrapoler ?

Graines 430–434. Pour chaque scène texturée, comparer un déplacement
et une immobilité complète avec le même bruit (0,20 ou 0,35).
Avant toute galerie, détecter le mouvement par corrélation des différences
entre pixels voisins. Sous bruit blanc indépendant de variance v dans
la différence, la somme de P produits a pour écart type v√P.
Estimer v par le carré de la médiane absolue divisée par 0,67449 avant
élévation au carré. Seuil fixé à 5 écarts types estimés. Hypothèse à
0,20 pour le spatial E1h, moins de 1 % de fausses alertes, rappel
supérieur à 90 % et baisse de 20 % de l'erreur latente moyenne équilibrée
face à l'extrapolation systématique. Comparer aussi copie et lissage.

### E1j — contraste local de déplacement

Graines 435–439, mêmes paires que dans le protocole E1i, générées à neuf.
Le signal est local et de signes opposés au départ et à l'arrivée.
Comparer E1i à la différence maximale absolue de deux sommes de blocs
3×3 adjacents, horizontalement ou verticalement. Diviser par √18 fois
l'écart type robuste E1i. Seuil fixe de 4,7 pour les 836 comparaisons
par scène, sans supposer leur indépendance. Hypothèse à 0,35, gagner
30 points de rappel et rester sous 1 % de fausses alertes. Vérifier
aussi si le rappel accru réduit l'erreur de prédiction.

### E1k — amortir la prédiction

Graines 440–444, paires E1j (256 par graine), bruits 0,05, 0,20 et
0,35, texture 0,6. Garder la décision de contraste. Comparer copie,
extrapolation entière, demi-amplitude et gain adaptatif. Estimer la
part de signal par 1 − variance robuste du bruit / énergie moyenne de
la différence brute, bornée entre 0 et 1. Multiplier par la racine
de la marge relative entre les deux meilleures directions E1h.
Ablations de chaque facteur. Hypothèse à 0,35, réduire l'erreur
quadratique latente spatiale équilibrée de 10 % face à E1j et battre
la copie et la demi-amplitude. À 0,05 conserver au moins 80 % du gain
de E1j face à la copie. Vérifier la dispersion et le témoin lissé.

### E1l — localiser l'amortissement

Graines 445–449, même protocole. Estimer la part de signal sur fenêtres
5×5 avant translation du changement latent. Comparer au gain global
E1k, au masque local seul et à une moyenne locale fixe 3×3 appliquée
au changement. Hypothèse à 0,20, le masque seul réduit d'au moins
10 % l'erreur spatiale équilibrée face à la demi-amplitude et bat
le gain global. Contrôler le coût et les erreurs sur scènes immobiles.

### E1m — transfert à une vitesse inconnue

Graines 450–454, mêmes paires, bruit 0,20 et déplacements de 1, 2
ou 3 pixels. Apprentissage spatial inchangé à 3 pixels. Tester le masque
E1l avec opérateurs appris, quatre translations fixes de 3 pixels ou
douze translations exactes (quatre directions pour chaque pas). Garder
le même encodeur et la même détection E1j. Hypothèse aux pas 1 et 2
réunis, la recherche sur douze translations diminue d'au moins 5 %
l'erreur équilibrée face aux quatre translations fixes et bat la copie.
Mesurer le coût, le rappel et le transfert au pas 3. Le pas réel
n'est communiqué qu'au simulateur.

### E1v — premier transfert à deux vidéos filmées

Priorité au test réel demandé, E1n reste ouvert. Source scikit-video
1.1.11, [documentation des vidéos de test](https://www.scikit-video.org/stable/datasets.html),
[distribution](https://pypi.org/project/scikit-video/1.1.11/).
Projet logiciel BSD-3-Clause, licence individuelle des séquences
non établie. Usage local de benchmark prévu par la documentation,
aucune redistribution des images ni des vidéos. Bikes et Carphone
pristine, toutes les images grises réduites à hauteur 24, largeur paire
proportionnelle, ordre natif. Aucun bruit ajouté, aucune coupe retirée.
Entraîner E1e uniquement sur chiffres, graines 455–459. Deux observations
pour prédire le code de l'image suivante à pas 1 (principal) ou 3.
Comparer copie, extrapolation linéaire, masque E1m à opérateurs appris
et banque E1m. Hypothèse de transfert si la banque réduit l'erreur
quadratique latente moyenne d'au moins 5 % face à la copie sur chacun
des films au pas 1. Tester aussi un gain scalaire causal par moindres
carrés borné à [0,1] appliqué au changement proposé par la banque.
Réinitialiser par film et pas, n'utiliser que les cibles déjà observées.
Hypothèse secondaire, battre la banque et la copie sur les deux films.
Mesurer aussi la dispersion, les gains par triplet et le temps CPU.

### E1v-b — contrôles exploratoires après lecture de E1v

Sur les mêmes films, graines 460–464, ajouter deux facteurs fixes
0,1 et 0,5 inspirés des gains moyens observés. Tester aussi le réglage
causal de la différence sans translation. Le réglage causal de la
banque bat-il chaque facteur fixe et le réglage sans translation au
pas 1 sur les deux vidéos ? Données déjà vues, diagnostic uniquement.

### E1v-c — combiner deux prévisions sans regarder la suite

Reprendre E1v à l'identique pour le décodage, les pas 1 et 3, le
spatial E1e entraîné sur chiffres seulement, graines 465–469. Référence
sur Bikes et Carphone, puis deux séquences réservées au test de cette
règle sans ajuster ses paramètres sur les résultats. Fichiers de test
[OpenCV 4.x](https://github.com/opencv/opencv/blob/4.x/samples/data/vtest.avi)
et [ImageIO](https://github.com/imageio/imageio-binaries/blob/master/images/cockatoo.mp4),
[documentation](https://imageio.readthedocs.io/en/v2.37.3/user_guide/standardimages.html).
Versions identifiées par SHA-256 dans le rapport. Licence propre à chaque
vidéo non confirmée. Benchmark local uniquement, aucun média redistribué.

Deux propositions de changement du code courant, banque E1m et
différence temporelle directe. Minimiser la somme des résidus carrés
sur les prévisions dont la cible est déjà observée, avec une pénalité
quadratique de 1 % de la trace de la matrice de Gram, coefficients dans
[0,1] indépendamment. Départ nul par film et pas. Témoins copie, gains
causaux individuels E1v-b et moyenne des deux prédictions ajustées.
Hypothèse principale au pas 1, le mélange réduit l'erreur quadratique
latente face à la copie sur chacun des deux nouveaux films sans dépasser
de plus de 1 % le meilleur témoin individuel ajusté sur chacun.
Comparer les ratios par graine et le temps CPU. Pas 3 secondaire.

### E1v-d — mémoire et changements de plan

Graines 470–474, pas 1, même entraînement et sources E1v-c. Deux vidéos
réservées [tree](https://github.com/opencv/opencv/blob/4.x/samples/data/tree.avi)
et [david](https://github.com/opencv/opencv_extra/blob/4.x/testdata/cv/tracking/david/data/david.webm)
des tests OpenCV 4.x. SHA-256 dans le rapport. Licence individuelle non
confirmée, benchmark local uniquement, aucun média redistribué.

Restreindre la largeur à 32 par interpolation bilinéaire après E1v.
Comparer l'historique complet à une demi-vie de 8 prévisions et à une
réinitialisation si la différence absolue moyenne entre deux images
dépasse 0,15 et six fois celle du changement précédent. Ignorer pour
l'ajustement les triplets qui traversent cette rupture détectée.
Mesurer séparément les films intacts et les raccords artificiels.
Pour chaque paire ordonnée des quatre anciens films entre eux, puis
des deux réservés entre eux, joindre les 64 dernières images du premier
aux 48 premières du second. Aucune position de coupe fournie au modèle.
Erreur latente sur les 12 premières prédictions après avoir vu la
première image du nouveau plan, puis les 35 suivantes. Exclure la
prédiction de la coupe elle-même. Hypothèse pour chaque variante,
réduire de 5 % l'erreur précoce moyenne des deux raccords réservés
face à la mémoire complète et limiter à 1 % la dégradation sur chaque
nouveau film intact. Comparer aussi la copie et le coût CPU.

### E1v-e — isoler l'effet du premier instant

Après E1v-d, mêmes données déjà vues, graines 475–479. Diagnostic
exploratoire. Comparer à la remise à zéro une copie ponctuelle à la
détection (aucun changement de mémoire) puis la même copie en écartant
aussi les deux triplets contaminés des sommes sans effacer le passé.
Mesurer séparément la première prévision, les onze suivantes et les
35 dernières. Hypothèse, la copie ponctuelle récupère au moins 80 %
de la baisse absolue d'erreur précoce moyenne de la remise à zéro sur
les deux raccords tree/david. Examiner les effets tardifs et films intacts.

### E1v-f — conserver une mémoire de secours

Graines 480–484, protocole E1v-d. Reprendre les 14 raccords, ajouter
deux films réservés OpenCV 4.x
[dudek](https://github.com/opencv/opencv_extra/blob/4.x/testdata/cv/tracking/dudek/data/dudek.webm)
et [faceocc2](https://github.com/opencv/opencv_extra/blob/4.x/testdata/cv/tracking/faceocc2/data/faceocc2.webm).
Licence individuelle non confirmée, test local, aucune redistribution.
Cinq blocs non chevauchants de 112 images par film, à partir de
0, 112, 224, 336, 448. Joindre 64 images du premier et les 48 dernières
du bloc correspondant de l'autre dans les deux sens. Tester aussi les
deux vidéos intactes et sous-échantillonnées par quatre, sans montage
ajouté. Inspection par échantillonnage, absence de coupe présumée.
Sur Bikes, repères manuels par mosaïque et vérification des différences
d'images, indices de début de plan 30, 76, 137, 187, 242 (base zéro).
Évaluer la détection exacte et les prévisions suivantes disponibles.

Mémoire longue E1v-e skip et courte reset, avec copie à la détection.
Combiner par régression scalaire bornée sur les seules erreurs déjà
observées depuis la dernière alerte. Priorité égale en l'absence
d'information. Comparer à la moyenne fixe, la copie ponctuelle et
l'historique complet. Hypothèse sur les dix nouveaux raccords, diminuer
d'au moins 2 % l'erreur moyenne des 12 premières prévisions face au
reset et battre la moyenne fixe. Examiner les 35 suivantes et limiter
la régression face au reset à 1 % sur chaque film sous-échantillonné.

### E1v-g — diagnostic du démarrage

Après E1v-f, graines 485–489, données identiques déjà examinées.
Comparer le mélange initial égal à une priorité courte quand les
propositions n'ont pas encore divergé. Ajouter une variante qui
pénalise le carré du poids long par 25 % de la somme des erreurs
quadratiques courtes échues dans le plan. Hypothèse exploratoire,
le démarrage court ramène l'excès d'erreur des dix nouveaux raccords
sous 1 % face à reset tout en conservant au moins 5 % de gain sur les
14 anciens. Isoler la deuxième prévision, première divergence possible.

### E1v-h — détecter une coupe malgré le mouvement précédent

Jeu de diagnostic Bikes déjà vu et test réservé sur les images
1199 à 1679 incluses de goldeneye.mp4 du
[dépôt de tests PySceneDetect](https://github.com/Breakthrough/PySceneDetect/tree/resources/tests/resources).
Vérification visuelle par mosaïques de chaque image, indices de début
de plan 1226, 1260, 1281, 1334, 1365 et 1590 (base 0). Les cinq
premiers sont également dans les [tests](https://github.com/Breakthrough/PySceneDetect/blob/main/tests/test_detectors.py)
de détection rapide. Testvideo.mp4 du même dépôt, fondus et transitions
progressives, compter les alertes sans assimiler les fondus à des
coupes franches annotées. Licence individuelle non confirmée, mesures
locales uniquement, empreintes SHA-256 dans le rapport. Contrôles de
mouvement E1v-f aux pas 1 et 4. Même décodage 32×24.

Pour la différence moyenne absolue d, médiane m des 9 différences
précédentes et médiane des écarts absolus à m (MAD). Au démarrage,
répéter la première valeur disponible. Comparer E1v-d, remplacement
du seul précédent par m, seuil absolu 0,08 seul, puis règle complète
d > max(0,08, 3m + 3 MAD). Pas de latence supplémentaire.
Hypothèse, au moins 5/6 coupes exactes sur le nouvel extrait avec au
plus une fausse alerte, aucune alerte sur les deux contrôles aux deux
cadences. Vérifier si la remise à zéro E1v-d pilotée par la nouvelle
règle réduit l'erreur quadratique latente de 2 % sur les 12 prévisions
suivant les coupes, comparée au détecteur historique. Cinq graines
490–494 pour la prédiction, détection déterministe sans poids appris.

### E1v-i — changement réparti dans l'image

Diagnostic après E1v-h, graines 495–499. Même source, ajouter l'extrait
850–1199 exclusif du même montage, annoté visuellement avant calcul.
Débuts de plan 876, 1019, 1055, 1099, 1174, 1176. Deux coupes très
rapprochées, tronquer les fenêtres de prévision avant la coupe suivante.
Ne pas assimiler cet extrait à un nouveau film indépendant.
Diviser en 12 blocs de 8×8. Compter les blocs dont la différence
moyenne absolue dépasse 0,06. Si d dépasse 0,08, accepter avec au moins
8 blocs, ou avec au moins 5 si le critère robuste E1v-h passe.
Comparer au seul seuil de 8 blocs. Hypothèse exploratoire, récupérer
la coupe 76 de Bikes, au moins 5/6 sur chaque extrait, au plus une
alerte supplémentaire par extrait et moins de 3 sur les deux vidéos
sous-échantillonnées réunies. Contrôler le coût et la prédiction.

### E1v-j — contrôle de ressemblance sans apprentissage

Même corpus déjà vu, diagnostic uniquement. Reprendre les candidats
hybrides E1v-i et calculer la corrélation centrée entre les images
entières. Comparer à la meilleure corrélation avec décalages de ±2
pixels sur les deux axes, zone centrale commune 20×28. Conserver la
coupe si la corrélation est inférieure à 0,5. Si les deux zones sont
uniformes, corrélation indéfinie remplacée par zéro. Hypothèse, au
moins 16/17 coupes, au plus une alerte en trop sur les extraits annotés
et moins de trois alertes au pas 4. Mesurer le coût sur un fil et
la détection seule sans entraînement ni réajustement des seuils.

## E6 — apprentissage continu autosupervisé, 16 décembre 2026

### E6a — prédire avant d'apprendre

Graines 500–504. Encodeur E1e gelé après entraînement sur chiffres.
Vidéos E1v-c à E1v-f, mêmes sources, licences et précautions, aucune
redistribution. Ordre cyclique vtest, cockatoo, tree, david, dudek,
faceocc2. Gris 32×24, 224 premières images par film. Les 120 premières
servent à l'apprentissage en ligne. Prévoir le changement du code
suivant à chaque position avec une convolution linéaire 3×3 sur la
dernière différence et un poids pour la banque E1m. Régression ridge
par sommes cumulées des produits, pénalité 0,001 fois la trace,
sans étiquettes, mise à jour seulement après mesure. Comparer à copie,
E1v-c (deux coefficients déjà adaptatifs), noyau seul et poids
figés après 16 transitions. Erreur quadratique sur les 102 prévisions
suivantes. Hypothèse, gagner au moins 5 % en moyenne des ratios par
film face à E1v-c et battre le gel sur au moins quatre films sur six.
Mesurer temps CPU, état persistant et dispersion des codes.

### E6b — retour à un film après apprentissage du suivant

Chaque film A est apparié au suivant B, le dernier au premier. Évaluer
sans adaptation les images 128 à 223 (base zéro) de A et B. Comparer
les états après A seul, B seul et A puis B avec maintien des sommes.
Aucun triplet ne traverse les séparations. Hypothèse, limiter à 2 %
la hausse moyenne d'erreur sur A par rapport à A seul et sur B par
rapport à B seul. Mesurer aussi la copie. Les fenêtres sont disjointes
dans cette expérience, les films ont déjà servi aux études précédentes.

Amendement avant la première mesure E6. Le décodeur ne livre que 68
images pour tree.avi malgré les 444 annoncées par le conteneur. Arrêt
avant entraînement. Remplacer tree par Bikes (E1v, 250 images), sans
retirer les coupes, conserver l'ordre et toutes les fenêtres.

### E6c — deux mémoires accessibles sans identifiant de film

Diagnostic après E6b, mêmes six vidéos déjà vues, graines 505–509.
Conserver les dix coefficients et la matrice de Gram de chaque film
A et B. Pour chaque prédiction réservée, calculer une matrice de Gram
des entrées seules depuis le début de l'extrait. Choisir la mémoire
dont la matrice est la plus proche en distance de Frobenius après
normalisation par la trace. Égalité en faveur du premier emplacement.
Ne fournir ni nom, ni résultat futur, ni étiquette de contexte.
Comparer au mélange brut, au mélange de statistiques normalisées par
trace, à la moyenne des deux prédictions et au modèle du film connu.
Hypothèse, ramener à moins de 2 % le surcroît d'erreur sur A et B et
faire mieux que le mélange brut sur les deux groupes. Conserver les
94 prédictions, même les premières. Mesurer aussi la fréquence de
sélection de la mémoire d'origine et le coût mémoire.

### E6d — six mémoires en concurrence

Même sélection sans ajustement, mêmes fenêtres, graines 510–514.
Placer les six films dans une seule banque. Hypothèse exploratoire,
retrouver la bonne origine sur au moins 75 % des prédictions et rester
sous 2 % d'erreur excédentaire moyenne face au modèle associé au film.
Comparer au mélange brut des six et à la moyenne des coefficients.
Les films ont déjà servi, aucune affirmation de transfert indépendant.

### E6e — deux mémoires dans un flux continu

Graines 515–519. Mêmes six vidéos, sources et encodeur E6a, apprentissage
en ligne sans nom ni frontière fournie. Deux ordres (E6a et son inverse),
deux tours dans chaque ordre. Images 0–95 au premier, 128–223 au retour.
Concaténation sans remise à zéro imposée. Détecteur causal E1v-j fixé.
Copier à l'alerte et ignorer pour l'apprentissage les triplets traversant
une alerte, dans toutes les variantes. Le premier changement vers un
nouveau plan reste imprévisible et compte dans le score global.

Comparer copie, une mémoire cumulative, une mémoire réinitialisée à
l'alerte, une mémoire de demi-vie 32 mises à jour et deux mémoires.
Pour cette dernière, comparer la matrice de Gram courante aux matrices
stockées, divisées par leur trace, par distance de Frobenius. Créer
le second état si la distance dépasse 0,20 après huit mises à jour,
puis mettre à jour le plus proche. Aucun remplacement. Écarter les
entrées d'énergie nulle de l'allocation. Prédire avant de mettre à jour.

Critère principal, baisse de 3 % de l'erreur quadratique latente face
à une mémoire cumulative sur les 94 triplets internes de chaque retour
et gain sur quatre films sur six. Calculer le ratio par film et ordre,
puis moyenner à poids égal. Contrôler le coût CPU, les changements
de mémoire, les détections, le début du retour et l'ensemble du flux.
Les limites connues des blocs servent uniquement au calcul des scores.

### E6f — deux rythmes et choix par erreur observée

Diagnostic sur les mêmes flux, graines 520–524. La sélection instantanée
E6e change souvent d'état. Comparer à un état remis à zéro à l'alerte
et un second à demi-vie 32 conservé. Lors d'une alerte copier et oublier
le bilan des deux prévisions. Sur les triplets valides, mettre à jour
les deux états et suivre leurs erreurs quadratiques à demi-vie 8.
Avant la cible suivante, pondérer les deux prédictions par l'inverse
de leurs erreurs cumulées (moitié chacune au départ). Comparer au choix
du meilleur passé et à la moyenne fixe, même budget de deux états.
Hypothèse sur les retours, gagner 1 % face à la remise à zéro et battre
la moyenne fixe. Examiner aussi les douze premiers triplets et le coût.

### E6g — transfert à réglages gelés, 16 décembre 2026

Graines 525–529. Reprendre E6f sur cinq vidéos jamais utilisées jusque-là,
dans les deux ordres, sans ajustement des hyperparamètres. Trois scènes
de gyropode issues des [tests torchvision](https://github.com/pytorch/vision/tree/main/test/assets/videos),
[exemple basketball](https://github.com/pytorch/vision/tree/main/gallery/assets)
et [extrait NASA de torchaudio](https://github.com/pytorch/audio/tree/main/test/torchaudio_unittest/assets).
Empreintes et versions dans le rapport. Licence de chaque extrait non
établie, évaluation locale uniquement, sans redistribution des médias.
Même découpage, scores et critères E6f (−1 % face au reset au retour,
battre la moyenne fixe). Rejouer aussi sans détecteur, toutes alertes
désactivées. Isoler le coût des prédicteurs et des alertes.

## E7 — couplage audiovisuel sur vidéos sonores

### E7a — le son passé aide-t-il à prévoir le code visuel suivant ?

Graines 530–534. Quatre sources sonores E6g, exclure basketball muet.
Premier flux vidéo et premier flux audio, 224 images à cadence native
par clip. Utiliser uniquement les échantillons mono décodés précédant
strictement la date de présentation de l'image courante. Variation
relative de l'amplitude RMS entre les 40 dernières ms et les 160 ms
précédentes, comprise entre −1 et 1. Multiplier la différence centrale
et le changement proposé par la banque E1m par cette variation. Ajouter
ces deux entrées à E6a, apprentissage en ligne à 12 coefficients.
Comparer au prédicteur visuel à 10 coefficients et aux mêmes 12 avec
son retardé d'une seconde, sans bouclage. Démarrer les trois après
1,2 seconde de contexte, écarter 16 prévisions de chauffe par film.
Aucune frontière interne fournie. Critère exploratoire, diminuer de
1 % l'erreur quadratique latente face à chacune des deux références,
et battre chacune sur au moins trois films. Même poids par film.
Les films sont ceux d'E6g, résultats visuels non utilisés pour le choix
de la règle. Pas de reconnaissance de parole ni de sémantique audio.

### E7b — vérifier la concentration du gain

Après E7a, graines 535–539. Garder les modèles entraînés en ligne
sur le préfixe 0–223 et geler les coefficients pour les images 224–299
des quatre mêmes sources. Exclure les triplets traversant la séparation.
Conserver le son causal continu, y compris les échantillons antérieurs
à la séparation nécessaires au retard d'une seconde. Comparer à la
copie, à l'image seule et au son retardé. Sur le préfixe E7a, mesurer
aussi l'effet de retirer du score la seule prévision où l'audio réduit
le plus l'erreur absolue quadratique par rapport à la vision. Diagnostic
de sensibilité a posteriori, aucune modification de l'apprentissage.
Hypothèse exploratoire, le gain sur NASA atteint 1 % face aux trois
témoins sur la fin du clip. Aucune revendication de transfert indépendant.

### E7c — intégrer les deux mémoires

Diagnostic sur les préfixes E7a déjà examinés, graines 540–544.
Même son, retard, fenêtre et chauffe. Activer les deux mémoires
E6f et le détecteur E1v-j, puis désactiver les alertes comme contrôle.
Prévision pondérée par erreur passée. Tester si l'avantage du son sur
NASA tombe sous 1 % après filtrage de la coupe observée avant la cible
203. Conserver les résultats des quatre films et les indices d'alerte.

### E7d — contrôle manuel de la coupe NASA

Après le constat d'absence d'alerte E7c, rejouer uniquement NASA avec
les mêmes graines et injecter une alerte à l'image 202 (base zéro),
observée après inspection. Hypothèse, le gain moyen du son passe sous
1 %. Ce contrôle utilise une annotation manuelle, exclure de toute
revendication de performance autonome.

### E7e — prédiction après un impact réel sur une autre vidéo

Sources du 16 décembre 2026. A. Owens, P. Isola, J. McDermott,
A. Torralba, E. H. Adelson et W. T. Freeman, *Visually Indicated
Sounds*, [arXiv:1512.08512](https://arxiv.org/abs/1512.08512).
[Greatest Hits](https://andrewowens.com/vis/), [exemples](https://andrewowens.com/vis/hits.html),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
hit_times.json est une extraction des annotations *_times.txt de
[vis-data.zip](https://web.eecs.umich.edu/~ahowens/vis/vis-data.zip).
Seuls les temps marqués hit entre 2 s incluses et 39,8 s exclues
sont gardés. Premiers exemples débruités des rubriques carpet, ceramic,
glass, metal, plastic et wood. Les matériaux changent dans chaque clip.
Aucun média inclus. Pas de reproduction de l'algorithme de l'article.

Graines 545–549. 1 200 images par film, gris 32×24. Extraire les
entrées E6a, le volume E7a et trois variations d'énergie spectrale
(0–500, 500–2 000, 2 000–8 000 Hz, fenêtres de Hann de 20 ms,
40 dernières ms contre 160 précédentes). Moduler le changement central
et la banque comme en E7a. Comparer à l'image seule, la copie et aux
deux sons retardés de 1 s. À chaque tour, apprendre par ridge E6a sur
les cinq autres vidéos entières après 1,2 s de contexte puis geler
les coefficients sur la sixième. Les annotations ne servent qu'au score.
Mesurer les trois prévisions à partir de la première image à ou après
chaque impact, puis toutes les prévisions. Moyenne des erreurs par film
avant calcul des ratios, même poids par film. Hypothèse, diminuer de
2 % l'erreur latente après impact face au visuel et au son multibande
retardé, avec gain sur au moins quatre films face aux deux. Contrôler
le volume seul et la proportion d'événements améliorés.

### E7f — distinguer un impact récent d'un intervalle

Diagnostic supervisé après E7e, sur les mêmes clips. Les annotations
servent cette fois à entraîner un classifieur linéaire et à l'évaluer
sur la sixième vidéo exclue. Comparer les 100 ms suivant chaque impact
aux 100 ms autour du milieu de deux impacts consécutifs (aucun autre
impact retenu dans cette fenêtre, un frottement reste possible).
Prendre les trois dernières observations disponibles à la fin de chaque
fenêtre. Moyenne et maximum de la différence absolue entre images
(moyenne spatiale et 95e centile) et des variations spectrales E7e.
Régression linéaire ridge (pénalité 0,1 sur la perte moyenne), centrage
et standardisation calculés sur l'entraînement seul. Aire sous la courbe
ROC par film avec demi-crédit aux égalités. Hypothèse, AUC moyenne
supérieure à 0,75 en fusion et au moins 0,05 au-dessus de la vision et
de la fusion avec son retardé. Comparer aussi au son seul. Mesure
déterministe sans graine. Ce test localise des événements dans des
fenêtres proposées, sans prédire les impacts futurs.

### E7g — détecter sans fenêtres proposées au test

Sur les mêmes films, même apprentissage supervisé E7f hors film testé.
Appliquer le score à chaque image, seuil fixé à 0,25 (la régression
centrée code approximativement les deux groupes par ±0,5), délai
réfractaire de 200 ms, sans recherche de maximum futur. Évaluer les
alertes entre 2 et 39,95 s. Apparier chaque alerte à un seul hit
antérieur de 150 ms au plus. Toute autre alerte est comptée comme
non appariée, y compris les contacts sans étiquette hit. Hypothèse
exploratoire, F1 moyen par vidéo du son seul supérieur à 0,70 et
supérieur de 0,10 au visuel. Mesurer aussi la fusion et son retard.

Diagnostic E7g ajouté après mesure. other_times.json reprend les
annotations scratch et None entre 1,85 et 39,95 s de la même archive
Greatest Hits, attribution et licence E7e. Pour chaque alerte non
appariée, relever la plus récente de ces annotations dans les 150 ms
précédentes, sans modifier l'apprentissage ni le score.

### E7h — discriminer les frottements, seuil fixé hors test

Même source et licence CC BY 4.0 que E7e. contact_times.json extrait
les temps des trois types entre 1,85 et 39,95 s. Entraînement sur
les six films E7e, validation sur le deuxième exemple de carpet, glass,
plastic et test sur le troisième des six rubriques E7e. Ne pas réentraîner
sur la validation. Même période que E7g, tronquée si le clip finit plus
tôt. Ne garder que les frappes à partir de 2 s avec 150 ms disponibles.
Ajuster sur les frappes et intervalles E7f, puis ajouter les frottements
comme négatifs. Comparer les six indices sonores E7f à une extension
par le profil énergétique des 100 dernières ms, normalisé à RMS égal
(dix tranches de 10 ms), puis avec les quatre indices visuels E7f.
Le niveau absolu n'entre pas dans la régression.

Seuil historique 0,25 et seuil par modèle qui maximise le F1 moyen
sur validation entre 0 et 0,50 par pas de 0,025 (plus haut si égalité).
Même appariement causal et période réfractaire E7g. Hypothèse,
le profil enrichi gagne 0,05 en F1 moyen face à E7f sonore recalibré
et réduit de 25 % les alertes sur frottements, avec rappel global
d'au moins 75 %. Mesurer aussi l'AUC frappe contre frottement à 100 ms
sur les vidéos contenant les deux classes. Déterministe, pas de graines.

### E7i — confirmation des alertes avant émission

Après E7h, conserver les six films d'entraînement et les trois de
validation. Quatre nouveaux tests, premiers exemples gravel, dirt,
paper, rock de Greatest Hits. Même source, licence et extraction que
contact_times.json, annotations dans confirmation_times.json.
Geler les seuils E7h pour les témoins. Candidats au-dessus du seuil du
détecteur initial, émission seulement si le score du profil au même
instant atteint le seuil de confirmation. Délai réfractaire E7g
appliqué après confirmation. Aucune attente supplémentaire. Choisir
le deuxième seuil sur validation seule par pas de 0,025 entre 0 et
0,50, ou aucun filtre. Maximiser le F1 moyen sous rappel global de
75 % au moins, sinon prendre le meilleur rappel. À égalité garder le
filtre le moins strict. Objectif sur les nouveaux films, gagner 0,03
de F1 moyen face au témoin initial, réduire les alertes sur frottement
de 25 % et conserver 75 % de rappel. Rapporter aussi la variante
entraînée avec frottements et la décision sur profil seul.


### E7j — confirmation audiovisuelle à attente bornée

Protocole fixé avant toute nouvelle mesure, base PR 41 fusionnée
`ddca88bf43520aecfccc8ac0799f24cdd3a8c05d`. Reprendre les six
enregistrements d'entraînement et trois de validation E7h/E7i. Le
premier détecteur garde son seuil 0,20. À sa première activation,
ouvrir une candidature; la confirmer à la première observation
dont le score de profil (son seul) ou de fusion E7h (profil et quatre
indices visuels) atteint le seuil. Expirer au-delà de 0, 50 ou 100 ms
sur la chronologie décodée, sans rétrodater l'alerte. Une candidature
expirée peut être remplacée. Délai réfractaire de 200 ms à partir
de l'émission, appariement à 150 ms après une frappe comme E7i.
Aucun accès aux annotations pendant la détection. Le 95e centile
visuel est un indice de changement local, pas une localisation spatiale
ni une preuve de contact.

Pour chaque modalité de confirmation, sélectionner sur validation
seule parmi les seuils 0 à 0,50 par pas de 0,025 et les délais
indiqués; maximiser F1 moyen sous rappel global >= 75 %, sinon
maximiser le rappel. Égalités: délai puis seuil les plus faibles.
Comparer à la confirmation à délai nul recalibrée, à E7i fixé
(0,20 et délai nul) et au détecteur initial (0,20). Mesurer
F1 moyen par film, précision et rappel agrégés, alertes sur frottement,
délai médian depuis l'annotation, attente médiane et maximale depuis
la candidature, coût CPU et empreintes des sources. Hypothèse: la
confirmation bornée gagne 0,03 de F1 face au détecteur initial,
réduit les alertes sur frottement de 25 %, conserve 75 % de rappel,
et améliore le F1 de 0,02 face à sa version instantanée. Pour
attribuer un gain à la vision, la fusion doit battre le profil sonore
borné de 0,02 de F1 sans réduire le rappel sous 75 %. Classification
supervisée déterministe, pas de graines; ne pas confondre avec
l'apprentissage prédictif JEPA.

Le premier diagnostic réutilise les quatre films E7i déjà examinés:
aucune validation indépendante. Pour une validation ultérieure, fournir
un JSON de nouvelles annotations, mêmes champs hit, scratch, None,
provenance et licence E7e, et des enregistrements distincts de tous les
lots E7h/E7i. Vérifier également l'absence de doublons de contenu,
pas uniquement les identifiants. Ne pas retoucher les réglages sur ces
films. Si la fusion semble aider, contrôler son apport par décalage
temporel du visuel et par un véritable détecteur spatial local.


### E7k — transfert à paramètres gelés sur de nouveaux enregistrements

Base PR 42, 870d1ff006a75a956e68aa3764b8680397847d57.
Reprendre exactement les six films d'entraînement et les seuils
E7j (aucune recalibration, aucun nouveau réglage). Réserver jusqu'à
six nouveaux exemples Greatest Hits: intersection des MP4 débruités
publiés sur https://andrewowens.com/vis/hits.html et des annotations
originales redistribuées sous CC BY 4.0 dans
https://huggingface.co/datasets/junhob/v2a-onset-audit (archive
greatest_hits_annotations.tar, révision c4b4208). Exclure tous les
identifiants E7h/i/j, trier par SHA-256 de JEPA-NOVA-E7k: suivi de
l'identifiant, prendre les six premiers; minimum trois. Aucun choix
selon les performances. Vérifier les labels avant mesure, échouer
si absents ou ambigus; contrôler les SHA-256 des fichiers
d'entraînement et l'absence de doublons exacts des fichiers de test.
Cela ne détecte pas les versions réencodées du même contenu.
Attribution Owens, Isola, McDermott, Torralba, Adelson, Freeman
(Visually Indicated Sounds, CVPR 2016, arXiv:1512.08512).
Pas de redistribution des médias. Seuils et métrique E7j inchangés.
Critères E7j inchangés, rapport par film et dispersion F1, latence
et coût. Contrôle du transfert à de nouveaux enregistrements
du même corpus, pas à une nouvelle collection. Aucun entraînement
aléatoire; modèle déterministe. Une future étude E7l isolera
la localisation visuelle et le visuel désynchronisé.


### E7l — compenser la translation globale et tester la synchronie

Base PR 43, cbf0ba13f37696fcb1ad0f1649eb1cb236e908fa.
Diagnostic sur six films E7k déjà évalués, mêmes six films
d'entraînement, empreintes vérifiées. Aucune validation indépendante.
Conserver le détecteur initial, le profil sonore et la fusion E7k.
Comparer deux nouveaux descripteurs de quatre indices visuels, même
dimension que la fusion initiale: maximum des moyennes de différence
absolue de 35 blocs 4x4 et fraction de l'énergie du bloc maximal,
puis moyenne et maximum des trois derniers instants. Support
central commun 20x28 dans les images 24x32. Variante brute et variante
compensée: choisir la translation du plan précédent sur ±2 pixels
par axe minimisant la moyenne de la différence absolue tronquée à 0,1
plus 0,001 par pixel de déplacement Manhattan, égalités en faveur
du déplacement nul ou plus petit. Même zone et mêmes descripteurs.
Un indice de concentration n'est pas une localisation annotée.
Ne pas confondre mouvement de caméra, mouvement global d'objet ou
changements de lumière; aucune segmentation ni rotation compensée.

Pour chaque fusion, contrôle à coefficients identiques: retarder
uniquement les quatre indices visuels du test de 1 s, sans bouclage,
avec préfixe disponible. Son et détecteur initial inchangés.
Entraînement supervisé ridge E7h sur les six films historiques,
seuil 0,20 et attente 50 ms pour toutes les confirmations, pas de
calibrage. Comparer F1 moyen par film et dispersion, rappel/précision
agrégés, AUC frappe/frottement, latences et coût CPU de l'extraction
visuelle. Hypothèse exploratoire: compensation gagne 0,02 de F1
face aux blocs bruts et à la fusion historique, et 0,02 face au
profil audio avec rappel >= 75 %. Pour un bénéfice temporel,
F1 synchronisé supérieur d'au moins 0,02 au contrôle retardé.
Contrôles unitaires synthétiques: translation pure, changement local,
changement local avec translation, préfixes, concentration et causalité.
Aucune revendication de localisation physique ni de JEPA entraîné.
Si succès, réserver de nouveaux films pour validation; sinon isoler
les causes par ablation sans régler sur E7k.


### E7m — correction visuelle résiduelle bornée

Base PR 44, 674b06437a65dd5062f644f0c3d7c38808a17bb5.
Conserver le détecteur initial et les 16 coefficients audio du profil
E7j. Ajuster quatre coefficients visuels (blocs bruts E7l) par ridge
0,1 sur les erreurs audio hors film: sur chacun des six films
d'entraînement, calculer le score du profil entraîné sur les cinq
autres, cible résiduelle = étiquette moins proportion positive des
cinq autres moins score audio. Concaténer ces résidus, standardiser
les quatre indices sur les six films seuls et apprendre sans
intercept. Le profil utilisé ensuite est réajusté sur les six films
comme E7j; la correction visuelle ne modifie pas ses coefficients.
Score final = audio + clip(correction, -c, c). c=0 reproduit
exactement le profil audio. Cette règle n'est pas une probabilité
calibrée ni une estimation individuelle de fiabilité.

Choisir c parmi 0, 0,05, 0,10 et 0,20 sur les trois films de
validation E7h. Autoriser une correction uniquement si F1 moyen
gagne au moins 0,01 et rappel global perd au plus 0,02 face à c=0;
maximiser F1, égalité au plus petit c. Sinon c=0. Seuil 0,20
et attente 50 ms pour toutes les confirmations, témoin initial
sans attente. Comparer profil seul, fusion directe par blocs E7l,
correction sélectionnée, correction fixe 0,10 (diagnostic) et
leurs variantes visuelles retardées d'une seconde avec poids et
borne identiques. Critère principal sur test indépendant: F1 de
la correction sélectionnée supérieur de 0,02 au profil seul,
rappel >= 75 % et perte <= 0,02 face au profil. Critère de synchronie:
gain de 0,02 face au retard. Si c=0, hypothèse de gain rejetée,
mais repli audio réussi; le diagnostic fixe ne sert pas à retoucher
la sélection. Rapporter F1 par film et dispersion, rappel/précision,
latences, coût et coefficients. Déterministe, pas de graines.

Nouveau lot: même page et archive d'annotations E7k, même tri
SHA-256 (sel E7k inchangé), exclusion de tous les identifiants
des rapports E7h/i/k, prendre jusqu'à six nouveaux films, minimum
trois. Aucun choix selon les scores. Vérifier les empreintes des
six films d'entraînement et trois de validation, absence de
doublons exacts avec les anciens fichiers et entre tests.
Les annotations dérivées sont CC BY 4.0, auteurs et provenance E7e/k.
Ne redistribuer aucun média. Même corpus, pas de preuve de transfert
hors collection ni de compréhension causale. Réserver les résultats
E7m à l'évaluation, pas au réglage de la borne.


### E8a — prévision intermodale autosupervisée à cible fixe

Base PR 45, 5bb24f8761dc422332137b639e1c391209f4a850.
Quitter la classification d'impacts: aucune annotation d'événement
utilisée pour apprendre ou mesurer. Cible fixe: log-énergie de
cinq bandes FFT (0–100–300–1000–3000–8000 Hz) sur fenêtre Hann
de 100 ms; plancher 1e-10. Prévoir la fenêtre se terminant à
t+100 ou t+300 ms, sans chevauchement avec le contexte audio.
Entrées audio: trois fenêtres disjointes de 100 ms jusqu'à t
(15 valeurs). Vision: 48 moyennes de blocs 4x4 de l'image
courante 24x32 et 48 de différences absolues au plan précédent.
Retard visuel d'une seconde avec dernière image disponible, sans
bouclage. Décodage des horodatages natifs via E7; pas de causalité
matérielle mesurée. Standardiser entrées et cibles sur entraînement
seul, ridge 0,1 avec intercept, ajustement déterministe. Aucun
encodeur latent appris: première référence prédictive à code fixe,
pas encore une JEPA multimodale complète.

Six films historiques E7e pour ajustement (identifiants de
hit_times.json, valeurs annotées ignorées). Test jusqu'à six MP4
débruités publics Greatest Hits, un par date de capture et aucune
date commune avec entraînement. Exclure tous les identifiants
E7h/i/k/m; ordre SHA-256 du sel JEPA-NOVA-E8a: et identifiant.
Privilégier dates jamais étudiées, puis dates historiques hors
entraînement si moins de six; minimum trois dates de test.
Aucune sélection selon l'audio ou les scores. Contrôler empreintes
et doublons exacts. La date est un proxy de session, pas une preuve
d'indépendance du lieu ou de l'objet. Source Owens et al.,
Visually Indicated Sounds, CVPR 2016, arXiv:1512.08512, page E7e.
Aucun média redistribué.

Témoins moyenne cible d'entraînement, copie du code audio actuel,
audio seul, vision seule, fusion, fusion entraînée avec vision
retardée, et intervention retardée à poids fixes pour vision
et fusion. Tous mêmes fenêtres, normalisation cible et métriques.
Mesurer MSE normalisée, moyenne et écart type par film, dispersion
des cibles et prédictions, gains relatifs par film, coefficients
et coût CPU. Hypothèse principale à 100 ms: fusion réduit MSE
de 5 % en moyenne relative face à audio seul et aux deux témoins
fusion retardée, gagne sur au moins deux tiers des films pour
chacun et bat copie et moyenne; dispersion de prédiction au
moins 5 % de la dispersion cible. Horizon 300 ms secondaire
sans choix post hoc. Si échec, conserver audio seul et évaluer
un code cible relatif aux changements; ne pas modifier ces tests.
Pas de graines pour ridge déterministe. Tests synthétiques
de fenêtre demi-ouverte, non-effondrement du code, préfixes,
absence de fuite future et séparation par date.


### E8b — dynamique relative, témoin de capacité et ablation affine

Base PR 46, 7e4aa74d99d76607528d00a98f3faa9f21dca926.
Cible = différence entre code spectral futur E8a et code courant,
standardisation sur entraînement seul. Trois fenêtres audio
passées, deux différences successives par bande (10 valeurs);
invariance à un décalage spectral constant, sauf plancher FFT.
Vision dynamique seule: quatre statistiques des différences
absolues moyennées par blocs 4x4 (moyenne, maximum, écart type,
part du bloc maximal), sur trois intervalles d'image successifs,
12 valeurs sans apparence statique. Même contexte causal et
horizons 100/300 ms, retard visuel de 1 s, mêmes cibles et fenêtres.
Témoin audio de capacité égale: ajouter 10 valeurs absolues
des différences et leurs deux moyennes (22 entrées comme fusion).
Régression ridge 0,1 E8a, sans étiquette. Comparer variation
nulle, moyenne, audio absolu E8a (reconverti en variation),
audio relatif, audio capacité égale, mouvement seul, fusion,
fusion entraînée avec visuel retardé, intervention retardée
à poids fixes. Aucun réglage sur test.
Ablation mathématique: moindres carrés affines sans pénalité en
float64, même design audio absolu, prédire y ou y-x_courant
puis rajouter x_courant; mesurer écart max des prédictions.
Une simple reparamétrisation est équivalente si le courant
est dans l'espace des entrées (hors conditionnement/rang).
La pénalité ridge peut casser cette équivalence. E8b teste
surtout le changement de caractéristiques, pas seulement la cible.

Même six films d'entraînement que E8a, sélection publique E8a
avec exclusion supplémentaire des six films E8a (même sel E8a,
priorité dates inédites puis dates connues hors entraînement),
six tests maximum, minimum trois dates distinctes. Vérifier
empreintes, aucun fichier de test déjà utilisé. Si dates déjà
connues, rapporter limite; aucune preuve d'indépendance des lieux.
Aucune redistribution de médias. Hypothèse principale à 100 ms:
fusion réduit MSE relative moyenne par film de 5 % face à
chacun des témoins audio absolu, relatif et capacité égale,
et aux deux contrôles retardés; gagne sur au moins deux tiers
des films pour chacun, bat variation nulle et moyenne, dispersion
>= 5 % de la cible. Horizon 300 ms secondaire. Rapporter MSE,
dispersion, paramètres, écart affine, temps CPU, résultats par film.
Déterministe; tests de causalité, invariance, capacité et équivalence.
Cible fixe, pas encore apprentissage d'encodeur JEPA.


### E8c — encodeur visuel temporel appris, cible fixe

Base PR 47, a43dbaaec096800992c4f8222b0dd9ca4dbd7e01.
Conserver la cible spectrale absolue E8a à +100 ms et le ridge
audio de 80 coefficients, ajusté sur entraînement seulement.
Apprendre une correction de son résidu, sans modifier ce témoin.
Vision: trois images grises 6x8, à t, t-100 et t-200 ms (dernière
image disponible); MLP 144→16→8→5, tanh, 2501 coefficients.
Le témoin audio résiduel 15→75→16→5 a exactement 2501 coefficients
également, mais une capacité fonctionnelle différente. Comparer
aussi ridge visuel résiduel (725 coefficients), audio ridge seul,
moyenne et intervention visuelle retardée à poids fixes. Le
modèle audio de base est inclus dans tous les résiduels.
Normalisation des entrées et cibles sur entraînement uniquement
(plancher écart type visuel 0,03), Adam 300 pas, lots 128,
lr 0,003, graines 801–803, un fil CPU, aucune sélection sur test.
Cible fixe non effondrée; mesurer dispersion et dimensions actives
du latent appris. Ce n'est pas encore un espace latent joint JEPA.

Contrôle positif synthétique: 2048 trajectoires entraînement
(graine 100), 1024 test (200), trois images de point lumineux
se déplaçant à gauche ou droite, bruit indépendant; cible
5D = 0,5 fois les cinq premières entrées audio + direction
fois [1,-1,0,8,-0,8,1,2] (cinq valeurs 1,-1,0.8,-0.8,1.2)
+ bruit gaussien 0,05. Le son ne révèle pas la direction.
Contrôle visuel désaligné par permutation des trajectoires.
Passer au réel seulement si les trois graines réduisent MSE
de 30 % face à audio ridge, audio neuronal et permutation,
dispersion latente >= 0,01 et au moins 2 dimensions d'écart
type >0,05. Ce test ne prouve pas une compréhension physique.

Si gate réussi, mêmes six vidéos d'entraînement E8a, six nouvelles
vidéos Greatest Hits au maximum, minimum trois dates distinctes
hors entraînement, exclusion E7h/i/k/m et E8a/b, sélection E8a
priorité dates inédites puis dates connues hors entraînement.
Contrôles SHA-256, aucune annotation utilisée. Visuel retardé
de 1 s sans bouclage. Critère réel: sur chacune des trois
graines, gain moyen relatif par film >=5 % face à audio ridge,
audio neuronal et intervention retardée, au moins deux tiers
des films gagnants pour chacun, dispersion latente moyenne
>=0,01. Rapporter aussi ridge visuel sans le choisir après test.
Comparer par film, pas par fenêtres corrélées. Pas de modification
du protocole après mesure. Même corpus, date proxy de session,
aucune preuve d'indépendance des lieux, aucun média redistribué.


### E8d — contrôle temporel strict et relation antisymétrique

Base PR 48, 681950e53c338254cace0deb84318da9ae81505d.
Corriger le raccourci E8c par une grille périodique 6x8, toutes
les 48 positions centrales et les deux directions par groupe.
Trois images avec un point avançant d'un pixel par pas. Chaque
groupe contient une banque de 48 images bruitées (bruit uniforme
0,05, point 0,9), utilisée pour les deux sens et les trois instants.
Chaque position est visitée exactement une fois par sens à chaque
instant; les séquences opposées à centre identique sont l'inverse
exact l'une de l'autre. Le contexte audio (15 valeurs normales)
et le bruit cible (5 valeurs normales, écart type 0,05) sont
communs à tout le groupe. Cible fixe 0,5 audio[:5] + direction
fois [1,-1,0.8,-0.8,1.2] + bruit. Aucune image unique, ni moyenne
non ordonnée, ni audio ne révèle le signe dans la distribution
empirique appariée. 32 groupes entraînement (3072 trajectoires),
12 groupes test (1152); graines de données et modèles 9101–9103,
test +10000. Grille et loi communes, nuisances inédites, pas de
transfert géométrique. Normalisation visuelle partagée dans le
temps, statistiques entraînement seules.

Témoins E8c audio ridge, audio neuronal, vision ridge, MLP
144→16→8→5 sur séquence ordonnée, même MLP entraîné séparément
sur chacune des trois images répétées et sur la moyenne répétée.
Nouvelle hypothèse: encodeur partagé 48→8 sans biais, produit
extérieur antisymétrique des deux paires successives moyenné,
projection 64→8 tanh sans biais, tête 8→5 sans biais (936
paramètres, contre 2501 du MLP). Aucun déplacement ni direction
explicitement fourni. L'antisymétrie est une propriété imposée,
pas une découverte apprise. Tous prédisent le résidu du même
ridge audio, Adam 300 pas, lots 128, lr 0,003, graines identiques.
Interventions ordre inversé et permutation indépendante des
séquences à poids fixes. Critère préfixé séparément pour les
deux réseaux: sur chacune des trois graines, MSE au moins 30 %
inférieure au meilleur témoin statique, audio ridge, audio neuronal
et aux deux interventions, dispersion latente >=0,01.
Rapporter aussi ridge visuel, nombre de paramètres, dispersion,
rang effectif entropique et CPU. Le rang faible peut être approprié
à cette cible à un facteur directionnel. Pas de réglage sur test.
Aucun média externe nécessaire; E8c réel reste ouvert, aucun
nouveau résultat vidéo réelle n'est revendiqué ici.


### E8e — deux voies temporelles à parité distincte

Base PR 49, 1e7e678217895869d00c36bf92c9c1be30352dfc.
Hypothèse: la voie antisymétrique E8d est insuffisante pour
des cibles qui ne changent pas toutes de signe par inversion.
Ajouter une voie symétrique sans perdre la précision du sens.
Grille périodique 6x8, trois images, vitesse entière 1 ou 2,
directions ±1, intensité 0,45/0,9. Banque de bruit par groupe,
audio et nuisance cible communs au groupe. Cinq facteurs
générés automatiquement: direction, vitesse signée, vitesse
absolue, intensité, produit vitesse-intensité. Cible = facteur
+ 0,5 audio + bruit 0,05, normalisation entraînement seule.
Les paires inversées ont exactement les mêmes images et audio,
les facteurs pairs sont identiques, les impairs opposés.
Positions centrales x paires pour entraînement, impaires
pour tests (pas de garantie de pixels jamais vus dans les
autres images). Les marges de direction sont équilibrées
par instant pour chaque vitesse/intensité; la vitesse peut
partiellement se lire via parité de position aux extrémités.
Témoin image unique à chaque instant et moyenne non ordonnée.
16 groupes d'entraînement, 8 groupes test à vitesses connues,
8 groupes test à vitesse 3 jamais entraînée, graines 9201–9203
avec jeux de test +10000 et +20000. Vitesse 3 secondaire,
extrapolation difficile sans loi géométrique explicite.

Ridge audio E8a gelé (80 coefficients). Apprentissage du
résidu par Adam 350 pas, lots 128, lr 0,003, un fil CPU.
Voie partagée 48→8 sans biais, produit extérieur successif
moyenné; partie antisymétrique 64→8 tanh sans biais →2,
partie symétrique concaténée à moyenne des trois codes
72→8 tanh →3 avec biais. La parité est imposée, non apprise.
MLP témoin 144→9→14→5 à paramètres comparables (1520
contre 1523 pour dual), relation antisymétrique seule E8d
(936), MLP statiques et moyenne avec même budget que MLP
ordonné. Normalisation visuelle commune aux trois instants.
MSE normalisée, par facteur, rang effectif latent, temps CPU
ajustement et inférence par architecture (mesure unique,
inclut bruit de chronométrage), paramètres et cohérence
de parité. Critère principal sur chacune des trois graines
et positions centrales réservées, vitesses connues: dual
réduit MSE de 30 % face au meilleur statique, de 20 % face
à odd-only, MSE <= 105 % du MLP ordonné, rang effectif >=2,
erreur de parité <1e-10. Rapporter séparément vitesse 3,
sans critère post hoc ni adaptation. Pas de vidéo réelle,
pas de prétention à une JEPA conjointe ni à une physique apprise.


### E8f — corrélation spatiale et transfert de vitesse

Hypothèse: une corrélation circulaire partagée réduit la dépendance
à la position absolue. Grille 6x8, toutes les positions centrales,
directions ±1, vitesses 1 et 3 à l'entraînement, 2 en interpolation,
4 exclue (ambiguïté circulaire), extrapolation d'intensité 1,1.
Nuisances indépendantes, graines 9301–9303, test +10000 et +20000.
Cibles E8e, ridge audio commun, normalisation cible entraînement.
Comparer MLP, dual E8e, relation E8d, image centrale répétée,
corrélation circulaire apprise avec encodeur ponctuel partagé,
ablation sans corrélation (moyenne spatiale), et témoin géométrique
argmax avec déplacement circulaire signé. Ce dernier est un
algorithme explicite, non une représentation apprise.
Critère primaire sur vitesse connue et nuisances nouvelles:
MSE corrélation au moins 20 % sous dual et meilleur statique
sur chaque graine, rang effectif >=2. Interpolation et intensité
hors distribution rapportées séparément sans réglage.
350 pas Adam, lot 128, lr .003, un fil CPU. Rapporter MSE par
facteur, paramètres, CPU et invariance par translation circulaire.
Pas de validation réelle ni de JEPA jointe. Le support de
corrélation contient les décalages possibles: biais inductif
explicite, pas découverte autonome de la géométrie.

Bilan E8f dans EXPERIMENTS.md. Critère rejeté trois fois. Ne pas adopter
la corrélation brute. Conserver dual et la géométrie comme références.
Le sous-lot d'intensité 1,1 est isolé dans le test +30000.

### E8g — centrage et amplitude, puis contrôle visuel réel

Avant résultats. Hypothèse E8g: un point occupe 1/48 de l'image.
Centrer chaque carte encodée par image, puis multiplier la moyenne
des produits par 48 devrait renforcer le pic sans amplifier le fond
constant. Plan factoriel 2×2, centrage oui/non et gain 1 ou 48. Pool global inchangé. Même initialisation, lots,
ridge, splits et optimisation E8f, nouvelles graines 9401–9403.
Critère conjoint sur chaque graine connue, centered_sum au moins
20 % sous corr brute et sous le meilleur statique, au plus 105 %
de la MSE dual, rang effectif >=2 et au moins deux coordonnées
actives. Vitesse 2 et intensité 1,1 descriptives. Les trajectoires
sont partagées avec E8f, seuls les tirages de nuisances sont nouveaux.

E8h, diagnostic distinct sans apprentissage. Une translation globale
estimée sur les deux dernières images réduit-elle l'erreur de
prédiction de l'image suivante sur des mouvements naturels ?
Quatre vidéos publiques de développement E1v-c, empreintes imposées,
ordre natif, 600 premières images au maximum, gris 24×32. Choisir
le décalage horizontal entier dans 0, ±1, ±2, ±3 maximisant la
corrélation centrée normalisée sur recouvrement central fixe (26
colonnes), premier maximum en cas d'égalité. Appliquer ce décalage
à l'image courante. MSE sur les mêmes colonnes face à la persistance
et au déplacement inverse. Succès si gain moyen par film >=2 %
face à la persistance et gain strict face aux deux témoins sur
au moins trois films. Pas de bord circulaire, aucune sélection
de plans, zéro paramètre, déterministe. Aucun transfert de poids
E8g. Reprendre aussi E8c selon son protocole si la source répond.

### E8i — moments de déplacement, protocole avant mesure

Le modèle E8g consomme huit cases de corrélation indépendantes.
Les cases ±2 ne portent jamais le pic à l'entraînement. Hypothèse:
une projection fixe en moments sur les décalages signés permet à
la même tête de lire un déplacement intermédiaire. Par canal,
centrer comme E8g, retirer le minimum des huit corrélations, mettre
au carré, normaliser par leur somme (plancher 1e-12). Fournir à
la tête les moments signé et absolu divisés par 3, la racine de
l'énergie moyenne de la carte centrée et le pool initial. Code 16,
tanh 16, sortie 5. Le décalage 4 ambigu est codé zéro pour le signe
et 4 pour la distance. Témoin à paramètres égaux, échanger les
coordonnées ±1 et ±3 avant projection, laisser ±2 fixes. Ce contrôle
teste la dépendance au codage, sans exiger une dégradation car
2 demeure le milieu. Géométrie fournie explicitement, sans argmax.

Même protocole E8g, graines 9501–9503. Succès par graine si MSE
vitesse 2 au moins 20 % sous centered_sum et audio, MSE connue
au plus 110 % de centered_sum, rang connu >=2, au moins deux
coordonnées actives. Rapporter dual et géométrie, sans sélection.
Exploratoire, vitesse déjà étudiée. Aucune conclusion de transfert
indépendant ni d'application aux films.

### Décision après E8i

E8g et E8i passent leurs critères synthétiques. E8h et E8c réel
échouent. Conserver les moments comme référence synthétique
géométriquement guidée et le ridge audio pour le réel. Voir
EXPERIMENTS.md pour les mesures, limites et hypothèses E8j.
Inclure reports/e8c-real.json dans l'historique des exclusions
pour les futures évaluations indépendantes.

### E8j — transfert hors milieu et ablations E8i

Graines 9601–9603. Entraîner sur 6×12, vitesses 1 et 4,
évaluer séparément 2 et 3 sur 6×12 puis 6×16 sans réajuster.
Point périodique, 32 groupes audio train, 8 test, 32 configurations
par groupe (directions et intensités équilibrées, positions tirées
uniformément). Mêmes nuisances et cibles E8e, ridge audio commun,
normalisation train, 350 pas Adam, lot 128, lr 0,003, un fil.
Moments E8i divisés par 4, demi-tour de signe nul. Comparer à
l'échange des coordonnées 1 et 4 des deux côtés, sans énergie,
sans moments et encodeur gelé. Même initialisation. Critère sur
chaque graine et chacun des quatre tests, MSE du modèle complet
au moins 20 % sous audio et sans moments, 10 % sous échange,
rang effectif >=2. Les autres ablations sont descriptives.
Géométrie explicite, test synthétique de développement.

### E8k — pondération visuelle sur les films E8c

Rejouer les douze fichiers figés E8c, SHA-256 obligatoires.
Exploration sur films connus uniquement. Même architecture et
graines 801–803. Sur les six films train, retenir à tour de rôle
chaque date entière (cinq plis). Réajuster normalisation, ridge
et réseau sur le complément. Minimiser la MSE moyenne par film
hors pli du résidu audio moins alpha fois la correction visuelle.
Alpha unique par graine, produit scalaire moyen divisé par énergie
moyenne, borné à [0,1], zéro si énergie nulle. Réentraîner sur les
six puis mesurer les six autres avec alpha figé. Comparer audio,
poids 1, poids appris et retard de 1 s à poids appris. Critère
sur chaque graine, gain relatif moyen par film >=5 % face à audio
et retard, au moins quatre victoires sur six face à chacun.
Un retour à zéro est une abstention. Aucun nouveau film de
confirmation consommé ici. Ordre d'exécution libre.

### E8l — interventions appariées et cache, avant mesure

E8j échoue au rang, mesuré à vitesse fixe. Tester si plusieurs
facteurs restent décodables malgré cette concentration. Nouvelles
graines 9701–9703. Même train que E8j. Tests 6×16, huit groupes
par graine (+10000), même banque, centre, audio et bruit pour
toutes les interventions. Comparer 2 à 3, chaque trajectoire à
son inverse, et inverser 0,45/0,90 au même endroit. Mesurer
sur les sorties dénormalisées la fraction des changements de bon
signe pour la coordonnée concernée et RMSE du changement divisée
par la taille du vrai changement. Critère diagnostic par facteur
et graine pour modèle complet et gelé, >=95 % de signes corrects
et erreur relative <=0,35. Rang par vitesse et groupé descriptifs.
Aucun remplacement du seuil E8j.

Tester aussi le calcul unique des 16 entrées de tête pour le
modèle gelé. Même initialisation, lots et pas, apprentissage de
la tête seule. Mesurer CPU incluant le cache train, octets du
tenseur persistant, erreur maximale entre sorties standardisées
gelées avec et sans cache. Un pas d'échauffement Adam hors mesure,
trois chronométrages alternés, médianes. Critère par graine,
temps réduit de 30 % et écart maximal <=1e-4. Le cache ne
s'applique pas à un encodeur entraîné ni à de nouvelles images.

### Bilan E8j–l

E8j échoue au rang, E8k échoue face à audio et retard, E8l passe
les interventions et le cache. Garder le ridge audio pour le réel.
Les diagnostics E8l ne remplacent aucun critère précédent.
Voir EXPERIMENTS.md pour les chiffres et la proposition E8m.

### E8m — mouvement local non périodique, protocole avant mesure

Graines 9801–9803, cible E8e, intensités 0,70/1,00. Deux points
sur lignes différentes d'une grille de hauteur 6. Le plus lumineux
est la cible, l'autre (0,55) bouge indépendamment. Fond uniforme
[0,0,05] indépendant par pixel et image. Centres horizontaux
uniformes à quatre cases des bords au minimum, aucun bouclage.
Train largeur 16, vitesses 1/4 équilibrées, 32 groupes de 32
exemples. Test largeur 20, vitesses 2/3, huit groupes (+10000).
Distracteur vitesse 1 à 4 et signe aléatoires. Même ridge audio
et tête E8l gelée côté encodeur, cache, Adam 350 pas, 128, lr
0,003, normalisation cible train. Corrélations sur décalages
−4 à 4 avec zéros hors champ. Comparer image brute et masque
de saillance fixe x fois (x/max image) puissance 4 avant encodage,
ainsi que géométrie argmax avec ridge résiduel. Cette règle exploite
explicitement la luminosité. Sur chaque graine, critère conjoint
pour la saillance, MSE au moins 20 % sous brute et audio, rang
effectif >=2, inversion du sens cible détectée dans >=95 % des
paires et RMSE du changement de direction prédit lors de la seule
inversion du distracteur <=0,20 (unités naturelles). Mesurer aussi
l'effet du cache face au même entraînement sans cache.

### E8n — pondération conditionnelle interne sur vidéos

Six films train E8c uniquement, SHA-256 figés. Validation imbriquée
par date, cinq plis externes et quatre plis internes. À chaque
ajustement, normalisation et seuils médians sur les films ajustés
uniquement. Architecture E8c à +100 ms, graines 801–803. Quatre
poids selon les variations absolues moyennes sur les deux transitions
des trois images et des trois spectres passés, haut/bas par médiane.
Calibrer chaque poids comme E8k sur les prédictions hors pli interne,
avec contribution divisée par le nombre total de fenêtres du film.
Zéro si énergie nulle ou alignement négatif. Appliquer le même
barème en recalculant mouvement et correction pour le retard 1 s.
Comparer à audio, poids unique E8k réajusté et retard. Par graine,
gain relatif moyen par film >=5 % face à audio et retard, >=4/6
victoires face aux deux, gain strict moyen face au poids unique.
Pas de nouveau film si échec. Un fil CPU, E8n exécuté en premier.

### E8o — distracteur devenant dominant

Protocole avant mesure. Même modèle gelé et tête entraînée avec
saillance E8m, nouvelles graines 9901–9903. Aucun réentraînement
entre conditions. Sur test uniquement, augmenter le distracteur
de 0,60 aux instants 2 et 3, cible et fond inchangés. Tester la
saillance E8m sur le film normal et perturbé. Hypothèse, la ligne
la plus brillante à la première image permet de conserver la
cible. Masquer les autres lignes avant saillance, même règle sur
toutes les images. Contrôle négatif, ligne choisie à la dernière
image sur la séquence perturbée. Aucun accès aux cibles pour
former les masques. La règle fournit explicitement l'invariance
de ligne et ne vaut pas pour des croisements.

Succès par graine si MSE avec ancrage initial sur perturbation
au moins 30 % sous saillance perturbée et contrôle final, au
plus 120 % de la MSE saillance normale, inversion de direction
cible détectée >=95 % et rang >=2. Rapporter le changement sous
perturbation à ancrage fixe. Contrôle de robustesse construit,
pas de prétention à un suivi appris.

Bras secondaire E8p sur ces mêmes graines, sans sélectionner entre
les bras. Ajouter à la MSE 0,10 fois tr(C²)/(tr C)² où C est la
covariance latente du lot, dénominateur protégé à 1e-12. Mesurer
sur films synthétiques normaux et perturbés. Critère propre par
graine sur films normaux, rang >=2, dispersion >=0,01, MSE <=110 %
du témoin non régularisé, détection des inversions >=95 %. Même
initialisation et ordre de lots. Le rang peut augmenter sans
information supplémentaire. E8p ne modifie pas le critère E8o.

### Bilan E8m–p

E8m, E8o et E8p échouent au seuil de rang malgré les gains de
précision. E8n échoue sur les films d'apprentissage et ne justifie
pas de nouveaux films. Voir EXPERIMENTS.md pour les limites et
la proposition E8q. Aucun changement de référence audiovisuelle.

### E8q — association après croisement 2D

Avant mesure. Test synthétique sur coordonnées, sans pixels.
La cible est suivie à t0 et t1, t2 masqué, deux détections sans
identité à t3 dans un ordre aléatoire. Mouvement rectiligne 2D,
vitesses des deux points tirées indépendamment dans [-2,2]²,
bruit d'observation gaussien 0,03 par axe. Entraînement sur
4096 trajectoires, centres à t2 indépendants dans [-5,5]².
Test sur 1024 croisements exacts à t2 (centre commun +10000).
Aucun réglage sur test. Graines 10001–10003. Réseau 2→16 tanh→2
prédit le déplacement t1→t3 depuis la différence t1−t0. MSE
sur déplacement observé, Adam 350 pas, lr 0,003, lots de 128.
Comparer à persistance et vitesse constante, choisir le candidat
le plus proche de la prédiction. Mesurer exactitude, RMSE
euclidienne avant association, rang du latent. Intervention
appariée, changer le préfixe suivi pour celui de l'autre objet
sans modifier les détections. Mesurer RMSE du changement prédit
divisée par RMS du changement réel sans bruit, et taux de double
identification correcte. Succès par graine si exactitude >=95 %,
écart à vitesse constante <=2 points en défaveur du réseau, double
succès >=90 %, erreur relative <=0,15 et rang >=2.

Ambiguïté séparée, dupliquer les entrées de croisement avec
identités finales opposées (échange ou traversée). Probabilités
softmax des distances carrées négatives divisées par 0,25,
température fixe sans calibration. Rapporter confiance, Brier
binaire et exactitude. Aucun gain possible au-delà de 50 % sur
ces paires. Expérience de diagnostic, pas de suivi vidéo appris.

### E8r — mouvement local et prévision sonore

Avant mesure. Utiliser uniquement les six vidéos train E8c,
empreintes obligatoires, cinq plis par date, prévision spectrale
à +100 ms et ridge audio E8a. Sur grille grise 6×8, extraire
pour les deux variations absolues successives à 100 ms le maximum,
la moyenne des quatre plus fortes variations et leur part de la
somme, soit six entrées. Ridge sur le résidu audio, mêmes poids
pour les interventions visuelles retardées de 250, 500 et 1000 ms,
sans bouclage, mêmes fenêtres. Témoin additionnel à deux moyennes
spatiales globales. Normalisations et ajustements par pli uniquement
sur entraînement. Déterministe, un fil CPU. Succès si gain relatif
moyen par film >=2 % et au moins 4 victoires sur 6 face à l'audio
et à chacun des trois retards, et gain moyen strict sur le témoin
global. Pas de nouveau film. Exécuter E8r en premier.

### E8s — association sur images synthétiques, avant mesure

Supprimer le préfixe déjà associé d'E8q. Graines 10101–10103,
réentraîner le même prédicteur sur les coordonnées E8q (4096).
Tests de 1024 scènes par graine à croisement exact (+10000) puis
passage proche (+20000, décalage indépendant uniforme dans
[-1,1] par axe pour le second centre). Mêmes vitesses et bruit.
Rendu arrondi sur 32×32, 1,5 pixel par unité, fond uniforme
[0,0,05]. Deux points, seul le premier instant marque la cible
(1 contre 0,7), ensuite 0,7 tous deux. Pas d'image à t2.
Détection fixe par seuil 0,5 et deux maxima. Si fusion de pixels
à une date visible, abstention comptée dans la couverture et comme
échec dans le taux total. Pas de filtrage selon la performance.

Tester les quatre permutations possibles aux temps t1 et t3
avec les deux points, minimiser la somme des deux distances
quadratiques entre prévisions et détections. Comparer au même
calcul à vitesse constante, au réseau utilisant seulement la
distance de la cible et à la proximité t0→t3. Partager le crédit
entre solutions ex æquo à 1e-5 près. Mesurer identité t3 et
chemin complet t1+t3 sur cas visibles, couverture, succès total
et marge entre les deux meilleures solutions. Succès par graine
et condition pour le réseau conjoint si couverture >=85 %,
identité sur visibles >=90 %, chemin complet >=85 %,
identité sur visibles à 3 points au plus sous vitesse constante,
et au moins 10 points au-dessus de proximité. Pas de suivi vidéo
réel, détection et contrainte bijective fournies.

### E8t — projection linéaire et limites, avant mesure

E8q rate l'amplitude. Sur la physique rectiligne imposée,
tester une application 2×2 sans biais, quatre coefficients ajustés
aux moindres carrés sur exactement le même train que le MLP
réentraîné, sans fournir le facteur temporel 2. Graines
10201–10203, protocole E8q, 4096 train et 1024 tests +10000.
Conserver les témoins MLP et géométrie. Par graine, exactitude
>=95 %, écart défavorable au plus 2 points face à géométrie,
double identification >=90 %, NRMSE <=0,15 et réduction de
RMSE de position >=25 % face au MLP. Rapporter le rang des deux
sorties sans seuil, pas de couche cachée. Aucun remplacement
des critères E8q. Mesurer aussi l'association E8s avec exactement
la même projection, sans réglage, sur les deux lots synthétiques
de ces nouvelles graines. Les scènes exactes E8s réutilisent
les trajectoires du test continu, donc comparaisons appariées.

Stress descriptif séparé +30000, même croisement à t2 mais
changement indépendant de vitesse après t2, bruit uniforme par
axe dans [-1,1] ajouté à la position finale. Mesurer également
le Brier des entrées contradictoires face à une prévision
constante 0,5 (Brier 0,25). Ne pas attribuer à la méthode la
détection des ambiguïtés impossibles à distinguer.

### Bilan E8q–t

E8q échoue sur l'amplitude, E8s passe sur images synthétiques,
E8t passe en coordonnées sur la loi rectiligne, E8r échoue
à améliorer l'audio. Aucune validation d'une JEPA conjointe
ou d'un suivi sur vidéo réelle. Détails et suite E8u dans
EXPERIMENTS.md.

### E8u — accélération et incertitude, avant mesure

Graines 10301–10303, trajectoires 2D p(t)=c+vt+at²/2,
v uniforme [-2,2], a uniforme [-0,4 ; 0,4] par axe, bruit
gaussien 0,03 indépendant. Trois observations t=-3,-2,-1,
croisement masqué à 0, prévision à +1. 4096 scènes train à
centres indépendants, 1024 tests à centre partagé (+10000).
Ajuster sans biais un déplacement depuis la dernière différence
seule (4 coefficients), puis les deux dernières (8 coefficients).
Comparer à persistance, vitesse constante et accélération constante.
Critère par graine en coordonnées, RMSE euclidienne du modèle à
trois observations au moins 30 % sous vitesse et modèle à deux
observations, au plus 105 % de la règle accélérée, identité
finale >=90 %. Mesurer aussi des chocs indépendants uniformes
[-1,1] par axe après le croisement sur les mêmes préfixes.

Incertitude descriptive sur le modèle à trois observations.
Calibrer un rayon de prévision de position à 90 % sur 2048 autres
croisements (+20000), choc Bernoulli 1/2, rang ceil(0,9(n+1))
des distances à la cible. Sur les mêmes données de calibration,
choisir la température minimisant le Brier parmi 0,0625, 0,125,
0,25, 0,5, 1, 2, 4 sur distances carrées négatives. Comparer à
0,25 et à la prévision uniforme. Rapporter séparément couverture,
confiance et Brier avec et sans choc et sur paires à étiquettes
opposées. Une calibration marginale ne garantit pas la couverture
par sous-groupe. En pixels (48×48, deux pixels/unité), quantifier
séparément les fusions et erreurs d'association à historique
fourni. Pas de détecteur appris.

### E8v — amplitude du changement sonore, avant mesure

Même protocole, six films train, décodage, cinq plis par date,
modèles et critères qu'E8r. Seule la cible change. Prédire les
valeurs absolues des variations des cinq log-énergies à +100 ms
par rapport aux 100 ms courantes. Contrairement à la différence
signée d'E8b, la phase de hausse ou de baisse est ignorée.
MSE standardisée train, gain relatif moyen par film >=2 % et
>=4 victoires sur 6 contre audio et chacun des retards 250, 500,
1000 ms, gain moyen positif face au mouvement global.
Déterministe, un fil CPU. Pas de nouveaux films. Exécuter E8v
en premier. SHA-256 et limites de téléchargement E8r inchangés.

### E8w — proposer deux identités en cas d'incertitude

Avant mesure. Évaluer une abstention à partir des deux détections
finales, après le croisement. Elle n'est pas disponible pour
anticiper le choc avant t=+1. Reprendre le prédicteur E8u à
8 coefficients sur de nouvelles graines 10401–10403. Sur 4096
croisements de calibration (+20000, probabilité de choc 1/2),
calculer la distance carrée de la vraie détection moins le minimum
des deux distances carrées. Seuil au rang ceil(0,95(n+1)).
Inclure toute détection dont le score est au plus le seuil.
Comparer à une prédiction unique et à une abstention indépendante
au même taux (couverture attendue calculée analytiquement).
Autre score descriptif, marge divisée par la distance entre
les détections, seuil propre sur le même lot.

Test principal indépendant de 4096 scènes (+10000, mélange 1/2).
Critère par graine, couverture >=94 %, au moins 75 % de décisions
uniques, erreur parmi ces décisions <=6 %, couverture supérieure
d'au moins 1 point à l'abstention indépendante. Tests de stress
appariés séparés (+30000, 2048 scènes sans et avec choc) et
étiquettes contradictoires pour les mêmes observations. Aucun
seuil spécifique choisi selon le régime test. La couverture sur
un mélange ne garantit pas la couverture dans chaque régime.

### E8x — apprentissage adapté à la quantification

E8u suggère une amplification du bruit des positions arrondies.
Nouvelles graines 10501–10503, même générateur et effectifs
qu'E8u, mêmes observations arrondies à 0,5 unité pour tous les
tests. Préfixes associés fournis. Entraîner sur 4096 trajectoires
continues puis comparer (a) ajustement continu brut, (b) mêmes
trajectoires arrondies, (c) correction analytique sans nouvel
échantillon, (d) vitesse constante. Conserver les lignes train
même si fusion, car seule la trajectoire cible est utilisée.
Test +10000 apparié avec et sans choc. Cible de régression et
détections au test arrondies. Par graine, succès principal pour
(c) sans choc si RMSE visible au moins 20 % sous (a), au plus
105 % de (b), identité totale au moins 5 points au-dessus de (a)
et au plus 2 points sous vitesse constante. Test avec choc et
association conjointe secondaires sans sélection.

Approximer l'arrondi par des erreurs indépendantes de variance
q = 0,5²/12 par observation et par axe. Pour les deux différences
de position successives X et le déplacement futur Y depuis la
dernière position, ajouter à XᵀX/n les blocs q[[2I,−I],[−I,2I]]
et à XᵀY/n les blocs q[0;−I]. Le terme croisé vient de la
dernière observation commune, avec signes opposés. Comparer à
l'ablation sans ce terme. Huit coefficients, aucun paramètre
de bruit choisi sur les tests. Approximation à tester, pas de
prétention de nouveauté théorique.

### Bilan E8u–x

E8u réussit en coordonnées, E8w sur son mélange de calibration
et test, E8v et E8x échouent aux critères conjoints. Garder la
vitesse constante comme témoin en pixels et le ridge audio en
vidéo réelle. Résultats, limites et suite E8y dans EXPERIMENTS.md.

### E8y — apprentissage direct du choix entre deux détections

Hypothèse avant mesure. Un classement logistique par paires entraîné
sur 4096 croisements sans choc gagnera au moins 2 points d'identité
totale sur la vitesse constante ET sur la régression de déplacement
arrondie, sur chacune des graines 10601–10603. Test de 1024 scènes
par graine (+10000), chocs appariés réservés au stress. Association
conjointe secondaire. Même loi physique que E8u en croisement,
tirages Python indépendants. Train en croisement pour les deux
modèles appris, donc comparaison interne uniquement.

Pour chaque candidat, utiliser le carré de la distance à la dernière
position et les produits scalaires du déplacement proposé avec les
deux déplacements passés. Soustraire les caractéristiques des deux
candidats, sans biais. Ajuster trois poids par Newton régularisé.
Référence géométrique par moindres carrés isotropes à deux coefficients
sur les mêmes scènes visibles. Les deux méthodes partagent ainsi
la même famille de frontières linéaires si le poids de distance est
négatif. Préfixes associés fournis, ordre final aléatoire, inversion
vérifiée, égalités à demi-crédit, fusion à toute date comptée zéro.

### E8z — décaler le point de rencontre

Après E8y, tester si le gain dépend du centre partagé. Sans réajuster
les poids E8y, déplacer la seconde trajectoire de 0, 1 ou 3 unités en
x avant arrondi (translation entière, équivalente après arrondi).
4096 scènes appariées sans choc par graine +20000. Ajouter le témoin
exploratoire à trois fois le dernier déplacement, suggéré par E8y.
Succès de transfert si le classement conserve au moins deux points
sur vitesse à 1 et 3 unités pour les trois graines. Mesurer aussi
l'écart apparié et son erreur standard conditionnelle par graine.

### E9a — modulation par la séparation estimée

Graines 10701–10703. Pour chacune, entraîner sur 6144 scènes E8y
avec rayon du décalage uniforme sur {0,1,3}, angle uniforme sur le
cercle, appliqué avant arrondi. Évaluer sans choc sur 2048 scènes
par rayon 0,1,2,3 (2 inédit), graines +10000 et mêmes tirages entre
rayons. Garder les règles de crédit E8y. Estimer la séparation r
à t=0 en prolongeant chaque dernier déplacement d'un pas depuis
t=-1. Ajuster deux classements E8y séparés pour r ≤ 1,5 et r > 1,5
(six paramètres). Comparer au classement global, à la régression,
à vitesse constante et au triple. Critère par graine sur la moyenne
des trois rayons vus, gagner au moins un point sur le classement
global et rester à moins de deux points de la meilleure référence
fixe ou régression sur chaque rayon vu. Rayon 2 secondaire.

### E9b — imposer une correspondance un à un

Après E9a, geler ses poids et comparer les mêmes scores sur de
nouvelles scènes (+30000 sur les graines E9a). Hypothèse principale,
soustraire le contraste du second préfixe à celui du premier gagne
au moins deux points sur le classement global individuel en moyenne
sur les quatre rayons pour chaque graine, sans perte par rayon.
Secondaire, la modulation E9a gagne-t-elle au moins un point sur
le classement global quand tous deux utilisent les deux préfixes ?
2048 scènes par rayon, même protocole apparié. Stress avec chocs
sans réajustement. Les deux préfixes sont déjà associés et chaque
objet fournit exactement une détection finale hors fusion.

### E9c — rejet après disparition

Poids E9a gelés (10701–10703), rayons équiprobables 0,1,2,3.
Par graine, 2048 scènes propres pour le plafond (+40000), 2048
autres pour le rejet (+50000), 4096 pour le test (+60000).
Conserver les scènes initialement sans fusion. Comparer les mêmes
scènes intactes, sans cible et sans concurrent. Remplacer la détection
manquante par un point indépendant uniforme sur la grille de −5,75
à 5,75 par demi-unité, distinct des deux positions finales.

Comparer attribution conjointe à vitesse constante et classement
global E9a, avec ou sans plafonnement du coût du concurrent.
Transformer les poids (a,b,c) en prédiction par les déplacements
successifs pondérés par −b/(2a), −c/(2a). Plafonner le carré de
distance du concurrent au quantile 95 % de son erreur vraie.
Après attribution, rejeter si la distance cible dépasse son quantile
95 % sur la deuxième calibration propre (rang supérieur, égalités
acceptées, ex æquo d'attribution répartis également).

Par graine, vitesse plafonnée contre vitesse conjointe avec même
procédure de rejet. Gagner au moins cinq points d'identifications
correctes sur toutes les scènes sans concurrent, rejeter au moins
60 % des cas sans cible et au plus 7 % des scènes intactes.
Comparer aussi au choix forcé. Stress secondaire sur nouvelles
scènes (+70000), remplacement à 0,5 unité de la position disparue
sur un axe aléatoire, sans recalibration. Aucune information sur
le remplacement fournie à la décision.

### E9d — autoriser les deux historiques à rester sans détection

Après E9c, tester une attribution partielle symétrique à vitesse
constante. Minimiser la somme de deux coûts tous deux plafonnés
au même quantile 95 % des résidus vrais groupés des deux pistes
sur 2048 scènes propres (+80000). Rejeter une piste si son coût
brut attribué dépasse ce plafond. Comparer à vitesse plafonnée
E9c avec ses seuils gelés. Sur 4096 nouvelles scènes par graine
(+90000, remplacement uniforme), exiger simultanément cinq points
de rejet supplémentaires sans cible, au plus deux points de perte
de bonnes réponses sans concurrent et au plus 7 % de rejets sur
scènes intactes. Stress proche sur +100000. Critères par graine.

### E9e — indice persistant et remplacement proche

Hypothèse avant mesure. Trois canaux synthétiques uniformes [0,1]
indépendants par objet et constants pendant sa vie peuvent distinguer
deux objets occupant presque la même position. Bruit gaussien
indépendant σ=0,10 par observation. Mémoire moyenne des trois
instants passés. Apparence finale indisponible pour toute la scène
avec probabilité 0,15. Remplacement proche E9c, sans fusion initiale.

Garder la règle partielle E9d. Coût mouvement à vitesse constante
plus somme des écarts quadratiques d'apparence divisée par
4σ²/3 (variance théorique de la différence). Comparer au mouvement,
à l'apparence seule et à la fusion avec permutation aléatoire des
deux observations finales d'apparence (échange une fois sur deux).
En absence, coût d'apparence nul. Pour chaque méthode et état de
disponibilité, calibrer le plafond au 95e centile des coûts vrais
groupés sur 4096 scènes intactes. Graines 10801–10803, test +10000
sur 2048 scènes appariées intactes, cible remplacée ou concurrent
remplacé. Pour chaque graine, exiger au moins 30 points de rejet
supplémentaires sans cible face au mouvement et à la permutation,
au plus 7 % de faux rejets intacts et au plus deux points de perte
d'identité sans concurrent face au mouvement. Stress sans recalibrage
sur les mêmes scènes, bruit σ=0,30, remplaçant de même apparence
latente ou indisponibilité complète. Contrôler les faux rejets
avec chaque niveau de bruit.

### E9f — estimer la fiabilité à partir du passé

Après le taux élevé de faux rejets sous bruit E9e, estimer la
variance par la somme des carrés centrés par piste et canal sur
les trois instants passés, divisée par 12 degrés de liberté.
Plancher 0,01. Remplacer la variance fixe du coût d'apparence
par cette estimation. Comparer à la fusion fixe et au mouvement.
Graines 10901–10903, même calibration intacte à σ=0,10 (4096),
test +10000 (2048). Pour chaque graine, sous bruit constant
σ=0,30, exiger au plus 10 % de faux rejets et au moins 10 points
de rejet supplémentaires sans cible face au mouvement. À σ=0,10,
perdre au plus 3 points de rejet sans cible face à la fusion fixe.
Stress secondaire si le bruit augmente seulement au dernier instant.

### E9g — dispersion de quatre lectures simultanées

Hypothèse avant mesure. Quatre lectures finales par candidat, à
budget égal, permettent de pondérer l'apparence sous hausse de bruit.
Générateur E9e, passé σ=0,10, absence 15 %, remplacement proche.
Par canal et candidat, erreur σ(√ρ Z + √(1−ρ) ε), Z commun aux quatre
lectures, ε indépendants. Moyenne seule avec variance de différence
0,01/3 + 0,01/4 contre moyenne adaptative remplaçant le dernier
0,01 par la variance intra-candidat groupée sur deux objets et
trois canaux (18 degrés de liberté, plancher 0,01). Témoin mouvement.

Graines 11001–11003, seuils E9e sur 4096 scènes intactes à σ=0,10
et ρ=0, test +10000 sur 2048 scènes par condition appariée.
Pour chaque graine à σ=0,30 et ρ=0, au plus 10 % de faux rejets,
au moins 15 points de baisse face à la moyenne seule et au moins
20 points de rejet utile au-dessus du mouvement si cible remplacée.
À σ=0,10 et ρ=0, perte de rejet utile au plus 3 points face à la
moyenne seule. Stress secondaire σ=0,30 et ρ=0,75 sans recalibration.

### E9h — deux paires indépendantes à budget constant

Après E9g, conserver quatre lectures et ρ=0,75 au sein de chaque
paire, avec biais indépendant entre paires. Pour chaque candidat
et canal, estimer la variance de la moyenne finale par le carré
de la différence des moyennes des deux paires divisé par quatre.
Moyenner ces six estimations, plancher 0,01/4. Comparer à E9g
sur les mêmes lectures. Graines 11101–11103, calibration intacte
4096 à σ=0,10 avec les deux paires corrélées en interne, test
2048 à +10000. À σ=0,30, par graine, au plus 15 % de faux rejets,
au moins 10 points de baisse sur E9g et au moins 20 points de rejet
utile de plus que mouvement. Stress si les deux paires partagent
le même biais, sans recalibrer. La séparation des sources est une
hypothèse du simulateur, aucune indépendance réelle n'est acquise.

### E9i — payer un pas de délai pour changer de lecture

Hypothèse avant mesure. À quatre lectures par candidat, en cas
de hausse du bruit, deux lectures maintenant puis deux au pas
suivant améliorent la décision si le biais se renouvelle. E9e
avec deux candidats persistants après éventuel remplacement proche.
Pas de position future. Le second lot est permuté au hasard et
réassocié par distance quadratique totale des apparences moyennes.
En cas d'égalité, utiliser la moyenne des deux paires futures.
Absence commune aux deux instants (15 %), retour au mouvement.
Même estimateur par groupes E9h pour quatre lectures immédiates et
pour deux plus deux, avec plafonds calibrés séparément. 75 % de
variance commune au sein de chaque instant par candidat et canal.
Corrélation du biais entre instants 0, 0,5 ou 1. À 1, même bruit
résiduel tiré pour les deux alternatives, ce qui isole la perte
d'association et l'effet des seuils.

Graines 11201–11203. Calibration sur 4096 scènes intactes à σ=0,10
et corrélation 0, test +10000 sur 2048 scènes par condition et
type (intact ou cible remplacée, poids égaux). Succès par graine
à σ=0,30 et corrélation 0 si le score équilibré (moyenne identité
correcte intacte et rejet de la cible remplacée) gagne 5 points,
les faux rejets baissent de 15 points au moins et les remplacements
manqués augmentent de 35 points au plus. Autres corrélations et
bruit initial secondaires. Un pas d'attente systématique contre
zéro. Aucun apprentissage des trajectoires futures.

### E9j — décider quand attendre

Après E9i, apprendre une règle sur les deux premières lectures.
Quatre cases par niveau d'écart minimal à la cible mémorisée
(distance au carré, seuils 0,04, 0,16 et 0,49), trois niveaux
de désaccord entre lectures (somme des carrés sur six composantes,
seuils 0,06 et 0,18). Par case avec au moins 32 exemples, attendre
si le gain moyen de décision dépasse 0,05, prix fixé d'un pas.
Sans indice, décider immédiatement. La règle ignore les étiquettes,
la persistance et les lectures suivantes lors de la décision.

Graines 11301–11303, calibration E9i. Apprentissage +20000, test
+30000, 1024 scènes par type et condition (mêmes quatre conditions
E9i pondérées également). Comparer utilité (score équilibré moins
0,05 × délai moyen) aux décisions toujours immédiates, toujours
différées et à l'espérance d'une attente aléatoire de même fréquence
globale. Par graine, dépasser les trois de 1 point avec au plus
50 % d'attente. Évaluation contrefactuelle des deux choix sur
les mêmes scènes. Quatre lectures consommées en cas de disponibilité
pour chaque choix, les deux branches sont calculées pour l'audit.

### E10a — intégration mouvement et apparence sur pixels

Hypothèse avant calcul. Sur les croisements E8s, ajouter une
mémoire de couleur issue des pixels au coût du réseau améliore
l'identité totale d'au moins deux points sur le réseau seul ET
sur vitesse constante pour chaque graine, sans réduire la proportion
de chemins entièrement corrects face au réseau. Graines 12001–12003,
4096 scènes train E8q, 1024 tests exacts +10000 et 1024 passages
proches +20000, poids égaux. Réserver +30000 et +40000 pour la
suite. Garder les 82 paramètres, Adam et 350 mises à jour E8s.
Aucun réglage sur les tests.

Trois images 32×32. Intensité E8s et trois canaux synthétiques
uniformes par objet, bruit gaussien σ=0,10 par canal et instant,
fond nul dans les canaux additionnels. Marquage initial seul.
Extraire la couleur aux deux maxima d'intensité, sans fournir
l'identité suivante. Pour chacune des quatre associations E8s,
ajouter au coût conjoint 0,3 fois la somme des résidus quadratiques
à la couleur moyenne de chaque chemin divisée par 0,10². Coefficient
fixé heuristiquement. Comparer à couleur seule et vitesse plus
couleur. Contrôles appariés sans réentraînement, couleurs latentes
identiques ou échangées au dernier instant. Égalités partagées,
fusions et erreurs de détection valent zéro. L'association utilise
les trois images, pas de prévision de couleur future.

### E10b — borner l'influence de la couleur

Après E10a, tester sur les scènes réservées si la couleur peut
départager les chemins géométriquement proches sans imposer un
changement d'identité à grande marge. Même entraînement déterministe
et mêmes graines, tests exacts +30000 et proches +40000. Pour
chaque scène ramener le coût couleur minimum à zéro et diviser
par le maximum de 1 et de son étendue. L'écart maximal ajouté
est donc une unité quadratique de mouvement. Même borne pour
vitesse et réseau. Par graine, gain d'identité totale du réseau
borné sur réseau seul d'au moins deux points en couleur stable,
perte au plus cinq points si échange et au plus un si identique.
Aucun balayage de seuil. Le coût reste heuristique.

### E10c — mouvement courbe sur quatre images

Hypothèse avant calcul. Le réseau à deux déplacements passés
gagne au moins un point d'identité totale sur chacun des témoins
vitesse, accélération et régression linéaire avec la même couleur
bornée, pour chaque graine sur couleurs stables sans choc. Contrôle
de robustesse, sous échange final la borne récupère au moins dix
points sur couleur brute pour le réseau. Évaluer aussi sans couleur,
avec couleur identique et sous choc imprévisible, sans sélection.

Graines 12101–12103. Physique E8u, instants −3, −2, −1, +1.
4096 trajectoires hors croisement arrondies au demi-pixel physique
(pas 0,5), préfixes associés au train. Régression E8u et réseau
4→16 tanh→2, Adam 350 pas de 128, taux 0,003, erreur quadratique
de déplacement. Test +10000 sur 1024 croisements par graine
appariés avec et sans choc. Réserver +20000 pour la suite.
Images 48×48, marquage initial E8s, couleurs E10a. Huit chemins,
même pénalité de variation de vitesse passée pour tous (somme des
carrés des différences de déplacements successifs), plus erreur
quadratique finale des deux pistes et coût couleur E10a ou E10b.
Fusions et erreurs de détection valent zéro. Crédit partagé à 1e−5.

### E10d — apprendre le classement des chemins

E10c échoue sur les trois graines. Sur tests réservés +20000,
comparer deux réseaux identiques initialisés à l'identique sur
les mêmes 4096 croisements train (graines 12201–12203), arrondis,
hors fusions, sans couleur au train. Même Adam et mêmes tirages.
L'un ajuste le déplacement de la cible vraie comme E10c. L'autre
minimise l'entropie croisée sur les huit chemins (logits opposés
aux coûts de mouvement avec pénalité passée). Entraînement supervisé
avec ordre canonique des pistes, toutes les permutations sont
énumérées et scorées par le même réseau sans indice de rang.
Test sur pixels avec ordre des maxima. Seule la comparaison interne
isole la perte. Critère par graine en couleur stable bornée sans
choc, gagner au moins un point sur le réseau de régression et
au moins égaler la vitesse constante. Contrôles de couleur et
choc identiques à E10c. Ne pas modifier le poids couleur.

### E10e — effet de la résolution à champ constant

Hypothèse avant mesure. L'arrondi pénalise les différences secondes.
Sur chaque graine, de 48 à 192 pixels de côté, exiger une baisse
d'au moins 40 % de la RMSE d'accélération sur historique correct
et un renversement du classement d'identité avec couleur bornée
sur scènes visibles aux trois résolutions (accélération derrière
vitesse à 48, devant à 192). Secondaire, comparer le réseau 48 gelé
et le réseau adapté à chaque résolution à la vitesse et à la
régression linéaire adaptée. Ne pas modifier le nombre de paramètres.

Graines 12301–12303, 4096 trajectoires train E10c par graine,
1024 croisements sans choc à +10000. Réserver +20000. Même champ
de 24 unités, grilles 48/96/192, observations continues, couleurs
stables et bruit couleur appariés. Fond d'intensité nul, deux
intensités finales égales, marquage seulement au départ. Huit
chemins E10c avec et sans borne de couleur (témoin sans couleur).
Rapporter fusions, erreurs du détecteur, identité totale et sur
intersection visible, erreur euclidienne quadratique moyenne sous
racine vers la position finale continue bruitée de la cible avec
historique arrondi correctement associé sur les 1024 scènes.

### E10f — apprendre une correction de vitesse

Après E10e, tester si le réseau utilise mieux les deux déplacements
quand une voie fixe fournit déjà deux fois le dernier déplacement.
Même réseau initialisé à l'identique, mêmes minibatchs, 114 paramètres
entraînables. Apprentissage sur le résidu par ajout de la vitesse
à la sortie avant calcul de la perte. Comparer à prédiction directe,
régression linéaire et vitesse. Graines 12401–12403, même générateur
et effectifs E10e, test +20000, grilles 48 et 192. Sans choc. Par
graine à 192, exiger au moins deux points sur le réseau direct en
identité totale avec couleur bornée, au plus un point de retard sur
la régression linéaire et baisse de RMSE d'au moins 15 % face au
réseau direct. À 48, perte maximale d'un point sur réseau direct.
Pas de modification du nombre d'itérations ni de réglage par grille.

### E10g — réplication et choc sur un nouveau lot

Après E10f, conserver les trois paires de réseaux à 192 (mêmes
graines et réentraînement déterministe, aucune mise à jour sur test).
Nouveau test +30000 de 1024 scènes par graine, sans et avec choc
E8u à l'instant final, même historique, mêmes couleurs. Réplication
sans choc si gain d'identité totale bornée d'au moins deux points
sur le réseau direct. Transfert sous choc si gain d'au moins un
point sur le direct et perte au plus un point sur le linéaire.
Critère conjoint par graine. Les gains sont aussi rapportés sans
couleur. Ce test ne change pas la résolution, il ne mesure pas
l'anticipation d'un choc indépendant du passé.

### E10h–i — freinage dépendant de la vitesse

Protocole avant mesure. Déplacement discret d, puis d/(1+k‖d‖)
au pas suivant. Deux objets de vitesses initiales indépendantes
uniformes par axe dans [−2,5, 2,5], observations aux instants
0, 1, 2 et 4, intersection au temps 3 pour le test, centres
uniformes dans [−3,3]², bruit de position σ=0,03. Train hors
croisement, 4096 scènes, k équiprobable 0,04 ou 0,24, aucun
exemple à 0,14. Graines 12501–12503. 1024 scènes par graine à
+10000 appariées entre k, grilles 48 et 192, couleur E10e et
même pénalité de chemin. Réserver +20000. Les directions restent
rectilignes, la vitesse décroît non linéairement.

E10h. Comparer réseau direct et correction neuronale E10f (114
paramètres), régression linéaire (8), vitesse constante et formule
analytique itérée depuis le dernier déplacement mesuré. Seule
cette dernière reçoit le vrai k, à titre de référence informée.
Par graine à k=0,14 et 192, succès si la correction réduit la RMSE
de position avec historique correct d'au moins 10 % face au
linéaire et au direct, sans perdre plus d'un point d'identité
totale face au linéaire avec couleur bornée.

E10i. Sur les mêmes scènes, ajuster par moindres carrés quatre
poids scalaires communs aux deux axes sur d₁, d₂, ‖d₁‖d₁, ‖d₂‖d₂.
Ablation à deux poids sans termes de norme. Succès à 192 et 0,14
si RMSE au moins 5 % sous l'ablation, au plus 105 % du réseau
corrigé et identité bornée à un point au plus sous ce réseau.
Cas 48 et intensités vues secondaires. Mesurer le CPU de prédiction
sur 1024 historiques préparés, hors rendu et association, un fil,
cinq échauffements puis médiane de sept séries de 50 appels.

### E10j — interpolation décentrée et extrapolation

Après E10i, tester si le gain radial repose sur le milieu des
deux intensités. Conserver les ajustements de 192 pixels, mêmes
graines et réentraînement déterministe. Scènes +20000, 1024 par
graine, appariées entre k=0,09 et 0,19 inédits. Stress k=0,34 hors
intervalle. Ajouter le témoin physique avec k fixé à 0,14 pour
tous les cas, sans accès à la vraie valeur. Par graine, aux deux
intensités intérieures séparément, exiger une RMSE du modèle
radial au moins 10 % sous le linéaire et sous le réseau corrigé,
avec au plus un point de perte d'identité sans couleur face à
ce dernier. Mesurer aussi la RMSE du réseau direct et celle du
témoin informé. Aucun réajustement après lecture des résultats.

### E10k — identifier le freinage individuel

Avant calcul. Loi E10h, k uniforme indépendant par objet entre
0,04 et 0,24, train 4096 scènes hors croisement, test 1024
croisements +10000 par graine 12601–12603. Réserver +20000 et
les changements de direction. Grilles appariées 48 et 192, couleurs
stables E10h. Comparer aux modèles E10h réentraînés sur ce train
continu. Historique correctement associé pour les erreurs physiques.
Les huit chemins concurrents sont évalués sans identités fournies.
Le vrai k est limité aux diagnostics sur historique correct.

Noter a et b les normes des déplacements successifs. En l'absence
de bruit, k=1/b−1/a. Écrêter dans le support connu, repli à 0,14
si une norme est nulle. Estimation stabilisée par interpolation entre
cette valeur et 0,14, poids de la mesure τ²/(τ²+V), τ²=0,20²/12.
Approximation au premier ordre V=2σ²(a⁻⁴+b⁻⁴+a⁻²b⁻²) tenant
compte du point commun. σ²=0,03²+(24/côté)²/12. Comparer à k
fixe, inversion écrêtée et k vrai. Diagnostic sans arrondi avec
le bruit de position seul. Faible vitesse si premier déplacement
continu observé inférieur à 1 en norme, même masque entre grilles.
Par graine à 192, viser une RMSE de k au moins 10 % sous inversion
et 10 % sous constante, sans hausse face à inversion à faible vitesse.

### E10l — corriger les mesures avant extrapolation

Sur les mêmes scènes, utiliser k stabilisé puis projeter les deux
déplacements sur la loi estimée. Si d et e sont les déplacements,
f(d)=d/(1+k‖d‖), r=e−f(d). Dans chaque direction propre de la
jacobienne de f, corriger d par (1+2j)r/[2(1+j+j²)] où j vaut
(1+ka)⁻² le long de d et (1+ka)⁻¹ transversalement. Ce coefficient
minimise localement l'erreur quadratique après linéarisation pour
un k fixé, avec covariance −σ² des erreurs de déplacements.
Reconstruire la dernière position par moyenne des trois positions
propagées et extrapoler deux pas. Approximation car k est estimé
sur les mêmes mesures. Témoins projetés à k fixe et à k vrai
(ce dernier uniquement pour le diagnostic). Succès par graine à
192 si RMSE de position au moins 10 % sous le modèle à quatre
poids et sous extrapolation stabilisée non projetée, sans perte
de plus d'un point d'identité avec couleur face aux quatre poids.
Rapporter aussi le coût E10h et les résultats à 48.

### E10m — coupler les deux normes à faible coût

Après E10l, ajouter au modèle à quatre coefficients les termes
‖d₁‖d₂ et ‖d₂‖d₁. Ils permettent à la vitesse mesurée sur un pas
de pondérer l'autre déplacement. Apprentissage direct du déplacement
futur par moindres carrés, mêmes données et cibles que le modèle
à quatre poids. Regrouper les facteurs en deux scalaires avant
multiplication en inférence. Graines 12701–12703, train 4096,
test 1024 à +20000 par graine, mêmes lois individuelles E10k.
Exiger par graine à 192 une baisse de RMSE d'au moins 5 % face
aux quatre poids, une RMSE au plus 105 % de la projection E10l,
un temps médian par lot inférieur à la moitié de celui de la
projection et au plus un point de perte d'identité avec couleur
face aux quatre poids. Contrôle secondaire à 48 et mesure du
coût des quatre poids avec le même regroupement. Aucune sélection
de degré sur le test. Réserver les virages pour la suite.

### E10n–o — virages et détection d'un changement de direction

Avant mesure. Reprendre le freinage individuel E10k. À chaque pas,
après freinage, tourner le vecteur déplacement d'un angle constant.
Signes opposés par objet, signe cible aléatoire. Croisement au
temps 3, observations 0,1,2,4. Train hors croisement 4096 scènes
par graine 12801–12803, amplitudes équiprobables 0, 15, 35 degrés.
Test +10000, 1024 scènes appariées entre ligne droite et 25 degrés
inédits, grilles 48 et 192, couleur stable. Réserver +20000.
Les prédicteurs ne reçoivent ni angle, ni signe, ni k.

E10n. Estimer l'angle signé des deux déplacements par atan2 du
déterminant et du produit scalaire, zéro si un déplacement est nul.
Borner à ±45°. Reprendre E10l en tournant le premier déplacement
dans le repère du second, puis remettre le premier corrigé dans son
repère pour reconstruire la position. Tourner les déplacements
prédits d'une puis deux fois l'angle. Comparer à l'ablation sans
rotation E10l, vitesse, régressions E10h–m et réseaux direct et
résiduel entraînés sur le mélange. Succès à 192 par graine si
RMSE en virage au moins 30 % sous E10l, au plus 105 % des six
poids et identité totale avec couleur au plus un point sous E10l.

E10o. Ignorer la rotation si |angle brut| ne dépasse pas le maximum
de 7,5° et deux écarts types approchés. Variance au premier ordre
sous ligne droite 2σ²(1/a²+1/b²+1/(ab)), a et b normes des pas,
σ² comme E10k. À 192, exiger par graine une RMSE en ligne droite
au plus 110 % de E10l, une réduction d'au moins 15 % face à E10n
en ligne droite et une RMSE en virage au plus 110 % de E10n.
Grille 48 secondaire. Rapporter taux de rotation activée sur vrais
préfixes et coût E10h. Les associations utilisent les huit chemins
E10c avec la même pénalité de changement de vitesse pour tous.

### E10p — pondération continue de la rotation

Après l'échec du seuil E10o en ligne droite, utiliser une loi
approchée à deux composantes. Probabilité a priori 1/3 de ligne
droite, sinon angle gaussien centré de variance T égale à la
moyenne des carrés de 15 et 35 degrés en radians. Si V est la
variance E10o et z l'angle brut, le log du rapport des probabilités
virage/droite vaut log(2) + log(V/(V+T))/2 + z²T/(2V(V+T)).
Multiplier z par la probabilité de virage et T/(V+T), puis borner
à ±45°. Approximation de bruit gaussien, pas de prétention à une
calibration sur des images réelles.

Nouvelles graines 12901–12903, +20000 pour le test, mêmes effectifs,
grilles et modèles E10n. À 192, exiger par graine une RMSE en
ligne droite au moins 5 % sous E10o et à 25 degrés au plus 105 %
de E10n. Stress de virages faibles à 10 degrés inédit sans réglage.
Les temps CPU mesurent séparément les prédicteurs comme dans E10h.

### E10q — deux coefficients pour la courbure

Protocole avant mesure. Graines 13001–13003, train 4096 scènes
E10n hors croisement, 1/3 de lignes droites, sinon amplitude uniforme
entre 0 et 35 degrés, sens opposés. Tests +10000, 1024 croisements
par graine, angles continus entre 0 et 35 degrés, contrôle apparié
à zéro et stress de virage interrompu après t=2. Même préfixe et
même bruit pour les deux futurs, freinage maintenu. Grilles 48 et
192. Réserver +20000. Même borne de couleur et coûts E10n.

Ajouter aux six colonnes E10m les vecteurs a et b des deux pas
multipliés par 1−cos(angle), nul si un pas est nul. Ajuster les
huit poids conjointement par moindres carrés. Comparer à six poids,
rotation explicite, vitesse et réseaux. À 192, succès par graine si
RMSE en virage au moins 10 % sous six poids, au plus 115 % de la
rotation explicite, perte d'identité avec couleur au plus un point
sur six poids, pas plus de 5 % de hausse de RMSE en ligne droite
sur six poids et temps de prédiction inférieur à la moitié de la
rotation E10n. Mesure CPU E10h, hors rendu et recherche des chemins.

### E10r — deux futurs indiscernables depuis le préfixe

Sur les mêmes scènes, comparer le modèle E10q à huit poids ajustés
sur la moyenne des deux destinations train (même nombre de préfixes).
À t=2, l'objet conserve son freinage mais cesse de tourner ou poursuit
son virage, à parts égales. Aucune étiquette de futur à l'inférence.
Pour deux cibles finales y et z, la moyenne des erreurs quadratiques
d'une prédiction p vaut ‖p−(y+z)/2‖² + ‖y−z‖²/4. Le second terme
donne un plancher pour tout prédicteur ponctuel commun sur ces paires.
Il ne s'applique pas à l'identification après observation finale.
À 192, exiger une baisse de RMSE du mélange d'au moins 15 % face à
E10q et une RMSE au plus 115 % du plancher sur chaque graine.
Rapporter le coût sur les virages poursuivis. Ce mélange est artificiel.

### E10s — conserver deux hypothèses

Après E10r, nouvelles graines 13101–13103, train 4096 et test +20000
1024 scènes appariées. Même loi. Ajuster deux sorties de huit poids
aux destinations poursuite et arrêt de rotation. Partager les huit
caractéristiques et ne fournir aucune information future au test.
Distribution à deux points équiprobables contre prévision unique
de leur milieu, contre poursuite seule et contre deux copies du
milieu. Évaluer par score d'énergie E‖X−y‖−½E‖X−X'‖ avec X et X'
indépendants de même distribution prédite. Pour deux points, moyenne
des distances à la cible moins un quart de leur séparation. Plus
faible est meilleur. Aucun choix de la meilleure branche après coup.

Succès par graine à 192 si baisse d'au moins 10 % du score moyen
face au milieu dans le mélange 50/50 et baisse d'au moins 5 %
quand chaque cas représente tour à tour 80 % du mélange, sans
changer les poids. Contrôles secondaires à 48, sur droites et sur
chaque futur pur. Rapporter le coût de projection des caractéristiques
vers les deux sorties avec construction des caractéristiques incluse.
Ne pas confondre ce score avec la RMSE ou l'identité après détection.

### E10t — une seule destination observée

Hypothèse avant calcul. Les huit caractéristiques E10q suffisent
à apprendre deux sorties équiprobables sans étiquette de branche.
Graines 13201–13203, 4096 scènes train E10q, une seule destination
choisie avec probabilité 1/2 par préfixe et graine indépendante
+40000. Seul le témoin E10s reçoit les deux futurs ordonnés.
Test +10000 sur 1024 nouvelles scènes appariées, historique correct,
grilles 48 et 192. Réserver +20000. Aucune entrée d'apparence.

Ajuster la moyenne par moindres carrés, blanchir les huit colonnes
par Cholesky sur train uniquement. Initialiser deux copies de la
moyenne avec perturbations opposées gaussiennes σ=0,02, Adam
500 pas de 256 exemples, taux 0,01, score d'énergie E10s. Replier
le changement de base dans les 16 coefficients pour l'inférence.
Contrôle sans perturbation, mêmes minibatchs. Aucun choix de sortie
a posteriori pour le score. Mesurer aussi la séparation moyenne
et son rapport à la séparation réelle, la corrélation des distances
et le score sur droites. Mesurer le CPU comme E10h.

À 192, succès par graine si le score d'énergie du mélange 50/50
baisse d'au moins 15 % face à la moyenne apprise, reste au plus
à 110 % du témoin E10s et si le rapport des séparations est dans
[0,7, 1,3]. Vérifier que les sorties identiques sans perturbation
restent confondues. Les deux futurs du simulateur servent à la
sélection de la cible, au témoin et à la mesure, jamais ensemble
à l'optimisation du candidat. Sauvegarder ses coefficients.

### E10u — direction des deux hypothèses

Après E10t, geler et recharger les poids JSON sans entraînement.
Nouveau test +20000 sur 1024 préfixes par graine, mêmes grilles.
Contrôle par rotation à 90° autour du milieu prédit, qui conserve
la distance entre prédictions. Séparer les paires distantes d'au
moins une unité physique et les lignes droites, sans utiliser ces
étiquettes à l'inférence. Sur toutes les courbes, exiger à 192 une
baisse du score d'énergie d'au moins 15 % face au contrôle tourné.
Sur les paires distantes exiger au moins 80 % des axes à moins de
20° de l'axe réel (modulo 180°, sortie confondue = échec) et une
erreur moyenne d'appariement bijectif au moins 25 % sous le contrôle.
Cette erreur diagnostique compare les deux affectations complètes
après coup, sans sélectionner la destination la plus proche seule.
Sur les droites, mesurer les écarts prédits supérieurs ou égaux
à une unité. Les identités de branche ne sont pas imposées.

### E10v — un futur rare et deux sorties à poids fixes

Avant mesure. Graines 13301–13303, simulateur E10t, 4096 scènes
train par graine. Deux régimes appariés, poursuite à 20 ou 80 %,
une seule suite observée sans étiquette. Réentraîner E10t à
poids égaux dans chaque régime. Calibration sur 2048 autres
historiques +10000 et une suite quantifiée par historique au même
taux, test +20000 sur 1024 paires inédites pondérées selon le
régime. Réserver +30000. Grilles 48 et 192. Même tirage de choix
entre grilles. Aucune mise à jour sur test.

Pour p masse de la sortie 0, d₀ et d₁ distances à la cible et D
distance entre sorties, minimiser la moyenne de
p d₀ + (1−p) d₁ − p(1−p)D. Solution globale bornée dans [0,1],
p = 1/2 + moyenne(d₁−d₀)/(2 moyenne(D)), repli à 1/2 si D nul.
Une permutation globale des sorties transforme p en 1−p.
Succès E10v par graine à 192 si, dans les deux régimes, baisse
du score d'énergie d'au moins 5 % face au même modèle à poids
égaux et hausse du score conditionnel rare de 25 % au plus.

### E10w — réutiliser les deux destinations apprises à parts égales

Recharger les matrices E10t des graines 13201–13203 dans l'ordre,
geler la géométrie et calibrer la seule masse p sur les mêmes
scènes de calibration E10v. Comparer à ces mêmes matrices à 50/50.
Par graine et pour les deux régimes à 192, demander au moins 5 %
de baisse du score global face à la version gelée à poids égaux
et un score rare au moins 10 % sous E10v calibré, sans dépasser
105 % du score global E10v calibré. Les jeux d'entraînement des
deux géométries diffèrent. Comparaison de stratégies de transfert,
sans isolation stricte de l'effet de fréquence au train.

Rapporter séparément les scores rares et fréquents, la séparation
relative et, sur paires réelles distantes d'au moins une unité,
la fraction des cas où les deux futurs ont des prédictions les
plus proches distinctes (égalité = échec). Ce diagnostic utilise
les vérités après coup, jamais pour la décision. Les poids calibrés
sont des masses des points prédits, pas des probabilités identifiées
des événements physiques.

### E10x — apprendre simultanément destinations et masse

Après E10v–w, tester un entraînement conjoint sans préentraînement
équilibré. Graines 13401–13403, 4096 scènes train, test +20000,
1024 préfixes par régime, même simulation, grilles et taux E10v.
Référence E10t réentraînée sur le régime déséquilibré. Même
initialisation, mêmes minibatchs et 500 pas Adam à 0,01. Ajouter
un seul logit global initialement nul, sigmoïde donnant p, et
optimiser le score pondéré. Aucune calibration ultérieure ni
étiquette de futur. Comparer à l'apprentissage à p=1/2 sans
calibration pour isoler l'effet du paramètre supplémentaire.

À 192, demander par graine dans les deux régimes un score rare
au moins 10 % inférieur au témoin, score global au plus 105 %
du témoin et au moins 90 % de préférences distinctes sur paires
distantes. Enregistrer les 16 coefficients et le poids de la
première sortie. La permutation complète des deux branches
accompagnée de p vers 1−p ne change pas la prévision.

### E10y — isoler fréquence et bruit de destination

Avant mesure. Graines 13501–13503, grille 192. Train 4096 scènes
E10t, calibration +10000 sur 2048 et test +20000 sur 1024 paires,
réserver +30000. Même préfixe, initialisation aléatoire relative
à la moyenne et minibatchs par graine. Comparer un modèle entraîné
avec taux de poursuite 0,5 à deux modèles entraînés aux taux 0,2
et 0,8. Une seule suite par exemple au train et en calibration.
Sélection imbriquée par même tirage uniforme. Calibration E10v
de chaque géométrie au régime évalué. Trois variantes appariées :
bruit de base commun, bruit gaussien supplémentaire σ=0,30 sur la
destination de poursuite ou sur celle d'interruption, même tirage
appliqué au train, en calibration et au test via flux indépendants
entre lots. Pas de modification des préfixes.

Hypothèse par graine sans bruit ajouté : même à fréquence équilibrée,
le score d'énergie de poursuite à masses égales est au moins 10 %
plus élevé que celui d'interruption. À fréquence 20 % de poursuite,
entraîner la géométrie à 50/50 doit réduire d'au moins 10 % le score
rare après calibration face à l'entraînement déséquilibré. Ajouter
le bruit à l'interruption plutôt qu'à la poursuite doit diminuer
l'écart poursuite moins interruption d'au moins 0,10 en entraînement
équilibré à masses égales. Mesurer aussi la distance au candidat
le plus proche par destination (diagnostic de géométrie uniquement).
Conserver les coefficients équilibrés sans bruit ajouté pour E10z.

### E10z — changement de fréquence en ligne

Après E10y, recharger ses trois matrices équilibrées sans bruit
supplémentaire, 192 pixels. Flux inédits +30000 de 2048 scènes
indépendantes, avec une seule issue quantifiée révélée après la
prévision. Quatre blocs de 512, taux de poursuite 20/80/20/80 %
et ordre inverse. Contrôle stationnaire à 50 %. Préfixes et tirages
uniformes appariés entre flux. Le modèle ne reçoit ni les dates
de transition, ni les taux, ni les étiquettes. Deux statistiques
par scène, différence des distances aux deux prédictions et leur
séparation. Formule E10v sur les 64 observations précédentes
contre historique complet et poids fixes 50/50. Régularisation
commune par huit pseudo-observations de séparation unitaire à
masses égales. Variante secondaire bornée à [0,30, 0,70].

Évaluation par score d'énergie espéré sur les deux futurs aux
taux locaux, aucun des deux futurs à venir utilisé pour choisir
les masses. Par graine, dans chacun des deux ordres, viser un gain
global d'au moins 5 % sur 50/50 et sur historique complet, et
au plus 3 % de perte face à 50/50 en stationnaire. Rapporter
séparément les 64 premiers pas après chaque bascule hors démarrage,
le reste des blocs hors 64 premiers pas, le score rare et le
score observé. La fréquence évolue entre scènes, pas dans la
trajectoire d'un même objet.

## E11a et E11b — adaptation sous contrainte

Hypothèse exploratoire pour chaque méthode et chaque graine E10y
gelée (16 coefficients) : gagner au moins 2 % sur le score d'énergie
espéré face à 50/50 avec au plus 10 % de dégradation moyenne sur le
futur localement rare dans **chaque** flux variable et au plus 1 %
en stationnaire. Seuils de recherche choisis avant mesure. Comparer
aussi à E10z (64 derniers résultats mesurés sur grille 192).

E11a ramène la masse E10z vers 0,5 par un facteur dans {0, 0,05, …, 1}.
Par graine, minimiser le score moyen variable sous les deux plafonds
pour tous les flux de calibration (20/80 et inverse, blocs 256 et
512, témoin 50/50). E11b borne directement l'écart à 0,5 par
(sqrt(1,10) − 1)/2. En effet, pour les distances a,b au résultat et
D entre prédictions, S(0,5) = (a+b)/2 − D/4 ≥ D/4 et
S(0,5+δ) − S(0,5) = δ(a−b) + δ²D ≤ (|δ|+δ²)D.
La borne protège donc chaque résultat, même hors distribution, pour
ce score et ces mêmes positions. Elle ne garantit aucun gain moyen.

Flux synthétiques de 4096 scènes appariées, mêmes tirages uniformes
entre variantes et ordres. Calibration graine +40000, test +80000,
uniformes respectivement +140000 et +180000. Test sur blocs 128 et
1024, fréquences minoritaires 15 % et 30 %, deux ordres, plus 50/50.
Rapporter aussi le score réalisé et les 64 premiers pas après bascule
hors démarrage. Aucun réajustement sur ces flux de test.

## E11c — fréquence connue, positions gelées

Hypothèse : même avec la fréquence exacte de chaque bloc, la borne E11b
empêche 2 % de gain quand la minorité vaut 30 %. Tester aussi si une
contrainte moyenne permet de satisfaire tout le critère E11a–b. Réutiliser
les seuils (gain ≥ 2 %, perte rare ≤ 10 % par flux, stable ≤ 1 %),
les 16 coefficients E10y et les neuf scénarios E11a–b. Nouvelles scènes
de calibration (16384, graine +220000) et de test (4096, graine +320000,
uniformes +420000). Comparer 50/50, E11b causal, oracles libre, borné,
et à budget moyen de 10 % ou 9 % (marge de transfert). Ces oracles
connaissent le taux, jamais le tirage courant. Aucun réglage sur test.

Pour chaque taux r et cible i, noter L_i la moyenne de la différence
des distances à la première et seconde position et D leur séparation
moyenne. Le surcoût à écart δ de 0,5 est L_i δ + D δ².
Projeter −(r L_1 + (1−r) L_2)/(2D) sur le domaine permis, en résolvant
pour la variante moyenne L_rare δ + D δ² ≤ budget × score rare initial.
Calibrer séparément par taux. En test, majorer aussi la réduction possible
sous borne ponctuelle h de E11b par h × somme sur les régimes des
valeurs absolues des sommes des termes linéaires espérés, divisée par
le score total 50/50 (terme quadratique positif ignoré). Ce certificat
ne concerne que les masses constantes par taux dans cet intervalle.

## E11d — adaptation en ligne sans taux fourni

Hypothèse par fenêtre (16 et 64) : atteindre sur chaque flux variable
au moins 2 % de gain espéré contre 50/50, dégrader le score moyen du
futur rare de 10 % au plus et le témoin stable de 1 % au plus. Fixer
les deux extrêmes par les solutions E11c à 9 % aux taux 0 et 1 sur
16384 scènes indépendantes (+520000 par graine E10y). Inclure 0,5 dans
l'intervalle. Borner E10z à cet intervalle après chaque mise à jour.
Aucune fréquence, durée ou frontière fournie en ligne. Tester sur les
neuf régimes E11c avec nouvelles scènes (+620000) et tirages (+720000).
Comparer aussi à E11b causal et à la sélection de l'extrême par taux
connu. Mesurer les choix du mauvais côté de 0,5 relativement à ce
dernier pendant les 64 pas après bascule hors démarrage et le reste,
égalité comptée séparément sur l'ensemble du flux.

Chronométrer les deux fenêtres sur les 4096 observations stationnaires
converties en coordonnées Python, médiane de cinq passages après chauffe.
Temps CPU par pas avec lecture de masse, distances et mise à jour,
hors prédiction des positions, grille, conversions et évaluation.

## E11e — sélection causale entre deux mémoires

Hypothèse : utiliser temporairement 16 observations quand les fenêtres
16 et 64 favorisent des branches opposées améliore le gain moyen face
aux deux fenêtres fixes. Conserver les deux historiques. Déclencher après
2, 4 ou 8 oppositions consécutives, utiliser la courte pendant 32 pas
y compris celui de la décision, remettre le compteur à zéro puis revenir
à 64. Aucun taux ni instant de bascule fourni. Limites E11d calibrées
sur 16384 scènes (+820000). Par graine, choisir la persistance minimisant
le score espéré moyen variable sur les flux de calibration E11a (+920000),
sous plafonds rare 10 % et stable 1 %, sinon repli sur 64. Tirages à
+100000 par rapport aux scènes. Tester sur nouveaux flux E11d (+1120000)
avec critères E11d par flux (gain ≥ 2 % sur 50/50, rare ≤ +10 %, stable
≤ +1 %). Compter les alertes sur le témoin stable et mesurer le délai
jusqu'au premier déclenchement dans les 64 pas après bascule, avec
nombre de bascules sans alerte. Ce délai ne prouve pas une détection
correcte. Mesurer aussi la part du temps passée en mémoire courte.

## Comparaison vidéo proposée après E11e — réutiliser un encodeur gelé

Candidat à évaluer, sans adoption à ce stade : V-JEPA 2.1 ViT-B/16
(80 M de paramètres annoncés, résolution 384), Mur-Labadia et al.,
[arXiv:2603.14482](https://arxiv.org/abs/2603.14482), [dépôt et poids
officiels](https://github.com/facebookresearch/vjepa2), consultés
le 17 décembre 2026. Avant toute exécution, vérifier la licence applicable
au fichier de poids et au code, figer révision et empreinte, mesurer
la faisabilité CPU sur un extrait. Aucun poids dans le dépôt.

Question : pour anticiper une frappe dans les 200 ms suivantes,
la représentation préentraînée apporte-t-elle un gain utile sur les
caractéristiques compactes du projet ? Première étape, constituer
un petit banc temporel avec les annotations historiques E7, vérifier
les horodatages et séparer les enregistrements par session. Réserver
des sessions inédites pour la confirmation. Aucune image ni piste
sonore postérieure à la coupure dans l'entrée, y compris au moment de
l'encodage. Comparer à historique identique une référence constante,
le mouvement visuel léger et l'encodeur gelé avec la même famille de
classifieurs linéaires. Comparer ensuite chaque variante avec et sans
audio, puis mesurer l'apport d'une mémoire si un signal exploitable
existe. Ne jamais injecter les annotations réelles en ligne.

Fixer avant le test les partitions, horizons, seuils et budgets sur
validation. Rapporter précision moyenne par film (AP), rappel à taux
de fausses alertes fixé, temps CPU total et par extrait avec et sans
cache, pic mémoire et coût de stockage. Distinguer coût initial et coût
récurrent. La sortie de l'encodeur ne fournit pas directement les deux
positions E11, une comparaison directe des scores serait invalide.

## E12a — référence visuelle avant comparaison à un encodeur gelé

Greatest Hits, Owens et coll., CC BY 4.0, mêmes extraits et annotations
dérivées E7k et E7m, SHA-256 vérifiés. Douze films historiques, donc
exploration uniquement. Dates jusqu'au 23 septembre 2015 inclus pour
ajuster, 24 septembre pour valider, suivantes pour évaluer. Aucun
découpage d'un film entre partitions. Une décision toutes les 100 ms
depuis 2 s jusqu'à 40 s ou fin du support moins 200 ms. Huit images
consécutives de PTS strictement antérieur à t. Cible : au moins un hit
dans [t,t+200 ms). Pas de son. Régression ridge déterministe sur les
sept différences absolues moyennées sur une grille 2×3, standardisation
train, pénalité 0,1 sur la perte moyenne, intercept libre. Comparer à
prévalence constante et au même modèle avec un seul mouvement global
par différence. AP par film avec ex æquo groupés. Seuil minimal donnant
≤ 10 % de fenêtres négatives signalées sur validation groupée, appliqué
tel quel au test. Rappel par fenêtre, pas par événement. Hypothèse :
gain AP macro ≥ 0,03 sur constante, supérieur au global et taux de faux
positifs test ≤ 15 %. Conserver toutes les fenêtres, aucune sélection
sur les résultats. CPU, coût de décodage et pic RSS documentés.

### E12b — provenance et compatibilité

[PyAV 16.1.0](https://pypi.org/project/av/16.1.0/) sous BSD-3-Clause,
dépendance facultative pour le décodage. Pour V-JEPA 2.1, [révision
Meta examinée](https://github.com/facebookresearch/vjepa2/tree/204698b45b3712590f06245fbfba32d3be539812),
arXiv:2603.14482. README sous section License, majorité du projet
MIT et trois utilitaires Apache 2.0. Pas de mention séparée identifiée
pour le fichier ViT-B/16 dans cette section. Dans cette révision,
[src/hub/backbones.py](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/src/hub/backbones.py)
définit l'URL de base active sur localhost:8300. Utiliser uniquement
l'URL HTTPS du README pour le contrôle de métadonnées. Clé indiquée
ema_encoder, configuration 64 images par défaut, taille 384, tubelets
de 2. L'entrée de huit images reste à vérifier avec le modèle lui-même.

## E12c — faisabilité de V-JEPA 2.1 ViT-B/16 sur CPU

Sur le premier extrait d'ajustement E12b uniquement, vérifier la sortie
de l'encodeur EMA gelé pour 8 images RGB, forme attendue 1×2304×768,
valeurs finies et dispersion non nulle entre jetons. Comparer à l'ordre
inversé à pixels identiques (diagnostic de sensibilité, sans cible).
Un passage initial puis trois chronométrés, un fil CPU, float32, sans
gradient. Redimensionner le petit côté à 384 puis recadrer au centre,
normalisation ImageNet. Mesurer CPU, pic RSS et taille de la sortie.
Exclure téléchargement et décodage du temps de l'encodeur. Pas de score
d'anticipation ni de sélection sur test. Aucun ajustement aléatoire.
Source, licences et révision documentées en E12b. Essai ponctuel hors
suite ordinaire, aucune redistribution. Contrôler archive, taille, clés
et enregistrer le SHA-256 mesuré à la première acquisition officielle.

## E12d — plan pilote fixé avant les scores

Sur chacun des douze films E12a, conserver le tick positif médian
supérieur (indice n//2 après tri, unité 100 ms), puis le tick négatif
le plus proche à au moins 1 s, sans frappe dans [t−0,3 s,t+0,5 s),
priorité au plus ancien à égalité. Les annotations servent à construire
les paires uniquement, aucun temps absolu ni ordre de classe en entrée.
Décisions répertoriées dans reports/e12d_pairs.json. Sélection équilibrée
artificiellement, négatifs éloignés des frappes et souvent antérieurs,
biais de position possible. Coût projeté d'environ 95 s CPU pour les
24 passages, hors initialisation. Exécution ponctuelle et séquentielle.

Même découpage par date, prétraitements E12a et E12c. Comparer sur huit
images strictement passées le mouvement global, local et la moyenne
des jetons de l'encodeur gelé. Centrer chaque représentation sur le
train puis normaliser chaque exemple en norme L2, ridge avec biais
libre et pénalité 0,1 sur la perte moyenne, aucune recherche de seuil.
Mesurer la fraction de paires où la fenêtre positive est mieux classée
(égalité 0,5), rapporter validation et test séparément. Poursuivre vers
un essai plus large si au moins trois des quatre paires de test sont
correctes et si le résultat dépasse les deux témoins. Rapporter temps
et RSS. Quatre paires ne permettent aucune conclusion générale.

## E12e — triplets symétriques sur six autres films Greatest Hits

Garder les cinq paires train E12d et le même ridge. Tester les deux
mouvements et la dernière image grise réduite à 6×10. Pas de nouveau
téléchargement de modèle à cette étape. Exclure les films E7h/i/k/m,
E8a/b/c et leurs secondes de capture ainsi que les dates train E12d.
Ordre SHA-256 E12e, priorité aux dates inédites puis une vidéo par
date. Annotations E7k/m (même archive CC BY 4.0, Owens et coll.).
Avant mesure, fixer pour chaque film le tick positif médian supérieur
parmi ceux ayant deux témoins symétriques sans hit de −300 à +500 ms
(intervalle semi-ouvert), écart minimal de 1 à 3 s par pas de 100 ms.
Limiter les trois ticks à [2,2 s, 39,4 s] et au support décodé moins
500 ms. Exclure les films sans triplet, compter les exclusions. Aucune
entrée temporelle absolue ni comparaison entre extraits dans le modèle.
Comparer la note de la fenêtre positive aux deux témoins séparément,
égalité 0,5. Les règles plus tôt et plus tard valent chacune 50 % en
moyenne. Hypothèse par méthode de mouvement : sur au moins quatre films,
moyenne ≥ 2/3, chaque sens strictement au-dessus de 50 % et moyenne
supérieure à l'image fixe. Pilote, pas une mesure de rappel en continu.

## E12f — V-JEPA 2.1 sur les mêmes triplets

Après mesure des témoins, figer le manifeste E12e. Rejouer sans
sélection les dix fenêtres train et les dix-huit fenêtres test.
Même extraction EMA, moyenne des jetons et ridge que E12d. Critère
de préférence pour l'encodeur : dépasser strictement le mouvement
local en moyenne et dépasser 50 % dans chaque sens. Mesurer CPU et RSS.

## E12g — témoins proches et alertes en continu

Conserver le ridge E12e sur les cinq paires d'ajustement, calibrer
le seuil comme E12a sur les trois films du 24 septembre 2015
(au plus 10 % des fenêtres négatives signalées). Exclure les films
E12e et ceux de son historique, les secondes de capture associées et
les dates d'ajustement et de calibration. Même sélection que E12e,
sel E12g et distance symétrique minimale de 600 à 900 ms. Prévoir
jusqu'à six dates de test distinctes, au moins quatre pour conclure.
Comparer mouvement local, global, dernière image. Hypothèse locale :
au moins 2/3 des comparaisons, plus de 50 % par sens et mieux que
les deux témoins. En continu, toutes les fenêtres E12a des films
retenus, AP moyenne par film supérieure aux deux témoins et à la
prévalence moyenne de 0,03 au moins pour cette dernière, rappel
par fenêtre ≥ 20 % et taux de faux positifs ≤ 15 %. Distinguer
les fenêtres des alertes : après émission, bloquer 500 ms, même en
cas d'erreur. Une alerte est juste si au moins une frappe survient
dans [t,t+200 ms). Rapporter les fausses alertes par minute de
décisions. Chaque film repart à zéro. Aucun réglage sur test.

## E12h — effet de la distance à centre fixé

Diagnostic sur les six films E12g, mêmes cinq paires train, mêmes
coefficients recalculés sans ajustement supplémentaire. Pour chaque
tick positif (frappe dans les 200 ms), exiger quatre témoins à ±600
et ±1200 ms dans le support E12g. Analyse principale stricte : aucun
hit entre −300 et +500 ms autour de chaque témoin. Analyse secondaire :
aucun hit seulement dans les 200 ms à prédire. Celle-ci permet de
séparer les témoins dont l'historique contient une frappe (entre le
PTS de la première des huit images inclus et la coupure exclue).
Compter aussi les centres médians E12g retenus sans les remplacer.

Hypothèse : pour le mouvement local, le taux de classement correct
face au témoin postérieur augmente d'au moins 10 points à 1200 ms
et la marge positive moins témoin augmente sur une majorité stricte
des films éligibles. Au moins quatre films exigés. Moyennes par film
puis entre films, égalités à demi-point. Rapporter les deux sens,
les trois représentations, les exclusions et la différence des marges.
Les fenêtres peuvent se chevaucher, aucune inférence par tick indépendant.

## E12i — périodicité sonore et anticipation à 200 ms

Six autres films Greatest Hits sélectionnés comme E12g, sel E12i,
hors historique E12g inclus, sans condition de triplet. Au moins
quatre films pour conclure. Toutes les fenêtres des cinq films train
E12a, seuil par modèle sur les trois films du 24 septembre (≤10 %
de fenêtres négatives signalées), alertes espacées de 500 ms. Même
ridge E12a, pénalité 0,1. Aucune annotation en entrée. Comparer
mouvement local seul, dix niveaux RMS logarithmiques sur 200 ms,
puis ajout du temps depuis la dernière attaque sonore, puis ajout
du rythme. Marge de sécurité audio 60 ms avant décision. Attaque
si RMS sur 20 ms supérieur à trois fois la médiane des dix blocs
précédents et à 0,003, délai minimal 160 ms. Derniers trois intervalles,
période médiane, dispersion relative et indicateur de prochaine
attaque prévue dans les 200 ms modulé par cette dispersion.
Hypothèse : AP moyenne par film du rythme supérieure de 0,02 ou plus
à chacun des trois témoins, rappel fenêtre ≥20 %, faux positifs ≤15 %
et pas plus de fausses alertes par minute que l'audio court. Mesurer
le temps CPU, les exclusions, les marges par film et la couverture.
Aucune fusion des modalités.

## E12j — valeur de la phase et rappel par frappe

Réserver jusqu'à six films (sel E12j, sélection E12i hors historique
E12i inclus, dates distinctes de train et validation). Au moins quatre
films pour conclure. Même train, validation, caractéristiques et ridge
qu'E12i. Décomposer en audio court, ajout du délai, ajout de période
et dispersion, puis ajout de l'indicateur de phase E12i. Aucun apport
visuel au modèle. Décisions toutes les 100 ms, pause de 500 ms, marge
audio 60 ms. Apparier chaque alerte à la première frappe non attribuée
dans [t,t+200 ms), uniquement à l'évaluation. Dénominateur : toutes
les annotations hit dans l'union des fenêtres évaluées.

Sur validation groupée seulement, maximiser les frappes détectées sous
10 fausses alertes/min parmi tous les seuils observés et le silence.
Départager par moins de fausses alertes puis seuil le plus haut.
Hypothèse : ajouter la phase améliore le rappel groupé de 5 points
au moins face aux intervalles sans phase et augmente le rappel sur une
majorité stricte des films, tout en respectant le plafond en test.
Rapporter aussi AP par fenêtre, précision et coût CPU. Pas de réglage
sur les résultats de test.

## E12k — sensibilité au volume et transfert du seuil

Huit films de développement E12a uniquement, quatre dates. À chaque
tour, exclure une date. Sur les trois dates restantes, produire les
scores hors apprentissage de chacune en ajustant sur les deux autres.
Calibrer un seuil commun par méthode sur ces scores regroupés, règle
E12j à 10 fausses alertes/min. Réajuster le ridge sur les trois dates,
tester sans réajustement sur la quatrième. Conserver garde de 60 ms,
fenêtres, appariement et pause E12j. Comparer délai seul et phase,
chacun avec niveaux RMS bruts ou divisés par le RMS quadratique des
50 blocs précédents (1 s, préfixe disponible au démarrage, plancher
0,00001, premier bloc nul). Normalisation aussi avant détection de pics.

Hypothèse par variante : gain de rappel moyen par date ≥ 5 points,
hausse sur au moins trois dates et ≤ 10 fausses alertes/min regroupées.
Mesurer AP moyenne par film et rappel par date. À titre diagnostique,
calculer aussi le meilleur rappel au même budget en choisissant le
seuil sur la date évaluée (oracle optimiste exclu du critère).
Stress secondaire sur les mêmes pistes avec gain numérique constant
×0,25 et ×4 sans saturation, sans modifier entraînement ni seuil.
Réserver de nouveaux films pour confirmation.

## E12l — décomposition exploratoire après E12k

Même validation et mêmes huit films, sans nouvel échantillon de test.
Intervertir les dix niveaux logarithmiques et les quatre propriétés
de pics du modèle avec phase entre versions brute et normalisée.
Hypothèse postérieure à E12k : à volume nominal, la normalisation
des pics seuls réduit davantage le rappel moyen par date que celle
des niveaux seuls. Vérifier également l'AP par film et les fausses
alertes. Aucun seuil choisi sur les dates évaluées.

## E12m–n — plafond groupé ou exigé sur chaque date

E12m : huit films E12k, même validation imbriquée et mêmes scores
bruts délai et phase, aucun changement de pics. Comparer le plafond
groupé à un plafond respecté sur chacune des dates de calibration
avec un seuil commun. Même optimisation et départage E12j. Produire
les points de courbe à 5, 10 et 20 fausses alertes/min et compter
les films silencieux (aucune alerte). Vérifier que le seuil groupé
à 10 reproduit E12k. Les seuils de silence dépassent le maximum de
calibration, sans garantie de silence hors échantillon.

E12n : sans choisir sur E12m, garder les deux règles à 10. Prédictions
de calibration hors date sur les quatre dates, puis ajustement final
sur les huit films. Jusqu'à six fichiers réservés, sel E12n, sélection
E12j hors E12j inclus, aucune date commune avec le développement.
Hypothèse principale pour la phase, délai en contrôle : la contrainte
par date réduit le maximum de fausses alertes/min par date hors
calibration, reste à 10 ou moins en moyenne groupée et conserve au
moins 80 % des vrais positifs groupés de la référence avec au moins
une détection correcte. Au moins quatre dates pour conclure. Compter
aussi les dates dépassant 10 et le rappel par date. Pas de réglage
sur la confirmation. E12m et E12n évaluées séparément.

## E12o — accès sélectif et réserve de sessions

A. Owens, P. Isola, J. McDermott, A. Torralba, E. H. Adelson,
W. T. Freeman, Visually Indicated Sounds, [arXiv:1512.08512](https://arxiv.org/abs/1512.08512).
[Page officielle](https://andrewowens.com/vis/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/),
[archive 456×256](https://web.eecs.umich.edu/~ahowens/vis/vis-data-256.zip)
consultées le 17 décembre 2026. Vérifier si l'index ZIP et les annotations
peuvent être lus par plages HTTPS sans rapatrier l'archive entière.
Exiger HTTP 206 et Content-Range cohérent. Dériver les identifiants,
exclure secondes historiques et dates de développement E12k. Priorité
aux dates jamais rencontrées, puis tri SHA-256 avec sel E12o, un seul
fichier par date, six dates pour confirmation et six en réserve.
Aucune sélection selon les scores. Ne stocker ni vidéo ni son dans Git.

## E12p — classement à trois horizons et confirmation du seuil E12n

Avant scores sur les six films de confirmation E12o, geler les choix.
Huit films de développement E12k, ridge délai et phase ajustés à 200 ms
comme E12n. Évaluer les mêmes scores pour les cibles à 100, 200 et 400 ms
sur le support commun (deux derniers ticks retirés pour 400 ms).
AP par film puis moyenne, contre prévalence par film. Exclure de
l'AP les films sans positif sur le support commun, compter les exclusions.
Développement hors date, puis confirmation avec les huit films train.
Critère principal à 200 ms : au moins quatre films évaluables, phase
devant délai et prévalence, avantage sur délai sur une majorité stricte
des films. Autres horizons descriptifs, pas de choix a posteriori.
Rejouer les seuils E12n déjà archivés sur support 200 ms, rapporter
frappes anticipées, fausses alertes et silence même en cas d'échec.
Priorité à la piste MP4 débruitée, WAV débruité du même enregistrement
si la vidéo ne contient pas de piste. Pas de remplacement ni d'accès
aux médias de réserve.

## E12q–r — rang causal et alertes à 200 ms

Modèle de phase E12m gelé dans sa définition. Trois règles fixées
avant mesure : score brut (référence), rang strict parmi les 50 scores
précédents (proportion strictement inférieure), et variante secondaire
qui départage les records stricts de rang 1 par le score brut via
1 + sigmoïde(score). Les deux rangs attendent 10 décisions (1 s)
et restent muets sur historique constant. Aucun score futur ni vérité
terrain pour transformer les scores. Réinitialiser par film. Compter
la première seconde dans la durée et les frappes évaluables.

E12q : développement E12m hors date imbriqué, recalcul du seuil groupé
par règle à 10 fausses alertes/min sur les dates internes, départage
E12j. Contrôler la référence contre E12m. Fixer ensuite les trois
seuils sur les prédictions hors date des huit films avant toute lecture
de la réserve. E12r : appliquer les seuils tels quels aux six films
réservés E12o, modèle ajusté sur les huit films. Pas de remplacement.
Hypothèse principale : le rang strict gagne au moins 5 points de rappel
groupé face au brut, reste à 10 fausses alertes/min ou moins et réussit
sur au moins trois films (≥ une frappe correctement anticipée). Même
critère exploratoire pour le départage. Rapporter le silence, les coûts
et les alertes dans les fenêtres sans frappe annotée autour de t
[t−500 ms,t+500 ms), avec couverture d'annotations complète, de 2,5 s
jusqu'à 500 ms avant la fin utile. Ce contrôle ne garantit pas
l'absence de tout bruit. Pause entre alertes de 500 ms.

## E12s — ablation rythme × règle de déclenchement

Statut : protocole exploratoire fixé avant calcul E12s. Ne lire ni
les médias E12r ni un nouveau lot à cette étape. Huit films E12q, quatre
dates, mêmes annotations, empreintes, support, garde audio 60 ms,
horizon 200 ms, pause 500 ms et définition de fenêtre calme E12q.
Validation imbriquée par date : scores internes hors date pour choisir
les seuils, scores externes sur la date exclue. Ridge déterministe
inchangé. Trois entrées : audio court (11 coefficients avec biais),
audio + délai (12), audio + délai + rythme (15). Pour chacune, brut
et rang strict E12q ; le rang sur audio/délai constitue un témoin
de maxima locaux sans périodicité explicite. Le témoin peut toutefois
contenir une information rythmique implicite. Budgets de calibration
communs 5, 10 et 20 fausses/min, départage E12j ; un seul balayage
des seuils par modèle et règle. Les taux réellement observés peuvent
différer. Aucun seuil choisi sur les dates externes.

Hypothèse principale (budget 10 fixé) : le rang rythme gagne au moins
5 points de rappel groupé face au rang délai et au rang audio, avec
≤10 fausses/min et sans augmenter le taux de fausses alertes réalisé
face à chacun des deux témoins. Le gain contre le brut rythme est
secondaire et ne prouve pas l'apport du rythme. Rapporter résultats
par film/date, silence, taux d'alertes dans les fenêtres calmes et
part des fausses alertes qui y surviennent, plus temps CPU et pic RSS.
Les budgets 5 et 20 sont descriptifs ; ne pas choisir a posteriori.
Exiger reproduction exacte E12q au budget 10 pour les deux règles
rythme, seuils et décomptes par film inclus. Aucun modèle activé.
Un seul fil Torch, aucune collecte nouvelle, aucun encodeur lourd.
Si le critère tient, figer une confirmation sur prises et sessions
hors historique avant accès aux signaux ; E12r reste consommé.

## E12t — contrôle synthétique de la régularité

Diagnostic indépendant d'E12s suspendu. Fixer 20 graines, 0–9 train,
10–19 test, 4 blocs de 8 intervalles chacun avec période tirée entre
22 et 65 pas de 20 ms et jitter uniforme ±2. Pour chaque graine,
permuter les mêmes 32 intervalles dans le témoin, même durée et nombre
d'événements, bruit de fond identique par indice, pics RMS idéalisés.
Pas de média ni de décodage. Ajuster séparément les deux régimes avec
le ridge E12q et les mêmes entrées audio, délai, rythme. Évaluer AP
macro sur graines inédites à 200 ms, sans calibration d'alertes.
Critère fixé dans le script avant exécution locale : gain rythme
moins délai ≥0,05 en régulier et différence de gains entre régulier
et permuté ≥0,05. Ce diagnostic teste un signal construit, pas la
compréhension de sons réels ni le transfert d'un modèle entraîné sur
un régime vers l'autre. Le mélange peut modifier la prévalence par tick
et conserve des régularités résiduelles. Pas d'activation par défaut.

## E12u — transfert du rythme sous corruption des observations

Diagnostic synthétique distinct d'E12s. Script et critère fixés avant
l'exécution locale. Modèles E12t ajustés sur les graines régulières
0–9 uniquement, sans corruption. Nouvelles graines 20–39 exclusivement
en test. Pour chaque graine : 33 événements réels, mêmes cibles et même
bruit de fond en condition propre, 6 pics physiques rendus inaudibles
(6 parmi les 32 après le premier), 6 pics parasites à mi-intervalle,
ou les deux. Les mêmes tirages sont utilisés en conditions simples
et combinée. Les parasites ont la même amplitude que les vrais pics.
Témoin supplémentaire : mêmes intervalles permutés (cibles déplacées),
modèle toujours ajusté sur le régime propre. Aucun réajustement sur
test. Comparer audio, délai et rythme via AP macro. Critère : gain
rythme–délai ≥0,05 dans chacune des quatre conditions périodiques.
Le témoin permuté est descriptif. Rapporter graines, coût et
dégradation face au régime propre. Les pics RMS idéalisés ne simulent
ni la diversité du son naturel ni la confusion sémantique complète.
Ne pas assimiler AP à rappel par frappe. Aucun changement de modèle.

## E12v — vote de période sur huit pics

Diagnostic synthétique, sans accès réseau. Avant calcul local, fixer
la variante suivante et le critère : huit derniers pics détectés
causalement par les règles E12u, distances entre paires entre 8 et
150 blocs, vote ±2 blocs, égalités en faveur de la période courte.
Exiger au moins deux paires, période médiane des distances soutenant
le vote, ancre au dernier pic soutenu, dispersion = 1 moins support
divisé par nombre de pics moins un (plancher zéro). Phase modulo
période. Trois descripteurs remplacés, délai et audio inchangés,
15 coefficients avec biais. Entraînement propre graines 0–9,
test 40–59, jamais 20–39. Même corruption et métrique AP que E12u.
Critère fixé dans le script avant exécution : gain de 0,03 ou plus
en parasites et combinaison, perte maximale 0,02 en propre et
omissions. Le témoin permuté est descriptif. Le diagnostic ne
distingue pas l'effet de la mémoire, du vote et de la phase modulo ;
aucun résultat général sur sons réels. Pas d'activation par défaut.

## E12w — mémoire adaptative conditionnelle

Avant calcul local : conserver les trois descripteurs du rythme initial
tant que les trois derniers intervalles ont une dispersion relative
≤0,15. Après huit pics, si dispersion >0,15, utiliser le vote E12v
seulement si sa dispersion ≤0,5 et son ancre est parmi les deux
derniers pics ; sinon garder la référence courte. Réévaluer à chaque
nouveau pic, aucune observation future. Les seuils sont heuristiques,
non optimisés. Mémoire bornée à huit pics, toujours 15 coefficients
avec biais ; pas de revendication de coût identique. Même protocole
E12v et critères : gain ≥0,03 en parasites ET combiné, pertes
≤0,02 en propre et omissions. Graines test inédites 60–79,
entraînement propre 0–9. Témoin permuté descriptif. Pas de réglage
sur ces graines ni activation par défaut.

## E12x — réparation causale d'intervalles

Hypothèse : une cadence stable fournit une référence pour corriger
un intervalle doublé (omission) ou deux intervalles courts dont la
somme correspond à la période (parasite). Fixer avant calcul : six
pics maximum, médiane p de trois intervalles précédents stables
(écart maximum 15 %), fusion des deux derniers si chacun <0,8p et
somme à ±0,15p, sinon division du dernier par deux s'il est à
±0,3p de 2p. En dehors de ces cas, revenir à la référence courte.
Ancre = dernier pic observé, horizon d'une période (pas de modulo),
trois descripteurs remplacés et 15 coefficients avec biais.
Comparer référence initiale, E12w et réparation sur mêmes graines
80–99 inédites, apprentissage 0–9 propre, AP macro et mêmes critères
E12v (gain ≥0,03 parasites et combiné, pertes ≤0,02 propre/omissions).
Témoin permuté descriptif. Un vrai changement de cadence peut
imiter une anomalie : pas de revendication d'identification causale
des événements réels. Aucun changement de modèle par défaut.

### Suite après E12x

Figer les variantes initiale et adaptative ; ne plus ajuster leurs
heuristiques sur le générateur E12t–x. Nouvelle série indépendante :
générateur à cadence évolutive, amplitudes variables et parasites
non centrés ; séparer apprentissage, calibration et test par graines.
Comparer à budget d'alertes identique, avec appariement événementiel,
coût CPU et incertitude entre séquences. Définir les distributions,
les partitions et le critère avant calcul. E12s reste suspendu.

## E12y — générateur indépendant, budget d'alertes

Protocole avant mesure. Deux séquences de 12 frappes, cadence évoluant
linéairement entre 24 et 60 blocs de 20 ms, jitter ±3 ; pause entre
séquences 180–250 blocs. Fond sinusoïdal bruité, amplitudes
log-uniformes 0,012–0,072 et décroissance sur deux blocs.
Régime combiné : masquer 5 frappes, ajouter 5 parasites non centrés
à au moins 8 blocs des événements et des autres parasites, y compris
en silence. Cibles identiques par paire. Graines inédites train 100–109
(propre uniquement), calibration 110–117 (deux régimes mélangés),
test 118–129 (deux régimes, rapport séparé). Descripteurs initiaux et
adaptatifs gelés, coefficients ridge réajustés sur train seulement.
Comparer délai, rythme et adaptatif, scores bruts et rang causal ;
calibrer un seuil par bras à 5/10/20 fausses alertes par minute,
sans accès au test. Horizon 200 ms, garde 60 ms, cooldown 500 ms,
appariement E12s. AP des scores bruts descriptif. Critère primaire
fixé rang/budget10 : gain adaptatif en rappel combiné ≥5 points
face au rythme ET délai, perte propre ≤2 points face au rythme,
fausses alertes combinées ≤10/min et ≤ chacun des témoins, propres
≤10/min. Autres budgets descriptifs, ne pas sélectionner après
mesure. IC bootstrap apparié par séquence, descriptif. Mesurer CPU,
RSS, faux en silence, séquences sans alertes. Pas de validation
réelle ni transfert de poids historiques. Aucun mécanisme activé.

## E12z — calibration par régime et score causal continu

E12y a montré une absence de gain adaptatif sur le critère primaire,
et le rang strict peut devenir muet au faible budget (égalité au rang
maximum). Ne pas changer le modèle rythmique. Tester le score de
dépassement du 90e percentile des 50 scores précédents, divisé par
l'écart 90e–10e percentile (quantiles par indices entiers), borné
à [-10,10], plancher échelle 1e-8 ; sentinelle -11 avant dix scores
ou historique entièrement plat. Comparer brut, rang, record E12q
et dépassement, même modèle initial, mêmes coefficients et données.
Apprentissage propre 100–109 comme E12y ; nouvelles graines
calibration 130–137, test 138–149, deux régimes appariés par graine.
Un seuil commun pour les deux régimes, contraint à respecter
individuellement chacun des budgets 5/10/20 sur calibration ;
maximiser le total d'événements anticipés, puis minimiser fausses
alertes, puis seuil le plus haut. Aucun réglage test. Critère primaire
budget 5 : gain de rappel combiné ≥0,05 face aux trois témoins,
perte propre ≤0,02 face au rang, et ≤5 fausses/min dans chaque régime
test. Autres budgets descriptifs. IC bootstrap apparié, temps CPU,
RSS, silence et faux en périodes calmes. Pas de nouvelle architecture,
pas de validation réelle. Même générateur qu'E12y : nouvelles graines,
non indépendance de la famille de simulations. Le seuil max peut
encore provoquer le silence ; ne pas relâcher le critère après mesure.

## E13a — apprendre en présence de perturbations

Hypothèse : exposer le prédicteur rythmique initial à des observations
corrompues durant l'ajustement améliore l'anticipation sous perturbation
à taille et quantité de données identiques. Ne plus modifier les
heuristiques de mémoire ou de score dans cet essai. Générateur E12y
inchangé ; nouvelles graines train 150–169, calibration 170–177,
test 178–189. Deux entraînements : 20 séquences propres, ou les mêmes
20 séquences dont les 10 graines impaires sont corrompues (cibles
physiques identiques). Vérifier même nombre de séquences, fenêtres,
positifs ; ridge E12i, 14 entrées + biais, mêmes hyperparamètres.
Calibrer chaque bras sur les deux régimes avec contraintes séparées
E12z et budgets 5/10/20 ; deux règles gelées, brute et record E12q.
Critère primaire record/budget5 : gain de rappel combiné ≥0,05,
perte propre ≤0,02 et ≤5 fausses alertes/min dans chacun des deux
régimes test pour le modèle mixte. Les autres résultats descriptifs.
IC bootstrap apparié, AP, fausses alertes, silence, CPU, RSS.
Aucun réglage sur les graines test historiques ou nouvelles.
Le générateur et les cibles idéalisées limitent la validité externe ;
il s'agit d'une expérience de robustesse, pas d'une validation
multimodale JEPA. Aucun nouveau modèle activé.

## E13b — complémentarité audio / mouvement simulé

Après E13a, ne pas multiplier les variantes de calibration audio.
Diagnostic de fusion de deux observations causales : rythme acoustique
E12i et proxy scalaire de mouvement (pas de vraie image). Le simulateur
connaît le calendrier des contacts et génère une rampe d'approche
9–18 blocs avant chaque contact, amplitude uniforme 0,4–1, bruit
uniforme 0–0,08. Ajouter des approches avortées de même forme,
éloignées d'au moins 18 blocs des contacts et autres leurres.
4 leurres en propre ; 8 et 6 approches réelles masquées en combiné.
Générateur audio E12y inchangé. Trois descripteurs du mouvement :
dernier échantillon, moyenne sur 5 blocs, différence des extrémités ;
garde 60 ms, aucune date de contact fournie au prédicteur.
Attention : le proxy est construit à partir du calendrier latent,
donc suppose explicitement une information anticipatrice ; il ne
démontre pas qu'une caméra réelle fournirait cette information.
Comparer rythme 15 coefficients, mouvement 4, fusion 18 (biais
inclus), même ridge, mêmes données. Le surcoût de 3 coefficients
par rapport à l'audio est déclaré ; ce n'est pas une ablation à
taille identique. Nouvelles graines train 190–209 (10 propres,
10 combinées), calibration 210–217, test 218–229 (régimes appariés).
Brut et record, seuil commun contraint par régime à 5/10/20 faux/min.
Critère primaire record/budget10 : fusion gagne ≥5 points de rappel
combiné face à chacun des témoins, perte propre ≤2 points face
à chacun, ≤10 faux/min dans les deux régimes test. IC appariés,
AP, silence, CPU, RSS ; autres budgets descriptifs.
Aucun réglage sur test ni activation. Cette expérience vérifie
seulement une complémentarité simulée, pas un JEPA multimodal
entraîné, ni une validation réelle. E12s reste suspendu.

## E13c — diagnostic temporel des alertes multimodales

Hypothèse : une partie des fausses alertes vient d'une anticipation
trop précoce pour la fenêtre de 200 ms. Garder le générateur et
l'ajustement E13b (train 190–209) identiques ; nouvelles graines
calibration 230–237, test 238–249, deux régimes. Comparer les scores
bruts des trois modèles avec délai causal de 0, 100 ou 200 ms
(score courant = score d'une décision passée ; sentinelle exclue
au démarrage). Aucun coefficient supplémentaire, aucun réajustement
du prédicteur selon le délai. Un seuil par bras, calibré sur les
deux régimes avec budgets séparés 5/10/20 faux/min ; mêmes cibles,
garde et cooldown E13b. Compter aussi les alertes non appariées
dont le prochain contact non consommé est à 200–400 ms, sans
supposer que ce contact explique causalement l'alerte.
Critère primaire fixé avant exécution : fusion brute retardée
de 100 ms au budget 5, gain de rappel combiné ≥5 points contre
fusion sans retard, perte propre ≤2 points et ≤5 faux/min dans
les deux régimes test. Toutes autres comparaisons descriptives ;
AP du score original, IC bootstrap apparié, coût CPU/RSS.
Le choix de la règle brute et du budget 5 est motivé par E13b
exploratoire, testé exclusivement sur de nouvelles graines.
Le retard réduit le temps d'anticipation utile ; pas d'activation
automatique, pas de validation sur de vraies images. Ce diagnostic
ne constitue pas un entraînement JEPA multimodal.

### E13d — effet du retard à seuil constant

Après E13c, hypothèse exploratoire : même sans recalibrer, retarder
la fusion de 100 ms diminue le rappel combiné. Rejouer les mêmes
séquences et la même fusion à 18 coefficients avec le seuil de
calibration E13c à 0 ms, budget 5. Vérifier les comptes par graine
contre le rapport original. Comparer les rappels appariés, les fausses
alertes par minute et le coût CPU/RSS. Aucun réglage, aucune conclusion
de généralisation. La variation de rappel seule ne valide pas le budget.

### Suite après E13d

Le délai fixe dégrade le rappel combiné de 10,42 points à seuil constant.
Abandonner cette piste dans ce protocole. E13e proposé, non mesuré :
tester si un accord minimal entre rythme et mouvement réduit les fausses
alertes en conservant les contacts. Comparer à la fusion immédiate sur
de nouvelles graines, sans ajouter de paramètres entraînés. Fixer la
règle, les budgets et le plan de test avant exécution. Contrôler le
taux de silence pour écarter une réduction triviale des alertes.

### E13e — protocole fixé avant exécution

Hypothèse : les fausses alertes dépendent plus souvent d'un seul bloc
de variables. Même générateur, ajustement E13c (190–209), calibration
250–257 et test 258–269 dans les deux régimes. Fusion immédiate brute
à 18 coefficients, un seuil commun calibré sur la référence pour
10 faux/min maximum par régime (budget intermédiaire E13c). Conserver
la planification des alertes, y compris les 500 ms de blocage. Veto
si l'une des deux contributions linéaires centrées sur l'apprentissage
est ≤0 (14 variables audio et rythme, 3 mouvement, biais séparé). Aucun nouvel ajustement.
Succès si, dans chaque régime, la référence a des vrais et faux positifs,
le filtre garde ≥90 % des vrais, retire ≥20 % des faux, reste à ≤10
faux/min et laisse au plus 1 séquence sur 12 sans alerte. Comparer
rappel et IC bootstrap apparié descriptif sur 1000 tirages, silence,
faux/min, CPU et RSS. AP du score brut commun avant veto. Aucun
balayage après test. Si échec, clore cette série de réglages et revenir
à l'évaluation des représentations apprises. Mouvement simulé, sans
images réelles ni preuve de généralisation.

### Bilan E13e et orientation E14 proposée

L'accord écarte des faux mais perd trop de contacts en combiné. Le
[rapport](../reports/e13e.json) ne justifie pas son activation.
Arrêter les réglages de décision sur ce simulateur. Question E14 :
un petit prédicteur latent autosupervisé exploite-t-il la synchronie
entre modalités pour anticiper un état futur sur des scènes inédites ?
Avant exécution, inventorier les essais antérieurs et choisir une tâche
non redondante. Comparer à coût égal les modalités alignées et décalées
ainsi qu'au meilleur témoin unimodal. Prévoir un contrôle de persistance,
une mesure de variance et de rang des représentations pour détecter
l'effondrement, un test de fuite temporelle et un bilan CPU/mémoire.
Aucune mesure E14 à ce stade.

### E14a — synchronie et prédiction latente, protocole avant mesure

E7a/b modulait la vision avec le volume réel, E8n évaluait des films
par date et E13 traitait les alertes. Ici le simulateur impose une
interaction identifiable. Position uniforme sur un anneau de 8 cases,
déplacement ±1 équiprobable. Le signe relie deux suites de 8 impulsions
lumineuses et sonores simulées, indépendantes du lieu. Son décalé :
bloc précédent indépendant, sans recouvrement. Bruit gaussien 0,35
sur les deux signaux, 0,08 sur l'image de position. Aucun média réel.

Graines 1401–1405, 4096 scènes train, 2048 test par graine (+100),
2048 en bruit 0,85 (+200) en diagnostic. Même loi spatiale, nouvelles
réalisations. Autoencodeur 8→16→6→8 ajusté sur images présentes
(200 pas), encodeur gelé commun. Prédire par MSE le latent de l'image
future (400 pas, Adam 0,005, lots 128). Aucune destination fournie à
l'optimiseur. Même réseau 32→48→32→6, initialisation et lots appariés.
Blocs absents à zéro. Bras image et lumière, son seul, décalé avec produit,
concaténation brute et produit aligné ajouté à la concaténation.
Le produit instantané est un a priori explicite. La cible apprise par
reconstruction distingue cette sonde d'un JEPA entraîné de bout en bout.

Exactitude de la destination par voisin latent parmi 8 gabarits propres.
Succès primaire si, sur ≥4/5 graines au bruit standard, produit aligné
≥10 points au-dessus du meilleur des deux unimodaux, du décalé et de
la persistance, rang effectif entropique ≥2 pour cible et prédiction,
variance prédite ≥1 % de celle des cibles train. Dispersion par graine.
Écart au réseau brut et à la règle analytique (position maximale et
signe du produit scalaire) descriptif. La persistance seule est faible
par construction. Mesurer CPU, pic RSS et paramètres. Pas de sélection
sur test, pas de revendication sur vidéos ou de nouveauté algorithmique.

### Après E14a — E14b proposé, sans mesure

[Résultat](../reports/e14a.json) : synchronie exploitable sur le jouet,
avantage de la règle analytique dans le bruit. Avant toute montée en
taille, tester un décalage temporel inconnu et variable sur de nouvelles
graines. Comparer à une corrélation sur plusieurs retards causaux,
au produit instantané et à la concaténation, avec le même historique
disponible. Ajouter un témoin qui choisit un voisin au hasard, et
rapporter séparément le choix du sens et l'exactitude de destination.
Prévoir un contrôle où les deux flux sont indépendants. Fixer les
critères et le coût admissible avant exécution. Ne pas retenir un
réseau plus coûteux sur la seule foi d'un succès au bruit standard.


### E14b — retard variable, protocole fixé avant mesure

Question nouvelle : la représentation par corrélations causales à plusieurs
retards aide-t-elle un petit prédicteur latent lorsque le retard audio varie ?
E14a reste un jouet construit ; ce nouveau test ne prétend pas résoudre
l'identifiabilité d'un générateur indépendant.

Anneau et cible E14a conservés. Historique de 24 ticks, retard par scène
uniforme 0–3, audio = signe de direction × lumière retardée × gain uniforme
[0,6 ; 1,4], bruit indépendant. Préfixe de 4 ticks généré pour éviter
tout enroulement artificiel. Corrélations sur 20 ticks communs, retards
candidats 0–4, sans accès au futur. Train 4096 scènes, bruit 0,35 ; test
2048 par graine : standard 0,35, bruit 0,85, retard inédit 4 au bruit 0,35
et contrôle indépendant (audio sans relation avec direction, même gain).
Graines train 1501–1505 ; test +100/+200/+300/+400. Pas de calibration.

Même encodeur gelé E14a et MLP de largeur 48/32 à 61 entrées (8 image,
24 lumière, 24 son, 5 corrélations ; blocs inutilisés à zéro). Quatre bras :
visuel, concaténation, produit instantané moyenné (retard 0), banque
de corrélations normalisées. 400 pas Adam 0,005, lots 128 appariés, cible
latente future uniquement. Témoin analytique : position argmax, signe de
la corrélation de valeur absolue maximale ; hasard : voisin ±1 équiprobable.
Rapporter choix du sens parmi les deux voisins de la position observée et
destination par recherche non contrainte parmi 8 gabarits ; variance/rang
latent, paramètres, CPU et RSS. Contrôle indépendant attendu à 50 % pour
le choix du sens, sans fuite. Critère primaire fixé : dans le bruit accru,
sur au moins 4/5 graines, banque ≥3 points au-dessus de concaténation,
≥5 points au-dessus de l'instantané, et à moins de 2 points sous la règle
analytique en choix du sens ; rang ≥2, variance ≥1 % de celle des cibles,
exactitude standard de destination au plus 2 points sous concaténation,
contrôle indépendant banque entre 45 et 55 % en choix du sens.
Retard inédit descriptif uniquement. CPU un fil, budget expérimental
30 s CPU hors import ; aucun entraînement long ni téléchargement.
Même nombre de paramètres, pas même coût de calcul des entrées :
chronométrage exploratoire incluant extraction des corrélations et
recherche de gabarits. Même si succès, ne pas activer sans comparaison
de coût répétée et générateur indépendant. Aucun réglage après test.


### E14c — agrégation invariante aux retards (protocole avant mesure)

Hypothèse : ne pas exposer l'indice de retard au prédicteur latent
permet de transférer vers un retard inédit, sans augmenter sa taille.
Réutiliser le générateur et les cinq retards causaux E14b mais avec
graines disjointes 2001–2005 (train), +100 (standard), +200 (bruit),
+300 (retard inédit), +400 (indépendant). Mêmes effectifs, bruit,
cibles latentes et étapes d'ajustement E14b. Aucun ajustement test.

Quatre bras : concaténation brute (image + lumière + son), corrélations
indexées (image + les 5 valeurs, sans flux brut), maximum absolu signé
(image + une valeur, moyenne des égalités) et agrégation apprise
(image + une valeur). Cette dernière utilise la même température
positive pour tous les retards, poids softmax(T*abs(c)) et somme
pondérée des c signés, T = 1+softplus(t), t initialisé à 2. Aucune
identité de retard. MLP commun de largeurs 48,32,6, dimension d'entrée
adaptée, pas de paramètres inutilisés pour égaliser artificiellement.
Pour les deux agrégats, mêmes initialisation et lots ; Adam 0,005,
400 pas sur MSE du latent futur. Autoencodeur E14b ajusté sur images
présentes (200 pas), gelé. Règle analytique E14b et hasard inchangés.

Critère fixé pour l'agrégat appris : sur au moins 4/5 graines, en sens,
gain retard inédit >=5 points face au modèle indexé ; écart à la
règle >=-2 points en bruit et retard inédit ; contrôle indépendant
45–55 % ; destination standard >= concaténation -2 points ; rang
latent et variance comme E14b en bruit et inédit. Nombre de poids
<= indexé ; CPU total <=30 s hors import. Comparer aussi au maximum
fixe : si ce dernier respecte les mêmes contraintes de précision,
ne pas préférer la variante apprise sans bénéfice mesuré. Rapporter
pour chaque bras exactitude libre et sens, dispersion par graine,
température finale, paramètres, RSS, CPU (incluant corrélations et
décodage). Test de permutation des retards avec égalités ; contrôle
de non-fuite vers cibles ; analyse des temps exploratoire uniquement.
Même famille de générateur : un succès ne valide ni une JEPA générale
ni une perception réelle. Pas d'activation. E12s reste suspendu.


### E14d — plusieurs événements concurrents, protocole avant mesure

Question : la compression au seul maximum E14c résiste-t-elle à un
signal dominant trompeur ? Nouveau générateur à trois fenêtres
indépendantes de 24 ticks et préfixe de 4 ticks par fenêtre, signaux
gaussiens lissés (moyenne de deux ticks adjacents), retards 0–3.
Deux fenêtres ou trois transmettent le même sens latent; un distracteur
éventuel, de position uniforme, transmet le signe opposé avec gain
1,8 et bruit audio/lumière 0,08 contre gain 0,7 et bruit audio 0,55,
lumière 0,45 pour les fenêtres normales. La position et le sens sont
uniformes sur anneau 8 et ±1. Bruit image 0,08. Le distracteur peut
dominer la corrélation normalisée mais aucune dominance n'est imposée
après génération. Apprentissage 4096 scènes, moitié avec distracteur
au sens d'une Bernoulli 0,5. Test 2048 par graine et régime : propre,
un distracteur, un distracteur avec retard inédit 4 dans toutes les
fenêtres, deux distracteurs (diagnostic de limite), contrôle indépendant
(remplacer les signes des trois fenêtres par des signes indépendants
de la direction, gain/bruit du régime un distracteur conservés).
Graines train 31401–31405, test +100/+200/+300/+400/+500.

Même objectif latent et autoencodeur E14c (200 pas), prédicteurs
48/32/6, 400 pas Adam 0,005, lots 128 appariés. Calculer cinq
corrélations normalisées sur 20 ticks dans chaque fenêtre. Comparer
concaténation brute des flux; 15 corrélations indexées; maximum
absolu signé global; médiane des trois maxima signés par fenêtre;
et leurs trois valeurs triées (invariant, conservation de plusieurs
indices). Pas de poids de pooling appris. Maximum et médiane:
même taille de réseau, égalités au maximum moyennées. Règles
analytiques: signe du maximum global et de la médiane; hasard
50 % en espérance. Critère primaire médiane : sur >=4/5 graines,
en sens avec un distracteur, +10 points vs maximum global et
écart >=-2 points vs règle médiane; mêmes contraintes en retard
inédit, perte propre <=2 points vs maximum, contrôle indépendant
45–55 %, rang effectif >=2 et variance >=1 % des cibles train
dans les deux régimes à un distracteur. CPU total <=30 s hors
import, même nombre de paramètres que maximum. Trié: appliquer
les mêmes seuils descriptivement, ne préférer au médian que si
gain moyen >=2 points de destination libre avec un distracteur
et en inédit. Mesurer par graine sens, destination, rang, variance,
temps et RSS; vérifier causalité, égalités et permutation des
fenêtres. Deux distracteurs descriptif (limite de majorité).
Aucune activation, pas de test réel ni revendication de généralité.


### E14e — fiabilité historique et abstention, protocole avant mesure

Diagnostic isolé de décision, non entraînement JEPA. Trois sources
émettent chacune un signe sur une direction binaire. Fiabilité par
source stable pendant 12 observations historiques dont les directions
sont déjà connues, puis une observation courante sans cible visible.
Chaque signe vaut la direction vraie avec probabilité p, sinon son
opposé. Amplitudes uniformes [0,5; 1,5] et bruit gaussien 0,15,
indépendants de p et des signes; signe mesuré après bruit. Le contexte
contient le nombre de signes historiques corrects k, pas la fiabilité
latente p ni la direction courante. Régimes : mélange de p=0,15/0,85
indépendamment par source (train, calibration et standard); deux sources
p=0,15 et une p=0,85 permutées (majorité trompeuse); p=0,5 partout
(ambigu, sans signal exploitable). Graines train 41001–41005, calibration
+100, test standard +200, majorité trompeuse +300, ambigu +400;
4096 scènes train, 2048 calibration, 4096 par régime test.

Comparer vote de signes non pondéré, somme des signaux bruts, règle
historique de log-odds l=log((k+1)/(13-k)), score sum(s*l), et score
appris sum(s*(a*l+b)). Deux paramètres partagés, initialisation
a=1,b=0, gradient logistique full batch, 100 pas, lr=0,1. Les labels
train proviennent de directions futures devenues observables; il ne
s'agit pas d'une perte latente. Confiance abs(score), décision signe
du score (égalité +1). Pour chaque bras seuil quantile 30% sur la
calibration standard seulement; garder score absolu >= seuil, égalités
conservées. Rapporter couverture et erreur conditionnelle, effectifs
et précision sans abstention; seuil gelé pour tous régimes. Critère
primaire appris, >=4/5 graines : gain précision >=15 points contre
majorité en régime trompeur, perte <=2 points contre règle historique
sur standard et trompeur, couverture trompeur >=50%, erreur sélective
trompeur <=5%, couverture ambigu <=30%, précision sans abstention
ambigu 45–55%. CPU <=15 s un fil, pas de GPU ni téléchargement.
Appliquer mêmes critères à règle fixe; préférer celle-ci si elle passe
et que gain moyen appris en erreur sélective trompeur <2 points.
Aucune optimisation après mesure. Tester permutation des sources,
absence de dépendance à la cible courante, séparation des graines.
Les historiques sont fournis, la stabilité de fiabilité et le retour
sur résultat sont des hypothèses fortes; aucune validation réelle.


### E14f — changement de fiabilité et retours différés, protocole avant mesure

Diagnostic de décision causal, non JEPA. Trois sources par flux,
fiabilités initiales indépendantes p=0,15 ou 0,85 équiprobables,
signes corrects avec probabilité p, amplitudes uniformes 0,5–1,5,
bruit gaussien 0,15 indépendant. 128 flux de 240 décisions par
graine et régime. À t=120, inverser les trois fiabilités en régime
changement ; stable : pas de changement. Régime différé : même
inversion, délai de retour 8 pas, 25% des retours manquants de
façon indépendante (un retour concerne les trois sources).
Autres régimes : délai 1, aucun retour manquant. Les décisions
utilisent seulement les retours effectivement arrivés avant la
prédiction, jamais le résultat courant. Aucun p communiqué.
Graines calibration 51001–51005 (stable), test stable +100,
changement +200, différé +300. Pas de réglage des hyperparamètres.

Comparer trois estimateurs de log-odds des signes correctement
prédits, l=log((1+c)/(1+n-c)): mémoire cumulative, fenêtre des
12 derniers retours reçus, et oubli exponentiel 0,85 par retour
reçu (c et n pondérés). Initialisation zéro. Fusion somme(s*l),
confiance absolue. Fenêtre: 12 bits de succès par source, buffer
commun; cumulative et exponentiel: 3 compteurs de succès et 1
compteur total. Mesurer états persistants, inclure file d'attente
des retours séparément, aucun poids entraînable. Calibration par
bras et graine: quantile 30% confiance après 24 pas de chauffe,
seuil fixe pour tous tests, égalités conservées. Rapport précision,
couverture et erreur sélective par phase (24–119 avant, 120–143
transition, 144–239 après), par graine et global; préciser si
couverture nulle. Délai de récupération: premier bloc non
chevauchant de 12 pas après bascule dont précision agrégée sur
flux >=80%, sinon censuré à 120. Écart de couverture signalé,
pas de prétention à couverture égale.

Critère primaire exponentiel sur >=4/5 graines: précision phase
après changement >= cumulative +10 points, >= fenêtre -2 points;
en stable avant: perte <=3 points vs cumulative; en différé après:
précision >=75%, couverture >=45%, risque <=15%; récupération
changement <=36 pas. Budget total <=30 s CPU hors import, états
persistants <=4 scalaires hors file de retours. Appliquer mêmes
critères de précision à fenêtre, sans contrainte de 4 scalaires;
ne préférer exponentiel si fenêtre seule passe. Tests de causalité
sur retours retardés/manquants et invariance des sources.
Aucune activation, pas de retours auto-générés ni d'inférence réelle.
Corrélation des sources réservée à une expérience séparée.


### E14g — redondance entre sources, protocole avant mesure

Diagnostic de décision synthétique, sans apprentissage latent. Après
E14e/f (fiabilité individuelle), isoler la dépendance des erreurs.
Cinq sources de signes binaires, fiabilité stable p=0,75 chacune,
direction uniforme. Chaque scène contient 48 événements historiques
avec résultat vérifié puis un courant sans résultat visible.
Régimes : indépendant (5 erreurs Bernoulli indépendantes) ;
copies (3 sources partagent exactement le même indicateur de
correction, deux indépendantes) ; partiel (ces 3 partagent un
indicateur avec probabilité 0,7 par événement, sinon indépendants) ;
dépendance nouvelle (historique indépendant, courant copies).
Permutation aléatoire des cinq sources par scène. Aucun identifiant
de groupe fourni. Graines 61001–61005 calibration indépendante
2048 scènes ; tests 4096 par graine et régime +100,+200,+300,+400.

Poids individuels log-odds historiques l=log((1+c)/(49-c)).
Témoin indépendant score somme(s*l). Estimer corrélations positives
des indicateurs de correction historiques, Pearson centrée, zéro
si variance nulle, diagonale exclue. Deux variantes : division
du poids par 1+somme des corrélations positives (souple) et
division par 1+nombre de corrélations >=0,5 (seuil). Aucune
corrélation des signes bruts (la vérité commune induit un accord
même entre sources indépendantes). Témoin oracle groupe connu
pour copies/partiel : division des trois poids par 3, non déployable
et non critère primaire. Calibration indépendante, seuil quantile
30% de abs(score), égalités conservées ; score>=0 signifie +1.
Rapporter précision, couverture, risque sélectif, Brier et
log-loss de sigmoid(score) comme confiance probabiliste non calibrée.
Aussi risque au meilleur 70% par confiance sur test (sans labels
pour le classement, départage déterministe par ordre de scène).
Critère primaire souple sur >=4/5 graines : copies, gain Brier
>=0,005 sur indépendant supposé et gain précision >=2 points ;
risque à couverture 70% <= témoin ; indépendant, perte précision
<=1,5 point et Brier <= témoin+0,005 ; partiel Brier <= témoin ;
CPU <=30 s, zéro paramètre appris. Appliquer mêmes seuils à variante
seuil ; privilégier meilleur Brier copies si les deux passent,
sans revendication de supériorité générale. Dépendance nouvelle
diagnostic seulement ; la mémoire ne peut connaître une dépendance
jamais observée. Tests de permutation, indépendance de la cible
courante, corrélation des erreurs et séparation des graines.
État théorique : 5 sommes, 10 cooccurrences, 1 effectif, hors
tampons ; calcul batch historique dans ce banc. Aucun déploiement.


### E14h — prévision de mouvement, protocole du 29 décembre 2026

Hypothèse : corriger les dépendances historiques réduit l'erreur
sur un futur continu au-delà de la seule fiabilité individuelle.
Banc synthétique de caractéristiques, sans pixels ni son réel.
Position et vitesse 2D gaussiennes indépendantes, futur à un pas
x+v encodé par projection orthonormale fixe vers quatre dimensions.
Cinq estimations de vitesse (3 visuelles, 2 acoustiques, axes
communs), bruit gaussien d'écart type uniforme entre 0,7 et 1,3
par source et scène. Sur trois sources tirées au hasard, fraction
de variance du bruit commune 0 / 1 / 0,7 / 1 sans préavis.
48 erreurs passées vérifiées, indépendantes dans le dernier cas.
Aucune cible courante en entrée. Comparer ridge (pénalité 1)
sur concaténation brute et sur vitesse agrégée par moyenne,
précision inverse de la variance et même précision divisée par
1+nombre de corrélations historiques >=0,5. Position toujours fournie.
Témoin analytique x+moyenne, ablation x seul. Entraînement indépendant
4096 scènes sans copies, tests distincts 2048 par régime, graines
72011 à 72015, sous-flux SeedSequence 0 à 4. Mesurer MSE latente,
dispersion des prédictions et coût. Succès sur au moins 4/5 graines :
copies, réduction relative >=10 % face au brut ET à la précision seule,
partiel sans perte face à la précision, indépendant dégradation <=2 %
face à la précision, variance totale prédite >=50 % de la cible,
CPU total hors imports <=30 s. Surprise descriptive. Rapporter écarts
appariés et dispersion entre graines. Aucun réglage après mesure.


### E14i — détection sans retour après rupture, 29 décembre 2026

E14g/h échouent sans historique représentatif. Hypothèse : une baisse
des distances entre observations simultanées permet de repérer trois
sources devenues dépendantes sans accès à la vitesse vraie. Même tâche
2D et projection fixe que E14h. Cinq sources, écarts types uniformes
[0,7, 1,3], 48 erreurs antérieures indépendantes pour la précision.
Huit instants après rupture, vitesses normales indépendantes communes
aux capteurs, cible au dernier instant disponible x+v. Fenêtres
préfixes 1, 4 (primaire), 8. Début de fenêtre connu, aucun retour.
Comparer ridge de précision E14h, même ridge avec division par trois
des poids du triplet détecté, et oracle du groupe (diagnostic).
Un seul ridge, pénalité 1, entraîné sur 4096 scènes indépendantes.
Pour chaque triplet prendre la moyenne sur les trois paires, les axes
et le temps des écarts quadratiques divisés par la somme des deux
variances historiques. Alerte sur le minimum sous le quantile 1 %
des minima de 4096 scènes de calibration indépendantes par fenêtre.
Pas d'apprentissage du seuil sur test.

Graines 73121–73125, SeedSequence [graine, flux], flux 0 entraînement,
1 calibration et 2–6 tests de 2048 scènes chacun : indépendant,
mouvement commun ×5 sans copies, triplet aléatoire partageant 100 %
puis 70 % de la variance de bruit, enfin sans copies avec bruit AR(1)
stationnaire de coefficient 0,85 indépendant entre capteurs (stress).
Mesurer MSE, réduction relative appariée, alerte par scène et triplet
exact sur toutes les scènes positives, variance prédite / cible.
Critère à quatre instants sur >=4/5 graines : fausses alertes <=2 %
et hausse MSE <=1 % dans les deux témoins sans copies hors stress,
copies complètes gain >=10 % et identification exacte >=85 %,
partiel gain >=3 %, ratio de variance >=0,5 hors stress.
CPU total hors imports <=30 s. Signaler séparément si ces mêmes
conditions passent dès un instant. Stress et huit instants descriptifs.
Aucun ajustement après mesure. Pas de preuve sur flux réel ou continu.


### E14j — contrôle de la persistance, 29 décembre 2026

Hypothèse distincte : calibrer sur un mélange de persistances peut
réduire les fausses alertes AR sans perdre la détection des copies
complètes. Mesurer le prix en sensibilité partielle, sans requalifier
E14i. Générateur et ridge E14i identiques, quatre instants uniquement.
Graines 74231–74235, flux 0 entraînement, 1 calibration indépendante,
2–6 mêmes régimes de test E14i (2048 chacun), flux 7 calibration
AR(1) à 0,85. 4096 scènes par flux de calibration et entraînement.
Comparer seuil E14i (quantile 1 % indépendant) et seuil prudent
(quantile 1 % du mélange équilibré indépendant et AR), à modèle égal.
Test additionnel flux 8 : mêmes copies complètes avec bruit persistant
AR(1) 0,85 sur les facteurs communs et individuels.
Critère prudent pour >=4/5 graines : dans chacun des trois témoins
négatifs <=2,5 % d'alertes et hausse MSE <=1 % face au ridge seul,
dans chacun des deux régimes de copies complètes identification exacte
>=85 % et réduction MSE >=10 %. Partiel diagnostic obligatoire
(gain et identification). Ratio variance >=0,5 partout, CPU <=30 s.
Ce test de robustesse suppose le régime AR connu en calibration,
sans accès à l'étiquette du régime du test. Aucun réglage après mesure.


### E14k — différences temporelles à budget égal, 29 décembre 2026

Hypothèse : comparer les variations des écarts entre capteurs,
normalisées par la dispersion des dix paires de la scène, réduit
l'effet de la persistance inconnue et retrouve une partie des
triplets partiels. Reprendre E14i/j (cinq capteurs, historique de
48 erreurs indépendantes, 16 coefficients ridge, division par trois
des poids du triplet signalé, projection fixe). Fenêtre alignée
de quatre instants primaire et douze descriptive, mêmes préfixes.
Même coefficient AR stationnaire pour tous les bruits actuels,
y compris commun, historique indépendant. Aucun retour actuel.

Graines 75341–75345, SeedSequence [graine, flux]. Flux 0 :
4096 scènes indépendantes, apprentissage au premier instant.
Flux 1 et 2 : 2048 scènes négatives chacun, AR 0 et 0,85,
calibration commune aux bras (quantile 1 % des minima du mélange
par bras et fenêtre). Tests 2048 scènes par cellule, flux
10+3i+j pour AR i dans [0, 0,50, 0,95] (trois valeurs), et j
dans [indépendant entre sources, triplet partageant 70 %, 100 %
de variance]. Tests appariés, aucune persistance fournie au modèle.
Comparer score brut E14j, brut relatif, différences relatives
(candidat) et moyenne des deux scores relatifs (diagnostic).
Score par paire = écart quadratique moyen sur axes et temps divisé
par somme des variances historiques. Variante différences sur
incréments successifs. Relatif = diviser par la moyenne des dix
scores de paires avant agrégation en triplets. Mesurer alertes,
triplet exact sur toutes les scènes positives, MSE et gain relatif
face au ridge de précision seul, ratio variance prédite / cible.

Succès opérationnel sur >=4/5 graines à quatre instants : pour
chaque persistance, fausses alertes <=2,5 %, dégradation MSE
négative <=1 %, copies complètes identification >=85 % et gain
>=10 %, partielles identification >=20 % et gain >=3 %, ratio
de variance >=0,5 partout. CPU global <=30 s hors imports.
Attribuer un bénéfice propre aux différences seulement si le candidat
passe et gagne au moins 1 point de gain MSE partiel moyen sur les
trois persistances face au brut relatif sur >=4/5 graines.
Ne pas substituer un autre bras ni la fenêtre longue au primaire.


### E14l — comparaison à date commune, 29 décembre 2026

Hypothèse dérivée du résultat secondaire E14k : sur de nouvelles
graines, douze instants permettent de détecter les erreurs partielles
mieux que les quatre derniers, à cible strictement identique.
Reprendre E14k sans modifier les scores ni les seuils de décision
scientifique. Graines 76451–76455, mêmes tailles, flux et AR que
E14k. Calibrer chaque fenêtre sur son suffixe à date 12, quantile
1 % du mélange 0 / 0,85. Comparer les différences sur les deux
suffixes et le brut relatif à douze. Même ridge, mêmes scènes,
même dernière observation et même cible. Critère par graine :
douze instants différences respectent toutes les bornes E14k et
gagnent au moins trois points de réduction MSE partielle face aux
quatre derniers en moyenne sur les trois AR. Exiger >=4/5 et
CPU <=30 s. Rapporter écarts appariés par graine, alertes et
identification. Pas de conclusion sur une rupture plus récente
que douze instants ni sur la généralisation hors générateur.


### E14m — alertes en flux et rupture inconnue, 29 décembre 2026

Hypothèse : confirmer le même triplet trois fenêtres consécutives
réduit le risque cumulé de fausse alerte face au détecteur E14l
instantané, sans trop retarder la première identification correcte.
Fenêtre glissante 12, pas 1, même score de différences relatives
et seuil E14l (flux 1 et 2, 2048 négatifs chacun, AR 0 et 0,85).
Pas de nouveau prédicteur : isoler le détecteur, sans mesure de MSE.
Cinq capteurs 2D et précisions historiques E14k. Graines 77561–77565,
SeedSequence [graine, flux], flux 10+3i+j pour AR 0 / 0,5 / 0,95
et indépendant / partiel / copies, 512 flux par cellule, 96 instants.
Rupture uniforme indices 24 à 55 inclus (base zéro), inconnue du
détecteur. À partir de la rupture, le triplet aléatoire partage
70 % ou 100 % de la variance des innovations gaussiennes. Conserver
l'état AR précédent, donc dépendance du bruit progressive si AR élevé.
Aucun changement sur témoins. 85 décisions par flux, démarrage sans
confirmation antérieure. Confirmation valable seulement tant que
les trois dernières détections concordent au-dessus du niveau requis.

Mesurer par AR le risque d'au moins une alerte sur flux négatif et
la fréquence par décision. Sur flux positifs, rapporter alertes avant
rupture, identification exacte du triplet dans les 12 et 24 premières
observations touchées, médiane et P90 du rang de première détection
correcte (première observation = 1, absences codées 25 sur horizon 24).
Une alerte incorrecte ne bloque pas la suite. Critère sur >=4/5
graines pour chaque AR simultanément : confirmation à trois ramène
le risque cumulé à <=10 %, sans hausse face au témoin simple,
identification à 24 >=90 % partiel et >=98 % copies, retard médian
supplémentaire <=4 observations dans les deux cas. CPU <=30 s hors
imports. Comparaison appariée, pas de réajustement après mesure.


### E14n — calibration par flux, 29 décembre 2026

Hypothèse : une fenêtre de 18 observations avec seuil calibré sur
le minimum d'un flux négatif entier contrôle le risque cumulé tout
en préservant la détection partielle à 24. Générateur, taille des
tests, flux 10–18 et métriques E14m, nouvelles graines 78671–78675.
Bras appariés : E14m confirmé trois fois (référence, calibration
E14l inchangée), fenêtre 12 puis 18 sans confirmation avec calibration
par flux. Pour chaque largeur, score de différences relatives
inchangé, seuil = minimum des quantiles empiriques 6 % des minima
par flux, séparément sur 1024 flux négatifs AR 0 et 1024 AR 0,85
(flux 3 et 4). Aucun accès à AR en test. Surveillance dès la première
fenêtre complète, 85 ou 79 décisions sur 96 instants. Les bras ont
donc des durées de surveillance et des coûts de calibration différents.

Critère du bras 18 sur >=4/5 graines, chaque AR simultanément :
risque cumulé <=10 %, identification exacte à 24 >=90 % partiel
et >=98 % copies, délai médian supplémentaire <=4 face à E14m
confirmé dans les deux cas. Appliquer les mêmes bornes au bras 12
descriptif. CPU <=30 s hors imports. Comparer les gains de risque
et les délais sans réajuster après mesure. Pas de garantie pour
une durée indéfinie, ni de conclusion sur la MSE.


### E14o — première alerte et deux fenêtres, 29 décembre 2026

Hypothèse : combiner les minima normalisés sur 12 et 18 observations
accélère la première alerte correcte sans compromettre la fiabilité
à 24 observations. Reprendre E14m/n, graines 79781–79785, mêmes
flux 10–18, 512 séries de 96 observations par cellule, AR 0 / 0,5 /
0,95, rupture aléatoire aux indices 24–55. Décisions identiques aux
indices 17–95 inclus pour tous les bras. Pas de retour ni d'accès
à la date du changement. Comparer fenêtres courte, longue et union.
Pour chaque largeur calibrer comme E14n sur les dates communes :
minimum des quantiles 6 % des minima par série (flux 3, 4, AR 0
et 0,85, 1024 séries négatives chacun). Diviser les scores par
ce seuil. Pour l'union, recalculer la même statistique sur le
minimum conjoint normalisé des deux fenêtres sur les mêmes séries.
Alerte si score inférieur au seuil. Triplet du minimum, priorité
à la fenêtre longue en cas d'égalité, puis au plus petit indice.

Préserver les métriques E14m, y compris les détections après erreur.
Pour le critère bloquant ne retenir que la première alerte du flux.
Succès si elle survient après le début du changement (première
observation incluse), au bon triplet, au plus tard au rang 24.
Rapporter aussi succès à 12, alertes prématurées, premier triplet
erroné aux rangs 1–24, absences à 24, médiane des rangs avec échecs
codés 25. Par graine, dans chacun des trois régimes AR : risque
sur flux négatif <=10 %, première alerte correcte à 24 >=85 % en
partiel et >=95 % en copies, perte <=2 points face à la longue sur
ces deux taux. Exiger aussi un gain moyen sur les trois AR >=10
points en partiel à 12 face à la longue. Succès si >=4/5 graines
et CPU total <=30 s hors imports. Aucun ajustement après mesure.
Aucune revendication sur la MSE ou une surveillance illimitée.


### E14p — conséquence sur la prédiction, 29 décembre 2026

Hypothèse distincte : en cas de dépendance partielle, la première
alerte de l'union réduit davantage l'erreur de déplacement sur
les 24 premiers instants touchés que la fenêtre longue, malgré
l'échec E14o. Reprendre sans retouche les trois détecteurs, dates,
tailles et flux de calibration et de test E14o sur graines 80891–80895.
Cible : déplacement synthétique 2D à un pas v (signal commun avant
bruit), accessible seulement à l'évaluation et à l'apprentissage
sur flux 0 indépendant de 4096 scènes, premier instant du générateur
E14i. Ridge sans biais pénalité 1, entrée vitesse moyenne pondérée
par précision historique, sortie 2D, quatre coefficients. Modèle
identique pour tous. Base sans alerte, fenêtres 12, 18, union et
témoin informé du triplet à la rupture. Dès la première alerte
incluse, diviser définitivement par trois les poids des trois
capteurs indiqués et renormaliser. Ni correction ni retour de cible.
Témoin informé inchangé si aucune rupture, pas un optimum.

MSE par coordonnée, sur les 79 décisions en négatif et sur les
12, 24 premières observations touchées et la totalité après rupture
en positif. Gain = 1 − MSE / MSE de base sur la même période.
Critère union sur >=4/5 graines et CPU <=30 s hors imports :
chaque AR perte négative <=1 %, gain à 24 >=3 % partiel et
>=8 % copies. Gain partiel à 24 supérieur à celui de la longue
d'au moins 0,5 point en moyenne sur les trois AR. Rapporter aussi
la comparaison à la courte. Pas de requalification d'E14o, aucune
conclusion sur vidéo réelle ou représentation apprise.


### E14q — correction réversible, 29 décembre 2026

Hypothèse : une correction expirant après six décisions sans alerte
réduit le coût d'une erreur devenue obsolète, tout en préservant
le gain E14p face à une dépendance durable. Fixer ridge, calibration,
détecteur union et calendrier E14p. Graines 81901–81905, flux 0
apprentissage 4096, 3/4 calibration 1024 chacun, 10–18 tests 512
par cellule. AR 0 / 0,5 / 0,95, négatif, partiel ou copies.
Indices de début uniformes 24–47 inclus pour ménager deux périodes
de 24 observations. Paire de séries positives partageant tous les
tirages : innovations communes persistantes ou arrêt après 24
observations, sans réinitialiser le bruit AR. La dépendance
résiduelle peut donc persister après arrêt des innovations communes.

Comparer aucune correction, première alerte définitive, alerte
courante seulement et dernière alerte valable six décisions
(déclenchement inclus, puis cinq, remplacement immédiat sur alerte).
Diviser les poids du triplet actif par trois. Absence de cible
et de dates de changement dans les décisions. MSE par coordonnée,
gain face à aucune correction, fraction des décisions corrigées.
Mesurer négatifs sur 79 décisions, positifs aux rangs 1–24, 25–36,
37–48 et 25–48. Mêmes instants pour les deux scénarios.

Critère du maintien six sur >=4/5 graines, CPU <=30 s hors imports :
pour chaque AR dégradation négative <=0,5 %, et pour chaque type
positif en moyenne sur les trois AR, aux rangs 25–48, avantage
>=5 points de gain sur la correction définitive après arrêt et
perte <=2 points en persistant. Aux rangs 37–48 après arrêt,
part corrigée moyenne <=10 % pour chaque type. Comparer aussi
le bras instantané à titre descriptif. Aucun réglage après mesure.


### E14r — atténuation entre deux alertes, 29 décembre 2026

Hypothèse : réduire progressivement le poids de la correction
améliore la récupération face au maintien six, en conservant
le bénéfice sur erreurs persistantes. Même protocole E14q, mêmes
tailles et indices de flux, graines disjointes 82911–82915.
Même dernier triplet, remplacement sur nouvelle alerte. Diviseur
1 + 2 × 2^(-d/2) aux âges d=0 à 5 depuis la dernière alerte,
puis 1. Demi-vie deux décisions fixée sans recherche. Comparer
aux diviseurs 3 sur six décisions, 3 sur la seule décision
courante et 1 sans correction. Mesurer MSE et gain aux rangs
25–36, 37–48, 25–48, négatifs sur les 79 décisions.

Succès si >=4/5 graines et CPU <=30 s hors imports. Par graine :
sur les rangs 25–48 en moyenne sur les trois AR, pour chacun des
deux types, avantage >=1 point de gain après arrêt et perte <=0,5
point en continu face au maintien six. Sur négatifs, dégradation
<=0,5 % face au ridge seul pour chaque AR. Aucun réglage après
mesure. Évaluer les compromis même en cas d'échec.


### E14s — transfert de dépendance, 30 décembre 2026

Hypothèse : l'atténuation réduit la pénalisation des sortants sans
sacrifier la précision face au maintien six. E14r inchangé sauf
graines 83921–83925 et changement de triplet après 24 décisions.
À bruit commun et tirages initiaux identiques, choisir uniformément
un autre triplet avec un ou deux membres communs (tirage indépendant).
Conserver la mémoire AR. Réutiliser les négatifs, tailles, indices,
régression, calibration et quatre bras E14r sur ces nouvelles graines.
Aucune information de transition fournie aux bras.

Sur les 24 décisions suivant la bascule, relever le premier rang
d'alerte exacte du nouveau groupe (25 si absent), taux à 12 et 24,
MSE et gain relatif au ridge seul, réduction moyenne de précision
brute des sortants (1 − inverse du diviseur). Détail par demi-période.
Par type et recouvrement, moyenne uniforme des trois AR sur les
24 décisions : gain atténué positif, perte au plus 0,5 point de gain
face au maintien et réduction brute des sortants strictement moindre.
Négatifs : perte au plus 0,5 % par AR face au ridge sur 79 décisions.
Succès si 4 graines sur 5 au moins et CPU hors imports ≤30 s.
Aucun réglage après mesure. Le délai mesure une première alerte,
pas la stabilité de la réattribution.


### E14t — mémoire et attente de réattribution, 30 décembre 2026

Hypothèse : avec un seul membre commun, avant la première alerte
correcte, le coût de l'attente sans correction dépasse celui de la
mémoire héritée. Graines 84931–84935, flux, effectifs, calibration,
ridge, seuils et fenêtres E14s inchangés. Comparaison appariée
aux rangs 1–12, 13–24 et 1–24 après transfert, négatifs sur 79 pas.
Gain en % de MSE face au ridge seul. Bras successifs :

- A : atténuation E14r.
- B : vider sa mémoire au changement, sans toucher aux alertes
  (y compris celle du pas courant) ni aux fenêtres du détecteur.
- C : aucune correction avant la première alerte exacte après
  changement, puis A. À partir de cette alerte A et B coïncident.
- D : triplet exact, diviseur 3 avant cette alerte, puis A.
- E : triplet exact et diviseur 3 en continu après changement.

B à E utilisent la vérité simulée, uniquement pour le diagnostic.
B−A isole la mémoire héritée, C−B le retrait des corrections
erronées avant détection, D−C le bénéfice de corriger pendant
l'attente, E−D le remplacement des corrections ultérieures.
Sans détection, attente sur toute la fenêtre. E n'est pas une borne
optimale. Mesurer aussi la fraction de flux avec alerte exacte
au plus tard au rang 19 et, parmi eux, avec le bon triplet encore
sélectionné aux cinq pas suivants sans interruption (état six,
pas nécessairement nouvelle alerte), et avec une alerte concurrente.

Critère par graine : moyenne uniforme des trois AR aux rangs 1–12,
pour partiel 1 et copies 1 séparément, D−C strictement positif et
supérieur à |B−A| d'au moins 2 points. Sur négatifs A perd au plus
0,5 % par AR. Succès si au moins 4/5 et CPU hors imports ≤30 s.
Deux membres communs descriptifs. Aucun ajustement après mesure.


### E14u — contrôle de cohérence récente, 30 décembre 2026

Hypothèse : sans connaître la bascule, suspendre une correction
si le groupe retenu n'est plus cohérent sur les quatre dernières
observations réduit le coût initial à un membre commun sans trop
perdre à deux. E14l n'est pas réouvert comme détecteur court :
seul le poids courant est modifié, jamais l'état ni les alertes.
Score rolling E14m fenêtre 4 du triplet actif, diviseur E14r si
score < 0,8 (énergie relative au moins 20 % sous la moyenne),
sinon 1. Seuil heuristique fixé avant mesure. Référence E14r,
instantané descriptif. Même banc E14s, graines 85941–85945.

MSE et gain face au ridge sur 1–12, 13–24 et 1–24, fraction des
corrections suspendues. Négatifs sur 79 pas. Par graine, moyenne
sur trois AR, pour partiel et copies séparément : gain supplémentaire
face à E14r ≥2 points sur 1–12 à un membre commun, perte ≤1 point
sur 1–24 à deux membres communs. Sur négatifs perte ≤0,5 % face au
ridge par AR. Succès si ≥4/5 et CPU hors imports ≤30 s. Aucun réglage.


### E14v — durée et arrêt, 30 décembre 2026

Hypothèse : le contrôle court E14u inchangé accélère la récupération
après arrêt sans perte importante en régime persistant. Graines
86951–86955, 256 flux par cellule, calibration 1024, entraînement
4096, indices, AR, partage, début et bras E14u. Aucun transfert.
Sur les mêmes tirages, dépendance de durée 12, 24 ou 36 décisions
ou persistante. Mesurer MSE, gain face au ridge et suspensions
sur les 12 décisions suivant chaque arrêt et les mêmes dates
en persistant. Négatifs indépendants sur 79 pas. Pas de date
communiquée au contrôleur. Aucun ajustement.

Critère par graine et par type de partage : moyenne uniforme sur
les trois AR et trois durées, avantage du contrôle face à
l'atténuation ≥1 point de gain après arrêt et perte ≤1 point en
persistant. Sur négatifs, perte ≤0,5 % face au ridge par AR.
Succès si ≥4/5 et CPU hors imports ≤30 s. Les fenêtres appariées
ne sont pas des répétitions indépendantes. Examiner les durées
séparément même si la moyenne satisfait les critères.


### E15a — transfert des corrections dans un prédicteur latent, 30 décembre 2026

Hypothèse : une meilleure estimation du déplacement réduit aussi
l'erreur sur la représentation future d'une image. Graines inédites
87961–87965. Images 12×12 périodiques, une tache gaussienne σ=1,2.
Centres initiaux uniformes, trajectoires intégrant les déplacements
E14 multipliés par 0,7 pixel. Encodeur PCA centré à 12 composantes
appris sur 2048 images indépendantes puis gelé. Sur 8192 transitions
indépendantes, apprendre par ridge (λ=1) un prédicteur du latent
suivant à partir du latent courant et de ses produits avec dx, dy,
dx², dy², dx·dy. Déplacement estimé par ridge E14p, appris sur
4096 exemples, capteurs indépendants pendant l'apprentissage.
Même prédicteur pour tous les bras. Témoin sans action régressé
sur le latent seul, persistance, vrai déplacement diagnostique et
contrôle par permutation circulaire des scènes courantes entre flux.

Test E14s, 128 flux par cellule, calibration 1024, mêmes indices et
AR. Partage partiel et copies persistants, transfert avec un membre
commun, négatifs indépendants. Mesurer aux rangs 25–48 pour tous
(début fictif sur négatifs). MSE latente et physique par coordonnée,
variance latente et rang effectif par rapport de participation.
Moyennes uniformes des gains relatifs par AR pour chaque graine.

Succès si ≥4/5 et CPU hors imports ≤30 s. Pour chaque graine :
sur les deux types persistants, contrôle E14u vs ridge seul ≥2 %
de réduction de MSE latente et gain physique positif. Sur les deux
transferts, perte latente ≤1 % face au ridge. Sur négatifs perte
≤0,5 % face au ridge. Dans chaque régime, gain latent ≥10 % face
au témoin sans action et à la permutation, rang effectif cible et
prédit ≥4 et variance prédite ≥50 % de la cible. Atténuation E14r
descriptive. Aucun réglage après mesure. Les cinq capteurs simulés
sont des estimations disponibles avant la cible, pas des modalités
indépendantes ni un mouvement inféré des pixels. Aucun média réel.


### E15b — anticipation à partir du passé, 30 décembre 2026

Hypothèse : la fusion d'un déplacement visuel bruité et de cinq
mesures terminées améliore la prévision à un pas face à la vision
seule et à la vitesse constante. Graines 88971–88975, PCA E15a
gelée, tache et échelle identiques. Deux images observées avec bruit
gaussien pixel σ=0,25 indépendant, cible propre. Position estimée
par phase du premier harmonique horizontal et vertical de la
reconstruction PCA. Différence circulaire / 0,7. Aucune position
vraie en entrée. Vitesse AR(1) stationnaire de coefficient 0,9,
innovation normale, rotation imprévisible ±90° avec probabilité
0,1 par transition. Contrôle séparé sans inertie (coefficient 0).

Sur 8192 transitions indépendantes avec inertie et capteurs
indépendants, ridge λ=1 vers le mouvement suivant depuis vision,
capteurs ou concaténation. Prédicteur latent commun par produits
E15a appris avec le mouvement prévu par fusion. Comparer persistance
du latent observé, vitesse visuelle constante, vision apprise,
capteurs seuls, fusion brute et fusion avec E14u (mêmes poids).
Ajouter vitesse visuelle constante par translation directe de la
tache estimée, et témoin immobile reconstruit. Pas d'accès aux
mesures du pas à prédire. Vérifier par remplacement du futur.

Test 96 flux par cellule, calibration 1024, mêmes indices, AR du
bruit et partage persistant E14 (indépendant, partiel, copies).
Après 24 mesures depuis le début de la perturbation, prédire les
24 déplacements suivants. MSE latente et physique, rang, ventilation
virages et pas ordinaires. Gains relatifs moyens uniformes sur
les neuf cellules par graine. Succès si ≥4/5 et CPU hors imports
≤30 s. Avec inertie, fusion corrigée : gain latent ≥2 % sur vision
apprise et sur chacun des deux témoins vitesse constante, gain
physique positif face à la vision apprise, rang prédit ≥4 dans
chaque cellule. Sans inertie aucun gain physique moyen >2 % face
au déplacement nul. Comparer aussi la fusion brute sans critère
de sélection. Aucun réglage après mesure. Pas de vidéo réelle.


### E15c — ablation appariée du mouvement visuel, 30 décembre 2026

Après E15b, hypothèse : le mouvement extrait des images apporte
au moins 1 % de gain latent et un gain physique positif à correction
E14u identique. Même protocole et mêmes bras, nouvelles graines
89981–89985. Ajouter capteurs corrigés sans déplacement visuel
(la représentation de l'image courante reste disponible). Garder
le décodeur latent commun E15b et comparer aussi les prédicteurs
latents réajustés séparément sur les mêmes transitions d'entraînement
pour vision et capteurs. Le contrôle principal est le bras capteurs
corrigés avec son propre prédicteur latent. Comparaison face à la
fusion corrigée, mêmes neuf cellules avec inertie et même agrégation.
Succès si ≥4/5 et CPU hors imports ≤30 s. Aucun réajustement sur test.


### E15d — bruit partagé, 30 décembre 2026

Hypothèse : partager le bruit entre l'image courante et la vitesse
visuelle pénalise la prédiction latente. Graines 90991–90995,
neuf cellules avec inertie E15c, mêmes tailles, calibration et poids
appris par graine puis gelés. Deux observations A et B de chaque
image (flux 163 et 164, σ=0,25). Croiser le latent courant A ou B
avec la vitesse visuelle calculée sur la paire temporelle A ou B.
Comparer AA+BB à AB+BA en moyennant les MSE avant les rapports.
Les vitesses prédites, latents et cibles restent les mêmes ensembles.
Capteurs corrigés avec prédicteur dédié comme référence, sur A et B.
Covariance centrée par coordonnée entre erreur circulaire de position
courante (unités déplacement, diviser par 0,7) et erreur sur la vitesse
suivante prévue, puis moyenne des coordonnées et des deux couplages.

Par graine, moyenne uniforme sur les neuf cellules. Succès si gain
latent croisé ≥1 % face au partagé, covariance moindre en croisé et
écart absolu de MSE physique ≤1e−12 dans chaque cellule. Au moins
4/5 et CPU hors imports ≤30 s. Comparaison aux capteurs descriptive.
Aucun réglage. Deux vues uniquement comme diagnostic synthétique.


### E15e — deux sorties sur une seule vue, 30 décembre 2026

Hypothèse : dissocier vitesse physique et translation utile au
prédicteur latent réduit le coût du bruit partagé sans seconde vue.
Graines 92001–92005, neuf cellules avec inertie E15c, mêmes données
d'entraînement par graine et régularisation. Garder la vitesse
fusionnée E15c pour la sortie physique. À partir des mêmes quatre
entrées (vitesse visuelle, capteurs), apprendre un deuxième ridge
4×2 vers la vitesse future moins l'erreur circulaire de position
estimée (en unités de déplacement). Entraîner un prédicteur latent
E15c de même taille avec cette translation. La position vraie est
réservée à la supervision synthétique et aux mesures. Une seule
vue par instant au test, mêmes corrections E14u. Comparer à fusion
E15c et capteurs corrigés avec prédicteur dédié. Mesurer aussi la
MSE de translation face au déplacement depuis la position observée
jusqu'à la cible (vitesse future moins erreur de position).

Critère par graine, moyenne uniforme sur les neuf cellules :
gain latent ≥1 % face à la fusion et ≥0,5 % face aux capteurs,
MSE de translation moindre que si l'on utilisait la vitesse fusionnée,
sortie physique inchangée. Succès si ≥4/5 et CPU hors imports ≤30 s.
Aucun réglage sur les essais. Pas de vidéo réelle.


### E15f — prédiction directe, 30 décembre 2026

E15e améliorait la translation mais dégradait le latent. Nouvelle
hypothèse : laisser la régression latente pondérer séparément les
vitesses visuelles et capteurs, sans cible intermédiaire de translation,
fait mieux que les capteurs corrigés. Graines inédites 93011–93015,
une vue, mêmes neuf cellules, données et sorties physiques E15e.
Ridge λ=1 sur les produits du latent avec les 15 monômes de degré
0 à 2 des quatre entrées. Comparer à E15c (capteurs dédiés et fusion),
et à un témoin de même taille remplaçant la vitesse visuelle par
deux gaussiennes indépendantes calibrées sur l'écart type visuel
d'entraînement (flux 165 apprentissage, 166 et indice de flux en test).
Mesurer aussi la durée CPU et les coefficients supplémentaires.
Par graine : gain latent moyen ≥1 % face aux capteurs dédiés et au
témoin de même taille, gain positif face à la fusion. Au moins 4/5
et CPU hors imports ≤30 s. Aucun réglage. En cas d'échec suspendre
les variantes sur ce banc et privilégier une comparaison de transfert.


### E15g — transfert visuel et coût, 30 décembre 2026

Hypothèse : le gain d'E15f résiste au changement de bruit et aux
virages avec un coût de prédiction acceptable. Reconstituer une fois
les cinq modèles E15f (93011–93015) et leurs seuils, les figer sans
adaptation. Nouveaux tests 94021–94025 appariés par indice, neuf
cellules et effectifs E15f, mêmes trajectoires et mêmes tirages de
bruit pour σ pixel 0,10 / 0,25 / 0,50. Références capteurs dédiés et
fusion compacte. MSE latente globale, sur virages à venir et hors
virages, rang effectif. Uniquement les mesures achevées. Agréger
les gains relatifs par moyenne uniforme des neuf cellules, puis
par graine. Les niveaux de bruit sont appariés.

Temps CPU de la seule prédiction latente à entrées préparées, lots
de 96 observations, y compris produits et projections propres à
chaque bras. Après échauffement, médiane de neuf blocs de 30 appels
par bras en ordre tournant, sur le même lot par graine à σ=0,25
(première cellule). Hors perception, correction commune et simulation.

Critère par graine à chaque σ : gain global ≥1 % face aux capteurs
et positif face à la fusion, perte sur virages ≤2 % face à chacun,
rang du direct ≥4 par cellule. Coût direct ≤2 fois celui des capteurs.
Succès si ≥4/5 et CPU total hors imports ≤30 s. Conserver les échecs
par critère et par niveau. Aucun ajustement. Simulations uniquement.


### E15h — choix entre les deux prédicteurs compacts, 30 décembre 2026

Nouvelle hypothèse exploratoire issue de E15g : utiliser la vitesse
visuelle seulement sur les images assez propres permet d'approcher
le meilleur bras compact sans connaître le bruit réel. Modèles et
calibration E15f gelés. Nouvelles graines test 95031–95035, mêmes
neuf cellules et effectifs. σ inédits 0,07 / 0,15 / 0,22 / 0,32 /
0,45 appariés. Estimation sur les deux images passées par médiane
des valeurs absolues des détails diagonaux de Haar 2×2 disjoints,
divisée par 0,67449. Aucune étiquette de bruit en entrée. Fusion
compacte si estimation <0,20 (seuil heuristique après E15g), sinon
capteurs corrigés dédiés. Deux jeux de poids, une seule prédiction
par exemple. Mesurer aussi la fraction de choix, MSE globale et
virages. Comparer les temps CPU en lots de 96 (comme E15g, niveau
0,22, première cellule), estimation et aiguillage inclus, entrées
visuelles et capteurs déjà préparés pour tous les bras.

Par graine : gain moyen face aux capteurs ≥0,3 % sur les cinq niveaux
et gain positif face à la fusion. À chaque niveau perte ≤0,5 % face
au meilleur bras fixe sur l'ensemble des pas et ≤2 % sur virages
(moyenne des rapports par cellule contre chacun des bras). Temps
≤2 fois les capteurs. Succès si ≥4/5 et CPU total ≤30 s hors imports.
Ne pas retoucher le seuil après observation. Pas de vidéo réelle.


### E15i — mémoire de qualité, 30 décembre 2026

Hypothèse : une moyenne causale des détails diagonaux approche
E15h à coût réduit lorsque le bruit change. Poids et seuils E15h
figés (93011–93015), tests 96041–96045, neuf cellules E15h.
96 flux par cellule, prévisions aux indices 47 à 94 inclus.
Trois segments de 16 décisions, alternance σ=0,12 et 0,40,
moitié des flux par sens initial. Image 46 au bruit initial.
Mesure courante : moyenne absolue des 36 détails diagonaux Haar
divisée par sqrt(2/π). État initial sur image 46 puis moyenne
exponentielle de poids courant 0,5. Fusion si état <0,20.
Aucune date de changement en entrée. Comparer aux deux bras fixes,
E15h et mesure courante seule. Mesurer MSE latente globale, par
bruit et sur virages, rang, taux de choix correct selon le seuil
de bruit simulé, délai jusqu'au premier choix attendu (0 immédiat,
16 si absent) et stabilité des trois premiers choix attendus
consécutifs. Le choix attendu ne garantit pas l'erreur minimale.

CPU apparié sur la première cellule, 96 × 48 prévisions en lot,
un échauffement, médiane de cinq passages en ordre tournant.
Mesurer séparément la sélection avec prédiction et la chaîne
depuis pixels bruités et observations capteurs jusqu'au latent
prédit (correction E14u comprise, simulation et calibration exclues).
Comparer aux capteurs et à E15h. Par graine, gains moyens sur
les neuf cellules ≥0,3 % face aux capteurs, positifs face à la
fusion, perte ≤0,3 % face à E15h. Délai moyen ≤2 décisions par
sens, prédiction avec sélection au moins deux fois plus rapide
qu'E15h et chaîne complète ≤1,20 fois celle des capteurs.
Succès si ≥4/5 et CPU hors imports ≤45 s. Aucun réglage après essai.


### E15j — utilité propre de la mémoire, 30 décembre 2026

E15i ne distingue presque pas mémoire et estimation instantanée.
Hypothèse : près du seuil, la mémoire aide suffisamment pour
compenser son retard. Même protocole et mêmes poids, sans retoucher
le seuil, sauf tests 97051–97055, bruit 0,17 / 0,23 et chronométrage.
Comparer les mêmes cinq variantes. Sur la première cellule de
chaque graine, chaîne complète E15i pour capteurs, estimation
instantanée et mémoire. Après échauffement, douze blocs alternant
les six permutations deux fois. Médiane des rapports au sein des
blocs, conserver les temps bruts. Pas de sélection de la meilleure
exécution. Rejouer pour mesurer la variabilité.

Par graine : gain latent mémoire ≥0,1 % face à l'instantané, positif
face aux deux bras fixes, perte sur virages ≤0,5 % face à l'instantané.
Délai moyen ≤2 décisions par sens. Coût ≤1,20 fois les capteurs
et ≤1,10 fois l'instantané. Succès si ≥4/5 et CPU hors imports ≤45 s.
Si la mémoire échoue, ne pas l'adopter ni régler son poids ici.


### E16a — prévision visuelle réelle, 30 décembre 2026

Hypothèse : une vitesse visuelle locale constante réduit la MSE
future face à la persistance. Deux clips MDN, mouvement et dimensions
inspectés avant protocole, sans scores. Développement flower, test
réservé rabbit320. Pas de réglage, pas d'apprentissage, pas de graines
pour ce calcul déterministe. Aucun recouvrement de clips entre lots,
même diffuseur. Dépôts sous CC0 1.0, attribution aux dépôts, auteurs
originaux des prises de vue non vérifiés séparément. Fichiers non
redistribués. Vérifier SHA-256 avant décodage, vidéo uniquement.

- [flower.mp4](https://github.com/mdn/interactive-examples/blob/13024db581b08fae11a0ca229497198b9b0534e7/live-examples/media/cc0-videos/flower.mp4) · [licence](https://github.com/mdn/interactive-examples/blob/13024db581b08fae11a0ca229497198b9b0534e7/LICENSE)
- [rabbit320.mp4](https://github.com/mdn/learning-area/blob/21973263ba859ff3477919087b488157f9d618a6/html/multimedia-and-embedding/video-and-audio-content/rabbit320.mp4) · [licence](https://github.com/mdn/learning-area/blob/21973263ba859ff3477919087b488157f9d618a6/LICENSE)

FFmpeg, niveaux de gris 0–1, largeur 64, hauteur 36 ou 48,
réduction par aire. Pour h=1 et 3, chaque triplet t−h,t,t+h
valide (pas de glissement 1). Région centrale 48×24 ou 48×32.
Blocs 8×8. Estimer sur les deux premières images un décalage
entier par bloc minimisant la MSE du bloc courant face au passé,
recherche ±3 pixels par axe, préférence au déplacement de norme
minimale à égalité. Reporter le même décalage de lecture dans
l'image courante pour prédire la suivante. Comparer à l'image
courante inchangée et au meilleur décalage commun à tous les blocs.
Mesurer MSE, MAE, gain relatif de MSE sur le clip, part de victoires
strictes et résultats par tiers temporel. Unité de validation : clip,
pas triplet. Succès exploratoire si gain local ≥2 % sur le clip
réservé à h=3, perte ≤1 % à h=1 et CPU de calcul total ≤30 s hors
décodage. Aucun réglage après mesure. Pas de validation E15.


### E16b — demi-pixels, 30 décembre 2026

Hypothèse : affiner le déplacement par bloc à un demi-pixel réduit
la MSE de prévision à un pas face au déplacement entier sans coût
important en précision à trois pas. Fleur et lapin E16a réservés
au développement. Deux nouveaux tests MDN dont seuls les métadonnées
et aperçus ont été examinés. Pas d'entraînement ni réglage après test.
Sources non redistribuées, vérifiées par empreinte dans le script.

- [bug_video_640.mp4](https://github.com/mdn/shared-assets/blob/37a0345c926d16c18525f739d20f1361b48c2f39/videos/learn/bug_video_640.mp4), 30 images/s. [Origine Pexels déclarée par le contributeur MDN](https://github.com/mdn/shared-assets/pull/59), [licence Pexels](https://www.pexels.com/license/). Prise originale non identifiée séparément.
- [video.mp4](https://github.com/mdn/dom-examples/blob/482bdd4e805ba5f683d3817af531b8250d179e3f/canvas/chroma-keying/media/video.mp4), renommer green.mp4, 60000/1001 images/s. [Licence CC0 du dépôt MDN](https://github.com/mdn/dom-examples/blob/482bdd4e805ba5f683d3817af531b8250d179e3f/LICENSE). Auteur de la prise non vérifié séparément.

Même protocole E16a, tous les triplets, pas h=1 et 3 en images
(et non en temps égal). Largeur 64, hauteur 36 et 38 respectivement,
région centrale 48×24. Après recherche entière ±3, essayer les huit
voisins à demi-pixel du gagnant local dans les limites ±3. Égalités
en faveur de l'entier, puis axes avant diagonales. Interpolation
bilinéaire à l'estimation et à la prévision. Mêmes témoins E16a.
Mesurer MSE, MAE, victoires et gains par tiers, gain relatif au local
entier et à la persistance. Succès si sur chacun des deux clips,
gain ≥2 % sur l'entier à h=1, perte ≤1 % sur l'entier à h=3, perte
≤1 % sur la persistance à h=1 et CPU total hors décodage ≤30 s.
Unité de comparaison : clip. Pas de validation du modèle E15.


### E16c — retour différé, 30 décembre 2026

Hypothèse : sélectionner par bloc la méthode ayant mieux prédit
l'image présente limite les pertes du demi-pixel face à la persistance.
Développement sur les quatre clips E16a/b, pas de réglage. Test
exploratoire sur [friday.mp4](https://github.com/mdn/interactive-examples/blob/13024db581b08fae11a0ca229497198b9b0534e7/live-examples/media/cc0-videos/friday.mp4) (MDN interactive-examples,
répertoire cc0-videos, [licence du dépôt](https://github.com/mdn/interactive-examples/blob/13024db581b08fae11a0ca229497198b9b0534e7/LICENSE)).
Aperçu examiné avant E16b, aucun score antérieur. Média non
redistribué. 185 images à 30 Hz. Un seul clip réservé, même diffuseur,
aucune généralisation. Pas de vidéo supplémentaire choisie après test.

Réduction et blocs E16b. Ramener le fond vert à 29,97 Hz en
gardant une image sur deux à partir de la première. Autres clips
inchangés (29,97 ou 30 Hz). Pour h=1,3 et t de 2h à N−h−1,
comparer les deux prévisions émises en t−h pour t (MSE locale
sur blocs 8×8). En t choisir pour t+h le demi-pixel seulement
en cas de victoire stricte, sinon persistance. Retard h images.
Comparer aux deux bras fixes, choix global selon la même règle,
mélange fixe 50/50 et oracle local a posteriori exclu des décisions.
Mesurer MSE, MAE, fréquence d'activation, accord avec l'oracle
sur blocs sans égalité, coût de sélection et temps total CPU.
Critère sur friday : à chaque horizon perte ≤1 % face à chacun des
deux bras fixes, gain ≥1 % face à au moins un des deux à chaque
horizon. CPU total hors décodage ≤30 s. Calcul déterministe sans
entraînement. Aucun changement de seuil après mesure.


### E16d — contours et lissage, 30 décembre 2026

Hypothèse : le mélange égal E16c améliore la prévision y compris
les contours face à une image inchangée et à un simple lissage.
Nouveaux extraits Chromium, premières images et métadonnées vues,
aucune mesure préalable. [Inventaire](https://github.com/chromium/chromium/blob/4e4d00cbd95899585772ea8cb3674bd5501bab30/media/test/data/README.md).
Pas de redistribution. [Licence Chromium](https://github.com/chromium/chromium/blob/4e4d00cbd95899585772ea8cb3674bd5501bab30/LICENSE) pour
[bear-320x240.webm](https://github.com/chromium/chromium/blob/4e4d00cbd95899585772ea8cb3674bd5501bab30/media/test/data/bear-320x240.webm)
(82 images, 29,97 Hz, pas de mention particulière dans l'inventaire).
[Licence AOM](https://github.com/chromium/chromium/blob/4e4d00cbd95899585772ea8cb3674bd5501bab30/media/test/data/licenses/AOM-LICENSE)
indiquée dans l'inventaire pour les trois vecteurs AV1 à 30 Hz :
[av1-svc-L1T2.ivf](https://github.com/chromium/chromium/blob/4e4d00cbd95899585772ea8cb3674bd5501bab30/media/test/data/av1-svc-L1T2.ivf), [av1-film_grain.ivf](https://github.com/chromium/chromium/blob/4e4d00cbd95899585772ea8cb3674bd5501bab30/media/test/data/av1-film_grain.ivf), [av1-show_existing_frame.ivf](https://github.com/chromium/chromium/blob/4e4d00cbd95899585772ea8cb3674bd5501bab30/media/test/data/av1-show_existing_frame.ivf).
8, 10 et 10 images respectivement. Écarter allintra (3 Hz et
scène similaire). Les cinq clips E16a–c ne participent pas au test.

E16b à largeur 64, hauteurs 48, 36, 52 et 44 respectivement.
Centre 48×24 si hauteur 36, sinon 48×32. Triplets t−h,t,t+h,
h=1 et 3 dès t=h, sans délai de sélection. Persistance, demi-pixel,
moyenne arithmétique fixe et flou spatial seul (filtre séparable
[1,2,1]/4 appliqué à l'image courante avant découpage).
MSE, MAE, erreur absolue des différences signées horizontales et
verticales (MAE des gradients), rapport de variation totale à la
cible. Mesurer aussi la MAE sur arêtes changeantes définies pour
l'évaluation seule par |gradient cible − gradient courant| ≥ 8/255.

Critère exploratoire par clip à h=1 : MSE du mélange inférieure aux
deux prédicteurs dont il est issu et au flou, MAE et MAE des gradients
inférieures à la persistance et au flou, variation totale ≥95 % de
la cible. Succès si au moins trois clips sur quatre dont bear et
CPU hors décodage ≤30 s. h=3 descriptif vu la brièveté. Aucun
apprentissage, aucun réglage après mesure. Pas de généralisation.


### E16e — direction du mouvement, 30 décembre 2026

Diagnostic après E16d, sans nouveau test indépendant. Sur les neuf
clips connus E16a–d, mêmes hauteurs et cadences que E16c/d, tous les
triplets E16b. Conserver les décalages estimés au demi-pixel, inverser
uniquement leur signe au moment de la lecture dans l'image courante.
Mélanger chaque prévision à parts égales avec la persistance.
Comparer également à la moyenne des deux mélanges (témoin symétrique,
mêmes amplitudes et aucun sens privilégié). Ne jamais lire la cible
avant la prévision. Mêmes métriques E16d. Compter les blocs mobiles.

Hypothèse descriptive à un pas : le mélange orienté bat le mélange
inversé et le symétrique en MSE et MAE de gradients sur ≥6/9 clips,
égalités comptées comme non-succès, CPU hors décodage ≤30 s.
Trois pas descriptifs. Aucun réglage. Inverser le signe conserve
les coefficients d'interpolation à permutation près mais change les
pixels échantillonnés. Ce contrôle n'isole pas tous les effets du flou.


### E16f — activité passée et transfert, 30 décembre 2026

Hypothèse : le mélange orienté E16e améliore les contours à un pas
sur deux sources plus longues, y compris face au témoin symétrique.
Fichiers de test Chromium, sans recouvrement connu avec E16a–e.
Aperçus et métadonnées consultés, aucune mesure préalable.
[Inventaire et provenance](https://github.com/chromium/chromium/blob/4e4d00cbd95899585772ea8cb3674bd5501bab30/media/test/data/README.md),
[licence générale du dépôt](https://github.com/chromium/chromium/blob/4e4d00cbd95899585772ea8cb3674bd5501bab30/LICENSE). Analyse locale de
ces fichiers de test uniquement, sans redistribution. Le dépôt ne
documente pas de licence individuelle des prises originales.
- [spherical_frag.mp4](https://github.com/chromium/chromium/blob/4e4d00cbd95899585772ea8cb3674bd5501bab30/media/test/data/spherical_frag.mp4)
  201 images à 30 Hz, vidéo équirectangulaire stéréo, moitié haute
  seule après réduction à 64×64, donc 64×32.
- [glass-blowing2-dolby-vision-profile-8-1-frag.mp4](https://github.com/chromium/chromium/blob/4e4d00cbd95899585772ea8cb3674bd5501bab30/media/test/data/glass-blowing2-dolby-vision-profile-8-1-frag.mp4)
  extrait de démonstration Dolby GlassBlowing2, 120 images à 60 Hz
  en 64×36, conserver les indices pairs pour 30 Hz. Luminance codée
  convertie en gris par FFmpeg sans rendu HDR perceptuel. Décrire
  également les 120 images natives à part, sans les compter deux fois.

Même décodage E16a (empreintes dans le script), centre 48×24,
triplets h=1 et 3, pas de glissement 1. Tous les bras E16e plus
demi-pixel seul. Mesures E16d sur chaque clip entier puis selon la
fraction des blocs 8×8 déplacés estimée à partir des deux images
déjà vues : zéro, >0 à 25 % inclus, >25 %. Aucun tri par cible.
Signaler les groupes vides. Unité de comparaison : clip, aucune
inférence statistique sur les fenêtres chevauchantes.

Succès si à h=1 à 30 Hz, sur chacun des deux clips, mélange strictement
meilleur en MSE et MAE de gradients que persistance et symétrique,
perte ≤1 % en MAE de gradients face au demi-pixel, variation totale
≥95 % de la cible. CPU total hors décodage ≤30 s. Trois pas et
strates descriptifs. Aucun apprentissage ni réglage après mesure.


### E16g — phase de décimation, 30 décembre 2026

Diagnostic après E16f, même vidéo GlassBlowing2. Hypothèse :
la perte de MSE face à la persistance à un pas à 30 Hz persiste
sur les images impaires (indices commençant à zéro). Comparer sans
réglage les deux phases et le traitement natif 60 Hz h=2 à même
durée de prévision. Vérifier l'identité des erreurs moyennes par
pondération des effectifs. Les deux phases se partagent les mêmes
événements, pas de test indépendant. Mesurer aussi la fraction
de paires adjacentes strictement identiques après réduction et les
erreurs des contours. CPU hors décodage ≤15 s.


### E16h — lumière et cohérence spatiale, 30 décembre 2026

Hypothèse : une variation uniforme d'éclairage peut créer de faux
déplacements. Aligner la moyenne de l'image précédente sur celle
de l'image courante avant la recherche E16b doit les réduire sans
modifier la cible ni dégrader sensiblement le mouvement régulier.
Aucun écrêtage après alignement, moyenne sur l'image entière.
Prévision à un pas par mélange égal E16e, témoin persistance.

Graines 98051–98055, 32 textures par graine, 36×64, intensités
entières uniformes de 48 à 207, lissage binomial 3×3 et arrondi.
Sur une même image courante, croiser trois mouvements horizontaux
(statique, ±1 pixel uniforme, ±1 pixel en sens contraires de part
et d'autre de la colonne 32) avec deux éclairages de la seule
image passée (inchangé ou ±24, signes aléatoires). Pour les deux
mouvements non nuls, évaluer la poursuite et le retournement
avec passé strictement identique. Décalages circulaires par moitié
dans le cas opposé. Mesurer MSE, erreur absolue des gradients,
erreur de vecteur, part de blocs déplacés. Indicateurs causaux :
valeur absolue du saut moyen et moyenne des distances euclidiennes
entre vecteurs de blocs voisins (horizontal et vertical), en pixels.

Succès si ≥4/5 graines et CPU hors décodage ≤30 s. Sur statique
éclairé réduire les faux mouvements d'au moins 20 points. Sur
translation éclairée poursuivie réduire la MSE d'au moins 10 %,
sur translation stable poursuivie perte ≤1 %. Sur mouvements
opposés poursuivis, décrire séparément le coût des frontières.
Aucun réglage. Diagnostic descriptif sur les onze clips connus
aux cadences proches de 30 Hz (E16e/f), pas de test indépendant.
Séparer les cas de saut ≥4 niveaux et de désaccord ≥0,5 pixel
avant correction. Conserver les cas sans activité et les effectifs.
Ne pas assimiler association et cause sur ces clips.


### E16i — concentration de la perte en verrerie, 30 décembre 2026

Après observation d'E16h (une décision représente 96,87 % du
surcoût net en phase paire), diagnostic descriptif sur le même clip,
pas un test indépendant. Hypothèse : une même transition domine
aussi la phase impaire. À horizon 33,3 ms, conserver toutes les
prévisions des deux phases et les index natifs à partir de zéro.
Par phase mesurer la contribution du plus grand excès de MSE
mélange moins persistance au surcoût net et à la somme des seuls
excès positifs, le gain sur les autres décisions, l'écart absolu
moyen entre images successives, les deux indicateurs E16h et les
erreurs des bras. Vérifier si les fenêtres passées des deux maxima
couvrent une même transition native et si chaque maximum explique
plus de la moitié de la perte nette. Examiner visuellement la
transition. Aucun changement de modèle, aucun retrait du résultat
principal ni ajustement de seuil. CPU hors décodage ≤10 s.


### E16j — repli après coupe observée, 30 décembre 2026

Hypothèse : la règle décalée E1v-j réduit l'erreur juste après une
coupe sans confondre panoramique et changement de scène. Transcrire
en NumPy les seuils gelés de cut_history.detectors (hybrid), puis
cut_similarity.similarity (corrélation <0,5). Comparer sans filtre,
filtre centré et décalé ±2, tous deux sur la même zone 20×28 de
l'image courante 24×32. Le passé est seul décalé. Images 48×64
réduites 2×2 pour la détection. Alerte en t sur le passage t−1 à t :
repli sur l'image t uniquement pour prédire t+1. Sinon mélange E16e.
Pas d'apprentissage, aucune optimisation sur la verrerie.

Test synthétique indépendant, graines 99061–99065, 24 textures
uniformes entières [32,223] de taille 24×32 par graine agrandies
×2. Montage de plans de 12 images, vitesse horizontale ±2 pixels
par pas, 23 raccords par graine. Contrôles indépendants sans coupe
par texture : statique, saut de lumière +30, panoramique 4 pixels
par pas, inversion soudaine de +4 à −4 (pas 6), décalages circulaires.
Mesurer rappel et fausses alertes, MSE du mélange, persistance et
replis aux pas après coupe et ailleurs. Par graine, règle décalée :
rappel ≥90 %, taux de fausses alertes ≤1 % sur chaque contrôle,
gain de MSE ≥20 % sur le mélange immédiatement après raccord et
perte ≤1 % ailleurs sur montage. Succès si ≥4/5 et CPU hors décodage
≤30 s. Ne pas compter comme erreur de détection la prévision d'une
coupe future ni retirer ces prévisions du bilan global.

Diagnostic distinct, nouveau montage de sources déjà vues E16a–c,
sans prétendre à une validation sur sources inédites : 4 tours en
ordre fleur, lapin, insecte, fond vert, Friday, 32 images par plan
(indices 0–127 sans répétition par source, fond vert décimé ×2),
même redimensionnement 64×48 pour tous. Seules les 19 jonctions
ajoutées sont annotées, les autres alertes restent non qualifiées.
Verrerie E16f aux deux phases 30 Hz, seule coupe annotée entre les
images natives 1 et 2. Mesurer aussi le coût du détecteur.


### E16k — mouvement après coupe, 30 décembre 2026

Diagnostic après E16j. Hypothèse : sans modifier la coupe ni
l'alerte, la persistance gagne sur un nouveau plan fixe, mais perd
sur une translation de deux pixels. Des textures très détaillées
peuvent favoriser le lissage par mélange même quand le mouvement
vient du plan précédent. Nouvelles graines 100071–100075.
32 couples indépendants par graine, mêmes textures E16j.
Comparer les mêmes couples à résolution initiale et après deux
passes de lissage binomial 3×3 circulaire arrondi. Pour chaque
paire, ne changer que la cible : translation horizontale de 0, 1,
2 ou 4 pixels de signe aléatoire commun. Même détection décalée
sur les deux premières images. Rapporter rappel, MSE du mélange,
du repli, de la persistance, du flou spatial 3×3 E16d et du mélange
symétrique. Sur textures initiales, succès si le repli réduit la
MSE à vitesse nulle et la dégrade à deux pixels sur ≥4/5 graines,
CPU ≤15 s hors imports. Vérifier l'hypothèse de lissage à titre
descriptif. Aucune vitesse future fournie aux prédicteurs, pas de
choix de règle d'après le test. Aucune validation indépendante réelle.


### E16l — incertitude sur le premier déplacement, 30 décembre 2026

Hypothèse : une distribution sur plusieurs translations du nouveau
plan réduit l'erreur probabiliste face à la persistance et au flou
sans surcoût important sur les contours de sa moyenne. E16j décalé
gelé. Après alerte, cinq images nettes : plan courant (poids 1/2)
et ses quatre translations cardinales de 2 pixels (1/8 chacune).
Sans alerte, mélange E16e seul dans tous les bras sauf persistance
pure. Témoins : mélange E16e, persistance pure, repli E16j, repli
sur flou E16k, moyenne ponctuelle des cinq hypothèses. Pas de choix
d'après la cible. Aucun réglage de masses sur le banc E11.

Graines 101081–101085. 32 paires indépendantes par graine, 48×64,
texture E16k plus six rectangles aléatoires par image, lissage
binomial une fois pour la moitié des paires. Cibles appariées :
translation de 0, 1, 2, 4 pixels, chacune des huit directions de
grille pour les vitesses non nulles (norme maximum). Moyenne
uniforme par direction puis par vitesse puis par scène. Détail
par vitesse, jamais de sélection du meilleur futur a posteriori.
Mesurer score d'énergie sur image entière (distance RMS en unités
0–1) : distance moyenne à la cible moins la demi-distance moyenne
entre tirages indépendants. Pour les prévisions ponctuelles, distance
RMS. Mesurer aussi MSE et MAE de gradients de la moyenne et variation
totale relative, rappel du détecteur, ressources.

Succès si ≥4/5 graines et CPU hors imports ≤30 s. Par graine :
score d'énergie réduit d'au moins 2 % face à chacun des deux replis
et à la moyenne ponctuelle, MSE et erreur de contours de la moyenne
au plus 2 % au-dessus du repli flou. Rapporter séparément les pertes
sur plans fixes et mouvements rapides. Diagnostic synthétique.

### E16m — transfert descriptif sur montage E16j, 30 décembre 2026

Hypothèse : les cinq options E16l gelées gardent un avantage face
aux deux replis et à leur propre moyenne sur les premières images
après coupe. Même montage réel connu E16j (ordre CLIPS, green une
image sur deux, quatre blocs successifs de 32 par source entrelacés).
Évaluer seulement les 19 raccords imposés, détecteur décalé sur
l'historique du montage, avant de consulter la cible suivante.
Mêmes métriques et seuils E16l sur la moyenne des raccords et sur
au moins 4 des 5 sources d'arrivée, CPU hors décodage ≤10 s.
Déterministe. Publier chaque source, les alertes et les échecs.
Ni validation indépendante, ni évaluation des fausses alertes.

Rectification avant mesure : CLIPS contient cinq sources, le clip glass est hors montage. Seuil de quatre sources inchangé.


### E16n — deuxième prévision après raccord, 30 décembre 2026

Hypothèse : si recaler l'image A sur B explique l'écart A→B,
extrapoler davantage au pas B→C. E16c attendait un retour sur
une prédiction antérieure, E16f comptait les blocs mobiles. Ici
mesurer directement le résidu de reconstruction de B par bloc 8×8.
Déplacement demi-pixel E16b d, poids w = max(0, 1 − SSE(A recalée
sur B, B)/SSE(A,B)), nul si dénominateur nul. Prédire B +
w × (B translatée par d − B). Même sens qu'E16e. Comparer à
la copie, E16e (0,5), translation seule et poids moyen spatial
de la paire. Sans entraînement. Pas de prédiction avant détection :
supposer le raccord connu juste avant A. Comparer la copie A→B
à la copie B→C. Mesurer MSE normalisée, MAE, erreur de gradient,
poids et taux de victoire par triplet. CPU hors décodage ≤10 s.

Nouvelle séquence [Bedroom](https://github.com/facebookresearch/sam2/tree/main/notebooks/videos/bedroom)
00000.jpg à 00059.jpg dans l'ordre, 20 triplets disjoints.
[Licence du dépôt](https://github.com/facebookresearch/sam2/blob/main/LICENSE)
Apache 2.0, droits propres des images non confirmés, analyse locale
sans redistribution. FFmpeg area, gris 64×48 comme E16j.
Contrôles descriptifs : les 60 premières images des cinq clips
E16m après même décimation de green. Aucun mélange entre sources.
Succès sur Bedroom si MSE au moins 2 % sous copie et E16e,
sans perte de plus de 2 % sur les gradients face à E16e et
victoire stricte MSE face à E16e sur ≥12/20. Rapporter séparément
l'ablation spatiale. Déterministe, pas de graines ; triplets
corrélés, cadences non harmonisées, aucune généralisation.


### E16o — recalage et poursuite, 30 décembre 2026

Hypothèse : un bon recalage augmente la confiance E16n mais ne
suffit pas à prévoir la poursuite. À passé A,B identique, exposer
exactement la même sortie aux trois cibles : poursuite (B+d),
arrêt (B) et retour (A). Les notations B+d désignent un déplacement
de l'objet seul. Pas de choix selon C. E16n gelé, copie, mélange
E16e, translation entière estimée, poids spatial moyen. Sans apprentissage.

Graines 102091 à 102095, 48 scènes par graine : 4 directions
cardinales × 3 amplitudes entières (1,2,3) × 4 répétitions.
Fond et objet indépendants uniformes entiers [32,223], 48×64,
rectangle 18×22 dont le coin dans B varie sur y=13..17, x=17..25.
Régions définies sur B seul : blocs 8×8 intérieurs entièrement
occupés, mixtes (frontière) ou vides. Évaluer dans le centre 32×48.
MSE en unités 0–1 par pixel, globalement et par région (cumul des
carrés divisé par effectif), poids moyen, MAE globale. Rapporter
aussi la fréquence de poursuite où E16n et E16e s'égalisent en MSE
si les deux autres issues sont équiprobables (interpolation affine,
aucun ajustement).

Diagnostic confirmé si ≥4/5 graines et CPU hors imports ≤10 s :
poids intérieur ≥0,90 et supérieur de ≥0,10 au poids frontière,
MSE globale locale au moins 5 % sous E16e en poursuite et au moins
5 % au-dessus dans chacun des deux autres cas. Un succès confirme
un compromis, pas un prédicteur universel. Les trois cibles d'une
scène ne sont pas indépendantes.

### E16p — mémoire de fiabilité du mouvement, 30 décembre 2026

Hypothèse : si les issues persistent statistiquement entre scènes,
une mémoire de deux scalaires peut réduire les excès E16o. À la
différence d'E16c (sélection binaire par bloc), estimer un gain
commun sur le résidu local. Émettre B + g D, D = E16n − B,
g = clip(U/V,0,1), initial 0,5 si V nul. Après révélation de C,
U ← 0,9 U + moyenne(D × (C−B)), V ← 0,9 V + moyenne(D²),
U et V initialement nuls. Aucun accès aux étiquettes ni aux
changements de régime. Comparer à cumul sans oubli, g=0,5 fixe,
E16n, E16e, copie. Pas de réglage, ni de remise à zéro entre régimes.

Graines 103101 à 103105, 192 scènes E16o indépendantes par graine
(direction et vitesse uniformes indépendantes). Quatre groupes de
48 : probabilité de poursuite 90 %, 10 %, 90 %, 10 %, sinon arrêt
ou retour à parts égales. Témoin négatif : permutation uniforme
des paires scène-issue complètes, mémoire réinitialisée au départ.
MSE globale, gain moyen et MSE par groupe et sur les six premières
scènes de chaque groupe. Succès sur ≥4/5 et CPU hors imports ≤15 s :
par graine MSE ordonnée au moins 5 % sous E16e, E16n, demi-gain et
cumul, et avantage relatif face au cumul supérieur d'au moins
5 points à celui obtenu après permutation. Le contrôle teste
l'ordre, pas la détection d'un événement inattendu. Aucune vidéo
réelle dans ce test. Les observations sont fournies après chaque essai.


### E16q — transfert sans réglage de la mémoire, 30 décembre 2026

Hypothèse : la calibration avec oubli E16p gelée exploite une
régularité temporelle sur vidéos inédites et bat aussi le cumul.
Quatre clips disponibles et décodables de [Intel IoT DevKit,
sample-videos](https://github.com/intel-iot-devkit/sample-videos/tree/master)
([CC BY 4.0](https://github.com/intel-iot-devkit/sample-videos/blob/master/LICENSE)).
bottle-detection.mp4, car-detection.mp4, people-detection.mp4,
person-bicycle-car-detection.mp4. Empreintes dans nova_real_gain16.py.
Aucune redistribution. Premières 288 images contiguës de chacun,
cadence native, FFmpeg area gris 64×48 comme E16n, centre 32×48.
Pas d'exclusion de scènes ou de remise à zéro sur alerte. Décompte
des alertes E16j décalées uniquement descriptif.

96 triplets disjoints par clip. Nouvelle mémoire par clip et par
permutation, jamais entre groupes d'un même flux. Prévoir C avec
A et B et les seuls retours antérieurs. Réutiliser E16p avec oubli
0,9 et ses témoins : cumul, demi-gain, E16n, E16e, copie. MSE
normalisée, gain moyen, six premiers essais et reste séparément.
Permutation des triplets complets (104111 à 104115), comparer la
moyenne des cinq MSE permutées à la MSE chronologique. Les
permutations ne sont pas des sources supplémentaires.

Succès si ≥3/4 clips et CPU hors décodage ≤15 s. Par clip :
MSE ordonnée avec oubli au moins 2 % sous E16e, E16n et cumul,
et au moins 1 % sous sa propre moyenne permutée. Égalité à zéro
non comptée comme victoire. Résultats par clip, sans pondération
par énergie entre clips. Vérifier la stabilité des bras fixes et
rejouer. Analyse exploratoire, vidéos d'un même dépôt, pas de
conclusion sur l'indépendance des prises ni la généralisation.

### E16r — marge théorique sur les quatre extraits E16q, 30 décembre 2026

Diagnostic après consultation d'E16q. Hypothèse : un seul gain
par image, même choisi après accès à la cible, laisse moins de
2 % de réduction possible face à E16n sur au moins 3/4 clips.
Si confirmé, arrêter le réglage de la mémoire scalaire bornée
pour ce banc. CPU hors décodage ≤10 s. Aucun résultat prédictif.

Même entrée, résidu D = E16n − B et cible Y = C − B, sans
permutation. Calculer a posteriori le minimum de MSE de B+gD
avec g dans [0,1] par clip, triplet puis bloc 8×8. Projection
g = clip(somme(DY)/somme(D²),0,1), g=0 si D nul. Vérifier
l'emboîtement des minima et la référence E16n avec E16q.
Rapporter en plus la fraction des triplets sans résidu et celle
des gains optimaux saturés à 1 parmi les triplets actifs. Usage
diagnostique exclusif, aucune réinjection des coefficients.


### E16s — deux déplacements successifs, 30 décembre 2026

Diagnostic sur les quatre extraits Intel déjà examinés en [E16q](E16q.md),
mêmes fichiers, empreintes et décodage. Hypothèse : une variation
relative du vecteur local repère mieux les cas où E16n perd contre
la copie que l'amplitude seule. E16f comptait les blocs mobiles,
E16q ajustait un scalaire après retour. Ici aucun ajustement.

72 quadruplets disjoints A,B,C,D par clip. Vecteurs E16b u (A,B)
et v (B,C) au même bloc 8×8. Mesure de discordance
||v−u||²/(||v||²+||u||²), zéro si les deux sont nuls.
Témoin amplitude ||v||², ablation sans direction
(||v||−||u||)²/(||v||²+||u||²). Arrondir les scores à 10 décimales.
Prévision E16n de D depuis B,C. Sur blocs où E16n diffère de
la copie, comparer les scores pour détecter MSE locale strictement
supérieure à la MSE copie. AUC avec demi-crédit aux égalités,
quartiles croissants de taille égale (ex æquo partagés au prorata),
fréquence de perte, MSE locale, copie et E16e. Décrire séparément
les blocs à v nul, les répétitions exactes entre images décodées
successives et le sous-ensemble actif avec u non nul. Aucune
exclusion selon D. Scores par bloc, pas de suivi d'identité.

Succès si ≥3/4 clips et CPU hors décodage ≤15 s. Par clip :
≥20 actifs dont ≥5 pertes et ≥5 autres, AUC discordance ≥0,60
et ≥0,05 au-dessus de l'amplitude, fréquence de perte supérieure
d'au moins 10 points au dernier quartile face au premier. Déterministe,
sans entraînement. Analyses descriptives sur blocs corrélés, sans
réglage de seuil de décision ni validation indépendante.

### E16t — coût de l'atténuation, 30 décembre 2026

Diagnostic après consultation d'E16s sur les mêmes quadruplets.
Une fréquence de pertes élevée ne garantit pas que les pertes
soient coûteuses. Hypothèse : réduire progressivement le déplacement
lorsque les vecteurs divergent réduit la MSE globale. Pour chaque
bloc, prévoir copie + (E16n − copie)/(1 + discordance E16s).
Aucune statistique future ou inter-images pour choisir le gain.
Témoins : copie, E16e, E16n, formule identique avec variation de
vitesse seule et gain constant 1/2 appliqué au résidu E16n.

Mesurer MSE et MAE globales, sommes des améliorations et des
dégradations de MSE par bloc face à E16n, décomptes stricts.
Succès si ≥3/4 clips et CPU hors décodage ≤15 s. Par clip :
MSE ≥2 % sous E16n et E16e, strictement sous variation de vitesse
seule, MAE au plus 1 % au-dessus d'E16n. Déterministe, pas de
réglage, même banc connu, aucune validation indépendante.


### E16u — suivre un bloc mobile, 30 décembre 2026

Hypothèse : comparer le mouvement récent à celui du même bloc
recherché à sa position précédente réduit les faux changements de
direction, sans masquer les vrais demi-tours. Diagnostic de mouvement
sur pixels, distinct de l'association avec identités des séries E8–10.
Aucun réglage sur les vidéos E16s.

Graines 105121 à 105125, 48 scènes E16o par graine (4 directions,
vitesses 1, 2 et 3, quatre répétitions). Triplets A,B,C à vitesse
constante, et C,B,C pour le demi-tour, avec les mêmes deux dernières
images. Doubler chaque scène avec une barre opaque grise (127) fixe
de 5 pixels perpendiculaire au mouvement, centrée sur le centre
entier de l'objet en B. Masque visible en C pour évaluer seulement.

Recherche entière E16a ±3, blocs 8×8. Mesurer v de C vers B.
Comparer à u de B vers A en gardant la grille fixe, en décalant
la fenêtre de v, ou de −v (témoin de signe). Alerte si u diffère
de v. Sur blocs comportant au moins un pixel visible de l'objet
et v égal au vrai déplacement arrière, mesurer faux positifs en
translation, rappel en demi-tour, couverture des blocs admissibles,
détail par vitesse. Les blocs exclus restent comptés dans la
couverture. Jamais de masque fourni à la recherche. CPU processus,
pic RSS, aucun entraînement.

Succès si ≥4/5 graines et CPU ≤20 s. Par graine, dans chacune
des deux conditions de visibilité, ≥50 blocs évalués, au moins
20 % de réduction relative des fausses alertes face au fixe et
au signe inversé (témoins strictement positifs), rappel ≥90 %
et au plus deux points sous le fixe. Diagnostic conditionnel,
pas un test de prévision d'une image future.

### E16v — retirer la barre du recalage antérieur, 30 décembre 2026

Diagnostic après E16u. Même protocole et graines, barre présente.
Hypothèse : comparer des pixels de l'obstacle fixe en suivant le
bloc mobile explique une partie des fausses alertes à trois pixels.
Conserver v, couverture et sélection E16u strictement inchangés.
Sur la seule estimation antérieure u de la fenêtre suivie, ignorer
les couples de pixels touchant la barre dans l'une ou l'autre image.
Comparer les erreurs quadratiques moyennes sur les couples restants,
écarter les candidats avec moins de 16 couples sur 64, revenir au
calcul ordinaire si aucun candidat. Témoin : même retrait avec barre
fictive décalée de 12 pixels sur le même axe vers les indices croissants.
La vraie position est fournie par le simulateur, aucune détection
automatique. Conserver le témoin suivi sans retrait et le fixe.

Succès si ≥4/5 graines et CPU ≤20 s. À vitesse 3, taux de fausses
alertes au moins 20 % sous suivi ordinaire et faux masque, témoins
positifs, rappel de demi-tour au plus 2 points sous suivi ordinaire.
Détail aux autres vitesses. Aucun réglage, aucune conclusion de
transfert réel ni d'amélioration de la couverture.


### E16w — abstention selon la marge, 30 décembre 2026

Hypothèse : une faible séparation entre les deux meilleures
correspondances signale les faux changements du suivi E16u.
Nouvelles graines 106131 à 106135, 48 scènes par graine, mêmes
directions, vitesses, barre et demi-tours appariés qu'E16u.
Dans chaque recherche de bloc, marge (coût 2 − coût 1)/coût 2
ou zéro si deux coûts nuls. Accepter si les deux marges (récente
et antérieure suivie) sont ≥0,15. Témoins sans abstention et
marge récente seule. Aucun masque ni mouvement réel en entrée.

Évaluer sur TOUS les blocs contenant un pixel visible de l'objet
en C, puis séparément sur le sous-ensemble E16u où le déplacement
récent est exact. Mesurer couverture, taux de fausses alertes
par décision rendue en translation et rappel des demi-tours parmi
tous les blocs (abstention = omission). Compter aussi les vrais
positifs et les alertes sur fond seul. Décrire la translation par
fraction de bloc occupée par l'objet en C (≤ ou > moitié) et
perte ou non de pixels de l'objet le long du trajet réel de C
vers B et A. Cette annotation est réservée au bilan.

Succès si ≥4/5 graines et CPU hors imports ≤20 s. Par graine
avec barre, tous blocs visibles : couverture ≥70 % dans les deux
situations, taux de fausses alertes réduit d'au moins 25 % face
au suivi sans abstention (taux initial positif), rappel global
au plus 5 points sous ce témoin. Rapporter sans barre et par
vitesse. Aucun entraînement, aucune validation vidéo réelle.

### E16x — confirmation spatiale, 30 décembre 2026

Hypothèse après E16w : plusieurs blocs voisins avec déplacements
opposés concordants peuvent confirmer un demi-tour au niveau de
la scène, malgré les échecs aux bords. Nouvelles graines 107141 à
107145, 48 scènes par graine, mêmes paires, vitesses et barre
qu'E16w. Grille complète, sans masque, un seul objet sur fond fixe.
Aucune abstention. L'unité devient la scène, pas le bloc.

Comparer : une alerte E16u suivie quelconque, une inversion exacte
(u = −v, v non nul), deux blocs quelconques en inversion exacte,
et deux blocs horizontalement ou verticalement adjacents en inversion
exacte avec même v non nul. Contrôle : scène fixe B,B,B. Mesurer
fausses alertes en translation et au repos, rappel en demi-tour,
détail par vitesse. Succès si ≥4/5 graines et CPU ≤20 s. Pour
chaque visibilité par graine, règle adjacente : ≤5 % de fausses
alertes en translation, aucune au repos et ≥90 % de rappel. Rapporter
si l'adjacence apporte quelque chose au-delà du nombre. Aucune
revendication de suivi d'identité ni de prédiction avant l'événement.


### E16y, E16z, E17a, E17b, E17c — cinq expériences, 30 décembre 2026

Enregistrement commun avant toute mesure. Détection après trois
images, sans identité, entraînement ni prédiction du futur.
E16x gelé (deux inversions exactes quelconques), contrôle une
inversion exacte, deux variantes sur le même champ entier suivi :
deux blocs avec angle entre u et v ≥135° (produit scalaire négatif
et deux fois son carré ≥ produit des normes au carré), puis même
condition avec répétition du même couple (u,v) sur deux blocs.
Pas d'exigence de voisinage. Aucune vérité terrain dans les votes.

Par expérience : cinq graines consécutives à partir de la graine
indiquée. 48 scènes par graine (4 directions cardinales × 3 vitesses
initiales de 1 à 3 × 4 répétitions). Fond 48×64, rectangle 18×22,
textures uniformes indépendantes [32,223], centre en B près de
(24,32), décalage indépendant ±2 sur chaque axe. Retour d'amplitude
différente des deux autres valeurs possibles en alternance.
Comparer pour chaque scène retour, poursuite à la même vitesse
finale en valeur absolue et arrêt en B. Partager A et B et la
réalisation du bruit entre les trois issues. Bruit gaussien
indépendant entre instants, arrondi et écrêté. Rapporter les
détections par issue, graine et règle. Réussite d'une expérience
si ≥4/5 graines et CPU processus hors imports ≤15 s. Par graine :
≥90 % de retours détectés, ≤5 % de faux positifs séparément en
poursuite et arrêt pour la règle désignée, plus conditions ci-dessous.

1. E16y (108151) : la règle exacte E16x résiste-t-elle au retour
   d'amplitude différente ? Témoin apparié de retour exact à
   détecter aussi dans ≥90 % des cas. Sans bruit.
2. E16z (108161) : l'angle récupère-t-il les retours de vitesse
   différente ? Sans bruit. Exiger aussi un gain de rappel ≥20
   points face à E16x sur ces nouvelles scènes.
3. E17a (108171) : stabilité de l'angle à des bruits d'écart-type
   8 et 24 niveaux de gris. Même champ de bruit multiplié, témoin
   sans bruit. Critères à chaque niveau, perte de rappel ≤5 points
   face au propre témoin à chaque niveau.
4. E17b (108181) : l'angle distingue-t-il le croisement du demi-tour ?
   Ajouter un second rectangle passant au premier plan, en sens
   inverse à vitesse 3, centre en B décalé de 1 pixel vers l'avant
   du premier et latéralement de ±8 pixels. Les centres projetés
   échangent leur ordre entre B et C en poursuite. Sans bruit.
   Rapporter aussi le témoin sans second objet.
5. E17c (108191) : la répétition du couple de vecteurs élimine-t-elle
   les erreurs parasites sur des scènes inédites combinant croisement,
   bruit 16 et barre grise 127 de 5 pixels centrée en B, perpendiculaire
   au mouvement ? Critères pour la répétition, avec strictement moins
   de faux positifs cumulés que l'angle et perte de rappel ≤5 points.

Dans chaque cas, les issues appariées ne sont pas indépendantes.
Les scènes sont simulées, sans validation vidéo réelle.


### E17d à E17m — dix expériences, 30 décembre 2026

Protocoles gelés ensemble avant calcul. Cinq graines consécutives
par test, départ 109201 puis +10 par lettre. Critère atteint sur
≥4/5 graines et CPU processus hors imports ≤20 s par expérience.
Rapporter temps, RSS, mesures par graine et témoins. Sans apprentissage.
Aucune intégration par défaut ni revendication de transfert réel.

**E17d — séparation.** Hypothèse : la superposition explique en
partie la perte E17b. Même simulateur E17b, mêmes votes, sans bruit,
directions horizontales seulement, 2 sens × 3 vitesses × 8 répétitions,
signes latéraux équilibrés. Apparier les écarts verticaux 0, 6, 12
pixels et l'absence de second objet à tirages identiques. Mesurer
demi-tours, poursuites et arrêts. Le rappel angulaire à 12 doit
dépasser celui à 0 d'au moins 20 points, avec ≤5 % de fausses
alertes par type à 12. Même à 12, recouvrement partiel possible.

**E17e–m — réassociation après disparition.** Question distincte
d'E10a (couleur) et E8w (deux hypothèses) : quel intérêt a la
structure spatiale en gris lorsque la position est ambiguë ?
128 paires par graine. Deux carrés 12×12 sur fond noir, rangés
gauche/droite, approche symétrique, disparition totale, réapparition
séparée. Chaque paire produit deux mondes de même passé : échange
des côtés ou retour chacun de son côté. Même bruit par position.
Seules les images avant et après le trou servent à la décision.
Extraction par colonnes non noires. Pas de coordonnées vraies en
entrée. Pas de suivi pendant la disparition. Les témoins position
et poursuite forcée ont chacun 50 % par construction.

Textures aléatoires de même histogramme (permutations de 36 niveaux
80 à 180 sur grille 6×6, agrandie ×2). Bruit gaussien indépendant
σ=4, arrondi et saturation [1,255] dans les objets. Comparer les
deux affectations bijectives. Références : moyenne brute et MSE
brute. Descripteurs centrés de norme unité à 12×12, 6×6 et 3×3
par moyenne locale. Score = moyenne des deux corrélations, décision
au plus grand score, égalité vers maintien. Précision sur les
deux identités ensemble. Variante miroir : maximum par objet sur
les deux orientations horizontales. Variante bandes : médiane des
corrélations centrées par ligne à 6×6. Décision sélective : accepter
si meilleur score miroir ≥0,6 et écart ≥0,15. Rapport de couverture
et précision conditionnelle. Nouvelles paires pour chaque test.

- E17e : la grille 6 bat la moyenne brute de ≥30 points et atteint
  ≥95 % sans autre perturbation.
- E17f : résistance à l'éclairage. Gains aléatoires uniformes
  [0,55;1,25] et décalages [−35;35] par objet après disparition.
  Grille 6 ≥95 % et ≥5 points au-dessus de la MSE brute.
- E17g : compression sous bruit σ=36. Grille 3 ≥90 % et perte
  ≤5 points face à 6. Comparer aussi à 12.
- E17h : cacher quatre lignes consécutives après disparition,
  valeur 127, début pair aléatoire par objet. Bandes ≥90 % et
  gain ≥3 points face à 6.
- E17i : réflexion horizontale des deux objets après disparition.
  Miroir ≥95 % et gain ≥20 points face à 6.
- E17j : objets proches, second motif obtenu en permutant les
  valeurs de six cellules distinctes du premier, σ=20. Grille 6
  ≥85 % et gain ≥10 points face à 3.
- E17k : textures identiques, contrôle d'indiscernabilité. Toutes
  décisions forcées à 50 % et couverture sélective ≤5 %.
- E17l : mélange équilibré de motifs indépendants, proches, clones
  et indépendants réfléchis, σ=20. Sélection : couverture ≥45 %,
  précision conditionnelle ≥95 %, gain ≥10 points face à miroir
  forcé. Compter aussi les bonnes réponses sur tous les essais.
- E17m : transfert combiné inédit : mêmes quatre groupes, σ=28,
  éclairage E17f et bande E17h ensemble. Seuils inchangés, exiger
  couverture ≥40 % et précision conditionnelle ≥90 %. Rapporter
  le détail par groupe pour E17l/m. Aucune correction sur le banc.


### Orientation après E17m — 30 décembre 2026

Le [bilan](BILAN-E17m.md) propose un jalon d’intégration visuelle.
E17n reste à préenregistrer. Aucun score sur un nouveau lot et
aucun changement de seuil ou de comportement par défaut.


### Phase 1 — E17n et E18a, 30 décembre 2026

Suite du [bilan](BILAN-E17m.md). Banc synthétique réservé avant
mesure, sans entraînement. Deux objets 12×12 sur fond sombre,
motifs E17e–m, autant de distincts, proches, clones et réfléchis.
Nouvelles graines, aucune optimisation sur le lot final. Mesurer
le pic RSS du processus et le CPU hors imports. Cinq graines par
expérience, critères par graine à satisfaire sur au moins quatre,
CPU total ≤30 s par expérience. Rejouer les métriques hors temps.

**E17n — coût de localisation.** Graines 110301–110305, 64 paires
de mondes E17l par graine (128 issues, échange et maintien).
Bruit σ=20. Après disparition, comparer recadrage exact et décalage
horizontal de 1 puis 2 pixels (signes aléatoires par fenêtre, mêmes
signes pour les deux amplitudes et issues, remplissage noir).
Règles E17 gelées : 6×6, miroir, miroir sélectif (score ≥0,6,
marge ≥0,15). Rapporter objets partiellement coupés et pixels perdus,
exactitude forcée, couverture, précision conditionnelle et rendement.
Hypothèse : une erreur de deux pixels coûte ≥10 points de rendement
sélectif et ≥5 points d'exactitude miroir face à l'exact.

**E18a — association depuis les pixels et prévision à un pas.**
Graines 110311–110315. Par graine 128 séquences équilibrées par
motif et vitesse d'approche (1 ou 6 pixels par pas). Images grises
40×80, départ à t=0, centres en x=16 et 64 à t=1, disparition
complète de t=2 à 8, retour à t=9 aux mêmes emplacements. Positions
verticales communes, aléatoires par séquence. Le mouvement linéaire
privilégie le maintien si lent, l'échange si rapide. Suivre ce choix
dans 3/4 des cas du lot principal, répartition équilibrée dans chaque
strate. Lot de contrôle indépendant à 1/2 (graines +100). À t=10
chaque objet poursuit le déplacement moyen entre t=1 et 9 (0 ou
6 pixels), avec perturbation horizontale uniforme −1,0,+1.
Cette dynamique favorise l'extrapolation, aucune image cible
fournie. Bruit σ=20 sur objets, fond uniforme aléatoire 0..24.
À la réapparition, cacher un bord vertical d'un ou deux pixels
dans 1/4 des séquences et supprimer un objet dans 1/16, sans
indication au modèle. Compter aussi ces échecs au dénominateur.

Détection par projection de colonnes, mémoire bornée de positions
et descripteurs, aucune position vraie dans le prototype. Comparer
sur les mêmes flux : maintien gauche/droite, vitesse constante,
apparence miroir 6×6, combinaison par ajout de 0,15 au score de
l'affectation préférée par le mouvement. Mesurer aussi abstention
miroir E17 et combinaison avec mêmes seuils (meilleur score visuel
≥0,6 et marge combinée ≥0,15). Comparer les classements à même
nombre de décisions (moitié des cas détectés, analyse descriptive).
Une association est correcte si les deux identités sont correctes.
Dénombrer échanges, absences de décision, détections manquées
(distance >3 pixels ou région absente), couverture, précision,
rendement total. Erreur euclidienne de position par identité à t+1
sur cas détectés, face à la copie de position après association.
Mesurer coût CPU, médiane et p95 muraux par séquence sur le même CPU,
décompression zlib en mémoire comprise, hors génération et notation.
Pas d'extrapolation aux codecs vidéo ou à l'énergie.

Succès principal si la combinaison forcée dépasse mouvement ET
apparence de ≥3 points de rendement, erreur de position ≥10 %
sous sa copie et CPU par séquence ≤2 fois celui de l'apparence.
Garde-fou : rendement combiné au plus 3 points sous l'apparence
sur le contrôle équilibré. Publier chaque condition, sans activer
la combinaison en cas d'échec. Pas de conclusion sur les vidéos
réelles, les objets multiples quelconques ou une JEPA intégrée.


# E18b–c • Protocole avant mesures

Aperçus GIF [Intel IoT DevKit](https://github.com/intel-iot-devkit/sample-videos/tree/master/preview), [CC BY 4.0](https://github.com/intel-iot-devkit/sample-videos/blob/master/LICENSE). Décodage gris 480×270. Repères manuels approximatifs (x,y) depuis le coin supérieur gauche, indices à partir de zéro. Aucun média redistribué.

- worker-zone-detection, développement, images 4:54 pas 10 inclus, casque (250,152) (196,110) (158,93) (142,79) (124,70) (112,66)
- one-by-one-person-detection, contrôle, 4:29 pas 5, col (239,132) (272,75) (283,47) (299,46) (290,46) (287,46)
- store-aisle-detection, contrôle, 0:40 pas 8, haut des vestes brune (295,126) (295,126) (294,126) (295,126) (299,126) (305,126) et verte (382,149) (372,141) (367,134) (368,134) (368,134) (365,134). Occlusion partielle finale.

E18b. Hypothèse de défaut de localisation. Compter les repères après initialisation à ≤12 px euclidiens d'une sortie locate brute. Isoler ensuite l'association E18a sur les deux vestes, carrés annotés de 48 px réduits à 12, image initiale contre chacune des cinq suivantes, deux ordres, seuils 0,60 et marge 0,15. Comparer à l'ordre fixe. Deux ordres ne doublent pas l'effectif indépendant.

E18c. Un suivi local initialisé à la main bat-il la position initiale fixe en erreur moyenne et taux à 12 px ? Corrélation normalisée sur 48 px, un point sur quatre par axe, rayon 20 px par axe, pas 2, toutes les images intermédiaires. Comparer modèle initial figé et mise à jour 25 % par image. Même réglage partout, contrôles vus pour annotation uniquement avant fixation. Rapporter chaque piste, temps CPU et mémoire. Déterministe, aucun apprentissage sur les scores. Petit diagnostic descriptif, aucune conclusion populationnelle.


## E18d • Contrôles après E18c, avant leur calcul

Hypothèse exploratoire sur le magasin déjà observé. La stabilité des zones échantillonnées peut suffire à l'acceptation. Comparer les signatures aux coordonnées initiales fixes dans chaque image future et aux centres annotés avec un décalage systématique de ±6 px sur chaque axe (quatre translations cardinales communes, sans déplacer la référence). Ajouter un témoin de décor seul sur deux zones fixes de rayonnage (50,90) et (435,60), visibles dans la première vue, mêmes indices, seuils et deux ordres. Si le décor donne aussi cinq acceptations correctes sur cinq dans les deux ordres, l'acceptation seule ne démontre aucune reconnaissance d'objet. Un échec de ce témoin n'écarte pas un effet du fond. Aucun nouveau réglage.


# E18e–g • Croisement vertical et suivi interrompu

[Vidéo Intel car-detection.mp4](https://github.com/intel-iot-devkit/sample-videos/blob/master/car-detection.mp4), [CC BY 4.0](https://github.com/intel-iot-devkit/sample-videos/blob/master/LICENSE), empreinte E16. Scène nouvelle pour E18, source déjà consultée en E16. Caméra fixe, image vide 0 comme référence. FFmpeg RGB 384×216. Centres manuels approximatifs (x,y), voiture claire puis rouge, numérotation depuis zéro, bords parfois tronqués.

| Image | Claire | Rouge |
|---|---|---|
|204|89,90|202,158|
|205|88,100|201,150|
|206|86,107|201,144|
|209|82,131|198,122|
|210|81,140|197,115|
|211|79,147|196,109|

E18e. Comparer 204→209, 205→210 et 206→211, ordre vertical inversé. Témoins ordre vertical et horizontal. Signatures E18a gris, miroir et seuils 0,60/0,15, zones 96×168 aux mêmes centres. Comparer vue complète, premier plan (écart absolu maximal RGB ≥35 par rapport à 0, autres pixels à 128), fond vide 0 seul sans silhouette. Hors cadre à 128 partout. Hypothèse de gain du masque si plus de paires correctes acceptées que les deux autres. Contrôle du biais de bord.

E18f. La même différence permet-elle d'initialiser automatiquement les deux pistes ? Groupes de colonnes avec ≥20 pixels changés, largeur ≥24, centre des extrema (lignes avec ≥10 pixels changés). Succès si exactement deux régions et deux centres à ≤12 px sur au moins 5/6 images. Rejouer E18e sur centres détectés, compter les absences comme échecs.

E18g. LocalTrack adaptatif initialisé manuellement en 204, mesurer distances aux six centres futurs 209–211, avec et sans suppression complète des deux voitures (substitution par image 0 en 206–208). Comparer mise à jour continue et gel de toute la piste pendant la coupure connue. Le gel doit réduire l'erreur moyenne face au suivi continu perturbé. Interruption simulée, aucune occultation naturelle supposée.

Diagnostic déterministe sans entraînement, un seul croisement, paires corrélées. Pas de généralisation ni de réglage sur cette scène. Publier erreurs, abstentions, temps CPU et mémoire.

# E18h • Après E18f, avant correction

Les colonnes actives fusionnent en une région après le croisement. Hypothèse exploratoire de liaison par des zones peu denses, sans preuve sur leur origine. Avant regions, conserver les pixels actifs ayant ≥75 % de voisins actifs dans un carré 15×15 centré, extérieur nul. Même seuil de réussite que E18f, mêmes six images, mêmes signatures et masque original pour le descripteur. Vérification descriptive supplémentaire sur les images adjacentes 203,207,208,212 déjà vues pour sélection, mais sans scores antérieurs (centres manuels respectifs [(90,83),(203,164)], [(85,114),(200,140)], [(84,123),(199,130)], [(78,153),(195,103)]). Comparer les deux méthodes sur ces quatre images. Aucune validation indépendante.

# E18i • Contrôle du sens de variation

E18h n'améliore pas le compte. Une ombre peut assombrir plusieurs canaux à la fois. Tester, sur les mêmes images déjà mesurées, le remplacement de la valeur absolue par un écart signé positif (au moins un canal RGB augmente de 35 ou plus). Sans filtrage de densité. Même fonction regions, mêmes seuils, même masque absolu pour les signatures, seul le positionnement change. Comparer à E18f, objectif ≥5/6 et publier les quatre images annexes. Risque connu de perdre une cible sombre sur fond clair. Dernière variante sur cette scène, exploratoire.

## E18j–n • 30 décembre 2026

[Plan E18j–m](E18j-m.md) déposé avant calcul, puis [E18n](E18n.md) défini localement après E18l et avant le test de rotation, publié avec les mesures. [Journal](EXPERIMENTS.md). Pour E18n, les six mêmes épisodes de chaque graine sont rendus avec et sans rotation. Aucun apprentissage ni sélection de modèle sur ces données. Seule la rotation est isolée par appariement. Les changements simultanés de taille et de motif entre lots appellent une ablation.

## 30 décembre 2026 • E18o–t

[Plan factoriel et rotations](E18o-r.md) puis [transfert réel](E18s.md) enregistrés avant scores. La sensibilité à la hauteur sur E18s motive [E18t](E18t.md), figé avant mesure sur six vues adjacentes. Aucune variante promue par défaut. [Journal](EXPERIMENTS.md) · [Reproduction](VISUAL.md).

## 30 décembre 2026 • E18u–z

[Hauteur et bruit](E18u-v.md), [polaire](E18w-x.md) et [contre-épreuves](E18y-z.md). Chaque plan a été enregistré avant sa série. E18v motive w, x expose la perte des coins et y change la famille de textures. Aucun changement de seuil, aucune promotion. [Résultats et coûts](EXPERIMENTS.md). Éviter de retester ces lots pour sélectionner des variantes. Le prochain essai doit porter sur une association réellement ambiguë avec protocole indépendant.

## 31 décembre 2026 • E19a–h

[Deux inversions et deux témoins](E19a-d.md), puis [transfert en magasin et recherche](E19e-g.md), puis [suivi local](E19h.md). Chaque plan a été déposé avant son calcul. Le magasin a été inspecté avant sélection, réservé aux scores e–g et déjà utilisé dans une autre tâche E18b. Le contrôle h est exploratoire sur épisodes vus. [Journal](EXPERIMENTS.md). Aucune supériorité démontrée face aux témoins simples. La prochaine question porte sur la génération de candidats, en séparant rappel des régions et association.

[E19i](E19i.md) répond à cette question sur les propositions stockées. Le rappel maximal est faible. Pour E19j, séparer mouvement de caméra, différence temporelle et alignement entre région et repère de torse. Garder les épisodes de développement distincts de toute nouvelle validation.

## 31 décembre 2026 • E19j–t

[Alignement et régions](E19j-m.md), [régression supervisée](E19n-p.md), [adaptation locale](E19q-r.md), [complémentarité](E19s.md), [transfert mobile](E19t.md). Chaque plan a été fixé avant sa série. Les résultats négatifs sont conservés dans le [journal](EXPERIMENTS.md). E19s est une analyse exploratoire, E19t ne confirme pas le gain de la combinaison. E19u proposé : comparer le premier pic après un seul clic aux gabarits fixes et adaptatifs, avec le même accès aux images et une prévision à horizon fixé. Ne pas confondre localisation conditionnée et détection automatique.

## 31 décembre 2026 • E19u–z

[Comparaison à une annotation](E19u-x.md) définie avant scores, puis [optimisation et extrapolation](E19y-z.md) après examen des erreurs. [Journal](EXPERIMENTS.md). La restriction de calcul à la fenêtre préserve les positions locales. Le succès au rayon de 12 pixels ne suffit pas pour choisir un prédicteur. Garder le suivi gris adaptatif, le maintien et la vitesse comme références. E20a proposé en phase 1 : mesurer le coût et la valeur d'une indication de perte de piste ou d'abstention en présence d'une disparition réelle, avec cas sans disparition et vidéo réservée. Aucune décision basée sur les coordonnées futures.

## 31 décembre 2026 • E20a–h, phase 1

Plans successifs enregistrés avant leurs mesures. [E20a–d](E20a-d.md) sépare absence et dérive, [E20e–g](E20e-g.md) change la portée et l'apparence après les échecs du cosinus, [E20h](E20h.md) vérifie le transfert sans réglage supplémentaire. [Journal](EXPERIMENTS.md) et [reproduction](VISUAL.md). Le seuil absolu ne suffit pas face au fond clair. Pour E20i, tester si le contraste centre/pourtour permet de refuser une localisation ambiguë, en comptant les amorces refusées comme pertes de couverture. Comparer à l'erreur absolue seule à couverture comparable sur développement puis figer avant nouvelle scène. Aucune modification du prototype par défaut.

## 31 décembre 2026 • E20i–o, phase 1

Plans enregistrés successivement avant mesures. [E20i–k](E20i-k.md) vérifie le contexte sur positions fixes, [E20l–m](E20l-m.md) prévoit un franchissement, [E20n](E20n.md) contrôle une image de mouvement, [E20o](E20o.md) audite la transition et les arrêts tardifs. [Résultats](EXPERIMENTS.md) · [exécution](VISUAL.md). Les quatre plans partagent des données. Seul E20k réserve trois pistes à la première comparaison, les analyses suivantes sont exploratoires. Distinguer à l'avenir l'instant du franchissement du centre et celui de disparition du dernier fragment. Pour E20p, tester un signal renouvelable d'occupation de la bande du bord, face à la prévision seule, y compris si aucun fond propre n'a été observé. Ne pas raffiner encore le seuil ou la durée d'une alarme persistante.

## 31 décembre 2026 • E20p–w, phase 1

Plans successifs et résultats consultables dans [le journal](EXPERIMENTS.md). [E20p–r](E20p-r.md) teste la présence à l'échéance, [E20s–u](E20s-u.md) le mouvement vers l'intérieur et la visibilité sous occultation, [E20v](E20v.md) sépare les images d'entrée et de sortie, [E20w](E20w.md) confronte le déplacement à une hypothèse immobile. La somme E20o est corrigée à partir des cinq lignes originales. Les arrêts, retours inversés et entrées réfléchies sont des contrôles construits. Les régions fixes de palace et du nouvel extrait Intel ne valident pas la reprise du suivi. Maintenir les règles inchangées jusqu'à un essai sur séquence indépendante avec identité annotée et retour par le bord. [Reproduction](VISUAL.md).

## 1er janvier 2027 • E20x–z et E21a–b, phase 1

[Plan de transfert](E20x-z.md) fixé après annotation visuelle et avant scores. Évaluer l'assemblage sans traces hors ligne puis isoler les erreurs en fournissant des informations privilégiées. [Diagnostic de rang](E21a-b.md) défini après E20z et avant ses propres mesures. Même extrait, sans portée confirmatoire. [Journal](EXPERIMENTS.md) · [reproduction](VISUAL.md).

Le point préféré par le gabarit peut être loin des deux manches. Ne plus ajuster sur cette vidéo. Pour E21c, tester l'hypothèse que la fenêtre carrée mêle trop le tissu et son environnement. Conserver le même nombre de candidats et d'échantillons, distinguer la partie centrale des voisins, comparer à la distance RVB pleine et au simple maintien, exiger un gain de localisation sans davantage de fausses rentrées. Prévoir des déplacements verticaux et des leurres. Une expérience sur une seule rentrée ne valide pas la phase 1.
