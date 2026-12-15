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
