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
