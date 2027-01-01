# Journal des expériences

| ID | Hypothèse | État | Résultats |
|---|---|---|---|
| E0 | Action utile et régularisation anti-collapse | Mesuré | 2,08 % avec régularisation, 22,92 % sans |

Les résultats JSON produits par les tests sont des mesures exploratoires, non des preuves de percée. Ajouter les résultats vérifiés avec le SHA Git, les versions de Python/PyTorch, le matériel et les paramètres. Conserver aussi les échecs.

## 15 décembre 2026 — E0 et E0b

E0 initial e0d2062f9f359caad9b08fa3cb7062acebf59cda, puis code des
[mesures](../reports/e0b.json) 954195afe65363519557ac04844378998cbec817.
Python 3.12.16, PyTorch 2.15.0+cpu, AMD EPYC 9V74 virtualisé, un fil PyTorch.
Commande du README avec --output reports/e0b.json. AdamW 0,003, lot entier
de 192 transitions, 300 pas, graines 0/1/2, 64 tests par graine.
Moyennes et écart-type échantillonnal entre graines (partition et initialisation
varient ensemble). Secondes CPU par entraînement, évaluations train/test incluses,
hors initialisation et ventilation par trajet inverse.

| Prédicteur | Train % | Test % ± écart-type | Rang effectif | Paramètres | s CPU |
|---|---:|---:|---:|---:|---:|
| MLP complet | 98,78 | 2,08 ± 0,90 | 13,42 | 7584 | 0,311 |
| Sans action | 15,45 | 1,04 ± 0,90 | 12,86 | 7584 | 0,314 |
| Sans régularisation | 88,37 | 22,92 ± 0,90 | 10,14 | 7584 | 0,245 |
| Matrices libres | 98,78 | 12,50 ± 4,69 | 14,42 | 6224 | 0,295 |
| Matrices partagées | 81,08 | 56,25 ± 13,62 | 12,08 | 5712 | 0,313 |

E0 retrouve les mêmes précisions après ajout des diagnostics. Le MLP complet
surapprend. Son gain face à la suppression de l'action est nul sur la graine 1.
La régularisation augmente le rang moyen mais dégrade la précision test ici.
Aucun effondrement total observé même sans cette pénalité.

E0b satisfait son critère sur les trois graines (42, 26, 40 bonnes réponses
contre 8, 5, 11 pour les matrices libres), avec 512 paramètres en moins.
Pas de gain de temps démontré. Sur les essais cumulés avec retour appris,
le partage donne 103/152 contre 22/152 pour les matrices libres.
Sans retour appris, 5/40 contre 2/40 et 6/40 pour le MLP sans régularisation.
Faibles effectifs, transitions répétables entre graines, analyse exploratoire.
Le partage exploite probablement la symétrie fournie. Ces résultats ne
démontrent ni compréhension spatiale générale ni nouveauté scientifique.

### Reprise

Sept tests locaux réussis. E0c avant E1 : regrouper les deux sens d'une arête
dans la même partition, tester de nouvelles graines et une permutation erronée
des paires comme contrôle. Conserver un jeu final indépendant. Comparer ensuite
un encodeur spatial au MLP sur des positions inédites. Voir RESEARCH.md.

## 15 décembre 2026 — E0c, trajets réservés dans les deux sens

Code fb08501ba952cab2ddce6a80bddd1e27ff702a1c, [rapport](../reports/e0c.json).
Même environnement CPU que E0b. Voir grouped.py et RESEARCH.md.
Graines 10 à 14, 300 pas. Moyennes et écarts-types échantillonnaux sur
5 graines. Temps CPU moyen par essai comme E0b, hors contrôles perturbés.

| Variante | Train % | Test % ± écart-type | Rang | Paramètres appris | s CPU |
|---|---:|---:|---:|---:|---:|
| Libres | 99,69 | 3,44 ± 1,71 | 14,10 | 6224 | 0,308 |
| Liées | 90,21 | 4,69 ± 3,66 | 11,46 | 5712 | 0,294 |
| Paires erronées | 66,56 | 2,81 ± 3,20 | 12,25 | 5712 | 0,312 |
| Périodique apprise | 99,79 | 99,69 ± 0,70 | 13,65 | 768 | 0,239 |
| Pixels mélangés | 29,38 | 0,94 ± 1,40 | 13,05 | 768 | 0,219 |
| Périodique fixe | 100 | 98,13 ± 4,19 | 16 | 512 | 0,129 |

Les trois dernières variantes stockent aussi 4096 octets de base fixe.
Les matrices liées seules échouent au critère de gain systématique.
La variante périodique apprise bat ses deux témoins sur chaque graine.
Elle passe de 6/320 avant entraînement à 319/320. Inverser les commandes
ou décaler uniquement l'image ramène séparément le score à zéro. Le
modèle utilise donc les deux entrées sur cette tâche. Les 320 essais
cumulés ne sont pas indépendants.

Contrôle ajouté ensuite, sans ajustement des hyperparamètres. La base
fixe passe de 3 à 314 succès sur 320. Elle manque le seuil de 95 % sur
la graine 11 (58/64). Une grande partie de la performance est accessible
en apprenant uniquement les matrices. La géométrie torique est fournie
et les translations ont une représentation linéaire en sinus et cosinus.
Aucune démonstration de découverte autonome de cette structure, de
compréhension linguistique ou de transfert à des images naturelles.

Dix tests locaux réussis. Toutes les métriques E0b hors temps sont
identiques après extraction de la boucle commune. Prochaine étape E1 :
réserver des positions, retirer les transitions qui les touchent de
l'apprentissage, varier l'apparence et comparer avec un encodeur spatial
appris sans grille périodique fournie. Garder une validation indépendante.

## 15 décembre 2026 — E1a et E1b

Code 23b4e8f452d0327a39c1f743113d05b785d26003. Même CPU AMD EPYC 9V74, Python 3.12.16,
PyTorch 2.15.0+cpu, un fil pour E1a. Protocole dans RESEARCH.md.
[Rapport E1a](../reports/e1a.json) avec moyennes et écarts-types échantillonnaux
pour cinq graines. 212 trajets appris par graine, 44 réservés. Temps CPU moyen
de la boucle seule. Les deux intensités deviennent identiques par normalisation,
donc seule la croix teste ici un changement réel d'apparence.

| Encodeur | Point % | Croix % | Paramètres | s CPU |
|---|---:|---:|---:|---:|
| MLP | 3,64 ± 3,45 | 8,18 ± 3,45 | 5712 | 0,377 |
| Périodique | 72,27 ± 17,56 | 62,27 ± 18,37 | 768 | 0,228 |
| Lignes et colonnes | 97,73 ± 5,08 | 96,82 ± 4,98 | 768 | 0,246 |
| Cases mélangées | 3,18 ± 2,59 | 3,18 ± 3,05 | 768 | 0,315 |
| Pixels directs | 8,18 ± 4,43 | 5,00 ± 3,73 | 8192 | 0,199 |

Le modèle factorisé bat le MLP à chaque graine. Sur point, 60/60 entrées,
100/100 mouvements internes et 55/60 sorties correctes. Les cinq erreurs
sont sur la graine 23. Sur croix, 60/60, 99/100 et 54/60. Inverser les
commandes donne 2,27 % dans les deux cas. Rang effectif moyen 13,12 sur 16.
Les positions réservées sont présentes dans la galerie de comparaison
à l'évaluation uniquement. Les lignes et colonnes sont connues et leur
séparation est imposée. Résultats exploratoires sur une seule grille.

### E1b — limite avec deux objets

[Énumération](../reports/e1b.json) déterministe sans paramètre appris.
Deux points sur les coins opposés d'un rectangle donnent les mêmes
marges que les deux autres coins. Sur 2016 scènes équiprobables, 1232
signatures distinctes limitent la reconnaissance à 61,11 % au mieux.
Ajouter la somme des coordonnées modulo 8 comme troisième axe distingue
les 2016 scènes avant compression (environ 3 ms CPU contre 2 ms).
Ce résultat ne garantit ni conservation après projection ni prédiction.

### Reprise

Le premier lancement E1a a échoué sur la dimension fixe 16 du témoin
pixels (64 dimensions). Correction par aplatissement des deux premiers axes,
relance complète, 15 tests locaux réussis et métriques E0b/E0c reproduites
hors temps. E1c : comparer deux et trois axes après projection à budget
comparable, pour deux points se déplaçant ensemble, avec scènes et retours
réservés. Séparer erreurs d'identification et de dynamique. Conserver un
monde indépendant pour validation avant toute revendication générale.

## 15 décembre 2026 — E1c, deux points en translation commune

Code 2a530192be3f280bcee7e8576102b89b024caa5a. [Rapport par graine](../reports/e1c.json).
AMD EPYC 9V74 virtualisé, PyTorch 2.15.0+cpu, Python 3.12.16, un fil.
Graines 30 à 34, 6016 trajets d'apprentissage et 2048 trajets de test par
graine, 500 lots de 256. Voir RESEARCH.md. Pourcentages moyens, écarts-types
échantillonnaux à un et quatre pas. Identification par comparaison de la
scène avec elle-même dans la galerie, pour détecter les ambiguïtés.

| Axes | Identification | 1 pas | 2 pas | 4 pas | 8 pas |
|---|---:|---:|---:|---:|---:|
| x,y | 58,75 | 58,44 ± 6,59 | 56,97 | 53,63 ± 7,06 | 52,27 |
| x,y,x | 58,75 | 58,16 ± 6,15 | 57,35 | 54,50 ± 3,34 | 52,45 |
| x,y,aléatoire | 99,22 | 60,16 ± 4,93 | 50,43 | 42,07 ± 5,81 | 47,79 |
| x,y,diagonale | 100 | 97,74 ± 1,26 | 81,36 | 46,90 ± 11,57 | 47,47 |

CPU moyen entraînement / évaluation en secondes, dans le même ordre :
0,365 / 0,101 puis 0,368 / 0,094 puis 0,371 / 0,099 et 0,365 / 0,095.
768 paramètres pour deux axes, 896 pour trois. Temps hors génération du
monde et préparation des signatures, aucune conclusion de vitesse.

La diagonale conserve 2016 codes distincts sur les cinq graines et gagne
à un pas sur chacune (10009/10240 au total, essais corrélés). Rang effectif
moyen 15,69 sur 16. Inverser la commande ramène la précision à 0,06 %.
L'axe aléatoire dissocie la capacité à distinguer les scènes et à prédire
leur mouvement. La géométrie des axes et les deux positions exactes sont
fournies, sans perception d'images naturelles ni mouvement indépendant.

Le diagnostic temporel échoue au critère à quatre pas. Les matrices
apprises sur une seule étape peuvent accumuler des erreurs. Le test ne
permet pas d'attribuer cette dérive à une cause précise. À huit pas, la
simple copie du départ atteint 100 % puisque la grille boucle. Aucun test
de planification. Les mesures à un pas ont été reproduites après ajout du
diagnostic. Vingt tests locaux réussis.

### Reprise E1d

Comparer la perte à un pas à une perte combinant un et quatre pas sur les
seules scènes d'apprentissage. Garder un témoin à coût CPU comparable,
mesurer le compromis à un pas et tester des suites avec changements de
direction sur de nouvelles graines. Conserver un monde indépendant avant
validation et poursuivre ensuite les commandes linguistiques.

## 15 décembre 2026 — E1d, apprentissage à deux horizons

Code 6a62cf2314b4a389b1f37e7c52a60b29965be46c, [mesures par graine](../reports/e1d.json).
AMD EPYC 9V74 virtualisé, PyTorch 2.15.0+cpu, Python 3.12.16, un fil.
Même modèle diagonal de 896 paramètres. Moyennes sur les graines 40 à 44,
écart-type échantillonnal à quatre pas. Temps CPU moyen de la boucle seule.
Les commandes A et B sont perpendiculaires. Évaluation sur 2048 départs
par graine en ligne droite, 4096 par motif de virage, essais corrélés.

| Perte et mises à jour | 1 pas % | AAAA % | AAAB % | ABAB % | s CPU |
|---|---:|---:|---:|---:|---:|
| Un pas, 500 | 98,12 | 47,77 ± 18,45 | 50,61 | 51,12 | 0,381 |
| Un pas, 1500 | 99,38 | 87,21 ± 17,40 | 86,43 | 87,05 | 1,233 |
| Un et quatre, droit, 500 | 96,93 | 93,18 ± 4,44 | 76,44 | 63,72 | 1,068 |
| Un et quatre, mixte, 500 | 98,09 | 93,93 ± 3,96 | 90,13 | 90,70 | 1,098 |

Le coût moyen du mixte est inférieur de 10,9 % à celui du témoin long,
dans la tolérance fixée. Gain moyen de 6,72 points sur AAAA et perte de
1,29 point à un pas. Le critère principal échoue : le mixte gagne contre
le témoin long seulement sur les graines 41 et 42. Il dépasse toutefois
le témoin court sur les cinq. L'apprentissage en ligne droite seule
transfère mal aux virages. Le mixte voit AABB, qui aboutit au même endroit
que ABAB sur cette grille. Les commandes sont fournies, sans planification.

### E1d bis — pénalité de retour, graines 50 à 54

| Variante, 500 mises à jour | 1 pas % | AAAA % | s CPU |
|---|---:|---:|---:|
| Un pas | 98,00 | 41,47 ± 6,04 | 0,364 |
| Mixte | 98,02 | 91,52 ± 4,05 | 1,065 |
| Retour | 97,42 | 27,73 ± 14,00 | 0,402 |

La pénalité échoue sur quatre graines face au témoin simple. Les 2016
codes restent distincts. Préserver les longueurs ne suffit pas à imposer
les bonnes directions. Le poids choisi peut aussi gêner l'optimisation,
hypothèse non tranchée. Conserver le mixte comme référence provisoire.
Le témoin long n'a pas été répété sur cette seconde série.

### Reprise

25 tests locaux réussis. E1c reproduit hors temps après mutualisation de
l'entraînement. Mesures initiales E1d conservées, reproduites hors temps
à l'ajout de l'extension. E2 : comparer des commandes textuelles à la
référence catégorielle mixte, séparer formulations et scènes réservées,
inclure des contrôles de mots mélangés et de commande absente. Prévoir
une validation indépendante sur une autre géométrie. Les essais actuels
restent limités à deux points qui se déplacent ensemble sur une grille.

## 15 décembre 2026 — E2a et E2b, du texte au mouvement

Code 135ec5e08fcb4f1c3e9142149586f189819f4e2e, [mesures par graine](../reports/e2.json).
AMD EPYC 9V74 virtualisé, PyTorch 2.15.0+cpu, Python 3.12.16, un fil.
Graines 60 à 64. Mondes E1d mixtes figés, 896 paramètres. Le générateur
apparie les phrases aux transitions à partir des directions réelles.
Le lecteur optimise la prédiction de l'état latent futur. Les quatre
opérateurs sont déjà appris avec des actions explicites.

48 formulations apprises, 48 autres recombinées avec les mêmes mots.
Par graine, 512 scènes de test et 24 576 couples phrase-scène pour le test
principal. Le lecteur ne voit que la phrase. La moyenne exacte sur ce
produit est calculée via la matrice des scores des quatre opérateurs.
Les essais sont corrélés. Pourcentages moyens, écarts-types entre graines.

| Lecteur | Paramètres ajoutés | Direction % | État futur % | CPU apprentissage texte (s) |
|---|---:|---:|---:|---:|
| Commande catégorielle | 0 | fournie | 98,86 ± 0,85 | sans objet |
| Mots isolés | 40 | 50 | 49,47 ± 0,39 | 0,111 |
| Mots adjacents | 112 | 100 | 98,86 ± 0,85 | 0,114 |
| Paires à distance 1 à 3 | 112 | 100 | 98,86 ± 0,85 | 0,115 |

Entraînement du monde 1,110 s CPU en moyenne, hors préparation et évaluation.
Les bigrammes satisfont le critère sur chaque graine. Sur les scènes
apprises et les formulations inédites, le score atteint 99,15 %.
Les formulations recombinées conservent toutefois les couples locaux
verbe-direction. Une lecture locale suffit. Avec la fenêtre élargie,
mélanger les mots donne 47,22 % sur l'état et retirer le texte 24,72 %.
Permuter les deux directions sans changer la cible initiale donne 0 %
sur la direction initiale, comme attendu.

### E2b — frontière de la fenêtre

Sur chaque graine, avec un ou deux mots insérés après chaque verbe, le
lecteur élargi atteint 98,86 % en moyenne contre 49,43 % pour les bigrammes
adjacents. Avec trois mots, les deux tombent à 49,43 %, tout comme avec
les verbes inconnus « sélectionne » et « écarte ». Deux directions visibles
réduisent le choix à deux possibilités. La fenêtre fournit explicitement
la portée maximale. Ces phrases artificielles ne démontrent ni compréhension
générale du français ni perception visuelle naturelle.

### Reprise

30 tests locaux réussis. Les scores E2a hors temps sont reproduits dans
le rapport étendu. E2c : mesurer si une petite mémoire du dernier verbe
traverse des incises de longueur variable sans confondre les propositions.
Comparer à la fenêtre et à un témoin lexical, isoler les verbes inconnus
et tester des distracteurs. Garder une géométrie indépendante pour la
validation finale et distinguer perception, choix de commande et dynamique.

## 15 décembre 2026 — E2c et E2d, mémoire des consignes

Code 6796331e4ec3f438b9106108bae49302b075aa74. Python 3.12.16, PyTorch 2.15.0+cpu, AMD EPYC
9V74 virtualisé, un fil. Modèle diagonal mixte de 896 paramètres, figé après
500 mises à jour. 300 mises à jour par lecteur. Scènes et formulations de
test réservées. Les 2016 états restent distincts sur les dix exécutions.
Les lecteurs reçoivent les mêmes lots dans chaque comparaison. Les
mémoires utilisent des listes de verbes, directions et connecteurs fournies.
En revanche, le rôle des verbes et les poids de contexte sont appris à partir
des transitions. Voir RESEARCH.md pour les hypothèses et le protocole.

### E2c — graines 70 à 74

[Rapport E2c](../reports/e2c.json). Précision sur l'état futur en %, moyenne
et écart-type échantillonnal sur cinq graines, positions avant et après
pondérées également. Chaque position croise 96 phrases et 512 scènes de
test par graine. Les observations sont corrélées. Temps CPU moyen de
préparation et apprentissage du lecteur, hors évaluation et monde (1,129 s).

| Lecteur | Poids ajoutés | Mots neutres | Incise avec panneau | CPU (s) |
|---|---:|---:|---:|---:|
| Mots | 40 | 48,11 | 24,03 ± 1,18 | 0,112 |
| Fenêtre | 112 | 33,74 | 64,97 ± 3,58 | 0,126 |
| Fenêtre filtrée | 112 | 96,20 | 48,16 ± 2,68 | 0,124 |
| Dernière direction | 64 | 96,20 | 48,16 ± 2,71 | 0,120 |
| Toutes les directions | 64 | 96,20 | 48,27 ± 2,68 | 0,123 |
| Mot précédent pondéré | 73 | 96,20 | 96,20 ± 5,67 | 0,164 |

Le filtrage suffit sur les mots neutres. La dernière direction seule réussit
quand la direction parasite précède la cible et échoue quand elle la suit.
Le lecteur pondéré satisfait le critère à chaque graine et rejoint la référence
catégorielle sur « panneau ». Le poids appris pour ce mot est proche de 0,075.
Avec « signal », la précision moyenne tombe à 72,12 %. Les verbes inconnus
donnent 25 % de directions correctes, comme l'absence de texte.

### E2d — graines 80 à 84

[Rapport E2d](../reports/e2d.json). Les deux lecteurs voient le même monde
par graine (1,139 s CPU en moyenne). Les lignes se comparent entre elles,
pas directement aux graines E2c. Les valeurs cue_weights sont les sigmoïdes
des coefficients individuels. La mémoire élargie additionne les coefficients
avant sigmoïde sur chaque segment.

| Lecteur | Poids ajoutés | Panneau % | Signal % | Incise entièrement changée % | CPU (s) |
|---|---:|---:|---:|---:|---:|
| Mot précédent | 73 | 98,79 ± 1,04 | 74,12 ± 0,86 | 74,12 ± 0,86 | 0,165 |
| Segment | 75 | 98,79 ± 1,04 | 98,79 ± 1,04 | 49,44 ± 0,70 | 0,187 |

Critère satisfait sur les cinq graines. « Malgré le grand signal » conserve
des indices appris avec « malgré le panneau ». Avec « nonobstant ce signal »
et un contexte final différent, le gain s'inverse. La mémoire étendue ne
démontre donc pas une compréhension du synonyme. Les verbes inconnus
restent hors du lexique et la sélection retombe à 25 %.

### Reprise

35 tests locaux réussis après correction d'un décalage d'un mot dans le
test des incises, sans modification des phrases. Scores E2c reproduits hors
temps après ajout d'E2d. E2e : séparer les effets du déterminant, de la
préposition et de la position de l'incise. Tester l'apprentissage sur
plusieurs formulations avec familles lexicales entièrement réservées et
comparer à une référence ignorant les mots inconnus. Préserver une autre
géométrie pour validation indépendante. Les scènes sont encore fournies
sous forme de coordonnées et la syntaxe est contrôlée.

## 15 décembre 2026 — E2e et E2f

Code 348604c43a8ce242d79c487c9cae2140785b8567. AMD EPYC 9V74 virtualisé, Python 3.12.16,
PyTorch 2.15.0+cpu, un fil. Modèle diagonal mixte de 896 paramètres,
500 mises à jour, figé pendant les 300 pas de chaque lecteur. Les 2016
codes restent distincts. Chaque condition croise 96 phrases et 512 scènes
réservées pour chaque position de l'incise. Les pourcentages portent sur
l'état futur, moyennes des deux positions puis des cinq graines, avec
écart-type échantillonnal. Voir RESEARCH.md pour les critères.

### E2e — graines 90 à 94

[Rapport E2e](../reports/e2e.json). Les bits des conditions indiquent le
remplacement de « malgré », « le » et « panneau », dans cet ordre. Temps
CPU moyens de préparation et apprentissage des lecteurs, hors évaluation
et entraînement du monde (1,186 s).

| Lecteur | Paramètres ajoutés | Mots connus % | Trois mots inconnus % | s CPU |
|---|---:|---:|---:|---:|
| Fenêtre filtrée | 112 | 49,57 ± 0,71 | 49,57 ± 0,71 | 0,125 |
| Segment E2d | 78 | 99,25 ± 1,06 | 49,73 ± 0,38 | 0,207 |
| Réseau local | 300 | 99,25 ± 1,06 | 45,93 ± 13,67 | 0,555 |

La mémoire E2d conserve 99,25 % dès qu'un seul indice reste familier.
Chaque remplacement coûte en moyenne 12,38 points après équilibrage des
deux autres facteurs. La chute se concentre sur le remplacement simultané.
Le réseau local sans rôles fournis échoue au critère. Effets moyens des
trois remplacements dans l'ordre : −8,63, −15,82 et −24,90 points.
Ces différences sont propres à ce vocabulaire artificiel. Le réseau
compte 300 coefficients dont quatre zéros fixes pour les mots inconnus.

### E2f — graines 100 à 104

[Rapport E2f](../reports/e2f.json). Même réseau local et mêmes lots par
paire, avec ou sans masquage aléatoire de 25 % des types en espérance.
Aucun masquage à l'évaluation. CPU moyen du monde 1,156 s, lecteurs
0,491 et 0,470 s. Aucun gain de vitesse établi.

| Incise | Sans masquage % | Avec masquage % |
|---|---:|---:|
| Trois mots connus | 90,26 ± 18,46 | 87,11 ± 19,30 |
| Deux mots inconnus | 49,34 ± 12,62 | 56,98 ± 12,03 |
| Trois mots inconnus | 50,06 ± 12,64 | 73,24 ± 14,49 |
| Quatre mots inconnus | 45,38 ± 11,10 | 62,15 ± 12,82 |
| Cinq mots inconnus | 36,64 ± 8,89 | 56,54 ± 12,70 |

Critère atteint sur les trois mots inconnus, gain sur chaque graine et
perte moyenne de 3,15 points sur les mots connus. La bonne direction
passe de 54,48 % à 81,04 % avec trois mots inconnus. Le modèle masqué
prédit mieux l'état si la direction parasite suit la cible (83,85 %)
que si elle la précède (62,64 %). Le nombre de mots reste un indice
important. Tous les mots inconnus ont le même vecteur nul. Le résultat
ne démontre donc pas une compréhension des synonymes.

La graine 100 atteint seulement 59,28 % avec la commande catégorielle
contre 96,53 à 100 % pour les quatre autres. Cet échec est conservé.
Ne pas comparer directement E2e et E2f, leurs mondes diffèrent.

### Reprise

41 tests locaux réussis et scores E2e reproduits après ajout d'E2f.
E2g : varier la longueur des incises pendant l'apprentissage, équilibrer
les positions et tester des longueurs réservées. Garder les scores de
direction séparés de la dynamique. Examiner la dispersion du modèle du
monde sur des graines nouvelles, en conservant une validation indépendante.

## 15 décembre 2026 — E2g, longueurs et stabilité

Code d4266c1557ca54e8f28b8b14ea2efbb0434a343b. AMD EPYC 9V74 virtualisé, Python 3.12.16,
PyTorch 2.15.0+cpu, un fil. Protocole dans RESEARCH.md. Moyennes en %
et écarts-types échantillonnaux par graine. Les 2016 codes restent distincts.

### Langage — graines 110 à 114

[Mesures](../reports/e2g.json). Monde E1d standard figé (896 paramètres,
1,133 s CPU en moyenne). Lecteurs masqués à 312 coefficients chacun, dont
quatre zéros fixes. CPU moyen de préparation et apprentissage 0,470 s
à longueur fixe et 0,499 s à longueur variable. 300 mises à jour.
Chaque longueur croise 96 phrases par position avec 512 scènes réservées.

| Mots inconnus | Direction, fixe | Direction, variable | État, fixe | État, variable |
|---|---:|---:|---:|---:|
| 1 | 61,77 | 66,25 | 60,97 | 65,46 |
| 3 | 81,15 | 70,31 | 80,10 | 69,48 |
| 5 | 61,46 | 69,38 | 60,67 | 68,51 |
| 7 | 60,73 | 66,77 | 59,97 | 65,95 |
| Moyenne 1, 5 et 7 | 61,32 ± 9,21 | 67,47 ± 9,52 | 60,54 ± 8,51 | 66,64 ± 8,90 |

Le critère de direction est atteint sur chaque graine. Le cas à trois
mots, longueur vue par le témoin, régresse. Sur les longueurs inédites,
la direction est correcte dans 54,31 % des cas quand le distracteur précède
la cible contre 80,62 % après (témoin 52,15 et 70,49 %). Tous les mots
inconnus sont codés par zéro. Les longueurs et les associations locales
changent ensemble, sans preuve de compréhension sémantique.

### Dynamique — deux séries séparées

[Montée progressive](../reports/e2g-world.json) et [retour vers le premier
pas](../reports/e2g-refocus.json). 500 lots identiques dans chaque paire.
Temps moyens de la boucle seule. Les cinq scores catégoriels du volet
langage ont été reproduits exactement dans la première série.

| Graines | Perte | Un pas | Minimum à un pas | Quatre pas droits | s CPU |
|---|---|---:|---:|---:|---:|
| 110–119 | Standard | 98,44 ± 1,09 | 96,63 | 90,34 ± 7,48 | 1,099 |
| 110–119 | Progressive | 98,24 ± 2,46 | 93,02 | 93,34 ± 5,10 | 1,111 |
| 120–129 | Standard | 98,37 ± 1,46 | 96,04 | 90,00 ± 9,06 | 1,137 |
| 120–129 | Progressive puis recentrée | 98,90 ± 1,44 | 95,36 | 88,61 ± 8,84 | 1,121 |

Aucun programme ne relève le minimum à un pas. La première variante
améliore la moyenne à quatre pas mais augmente la dispersion à un pas.
La seconde sacrifie 1,40 point à quatre pas. Hors agrégats, la graine 100
passe de 59,28 à 72,95 % à un pas avec la première variante et de 25,83
à 45,41 % à quatre pas. L'échec reste partiel. Maintenir E1d comme référence.

### Reprise

45 tests locaux réussis. E2h : étudier le biais avant/après en plaçant
le distracteur indépendamment dans chaque proposition. Comparer à une
lecture bidirectionnelle à poids partagés. Sur la dynamique, dissocier
initialisation et partition avec des graines croisées avant tout nouveau
réglage. Conserver un monde indépendant pour validation finale.

## 15 décembre 2026 — E2h, ordre et stabilité

Code e9979eda6c7d1ffefe27fb2a891693c99b6fd776. AMD EPYC 9V74 virtualisé, PyTorch 2.15.0+cpu,
Python 3.12.16, un fil. Protocole dans RESEARCH.md. Monde mixte E1d
(896 paramètres, 500 pas) et lecteurs de 312 coefficients dont quatre
zéros fixes. Les 2016 états restent distincts. Les mesures de langage
croisent par graine 512 scènes réservées et 96 phrases par configuration.
Moyennes sur 1, 5 et 7 mots inconnus et quatre placements indépendants.
Les colonnes avant et après indiquent la précision de direction selon
la position du parasite de la proposition utile. Écart-type échantillonnal
entre graines. Temps CPU moyen de préparation et apprentissage du lecteur.

### Lecture dans les deux sens — graines 130 à 134

[Mesures](../reports/e2h.json). Monde 1,142 s en moyenne.

| Lecteur | Avant % | Après % | Direction % | État futur % | s CPU |
|---|---:|---:|---:|---:|---:|
| Avant, 300 pas | 54,86 | 66,53 | 60,69 ± 11,23 | 59,40 | 0,517 |
| Deux sens, 300 pas | 49,51 | 68,06 | 58,79 ± 8,69 | 57,59 | 0,852 |
| Avant, 600 pas | 54,72 | 75,17 | 64,95 ± 7,06 | 63,79 | 1,026 |

Critère non atteint. Seule la graine 134 progresse sur le cas avant.
La moyenne des scores des deux sens est invariante au renversement de
la phrase entière. Ce choix peut supprimer des indices d'ordre utiles.
Les deux lectures partagent le même masque. Le témoin long voit plus de
lots différents. Les chiffres E2g ne sont pas directement comparables.

### Suites de mots inconnus — graines 150 à 154

[Mesures](../reports/e2h-compact.json). Monde 1,155 s en moyenne.

| Lecteur, 300 pas | Avant % | Après % | Direction % | État futur % | s CPU |
|---|---:|---:|---:|---:|---:|
| Avant | 55,76 | 81,77 | 68,77 ± 11,08 | 67,72 | 0,538 |
| Un repère par suite | 58,65 | 84,79 | 71,72 ± 3,61 | 70,59 | 0,577 |
| Suppression | 24,79 | 64,17 | 44,48 ± 2,77 | 43,85 | 0,577 |

Le repère gagne sur trois graines sur cinq dans le cas avant, donc
échoue au critère strict. Sur sept mots, sa précision de direction passe
de 71,72 % à 34,17 % en ajoutant « maintenant » devant chaque direction
principale. Ce mot est inconnu. Après compression, les deux directions
sont précédées du même repère. Le modèle dépend de cet indice et ne
dispose plus des mots permettant de distinguer les deux rôles.

### Dynamique — quatre initialisations croisées avec quatre partitions

[Mesures](../reports/e2h-world.json). 1,129 s CPU par boucle en moyenne.
La cellule 100/100 reproduit exactement les mesures hors temps d'E2g
(59,28 % à un pas). Sur la même partition, les trois autres initialisations
atteignent 96,97 à 100 %. Avec la même initialisation, les trois autres
partitions atteignent 91,26 à 99,85 %.

Part de variance descriptive calculée par variance des moyennes de ligne
ou de colonne divisée par la variance des 16 cellules, diviseurs population.
À un pas, initialisation 28,19 %, partition 20,59 %, reste 51,22 %.
À quatre pas, 24,20 %, 29,87 % et 45,94 %. Ce résidu mêle interaction
et effets des lots. La graine 100 a été choisie pour son échec, une seule
suite d'indices est utilisée et les scènes aux indices tirés varient par
partition. Ne pas extrapoler les proportions.

### Reprise

51 tests locaux réussis. Garder le lecteur avant comme témoin. E2i :
tester des couples de consignes à cibles opposées, compter les collisions
après encodage et calculer la borne de précision avant tout entraînement.
Comparer des indices connus et des mots inconnus distincts. Sur le monde,
répéter les cellules difficiles avec plusieurs ordres de lots en séparant
leur graine de celle des virages. Conserver un monde de validation indépendant.

## 15 décembre 2026 — E2i, information et apprentissage

Code f671fcf9796c8f28747e05784b4097bcd65a66c3. AMD EPYC 9V74 virtualisé, Python 3.12.16,
PyTorch 2.15.0+cpu, un fil pour les entraînements. Protocole dans RESEARCH.md.

### Audit exact avant apprentissage

[Énumération](../reports/e2i.json), 0,170 s CPU hors importations, aucun
poids appris. Pour un code c et une direction a, compter n(c,a). La
meilleure table déterministe choisit une direction majoritaire pour chaque
code. Son score vaut Σ_c max_a n(c,a) / N. Aucune décision aléatoire
fondée sur le même code ne peut améliorer cette espérance. L'entropie
conditionnelle mesure l'incertitude résiduelle en bits. Les quatre cibles
sont équilibrées au départ (2 bits). Les résultats ci-dessous sont exacts
sur chaque collection finie, sans intervalle d'échantillonnage.

« sélectionne droite et écarte gauche » et « écarte droite et sélectionne
gauche » demandent des mouvements opposés. Les deux verbes inconnus
reçoivent le même zéro. Les huit phrases forment quatre paires ambiguës.
Il reste un bit d'incertitude et le plafond est de 50 %. Avec des identifiants
distincts ou les verbes connus, le plafond est de 100 %. Rien ne garantit
que la signification des nouveaux verbes soit apprise.

| Jeu à 384 phrases | Zéros conservés | Un repère | Deux au maximum | Suppression |
|---|---:|---:|---:|---:|
| Incise inconnue seule, chaque longueur | 100 % | 100 % | 100 % | 50 % |
| Sept mots et « maintenant » | 100 % | 50 % | 100 % | 50 % |
| Sept mots et « dès maintenant » | 100 % | 50 % | 50 % | 50 % |

Dans les cas à 50 % de ce tableau, 96 signatures regroupent chacune
quatre phrases et deux directions équiprobables. Les fenêtres locales
et leur version symétrique sans compression gardent un plafond de 100 %
sur ces trois jeux. Cela ne démontre pas que le réseau puisse réaliser
la table optimale, ni que le sens de lecture soit sans importance.

### E2i bis — apprendre après compression

[Essais appariés](../reports/e2i-paired.json), graines 170 à 174, lecteur
de 312 coefficients sur monde figé de 896 paramètres. Moyennes et écarts-types
échantillonnaux de direction. Chaque configuration croise 384 phrases et
512 scènes. Temps CPU moyen d'entraînement du monde 1,100 s, 300 lots
pour chaque lecteur. Les 2016 codes spatiaux restent distincts.

| Repères maximum | Avec « maintenant » | Ordinaire, 1/5/7 mots | CPU lecteur |
|---|---:|---:|---:|
| Un | 26,98 ± 7,13 % | 73,02 ± 5,40 % | 0,534 s |
| Deux | 30,57 ± 6,71 % | 72,29 ± 7,77 % | 0,542 s |

Le critère échoue, gain sur deux graines seulement. Avec « maintenant »,
la précision d'état passe de 26,61 à 29,69 %. Rétablir la distinction
de longueur ne suffit pas. Le marqueur supplémentaire devant la cible
n'apparaît pas explicitement dans le corpus d'entraînement.

### Dynamique — lots et changements de direction

[18 essais](../reports/e2i-world.json), partition 100, 500 mises à jour.
Les deux cellules E2h avec lots et virages 100 sont reproduites hors temps.
Elles donnent respectivement 59,28 et 96,97 % à un pas. Les moyennes
ci-dessous incluent ces cellules. Les 2016 codes restent distincts.

| Initialisation | Un pas | Étendue à un pas | Quatre pas | CPU moyen |
|---|---:|---:|---:|---:|
| 100 | 71,27 % | 57,28 à 89,55 % | 50,92 % | 1,074 s |
| 140 | 98,10 % | 96,68 à 99,22 % | 86,63 % | 1,064 s |

Les neuf combinaisons de lots et de virages restent sous 90 % avec
l'initialisation 100 et au-dessus avec 140. Les tirages modulent fortement
le premier cas sans expliquer seuls la différence. Partition choisie pour
sa difficulté, deux initialisations seulement, aucune généralisation.

### Reprise

55 tests locaux réussis. E2j : isoler le manque d'exemples en entraînant
sur des repères placés aussi devant la cible. Comparer les deux plafonds
et les deux lecteurs sur des mots et longueurs réservés. Pour les verbes,
tester des identifiants séparés avec quelques démonstrations de mouvement
et une autre paire de directions au test. Garder un monde indépendant.

## 15 décembre 2026 — E2j, rôle des verbes et exemples avec repères

Code 4a3bcacef95d322c346009b296353b20923191e0. [Rapport](../reports/e2j.json).
Python 3.12.16, PyTorch 2.15.0+cpu, AMD EPYC 9V74 virtualisé, un fil.
Graines 180 à 184, moyennes et écarts-types échantillonnaux entre graines.
Monde mixte E1d figé après 500 pas, 896 paramètres, 1,140 s CPU en moyenne.
Les 2016 codes restent distincts. Voir RESEARCH.md pour les critères.

### Deux dictionnaires candidats

Le lecteur E2a de 112 poids (300 lots, 0,114 s CPU) traduit les commandes
avec les deux correspondances possibles entre « sélectionne / écarte »
et « choisis / évite ». Les deux conventions, même la convention inversée,
sont testées à parts égales. L'information apprise pendant un épisode
se limite au choix d'une permutation, soit un bit. Les poids restent fixes.

Chaque graine comprend 1504 départs × deux axes × deux conventions, soit
6016 épisodes qui se recouvrent. Chaque démonstration mentionne les deux
verbes. Le sélecteur minimise l'erreur sur le déplacement latent observé.
Le test croise quatre phrases de l'autre axe avec les 512 scènes réservées.
Les scores sont calculés par la matrice des réussites des quatre opérateurs.
Environ 4,7 ms CPU par graine pour les épisodes vectorisés, hors préparation
de la galerie et de la matrice. Le témoin fusionné efface les deux verbes
et ne peut choisir leur convention (crédit de 0,5).

| Condition | Bonne direction % | État futur % |
|---|---:|---:|
| Aucune observation | 50,00 ± 0,00 | 49,17 ± 0,90 |
| Verbes fusionnés | 50,00 ± 0,00 | 49,17 ± 0,90 |
| Une observation | 99,96 ± 0,10 | 97,77 ± 2,41 |
| Trois observations | 100,00 ± 0,00 | 97,81 ± 2,40 |
| Mouvement inversé, cible maintenue | 0,04 ± 0,10 | 0,58 ± 0,70 |
| Dictionnaire fourni | 100,00 ± 0,00 | 97,81 ± 2,40 |

Critère atteint sur les cinq graines. La direction et le dictionnaire ont
ici les mêmes scores. L'inversion confirme la dépendance à l'observation.
Les rôles, la syntaxe, les directions et les déplacements élémentaires sont
déjà disponibles. Les deux hypothèses prédisent des mouvements opposés.
Le test ne mesure ni découverte libre d'un sens ni rétention entre épisodes.

### Repères — comparaison à budget de 300 lots

Lecteurs distincts de 312 coefficients chacun. Même ordre de lots, même
lexique et même masquage aléatoire de base. Sur la moitié des phrases
avec incise, tester le remplacement de toute l'incise introductive par
des zéros et/ou l'insertion d'un zéro devant la direction utile de chaque
proposition. Les deux variantes isolées ont été ajoutées après les essais
principaux. Tous les scores de direction ci-dessous sont en pourcentage.
Le contrôle difficile comporte sept mots inconnus et « maintenant ».
La colonne ordinaire regroupe les longueurs 1, 5 et 7 sans ce mot.

| Repères max. | Exemples ajoutés | Difficile | Ordinaire | s CPU lecteur |
|---|---|---:|---:|---:|
| 1 | Aucun | 33,13 ± 3,89 | 64,53 ± 6,52 | 0,604 |
| 1 | Les deux | 47,81 ± 1,00 | 65,89 ± 7,46 | 0,570 |
| 2 | Aucun | 32,50 ± 5,62 | 66,51 ± 3,50 | 0,573 |
| 2 | Incise masquée | 38,59 ± 7,22 | 84,70 ± 3,36 | 0,560 |
| 2 | Repère devant la cible | 69,06 ± 11,46 | 63,13 ± 3,18 | 0,623 |
| 2 | Les deux | 87,71 ± 7,63 | 67,59 ± 10,35 | 0,595 |

Les deux critères sont atteints. Sur le contrôle difficile, les deux
changements combinés à deux repères dépassent chacun isolément sur les
cinq graines. La précision d'état passe de 31,87 à 85,68 %. À un repère,
le plafond de direction reste 50 %. L'incise masquée seule fait mieux sur
les cas ordinaires. Les suites sont réduites à un ou deux zéros, donc les
longueurs 4 et 7 deviennent identiques après compression. Le transfert
porte sur cette structure, pas sur le sens des mots remplacés.

### Reprise

61 tests locaux réussis. Résultats principaux reproduits hors temps
après ajout des contrôles. E2k : élargir le nombre de correspondances
possibles, présenter séparément les verbes et tester quand les exemples
sont ambigus ou contradictoires. Inclure une référence géométrique simple
et mesurer l'incertitude. Pour les repères, comparer un mélange équilibré
des deux types d'exemples sur de nouvelles graines. Conserver un monde
indépendant pour la validation finale.

## 15 décembre 2026 — E2k, incertitude sur une commande manquante

Code a96d1f28fa584cb1ef523df5001733df7f055219. Python 3.12.16, PyTorch 2.15.0+cpu, AMD EPYC
9V74 virtualisé, un fil. Modèle diagonal mixte de 896 paramètres, figé
après 500 pas. Les 2016 états restent distincts. Voir RESEARCH.md.
Moyennes sur cinq graines et écarts-types échantillonnaux. Les 6144
épisodes par graine partagent leur modèle et peuvent réutiliser les scènes.

### Dictionnaires — graines 190 à 194

[Mesures](../reports/e2k.json). Les 24 permutations sont équiprobables.
Les mots sont des identifiants sans analyse linguistique. Le verbe
demandé est toujours absent des exemples. Le modèle latent identifie
la translation observée, puis une règle bayésienne explicite déduit
la direction manquante par élimination. La confiance est la probabilité
maximale calculée avec les vraisemblances imposées, sans calibrage appris.
Les précisions incluent les décisions sous le seuil de 80 % et partagent
les égalités. La colonne abstention donne la part sous ce seuil.

| Démonstrations | Direction % | État futur % | Confiance % | Abstention % | Brier |
|---|---:|---:|---:|---:|---:|
| Aucune | 25,00 | 24,17 | 25,00 | 100 | 0,750 |
| Un verbe | 33,33 | 32,23 | 33,00 | 100 | 0,667 |
| Deux verbes | 49,99 | 48,33 | 48,99 | 100 | 0,501 |
| Trois verbes | 99,94 ± 0,09 | 96,61 | 96,91 | 0,06 | 0,002 |
| Contradiction visible | 49,97 ± 0,04 | 48,31 | 49,03 | 99,90 | 0,501 |
| Substitution silencieuse | 0,02 ± 0,04 | 0,03 | 96,91 | 0,07 | 1,919 |

Critère atteint sur les cinq graines. La géométrie directe atteint
100 % avec trois verbes, 50 % en contradiction et 0 % en substitution
silencieuse. Elle est suffisante sur cette grille. Les deux méthodes
utilisent le même prédicteur latent pour l'état futur. Le remplacement
silencieux est construit pour produire un autre dictionnaire cohérent.
Le monde prend 1,180 s CPU en moyenne et les six conditions ensemble
0,069 s en latent ou 0,060 s en géométrie, hors préparation des prédictions.

### Repères

Lecteur de 312 coefficients, 300 lots. Précisions de direction en %.

| Entraînement | Ordinaire | Difficile | s CPU |
|---|---:|---:|---:|
| Incise masquée | 81,56 ± 5,50 | 28,75 ± 12,43 | 0,572 |
| Incise masquée et repère | 65,35 ± 4,49 | 89,90 ± 4,59 | 0,609 |
| Mélange équilibré | 82,31 ± 2,04 | 82,29 ± 6,82 | 0,599 |

Le mélange améliore le minimum des deux précisions sur chaque graine.
Le garder comme témoin polyvalent. La recette spécialisée reste devant
sur le contrôle difficile en moyenne.

### Vérification sélective — graines 200 à 204

[Mesures](../reports/e2k-verify.json). Substitutions indépendantes à 10 %.
Le troisième exemple est compté seulement si les deux premiers votes
divergent pour un verbe. Les neuf observations sont simulées à l'avance
pour comparer les stratégies sur les mêmes données. Le nombre d'exemples
utilisés ne mesure donc pas une économie CPU. Erreurs confiantes en %
de tous les épisodes, seuil 80 %.

| Stratégie | Exemples | Direction % | Erreurs confiantes % |
|---|---:|---:|---:|
| Un par verbe | 3 | 81,75 ± 0,21 | 8,64 |
| Deux par verbe | 6 | 88,69 ± 0,36 | 1,60 |
| Sélective | 6,56 | 96,66 ± 0,21 | 1,04 |
| Trois par verbe | 9 | 96,93 ± 0,22 | 1,02 |

Critère atteint sur les cinq graines. Environ 27 % d'exemples en moins
qu'avec neuf, pour 0,28 point de précision en moins. Quand la même
substitution trompeuse persiste, la stratégie sélective donne 100 %
d'erreurs confiantes. Le contrôle viole l'hypothèse d'erreurs indépendantes.
Temps CPU moyen du monde 1,099 s, comparaison des quatre stratégies
0,076 s pour le bruit indépendant et 0,056 s pour le contrôle persistant.

### Reprise

68 tests locaux réussis. E2l : tester la vérification à partir d'une
seconde source indépendante contre les erreurs persistantes. Faire
varier la corrélation des erreurs, et inclure des dictionnaires avec
synonymes pour mesurer le coût d'une bijection supposée à tort. Conserver
une géométrie indépendante avant validation générale.

## 15 décembre 2026 — E2l, sources et synonymes

Code 8c87ceb7a8feefb75b03945c35bf3ed9bf21891d. [Rapport par graine](../reports/e2l.json).
Python 3.12.16, PyTorch 2.15.0+cpu, AMD EPYC 9V74 virtualisé, un fil.
Graines 210 à 214, monde mixte E1d figé, 896 paramètres, 500 pas.
Les 2016 codes restent distincts. Temps CPU moyen de 1,109 s pour
l'apprentissage, 0,088 s pour les sources et 0,046 s pour les familles
de dictionnaires hors préparation commune. Les modules d'inférence
sont explicites et ne rajoutent pas de poids appris. Moyennes sur cinq
graines, écarts-types échantillonnaux. Protocole dans RESEARCH.md.

### Des sources qui se trompent ensemble

6144 épisodes par graine. Chaque consultation montre les trois autres
verbes. Chaque source propose la direction la moins observée, avec tirage
partagé en cas d'égalité. A est réinterrogée sur de nouvelles scènes ou
comparée à B. C arbitre si A et B divergent. Sans majorité, abstention.
Le nombre de consultations est simulé, toutes les réponses étant précalculées.

| Stratégie | Corrélation A/B | Réponses % | Erreurs sur tous les essais % | Erreurs parmi les réponses % |
|---|---:|---:|---:|---:|
| A seule | — | 100 | 20,28 ± 0,55 | 20,28 |
| A répétée | — | 99,96 | 20,26 ± 0,51 | 20,27 |
| Accord A et B | 0 | 68,01 | 4,27 ± 0,09 | 6,29 |
| Arbitrage C | 0 | 99,98 | 10,59 ± 0,47 | 10,59 |
| Accord A et B | 0,5 | 84,21 | 12,41 ± 0,23 | 14,73 |
| Arbitrage C | 0,5 | 99,98 | 15,45 ± 0,11 | 15,46 |
| Accord A et B | 1 | 99,97 | 20,26 ± 0,52 | 20,27 |
| Arbitrage C | 1 | 99,98 | 20,26 ± 0,52 | 20,27 |

Critères atteints à corrélation nulle sur chaque graine. Avec lecture
parfaite des mouvements et sources indépendantes, P(deux erreurs) = 0,04,
P(accord) = 0,68 et P(majorité erronée) = 0,104. Les mesures suivent
ces prédictions. Le gain tient à l'indépendance imposée aux simulations.
Si A et B reproduisent la même erreur, le système ne sollicite presque
jamais C malgré son indépendance. Les erreurs sont des substitutions
construites, pas des observations de sources humaines.

### Si deux verbes désignent la même direction

768 épisodes bijectifs et 4608 épisodes avec synonymes par graine.
Le score de Brier diminue quand les probabilités attribuées aux bonnes
directions s'améliorent. Les précisions avant vérification incluent toutes
les décisions, avec partage des égalités.

| Hypothèse | Bijections, direction % | Synonymes, direction % | Brier sur synonymes |
|---|---:|---:|---:|
| Bijection imposée | 99,97 | 25,01 ± 0,01 | 1,210 |
| Une paire synonyme imposée | 0,01 | 41,66 ± 0,01 | 0,585 |
| Mélange des familles | 99,97 | 25,01 ± 0,01 | 0,864 |
| Mélange puis contrôle direct | 99,97 | 99,98 ± 0,05 | 0,005 |
| Observation directe seule | 99,97 | 99,98 ± 0,05 | — |

Les critères initiaux sont atteints mais le gain de précision après
vérification s'explique entièrement par le contrôle direct. Le mélange
réduit le Brier sans changer la précision moyenne sur les synonymes.
Le seuil de 80 % déclenche une requête dans 100 % des épisodes des deux
familles. La démonstration du mot cible seule reproduit chaque décision
avec une observation au lieu de quatre, et 98,98 % d'états futurs corrects
sur les synonymes. Les démonstrations directes sont ici sans corruption.
Le système ne découvre pas de synonymes en langage naturel.

### Reprise

73 tests locaux réussis. Les résultats initiaux ont été reproduits à
l'identique hors temps après ajout du témoin direct. E2m : comparer à
budget égal des contrôles aléatoires de C même en cas d'accord, et une
politique qui choisit entre sources selon leur fiabilité estimée sur un
ensemble séparé. Pour le langage, introduire des démonstrations directes
bruitées et comparer à une observation directe unique. Réserver une autre
géométrie avant validation indépendante.

## 15 décembre 2026 — E2m, fiabilité et bruit

Code 1e6f73a15a69fdcda5c1b8ca0091e0930e420cf1. Python 3.12.16, PyTorch 2.15.0+cpu, AMD EPYC
9V74 virtualisé, un fil. Monde E1d mixte figé, 500 pas, 896 paramètres.
Les 2016 codes restent distincts. Précisions de direction en %, moyennes
et écarts-types échantillonnaux sur cinq graines. Voir RESEARCH.md.

### Répartir un budget fixe — graines 220 à 224

[Rapport](../reports/e2m.json). 1536 épisodes de calibrage étiquetés sur
les scènes d'apprentissage et 6144 épisodes sur scènes réservées par graine
et régime. Douze taux de succès lissés par ajout d'un succès et d'un échec
par cellule. La règle compare ces taux selon le contexte et l'accord A/B.
Toutes les stratégies rendent une réponse. Chaque consultation d'une source
contient trois démonstrations. Les trois allocations demandent A et B puis
C dans 1536 cas, soit 2,25 consultations par épisode hors calibrage.
Le budget est simulé, toutes les réponses étant précalculées. C peut être
consultée sans être retenue si sa fiabilité estimée est inférieure.

| Politique | Stable | Inversion complète |
|---|---:|---:|
| A/B seuls | 79,76 ± 0,66 | 80,03 ± 0,58 |
| C au hasard | 82,59 ± 0,70 | 77,95 ± 0,78 |
| C en priorité sur désaccord | 84,11 ± 0,57 | 81,55 ± 0,49 |
| C selon le gain estimé | 85,07 ± 0,54 | 78,64 ± 1,45 |

Critère atteint sur les cinq graines en régime stable. Le gain estimé
alloue environ 1007 vérifications sur 1536 à des accords A/B. La politique
se dégrade quand le calibrage devient caduc. CPU moyen du monde 1,134 s,
comparaisons de sources 0,056 s et essais de vocabulaire 0,098 s hors
préparation commune.

### Démonstrations bruitées — mêmes graines

768 épisodes bijectifs et 4608 avec synonymes par graine. Les données
directes sont partagées entre conditions, avec 20 % de substitutions
indépendantes. Le contrôle propre ne corrompt que le mot demandé.

| Exemples | Bijections | Synonymes |
|---|---:|---:|
| Un direct | 78,96 ± 1,16 | 79,91 ± 0,40 |
| Trois indirects bruités et un direct | 78,96 ± 1,16 | 79,91 ± 0,40 |
| Trois indirects propres et un direct | 78,96 ± 1,16 | 83,30 ± 0,28 |
| Quatre directs | 94,81 ± 0,45 | 94,69 ± 0,24 |

Le critère du mélange bruité échoue. Il conserve les scores du témoin
unique. Sur les synonymes, son Brier se dégrade de 0,348 à 0,358.
À quatre exemples, observer directement la cible quatre fois donne le
meilleur score ici. Les erreurs indépendantes favorisent la répétition.
Les mots restent des identifiants artificiels.

### E2m bis — graines 230 à 234

[Rapport complémentaire](../reports/e2m-drift.json). Après le calibrage
initial, observer 256 épisodes sans étiquette (512 consultations A/B).
Comparer les fréquences de désaccord aux deux permutations possibles des
contextes. Décision figée sur les 5888 épisodes suivants. CPU moyen du
monde 1,121 s et de la comparaison des stratégies 0,092 s. La sélection
directe consulte une seule source par épisode après surveillance, contre
2,25 pour la politique de gain estimé. A et C sont les choix directs
appris dans les deux contextes sur les cinq graines.

| Changement | Gain estimé figé | Gain corrigé | Direct figé | Direct corrigé |
|---|---:|---:|---:|---:|
| Aucun | 85,28 | 85,28 | 89,89 | 89,89 |
| Inversion complète | 77,98 | 85,15 | 70,03 | 89,98 |
| C seule | 81,68 | 81,68 | 79,82 | 79,82 |

Critère atteint. Détection des cinq inversions complètes, aucune fausse
alerte en régime stable. Aucune détection du changement de C seule,
invisible dans les données surveillées. L'inversion possible est fournie
à l'algorithme. Les résultats ne valident pas une détection générale.

### Reprise

78 tests locaux réussis après correction d'un jeu de test qui ne fournissait
que deux sources au calibrage. Scores initiaux reproduits hors temps.
E2n : comparer à budget égal une surveillance tournante des trois paires
et une surveillance A/B seule. Tester les changements isolés de chaque
source et les dégradations graduelles. Séparer coût de calibrage et coût
de surveillance. Préserver une géométrie indépendante avant validation.

## 15 décembre 2026 — E2n, surveillance tournante

Code d86ce33b4d3bcc3112541a461702c94338c353c3. Python 3.12.16, PyTorch 2.15.0+cpu, AMD EPYC
9V74 virtualisé, un fil. Monde mixte E1d, 896 paramètres, 500 pas,
2016 codes distincts sur les dix graines. Protocole dans RESEARCH.md.
Précisions de direction en %, moyennes et écarts-types échantillonnaux
entre graines. Les scénarios partagent les mêmes tirages par graine.

### Dégradation isolée — graines 240 à 244

[Rapport](../reports/e2n.json). Chaque colonne de dégradation agrège les
trois sources et les six blocs affectés, 384 requêtes distinctes des
épisodes de surveillance par bloc. Les sources sont simulées et chacune
illustre les trois autres verbes. Les alertes ne consultent aucune cible.

| Politique | Paires par bloc | Brusque | Progressive | Ensemble |
|---|---:|---:|---:|---:|
| Aucune | 0 | 80,20 | 84,33 | 82,26 ± 0,90 |
| AB fixe | 384 | 86,62 | 87,73 | 87,17 ± 0,67 |
| Rotation | 384 | 89,92 | 89,49 | 89,71 ± 0,39 |
| Rotation réduite | 192 | 89,92 | 89,41 | 89,67 ± 0,34 |

La rotation complète dépasse AB sur chaque graine et ne déclenche aucune
fausse alerte sur 40 blocs stables. Elle identifie la source dégradée
sur 100 % des blocs brusques et 75,56 % des blocs progressifs. AB peut
se replier sur C mais ne distingue pas A de B. Sur le choc partagé, les
quatre politiques donnent 63,09 % de bonnes réponses sans détection.
Le détecteur ne surveille que les hausses de désaccord.

### Vérification indépendante des paramètres sur de nouvelles graines

[Rapport complémentaire](../reports/e2n-reference.json), graines 245 à 249,
même simulateur. Sur les dégradations isolées, AB atteint 87,16 ± 0,53 %,
la rotation 89,64 ± 0,65 % et sa version réduite 89,61 ± 0,68 %.
L'écart moyen reste sous un point. La version réduite signale toutefois
3 des 40 blocs stables contre 0 pour la complète. Sur les erreurs
communes, la version réduite seule ne signale aucun des 30 blocs affectés.
Avec 24 références par bloc et alerte dès six erreurs, le diagnostic
supplémentaire en signale 28 sur 30, avec 0 fausse alerte sur 40 blocs
stables. Ces références sont supposées exactes. Elles ne servent ni à
désigner une source fiable ni à corriger les réponses. La précision sur
le choc partagé reste à 63,23 %. Les mesures ne valident pas le dispositif
sur des données réelles.

### Coûts et reprise

Calibrage commun de 4608 consultations par graine, puis 768 ou 384
consultations de surveillance et 384 consultations de réponse par bloc.
Le contrôle étiqueté vérifie 24 réponses déjà collectées. Le budget
de surveillance diminue de moitié et le total hors calibrage d'un tiers.
Ces budgets sont simulés. Le programme précalcule les scénarios. Temps
CPU moyens monde / calibrage / simulation, respectivement 1,107 / 0,010 /
0,063 s pour la première série et 1,073 / 0,011 / 0,060 s pour la seconde.

83 tests locaux réussis et scores E2n reproduits hors temps. E2o :
comparer des références rares et imparfaites, distinguer les alertes
des politiques d'abstention et chiffrer la couverture. Revenir ensuite
aux représentations multimodales sur une géométrie différente, en
préservant un environnement indépendant pour la validation finale.

## 15 décembre 2026 — E2o et E3a

Code 20125169ba77f0487ff5a184360288d3a00e3593. Python 3.12.16, PyTorch 2.15.0+cpu, AMD EPYC
9V74 virtualisé, un fil. Protocoles dans RESEARCH.md.

### E2o — clôture de la surveillance

[Mesures](../reports/e2o.json), graines 250 à 254. Monde E1d mixte
896 paramètres, 2016 codes distincts, 500 pas, 1,140 s CPU en moyenne
et 0,066 s pour la simulation. Les alertes entraînent l'abstention pour
tout un bloc de 384 réponses. Risque calculé parmi les réponses données
en phase de choc, agrégé sur les cinq graines.

| Références | Alertes stables / 40 | Chocs détectés / 30 | Couverture en choc | Erreur en choc |
|---|---:|---:|---:|---:|
| Aucune | 0 | 0 | 100 % | 37,42 % |
| 12 exactes | 3 | 28 | 6,67 % | 41,54 % |
| 24 exactes | 2 | 28 | 6,67 % | 35,29 % |
| 12 bruitées | 4 | 20 | 33,33 % | 38,05 % |
| 24 bruitées | 2 | 21 | 30 % | 37,12 % |
| 12 dépendantes | 0 | 2 | 93,33 % | 37,29 % |
| 24 dépendantes | 0 | 2 | 93,33 % | 37,50 % |

Le critère des 24 références indépendantes bruitées est atteint juste
au seuil de détection. L'abstention réduit la couverture et ne montre
pas d'amélioration nette de l'exactitude conditionnelle. Seuls deux
blocs affectés restent avec les références exactes. Copier une réponse
contrôlée une fois sur deux masque presque tous les chocs. Clore cet axe
exploratoire sans déployer de politique automatique.

### E3a — mouvement conditionné par une image, un axe et deux tons

[Mesures](../reports/e3a.json), graines 260 à 264. Entraînement à zéro
sur la nouvelle grille, sans transfert des poids E2. Huit positions
intérieures réservées par graine, 32 trajets de test et 16 paires sonores
par position et axe, soit 512 prédictions par graine. Les états réservés
figurent dans la galerie de 60 images candidates à l'évaluation. Les 60
codes restent distincts. La commande complète est utilisée pour générer
les sons et les cibles. Dans les variantes audio, le lecteur textuel ne
reçoit que l'indice de l'axe. Un test vérifie l'absence de fuite du signe.

| Variante | Paramètres actifs | Notes initiales % | Nouvelles notes % | s CPU |
|---|---:|---:|---:|---:|
| Commande complète fournie | 1280 | 100 ± 0 | — | 0,518 |
| Spectres moyennés | 1416 | 50 ± 0 | — | 0,614 |
| Spectres ordonnés | 1416 | 100 ± 0 | 70,55 ± 20,52 | 0,606 |
| Centre de gravité spectral | 1288 | 100 ± 0 | 100 ± 0 | 0,648 |

Moyenne et écart-type échantillonnal. Temps CPU moyen des 500 mises à
jour, génération et analyse des sons comprises. Aucun gain de temps
démontré pour le lecteur compact. L'ordre des deux notes est nécessaire
dans ce protocole : leur moyenne donne exactement la même entrée pour
les deux destinations. Inverser les fenêtres inverse la prédiction dans
100 % des cas pour les deux lecteurs temporels. Changer l'axe seul ramène
l'exactitude initiale à zéro. Effacer l'image donne 0 % pour les spectres
ordonnés et 1,25 % pour le lecteur compact.

Le lecteur ordonné échoue au critère de transposition. Le lecteur compact
le dépasse sur chaque graine en fournissant explicitement la moyenne des
indices fréquentiels pondérée par la puissance. Deux paires de fréquences
ne suffisent pas à démontrer l'apprentissage général d'une relation
montante ou descendante. Une règle de seuil pourrait suffire. Les mots
sont deux catégories et les notes précèdent l'action. Aucun test de parole,
de sons naturels ou de prédiction du son futur.

### Reprise

88 tests locaux réussis. Mesures initiales E3a reproduites hors temps
après ajout de la transposition. E3b : utiliser des paires disjointes
entièrement plus graves ou plus aiguës, faire varier l'intervalle et le
bruit et comparer à une différence explicite entre hauteurs. Garder un
monde indépendant pour validation finale.

## E3b à E3d — comparer les notes hors registre

Base 32240e6, Python 3.12.16, PyTorch 2.15.0+cpu, un fil. Commandes dans
le README, hypothèses dans RESEARCH.md, mesures par graine dans
reports/e3{b,c,d}.json. Entraînement E3a repris de zéro pour chaque
variante et graine, 500 pas de 128 exemples sur 500/1250 Hz. Évaluation
sans mise à jour. Pour chaque condition, 8 départs réservés × 16 paires
sonores × 2 axes × 2 ordres = 512 prédictions appariées, avec les mêmes
tirages de phase, amplitude et bruit entre conditions. Ces observations
ne sont pas indépendantes. Les moyennes donnent le même poids aux
conditions puis aux graines. Les 60 codes visuels restent distincts et
le contrôle aux fréquences apprises atteint 100 % partout. Le champ
order mesure l'ordre strict du descripteur avant inversion, avec le
centre spectral comme diagnostic auxiliaire pour le spectre brut.

### E3b — graines 265 à 269

Huit conditions par graine. Exactitude de destination en %, moyenne ±
écart type entre graines, secondes CPU moyennes de la boucle d'entraînement.

| Entrée | Paramètres actifs | Exactitude | CPU |
|---|---:|---:|---:|
| Spectres ordonnés | 1 416 | 50,90 ± 6,96 | 0,604 |
| Centres spectraux | 1 288 | 71,80 ± 6,33 | 0,626 |
| Centres recentrés | 1 288 | 89,47 ± 2,40 | 0,618 |

Le recentrage gagne sur chaque graine. Pour 1750/1875 Hz à faible bruit,
le score passe de 53,01 à 99,34 %. Le seuil de robustesse échoue.
À 125/250 Hz sous bruit fort, l'ordre spectral est correct dans 65,16 %
des paires et la destination dans 64,96 % des cas après recentrage.
Le calcul fournit explicitement l'écart, ce qui retire la composante
commune aux notes. Le modèle apprend à exploiter cette information.

### E3c — graines 270 à 274

À bruit fort sur les quatre paires espacées, le pic centré atteint
100 % contre 77,81 % pour les centres recentrés. Gain supérieur à
10 points sur chaque graine. Temps CPU respectifs 0,616 et 0,627 s,
1 288 paramètres chacun. Les notes espacées tombent exactement sur
les fréquences de la grille. Sur 225/275 et 1725/1775 Hz, les deux
indices de pic sont toujours égaux. Résultat de 50 % aux deux niveaux
de bruit contre 63,44 et 51,23 % pour les centres. Les deux hypothèses
sont satisfaites dans ce cadre.

### E3d — graines 275 à 279

| Pic centré | Proches, bruit faible | Proches, bruit fort | Espacées, bruit fort | CPU |
|---|---:|---:|---:|---:|
| 64 points | 50 % | 50 % | 98,44 % | 0,625 s |
| 512 points | 90,51 % | 88,61 % | 98,43 % | 0,900 s |

Le complément par zéros affine la grille de calcul sans ajouter
d'observations. Les deux variantes utilisent 1 288 paramètres. Le
temps de boucle augmente de 44 % et l'évaluation passe de 12,8 à
23,7 ms. Les égalités du pic fin sur les paires proches passent à
0 % à faible bruit et 0,078 % à fort bruit. Les deux critères par
graine échouent à la graine 276 (71,97 % sur les proches à faible
bruit et 92,68 % sur les espacées à fort bruit). Sur ses paires proches, l'ordre extrait est correct à 100 %. Distinguer les pics
ne garantit donc pas la bonne destination.

### Reprise

92 tests locaux réussis. E3b et E3c reproduits hors chronométrage. E3e : isoler le rôle de l'amplitude de
l'écart dans le routage. Comparer à un écart de magnitude fixe avec
signe extrait du pic, conserver zéro en cas d'égalité, et mesurer les
erreurs malgré un ordre correct. Vérifier ensuite des intervalles
aléatoires hors grille et des timbres complexes sur données réservées.
Ces essais réutilisent des fréquences synthétiques et un monde simple.
Aucune validation sur parole ou sons naturels.

## E3e à E3g — isoler lecture audio et choix du déplacement

Base 584aa0c. Python 3.12.16, PyTorch 2.15.0+cpu, un fil. Commandes
dans le README, hypothèses dans RESEARCH.md, mesures par graine dans
reports/e3ef.json et reports/e3g.json. Chaque graine reprend E3d fin
depuis zéro (500 pas, 1 288 paramètres actifs). Les variantes partagent
ensuite les mêmes poids gelés et les mêmes signaux. Par condition et
graine, 128 paires × deux ordres × deux axes. Les 512 décisions sont
appariées. Moyennes équilibrées, dispersion indiquée en écart type
entre les cinq graines. Sur les 15 entraînements, les 60 codes visuels
restent distincts et les fréquences apprises donnent 100 %.

### E3e — graines 275 à 279

Les 60 exactitudes de référence E3d sont reproduites. La transformation
fixe remplace chaque demi-écart centré par trois fois son signe, avec
zéro en cas d'égalité. Elle fournit l'échelle de l'entraînement. Le sens
vient des pics observés. Seul le contrôle oracle utilise le sens attendu.

| Destination correcte (%) | Écart mesuré | Écart fixe |
|---|---:|---:|
| Proches, bruit 0,1 | 90,51 ± 10,92 | 100 ± 0 |
| Proches, bruit 0,4 | 88,61 ± 11,88 | 99,96 ± 0,09 |
| Espacées, bruit 0,4 | 98,43 ± 3,22 | 100 ± 0 |

La graine 276 passe de 71,97 à 100 % sur les proches à bruit faible.
Dans ce groupe, toutes graines confondues, le poids maximal moyen des
deux voies sonores passe de 0,552 à 0,937. L'entrée linéaire sans biais
suivie de softmax tend vers deux poids égaux quand l'écart tend vers
zéro. L'intervention suffit à corriger toutes les erreurs observées
avec ordre strict correct. Les trois critères sont atteints. Attention,
la magnitude fixe amplifie aussi un ordre erroné.

### E3f — graines 280 à 284

| Destination correcte (%) | Écart mesuré | Écart fixe |
|---|---:|---:|
| Sons purs, bruit 0,1 | 97,54 ± 2,30 | 100 ± 0 |
| Sons purs, bruit 0,4 | 97,19 ± 2,35 | 99,69 ± 0,33 |
| Harmonique 2, bruit 0,1 | 75,31 ± 4,29 | 75,94 ± 3,88 |
| Harmonique 2, bruit 0,4 | 76,09 ± 2,76 | 76,72 ± 2,51 |

Les deux hypothèses sont satisfaites. Zéro erreur de destination avec
ordre strict correct pour l'écart fixe. Le contrôle oracle atteint
100 % en E3e et E3f. Le pic dominant peut correspondre à un multiple
de la fondamentale. À bruit faible avec harmonique 2, seulement 75,94 %
des paires restent dans l'ordre et aucune égalité n'est observée.

### E3g — graines 285 à 289

Les deux lecteurs utilisent la magnitude fixe. Si un pic autour de la
moitié de la fréquence dominante atteint 40 % de son amplitude, la
variante corrigée retient ce pic inférieur. Ce seuil dépend du simulateur.

| Son et bruit | Pic dominant (%) | Correction (%) |
|---|---:|---:|
| Pur, 0,1 | 100 ± 0 | 100 ± 0 |
| Pur, 0,4 | 99,92 ± 0,17 | 98,83 ± 1,03 |
| Harmonique 2, 0,1 | 75,94 ± 3,00 | 99,77 ± 0,21 |
| Harmonique 2, 0,4 | 75,94 ± 3,29 | 97,66 ± 0,73 |
| Harmonique 3, 0,1 | 76,09 ± 2,95 | 76,09 ± 2,95 |
| Harmonique 3, 0,4 | 76,80 ± 2,27 | 75,70 ± 2,32 |

Le gain sur la deuxième harmonique dépasse dix points sur chaque
graine à bruit faible. L'erreur absolue moyenne de fréquence passe de
465,7 à 5,7 Hz. Le critère de préservation des sons purs échoue à
bruit fort sur la graine 289 (−2,34 points). Aucune amélioration sur
la troisième harmonique. Pour ce contrôle, la note basse est tirée entre
300 et 1100 Hz au lieu de 300 et 1400 Hz, afin de rester sous Nyquist.
Comparer les deux lecteurs dans chaque ligne, le registre change entre
types d'harmoniques.

### Coût et reprise

Secondes CPU moyennes par graine, boucle d'entraînement puis évaluation
complète des variantes et diagnostics réunis. E3e 0,841 et 0,048,
E3f 0,913 et 0,019, E3g 0,939 et 0,023. Les nombres de conditions
diffèrent. 97 tests locaux réussis. E3e/f reproduits hors temps.

E3h : comparer à une estimation de période par autocorrélation normalisée
sur un registre commun, avec harmoniques 2 et 3 simultanées, sons purs
et bruit. Mesurer les erreurs d'octave et le coût par note. Conserver
le cas de faible amplitude et réserver des timbres indépendants. La
règle de signe convient ici car la distance à parcourir est constante.
Tester séparément un monde où la taille de l'intervalle porte une
information utile avant toute adoption générale. Aucune mesure sur
enregistrement naturel.

## E3h à E3j — plusieurs harmoniques et fondamentale absente

Base bee9ec2, Python 3.12.16, PyTorch 2.15.0+cpu, un fil. Commandes
dans le README, hypothèses dans RESEARCH.md, mesures par graine dans
reports/e3h.json, e3i.json et e3j.json. Reprise de l'entraînement E3d
fin pour chaque graine (500 pas, 1 288 paramètres actifs). Tous les
lecteurs d'une graine utilisent les mêmes poids gelés et le signe E3e.
Les 60 codes visuels restent distincts. La lecture sonore est programmée.

### Protocole commun

128 paires par graine et condition, jouées dans les deux sens sur
deux axes, soit 512 prédictions appariées. Sons de 64 échantillons
à 8 kHz, note basse uniforme entre 300 et 1100 Hz, écart uniforme
entre 20 et 180 Hz. Phases, fréquences, amplitudes et bruit appariés
entre timbres. H2 et H3 désignent les composantes à deux et trois
fois la fréquence fondamentale. Leur amplitude relative est tirée
indépendamment entre 0 et 2, puis le vecteur de coefficients est
normalisé. Bruit gaussien d'écart type 0,1 ou 0,4. Moyennes équilibrées,
écarts types entre cinq graines. Comparer les méthodes au sein d'une
expérience, les graines changent entre expériences.

### E3h — graines 290 à 294

Avec fondamentale, H2 et H3 à faible bruit, l'autocorrélation obtient
84,22 ± 2,02 % de destinations correctes contre 78,59 ± 2,73 % pour
E3g et 68,59 ± 3,64 % pour le pic seul. Le gain de dix points par
graine échoue. Sur sons purs bruités, 87,97 % contre 98,91 % pour E3g.
Le sous-groupe avec au moins une amplitude inférieure à 0,75 tombe à
81,20 % pour l'autocorrélation. Sur toutes les notes pures bruitées,
9,53 % des estimations sont à une octave près du type double ou moitié
(tolérance de 0,1 octave), contre 0,47 % pour E3g. La période estimée
peut être un multiple de la période réelle.

### E3i — graines 295 à 299

Le lecteur compact évalue trois candidats sur une FFT de 256 points.
Il choisit le pic proche du candidat dont les multiples cumulent la
plus forte puissance au-dessus du seuil. Version complète à 512 points.

| H2 et H3 avec fondamentale | Bruit 0,1 | Bruit 0,4 | CPU par note |
|---|---:|---:|---:|
| E3g | 76,88 ± 3,06 % | 75,08 ± 3,83 % | 2,09 µs |
| Autocorrélation | 83,28 ± 3,97 % | 78,28 ± 3,10 % | 1,24 µs |
| Compact | 98,59 ± 0,71 % | 93,52 ± 2,60 % | 1,59 µs |
| Complet | 99,84 ± 0,35 % | 95,63 ± 2,43 % | 2,56 µs |

Le gain minimal du compact à faible bruit est de 18,75 points face à
E3g. Sur sons purs, pertes moyennes de 0,78 et 0,94 point. Les critères
sont atteints sur ces essais. Sans fondamentale, le compact tombe à
75,31 % à faible bruit, avec 49,30 % d'erreurs d'octave. Le test
unitaire à 500 Hz avec H2 dominante donne 468,75 Hz en compact et
484,375 Hz en complet. Le maximum proche de la fondamentale peut se
décaler malgré une bonne lecture du sens.

### E3j — graines 300 à 304

Estimer la fréquence directement par division du pic dominant en
vérifiant la présence de maxima locaux compatibles. Les deux harmoniques
peuvent soutenir un candidat même si la fondamentale est absente.
Le test à 500 Hz donne désormais 500 Hz.

| Destination correcte | Compact E3i | Division E3j |
|---|---:|---:|
| Fondamentale + H2 + H3, bruit 0,1 | 98,63 ± 0,98 % | 100 ± 0 % |
| Fondamentale + H2 + H3, bruit 0,4 | 93,98 ± 1,76 % | 98,01 ± 0,81 % |
| H2 + H3 seules, bruit 0,1 | 74,26 ± 2,65 % | 71,72 ± 3,38 % |
| H2 + H3 seules, bruit 0,4 | 74,88 ± 3,85 % | 71,56 ± 3,52 % |
| Sons purs, bruit 0,4 | 98,24 ± 1,24 % | 96,37 ± 0,85 % |

Avec fondamentale et deux harmoniques à faible bruit, l'erreur absolue
moyenne passe de 12,91 à 4,42 Hz. Sans fondamentale, elle passe de
1 165,15 à 456,43 Hz mais la prédiction du déplacement se dégrade.
Le critère de fréquence est atteint, le gain de dix points échoue.
Diagnostic exploratoire sur les 640 paires sans fondamentale à bruit
faible : parmi les 181 paires dont la première estimation est supérieure
ou égale à la seconde, 155 ont exactement une estimation à 5 % près de
la fréquence attendue et 26 n'en ont aucune. Ce décompte se reproduit
avec inferred sur notes(seed, (0, 2, 3), 0.1) en comptant les rapports
estimation/fréquence dans [0,95, 1,05] pour chaque paire.

### Ressources et suite

Temps CPU moyens en secondes par graine (entraînement puis évaluation
incluant les répétitions de chronométrage) : E3h 0,961 et 0,342,
E3i 0,856 et 0,559, E3j 0,857 et 0,449. Temps des lecteurs seuls
sur lots de 256 notes, après un appel initial, médiane de cinq séries
de cinq appels divisée par le nombre de notes, puis moyenne sur toutes
les conditions et graines. En E3j, 1,87 µs par note contre 1,64 pour
le compact et 2,61 pour le complet. Les mesures dépendent du processeur
et de la taille de lot. Aucune mesure de consommation électrique.

102 tests locaux réussis. E3h, E3i et E3j reproduits hors chronométrage. E3k : tester une décision commune aux deux
notes en conservant plusieurs hypothèses de hauteur. Contrôler le risque
d'exploiter l'écart borné en évaluant aussi des sauts de plus d'une
octave et des changements de timbre entre notes. Conserver un jeu final
indépendant. Aucune validation sur parole ou musique enregistrée.

## E3k à E3n — décision commune et retrait du pic dominant

Base 6e3c5c8, Python 3.12.16, PyTorch 2.15.0+cpu, un fil. Hypothèses et
critères dans RESEARCH.md, commandes dans le README, résultats par graine
dans reports/e3k.json à reports/e3n.json. Chaque graine reprend E3d fin
(500 pas, 1 288 paramètres actifs). Lecteurs programmés, poids gelés et
routage E3e fixe. Les 60 codes visuels restent distincts. Inversion des
notes vérifiée directement pour chaque lecteur et chaque lot.

128 paires par condition et graine, deux axes et deux ordres, donc
512 décisions appariées. Moyennes équilibrées sur cinq graines, dispersion
en écart type entre graines. Les tableaux rapportent les destinations
correctes en %. Le champ both exige deux fréquences à 5 % près de leur
cible. Bruit gaussien d'écart type 0,1 ou 0,4. H2, H3 et H4 désignent
les multiples 2, 3 et 4 de la fréquence de base. Comparer les variantes
sur les mêmes graines à l'intérieur de chaque expérience.

### E3k — graines 305 à 309

Pour chaque paire, les trois diviseurs possibles du pic dominant de
chaque note forment neuf couples. Le contrôle indépendant pénalise les
divisions. La proximité favorise les intervalles courts. L'accord de
timbre favorise des composantes présentes aux mêmes rangs. Ces règles
sont explicites. Le lecteur ne voit ni la cible ni le type de paire.

| Faible bruit | E3j | Indépendant | Proximité | Accord de timbre |
|---|---:|---:|---:|---:|
| Petits écarts, H2+H3 seules | 70,47 | 70,47 | 88,36 | 79,53 |
| Grands sauts, H2+H3 seules | 87,58 | 87,58 | 81,25 | 100 |
| Petits écarts, changement de timbre | 79,77 | 79,77 | 94,61 | 77,73 |

L'accord de timbre gagne 9,06 points sur la première ligne mais la
restitution des deux hauteurs reste à 37,34 %. Pour les grands sauts
sans fondamentale, elle reste à 35,62 % malgré les 100 % de destinations
correctes. Le critère de préservation échoue avec changement de timbre
sur petits écarts (−2,11 points en moyenne sur les bruits). La proximité
améliore la restitution des deux hauteurs à 79,22 % sur la première ligne
mais pénalise les sauts dépassant une octave.

### E3l — graines 310 à 314

Après interpolation du pic dominant, ajuster puis retirer une sinusoïde
par projection sur deux vecteurs orthonormés. Chercher dans le résidu
les multiples qui départagent les diviseurs. La variante sans retrait
utilise la même interpolation et les mêmes bandes sur le son initial.

| H2+H3 seules | E3j | Proximité | Sans retrait | Retrait |
|---|---:|---:|---:|---:|
| Petit écart, bruit 0,1 | 70,31 | 88,20 | 95,31 | 97,03 ± 0,65 |
| Petit écart, bruit 0,4 | 71,41 | 89,45 | 90,94 | 91,88 ± 1,88 |
| Grand saut, bruit 0,1 | 86,56 | 81,25 | 99,69 | 99,06 ± 0,65 |
| Grand saut, bruit 0,4 | 88,13 | 82,34 | 97,34 | 97,19 ± 0,89 |

Sur la première ligne, both passe de 34,69 à 94,84 % face à E3j.
Les critères passent, y compris en changement de timbre. L'ablation
montre que le retrait apporte seulement 1,72 point de destination
supplémentaire sur cette ligne. Temps par note de 1,85 µs sans retrait,
3,33 avec retrait, 1,91 pour E3j. Le seuil initial est conservé pour
reproduire l'échec suivant.

### E3m — graines 315 à 319

À bruit faible, le retrait donne 97,81 % avec H2+H3 seules, 97,34 %
si elles sont désaccordées, 72,50 % en ajoutant H4. Sur sons purs,
il chute à 67,19 ± 5,52 % contre 99,45 % pour E3j. Sans retrait, la
destination atteint 81,56 % mais both vaut zéro. À bruit fort, H2+H3
seules donnent 89,84 %, sous le seuil de 90 %. Seule la baisse prévue
avec H4 et le critère H2+H3 au bruit faible sont confirmés.

### E3n — graines 320 à 324

Le seuil initial de 12 fois l'énergie moyenne par échantillon ne vaut
que 0,1875 fois l'énergie totale. Avec la FFT non normalisée, il accepte
trop de fluctuations. Remplacer ce seuil par six fois l'énergie totale
du résidu, puis ajouter un quatrième candidat et un quatrième multiple.
Ce facteur est une hypothèse de travail, sans calibration probabiliste.

| Signal et bruit | E3j | Retrait initial | Corrigé, 3 | Corrigé, 4 |
|---|---:|---:|---:|---:|
| Pur, 0,1 | 98,98 | 67,97 | 98,59 ± 1,50 | 96,72 |
| Pur, 0,4 | 95,78 | 64,84 | 98,75 ± 1,62 | 98,59 |
| H2+H3, 0,1 | 72,58 | 97,97 | 93,91 ± 0,86 | 93,91 |
| H2+H3, 0,4 | 72,89 | 88,91 | 76,41 ± 2,43 | 76,25 |
| H2+H3+H4, 0,1 | 65,47 | 73,28 | 69,06 | 87,19 ± 1,80 |
| H2+H3+H4, 0,4 | 67,19 | 71,88 | 65,31 | 77,03 ± 4,61 |

Les trois critères à faible bruit sont atteints. Sous bruit fort sans
fondamentale avec H2+H3, both tombe de 80,16 à 50,62 % après correction.
Un seuil fixe ne résout pas le compromis sur tous les sons.

### Ressources et suite

Secondes CPU moyennes par graine, entraînement puis évaluation incluant
les chronométrages répétés : E3k 0,924 et 0,906, E3l 0,911 et 0,860,
E3m 0,863 et 0,414, E3n 0,891 et 0,702. Méthode de mesure E3h par lots
de 256 notes. E3n coûte 3,22 µs par note avec trois candidats et 3,34
avec quatre, contre 1,95 pour E3j. Ces temps varient selon la machine.

108 tests locaux réussis. E3j à E3n reproduits hors chronométrage. E3o : comparer une estimation du bruit hors
des pics et une deuxième fenêtre temporelle uniquement en cas
d'ambiguïté. Mesurer coût, couverture et erreurs sur sons purs, mélanges
et changements de timbre, avec un budget fixe d'échantillons comme
contrôle. Tester ensuite une distance de déplacement variable. Garder
un monde indépendant et des enregistrements naturels pour validation.

## E3o à E3q — durée d'écoute et distance variable

Base 9ffae31. Python 3.12.16, PyTorch 2.15.0+cpu, un fil. Commandes dans
le README, hypothèses dans RESEARCH.md, mesures par graine dans
reports/e3o.json, e3p.json et e3q.json. Pour chaque graine, 500 pas
d'entraînement E3d fin puis poids gelés. Les 60 codes visuels restent
distincts. Les comparaisons sont appariées dans chaque expérience.
Moyennes équilibrées sur les conditions puis les cinq graines, avec
écart type entre graines. Bruit gaussien d'écart type 0,1 ou 0,4.
H2 et H3 désignent les composantes à deux et trois fois la fréquence
nominale. Aucun enregistrement naturel.

### E3o — graines 325 à 329

Huit conditions par graine, 128 paires par condition, deux ordres et
deux axes. Le lecteur E3n utilise quatre candidats et l'énergie totale
du résidu. Les autres variantes estiment le bruit par la médiane des
puissances résiduelles hors extrémités, divisée par ln(2). Les pics
intérieurs restent dans le calcul, la médiane limite leur influence.
La sélection privilégie une composante près du seuil ou une faible
marge relative entre les deux meilleurs scores, pour au moins une note.

| Politique | Échantillons distincts par note | Destination (%) | Deux hauteurs à 5 % (%) | CPU par note |
|---|---:|---:|---:|---:|
| E3n | 64 | 88,65 ± 2,08 | 76,21 | 3,32 µs |
| Fixe | 64 | 90,55 ± 1,50 | 79,53 | 4,97 µs |
| Fixe | 80 | 91,64 ± 1,34 | 82,13 | 5,11 µs |
| Fixe | 128 | 92,83 ± 1,53 | 85,43 | 5,51 µs |
| Aléatoire | 80 | 91,17 ± 1,39 | 81,05 | 7,42 µs |
| Sélective | 80 | 91,68 ± 1,44 | 82,71 | 7,57 µs |

Les deux sélections réexaminent 32 paires sur 128. Les 64 premières
valeurs sont recalculées pour ces paires, soit 96 échantillons traités
en moyenne par note pour 80 distincts. La sélection couvre 40,70 % des
erreurs initiales contre 25,41 % au hasard (erreurs ciblées divisées
par toutes les erreurs à 64). Le gain de 0,51 point sur le hasard
échoue au critère d'un point. L'écart de 0,04 point face à 80 fixes
ne justifie pas le surcoût. Le CPU dépasse même 128 fixes. Mesure des
lecteurs seuls, médiane de cinq séries de trois appels après échauffement
sur 256 notes, puis moyenne sur les lots. Les lots sont homogènes et le
classement exige le lot entier. Aucune mesure de latence en direct ni
d'énergie électrique. Retenir 80 fixes pour la comparaison suivante.

### E3p — graines 330 à 334

Le son indique le sens et l'écart absolu distingue un pas (200 Hz)
de deux (400 Hz) avec un seuil imposé de 300 Hz. Le mot donne l'axe.
Le modèle a appris des transitions à un pas uniquement. On réapplique
le même opérateur au code prédit ou au code le plus proche dans la
galerie des 60 images. Cette projection suppose une galerie complète
disponible, sans accès à la destination correcte. Les départs réservés
permettant deux pas dans la direction testée donnent 368 à 416 exemples
par condition et graine. Le nombre de pas est équilibré. Les directions
peuvent dépendre de la position par exclusion des bords.

| Sons purs, bruit 0,1 | Un seul appel | Répétition latente | Avec projection |
|---|---:|---:|---:|
| Un pas demandé | 95,45 % | 88,35 ± 0,99 % | 88,35 ± 0,99 % |
| Deux pas demandés | 0 % | 92,80 ± 4,59 % | 94,91 ± 0,42 % |

Le seuil de 90 % sur deux pas est franchi, mais la perte sur un pas
dépasse deux points. Avec sens et distance exacts, la répétition latente
atteint 97,69 % sur deux pas et la projection 100 %. Le gain de 2,31
points vient d'une seule graine. Le modèle ne choisit pas de plan et
n'apprend pas la convention de distance. Sans fondamentale, au bruit
fort, la projection donne 59,46 % sur un pas et 80,34 % sur deux.

### E3q — graines 335 à 339

Même observation fixe et même projection, en faisant varier le facteur
du seuil spectral. Le seuil de distance reste à 300 Hz.

| Destination (%) | Facteur 6 | Facteur 10 |
|---|---:|---:|
| Sons purs, bruit 0,1, un pas | 88,92 ± 0,54 | 98,52 ± 0,28 |
| Sons purs, bruit 0,1, deux pas | 95,11 ± 1,54 | 99,81 ± 0,11 |
| H2 et H3 seules, bruit 0,4, un pas | 59,19 ± 2,54 | 43,75 ± 3,22 |
| H2 et H3 seules, bruit 0,4, deux pas | 81,22 ± 0,91 | 75,79 ± 1,52 |

Les deux critères sur sons purs passent. Le critère de préservation
échoue avec une perte moyenne de 10,44 points. Sur un pas sans
fondamentale au bruit fort, la distance seule est correcte à 50,30 %
avec le facteur 10. Aucun remplacement général du seuil. Sur ces cinq
graines la projection et la répétition latente donnent les mêmes scores.

### Ressources et suite

1 288 paramètres actifs. Secondes CPU moyennes par graine, entraînement
puis évaluation complète : E3o 0,875 et 1,255 avec chronométrages répétés,
E3p 0,884 et 0,062, E3q 0,920 et 0,117. Les durées dépendent du matériel.

112 tests locaux réussis. E3n à E3q reproduits hors chronométrage. E3r : comparer un lecteur qui conserve
plusieurs écarts plausibles à la décision dure sur une seule paire de
hauteurs. Contrôler séparément le sens, la distance et la destination,
inclure des intervalles proches du seuil et des commandes successives
sur deux axes. Pour l'écoute sélective, tester la réutilisation des
calculs du préfixe et des lots mixtes avant toute conclusion de coût.
Réserver un autre monde pour validation.

## E3r et E4a–b — des séquences imposées au choix d'un trajet

Base 9baa9cb. Python 3.12.16, PyTorch 2.15.0+cpu, un fil. Hypothèses
dans RESEARCH.md, commandes dans le README et rapports par graine dans
reports/e3r.json, e4a.json et e4b.json. Quinze entraînements E3d fin
de 500 pas, 1 288 paramètres actifs, puis poids gelés. Les 60 codes
visuels restent distincts. Moyennes équilibrées et écarts types entre
cinq graines par expérience. Bruit gaussien d'écart type 0,1 ou 0,4.
Le lecteur acoustique, le seuil de distance et la recherche sont
programmés. Les sons sont synthétiques.

### E3r — graines 340 à 344

256 séquences par graine, réutilisées sur huit conditions. Départ
réservé, quatre commandes alternant les axes, un ou deux pas par
commande. Projection après chaque pas sur le code le plus proche
parmi les 60 images. Aucune position réelle intermédiaire fournie.
Avec commandes exactes, la projection donne 96,72 ± 7,34 % de cases
finales correctes, contre 91,64 ± 13,01 % sans projection.

Le vote pondère seize écarts issus des quatre diviseurs de chaque
pic. Le vote borné favorise explicitement la plage 150–450 Hz. Tous
les écarts réels (200/400 et 290/310 Hz) sont dans cette plage. H2+H3
désigne deux harmoniques sans la fondamentale.

| Case finale correcte | Sons purs | H2+H3 |
|---|---:|---:|
| Seuil 6 | 70,88 ± 6,15 % | 52,62 ± 3,78 % |
| Seuil 10 | 91,60 ± 6,89 % | 43,81 ± 2,37 % |
| Vote simple | 91,46 ± 6,87 % | 43,63 ± 2,58 % |
| Vote borné | 91,88 ± 6,93 % | 55,64 ± 1,70 % |

Le vote borné préserve les sons purs. Le gain de 3,02 points sur H2+H3
échoue au critère de cinq points. Sur ces sons, le sens est correct
dans 87,50 % des commandes, la distance dans 90,24 % et les deux
dans 84,31 %. Les cases correctes après chaque commande passent de
83,50 à 70,78 puis 62,68 et 55,64 %. Les quatre positions sont toutes
correctes dans 53,91 % des séquences. Les bords bloquants et les erreurs
qui se compensent permettent une bonne arrivée malgré une commande
mal comprise. Le score final H2+H3 aux écarts 200/400 passe de 77,11 %
à faible bruit à 32,03 % à bruit fort.

### E4a — graines 345 à 349

Chaque bouton associe un axe catégoriel à une paire de sons. Chaque
jeu comporte huit boutons mélangés, utilisables plusieurs fois. Les
écarts sont 200 et 400 Hz. Les images initiale et cible sont repérées
par leurs indices dans la galerie. Le prédicteur calcule les 480
transitions possibles et les projette dans cette galerie. Le parcours
en largeur (BFS) cherche un nombre minimal de commandes dans ce graphe.
Le glouton choisit le voisin le plus proche du but en distance latente
et abandonne en cas de boucle. Le simulateur exécute ensuite le plan
sans corriger les choix et mesure le minimum réel indépendamment.

56 couples ordonnés de départ et de but entre les huit cases réservées,
huit jeux de boutons par graine. Les 2 240 trajets par condition
partagent donc seulement 40 jeux et cinq modèles. La recherche peut
traverser des positions vues à l'entraînement. Les échecs incluent
l'absence de chemin. Une commande de deux pas coûte autant qu'une
commande d'un pas.

| Indices sonores | Succès glouton | Succès BFS | Succès BFS optimal |
|---|---:|---:|---:|
| Décodage exact fourni | 56,43 % | 100 % | 100 % |
| Purs, bruit 0,1 | 55,89 % | 99,06 ± 2,10 % | 98,35 ± 2,30 % |
| Purs, bruit 0,4 | 56,43 % | 100 % | 100 % |
| H2+H3, bruit 0,1 | 46,43 % | 85,22 ± 12,88 % | 74,15 ± 14,34 % |
| H2+H3, bruit 0,4 | 32,01 % | 63,79 ± 13,93 % | 44,96 ± 9,21 % |

Les deux critères sur tons purs passent. Le seuil de 70 % de succès
optimal sur H2+H3 à bruit fort échoue. Dans ce cas 76,96 % des arcs
sont corrects et aucun chemin prédit n'existe dans 2,10 % des cas.
Sur les sons purs, 318 boutons sur 320 sont bien lus au bruit faible
et 320 au bruit fort. Ce petit écart ne démontre aucun bénéfice du bruit.

### E4b — graines 350 à 354

La variante collective maximise la somme des logarithmes des votes
sur les 24 permutations possibles par axe. Elle suppose les quatre
mouvements distincts disponibles sur chaque axe. Le contrôle négatif
remplace un déplacement de deux pas par un doublon d'un pas sur
chaque axe, en conservant toutes les cibles accessibles.

| Jeu et sons | Succès séparé | Succès collectif | Optimal séparé | Optimal collectif |
|---|---:|---:|---:|---:|
| Complet, purs, 0,1 | 99,06 % | 100 % | 98,53 % | 100 % |
| Complet, H2+H3, 0,1 | 92,99 % | 98,57 % | 81,56 % | 98,57 % |
| Complet, H2+H3, 0,4 | 59,38 % | 71,47 % | 44,87 % | 71,47 % |
| Doublons, purs, 0,1 | 99,55 % | 47,05 % | 99,02 % | 47,05 % |
| Doublons, H2+H3, 0,4 | 49,38 % | 35,89 % | 42,37 % | 35,89 % |

Sur jeu complet et H2+H3 à bruit fort, le succès optimal passe de
44,87 ± 8,56 % à 71,47 ± 6,77 %. Les critères passent, y compris
la perte anticipée sur doublons. Conserver la contrainte uniquement
si la composition du jeu est connue. Les rapports donnent des moyennes
sur huit jeux par graine. correct_buttons est un nombre moyen sur huit.

### Ressources et suite

Secondes CPU moyennes par graine, entraînement puis évaluation complète :
E3r 0,909 et 0,560, E4a 0,863 et 0,111, E4b 0,894 et 0,397.
En E4a, sons purs peu bruités, environ 1,55 ms pour décoder et bâtir
un graphe hors génération de sons et 11 µs par recherche BFS hors
exécution et évaluation. Ces coûts dépendent de la machine et de la
taille de grille.

117 tests locaux réussis. E3r et E4a–b reproduits hors chronométrage.
E4c : tester une correction après observation de la case atteinte
quand un bouton contredit la prédiction, sans supposer de catalogue
complet. Comparer à une simple nouvelle recherche sans correction,
avec même plafond de commandes, compter détours et échecs. Réserver
des agencements avec obstacles pour une validation indépendante.

## E4c et E4d — retour d'observation et correction des boutons

Base cdfeb7c. Python 3.12.16, PyTorch 2.15.0+cpu, un fil. Commandes
dans le README, critères dans RESEARCH.md, rapports par graine dans
reports/e4c.json et e4d.json. Chaque graine reprend E3d fin (500 pas,
1 288 paramètres actifs), puis les poids restent gelés. Les 60 codes
visuels sont distincts. Le vote individuel E3r décode chaque bouton.

Pour chaque condition, 56 couples de cases réservées × 8 jeux mélangés
× 5 graines donnent 2 240 trajets appariés. Les trajets partagent
40 jeux et cinq modèles. La dispersion est l'écart type entre graines.
Les doublons remplacent un bouton de deux pas par un bouton d'un pas
par axe. Les buts restent accessibles. Sons purs à bruit 0,1 ou H2+H3
sans fondamentale à bruit 0,4. Ces conditions font varier deux facteurs
à la fois. Comparer les méthodes sur une même condition.

La case exacte est fournie après chaque commande. La recherche est
relancée depuis cette case. Une commande vaut une unité, même pour deux
pas. Plafond de 12 unités, mémoire réinitialisée par trajet. Le graphe
réel sert uniquement à exécuter le bouton et à calculer le minimum de
référence. L'axe est connu. Les règles de correction sont programmées.

### E4c — graines 355 à 359

La mémoire locale remplace une transition à la case observée. Le
transfert élimine en plus les mouvements incompatibles pour ce bouton
parmi quatre colonnes prédites sur son axe. Si une seule colonne reste,
elle est appliquée à toute la grille, en respectant les observations.
Un effet ambigu au bord peut ainsi attendre une observation ultérieure.

| H2+H3 | Méthode | Succès | Optimal | Sans chemin | Plafond |
|---|---|---:|---:|---:|---:|
| Complet | Recalcul | 74,06 ± 12,95 % | 50,49 % | 2,10 % | 23,84 % |
| Complet | Locale | 86,70 ± 7,97 % | 50,49 % | 2,10 % | 11,21 % |
| Complet | Transfert | 94,02 ± 5,35 % | 51,83 % | 3,17 % | 2,81 % |
| Doublons | Recalcul | 70,27 ± 17,96 % | 55,22 % | 3,21 % | 26,52 % |
| Doublons | Locale | 79,11 ± 15,25 % | 55,22 % | 3,21 % | 17,68 % |
| Doublons | Transfert | 92,19 ± 8,22 % | 56,21 % | 3,62 % | 4,20 % |

Les critères sont atteints. Sur sons purs le transfert atteint 100 %
dans les deux jeux. Sur H2+H3, il réduit les arrêts au plafond mais
laisse davantage d'impasses prédites. Les succès coûtent en moyenne
1,06 et 1,01 commande supplémentaire par rapport au minimum réel.

### E4d — graines 360 à 364

En cas d'impasse seulement, essayer au hasard un bouton encore inconnu
sur la case ou rechercher un chemin dans l'union des effets compatibles.
Ce chemin optimiste peut combiner des hypothèses contradictoires. Seule
sa première commande est jouée avant révision. Le plafond reste inchangé.

| H2+H3 | Méthode | Succès | Optimal | Recours totaux | Détour moyen |
|---|---|---:|---:|---:|---:|
| Complet | Transfert | 92,63 ± 6,51 % | 39,60 % | 0 | 1,44 |
| Complet | Hasard | 96,83 ± 3,44 % | 40,00 % | 459 | 1,57 |
| Complet | Exploration | 97,59 ± 3,09 % | 39,87 % | 311 | 1,60 |
| Doublons | Transfert | 86,70 ± 7,35 % | 41,88 % | 0 | 1,27 |
| Doublons | Hasard | 94,64 ± 3,86 % | 42,77 % | 938 | 1,51 |
| Doublons | Exploration | 96,34 ± 2,93 % | 44,02 % | 544 | 1,47 |

Optimal est la part de tous les trajets réussis au coût minimal.
Détour moyen = somme des commandes excédentaires sur les seuls succès
divisée par leur nombre. Les recours comptent les commandes exploratoires,
parfois plusieurs par trajet. Les échecs de l'exploration atteignent tous
le plafond. Les critères passent en moyenne, mais les gains sur le hasard
restent modestes (+0,76 et +1,70 point). Sur sons purs les trois méthodes
réussissent tous les trajets. Le retour exact et la stabilité des boutons
limitent la portée des conclusions.

### Ressources et reprise

Secondes CPU moyennes par graine, entraînement puis évaluation complète :
E4c 0,854 et 0,307, E4d 0,885 et 0,346. Sur H2+H3, la navigation E4d
coûte 73,6 µs par trajet complet contre 52,8 au hasard et 91,8 µs
avec doublons contre 59,8 au hasard, hors construction des graphes.
121 tests locaux réussis. E4c et E4d reproduits hors chronométrage.

E4e : injecter des observations temporairement erronées en gardant
la vraie position côté simulateur. Comparer transfert immédiat, exigence
de confirmations et correction réversible. Mesurer aussi le coût des
échecs et les effets persistants d'une mauvaise observation. Réserver
les obstacles pour un autre monde de validation.

## E4e à E4g — observations erronées en navigation

Base c09a38b, Python 3.12.16, PyTorch 2.15.0+cpu, un fil. Commandes dans
le README, hypothèses dans RESEARCH.md, mesures par graine dans
reports/e4e.json à e4g.json. Entraînement E3d fin de 500 pas par graine,
1 288 paramètres actifs, puis poids gelés. Les 60 codes restent distincts.
Le vote borné E3r décode séparément chaque bouton. Les corrections sont
programmées et oubliées après chaque trajet.

Chaque condition réunit 56 couples réservés × 8 jeux complets × 5 graines
soit 2 240 trajets appariés, partageant seulement 40 jeux et cinq modèles.
Les tableaux portent sur les sons difficiles (H2+H3 sans fondamentale,
bruit 0,4). Les rapports incluent les sons purs à bruit 0,1. Moyennes
équilibrées, dispersion entre graines. Chaque expérience change de
graines. Comparer les variantes au sein de chaque expérience.

Départ exact. Après chaque commande le simulateur rapporte la vraie
position ou une voisine directe. Le navigateur recalcule son itinéraire
depuis le rapport retenu. Arrêt au but estimé, sans chemin ou à 12
commandes. Le succès mesure la position physique à l'arrêt, y compris
au plafond. Un faux arrêt signifie que le but déclaré est incorrect.
Un graphe dégradé contient encore au moins une transition initialement
correcte devenue fausse. Le compteur failed_commands additionne toutes
les commandes des trajets échoués, extra les détours des seuls succès.

### E4e — graines 365 à 369

Une seule observation fausse, juste après la première commande. La
confirmation exige une deuxième observation compatible du même bouton
avant transfert, tout en corrigeant localement dès la première. La
révocation restaure l'état précédent de la mémoire si aucun des quatre
mouvements ne peut expliquer la transition suivante et ignore celle-ci.

| Méthode | Succès | Graphe dégradé | Commandes sur échecs |
|---|---:|---:|---:|
| Immédiate | 80,36 ± 9,46 % | 82,72 % | 3 287 |
| Confirmation | 80,09 ± 10,42 % | 81,07 % | 3 411 |
| Révocation | 82,68 ± 8,40 % | 30,18 % | 2 623 |

La révocation divise par plus de deux la fréquence de dégradation,
mais le gain de 2,32 points manque le seuil de trois. Les trois méthodes
donnent 3,21 % de faux arrêts. Sans erreur de position, l'immédiat
et la révocation atteignent 92,01 %. Sur sons purs avec première erreur,
la confirmation atteint 95,45 % contre 94,51 % pour l'immédiat.

### E4f — graines 370 à 374

Chaque lecture a 15 % de risque de signaler une voisine. Le contrôle
sélectif vérifie toute surprise ou arrivée, par deux lectures de plus.
Décision majoritaire, première lecture retenue si les trois diffèrent.

| Erreurs indépendantes | Succès | Faux arrêts | Lectures par trajet |
|---|---:|---:|---:|
| Immédiate | 82,72 ± 4,67 % | 2,46 % | 4,37 |
| Révocation | 83,17 ± 3,92 % | 2,50 % | 4,42 |
| Systématique | 87,54 ± 4,79 % | 0,58 % | 11,22 |
| Sélective | 87,59 ± 4,81 % | 0,62 % | 7,94 |

Le gain sélectif de 4,87 points face à l'immédiat reste sous les cinq
points prévus. Les deux autres critères passent avec 29,3 % de lectures
en moins face au systématique et un écart de réussite de 0,05 point.
Quand la deuxième lecture répète exactement la première, leur majorité
est imposée. Les deux vérifications retombent à 82,72 % par construction.

### E4g — graines 375 à 379

Après chaque commande, la première lecture a le même risque de 15 %.
À chaque instant suivant, le rapport précédent est conservé avec
probabilité p, sinon une nouvelle lecture indépendante est tirée.
Les observations restent sélectives, aux instants 0,1,2 ou 0,3,6.
L'arrêt anticipé saute la dernière lecture si les deux premières
concordent. Les tirages sont préparés par commande pour toutes les
variantes afin de ne pas décaler les erreurs futures.

| p | Vérification | Succès | Lectures par trajet | Intervalles attendus |
|---|---|---:|---:|---:|
| 0,65 | Consécutive | 89,60 ± 6,47 % | 10,37 | 5,60 |
| 0,65 | Espacée | 91,92 ± 6,54 % | 9,67 | 15,46 |
| 0,65 | Espacée avec arrêt | 91,92 ± 6,54 % | 7,78 | 9,78 |
| 0,90 | Consécutive | 88,48 ± 6,18 % | 10,64 | 5,80 |
| 0,90 | Espacée | 89,60 ± 6,86 % | 10,41 | 16,94 |
| 0,90 | Espacée avec arrêt | 89,60 ± 6,86 % | 7,86 | 9,29 |

Les critères passent en moyenne. Gains de 2,32 et 1,12 point en
espaçant. À p = 0,65, 19,6 % de lectures économisées par arrêt anticipé
face à l'espacement systématiquement mené à terme. Le vote est identique
par construction. L'attente dépasse encore celle des lectures consécutives.
Les lectures comptées correspondent aux demandes du navigateur, sans
mesure de latence physique ni d'économie électrique. Le simulateur
génère toute la série, même si certaines valeurs restent inutilisées.

### Ressources et suite

Secondes CPU moyennes par graine, entraînement puis évaluation complète :
E4e 0,885 et 0,411, E4f 0,958 et 0,560, E4g 0,859 et 0,617.
128 tests locaux réussis. Scores E4e à E4g reproduits hors temps.

E4h : imposer un budget total commun aux mouvements et aux attentes.
Comparer un contrôle limité aux arrivées à la vérification de toutes
les surprises et tester la perte si le point se déplace pendant
l'attente. Réserver les obstacles pour une validation indépendante.

## E4h et E4i — quand attendre coûte un déplacement

Base 54cccb5, Python 3.12.16, PyTorch 2.15.0+cpu, un fil. Commandes
dans le README, hypothèses dans RESEARCH.md, mesures par graine dans
reports/e4h.json et reports/e4i.json. Chaque graine reprend E3d fin
(500 pas, 1 288 paramètres actifs), puis les poids restent gelés. Les
60 codes visuels sont distincts. Vote borné E3r, correction immédiate
E4c et recherche en largeur. La politique de vérification est programmée.

Par condition, 56 couples de cases réservées × 8 jeux complets × 5
graines donnent 2 240 trajets appariés partageant 40 jeux et cinq modèles.
Sons synthétiques H2+H3 sans fondamentale, bruit 0,4. Une commande
coûte une unité quelle que soit sa longueur et inclut une observation.
Chaque intervalle attendu coûte aussi une unité. Première observation
erronée avec probabilité 0,15, persistance du dernier rapport 0,65 par
intervalle. La dérive, lorsqu'elle est activée, déplace le point vers
une voisine avec probabilité 0,1 par intervalle attendu. Elle précède
la lecture et peut rendre un ancien rapport obsolète. Tirages appariés
par numéro de commande. Le succès mesure la position physique à l'arrêt,
y compris au plafond. Un faux arrêt indique un but déclaré à tort.
Moyennes et écarts types entre graines. Comparer les méthodes sur les
mêmes graines dans chaque expérience.

### E4h — graines 380 à 384

Si six unités restent, contrôle par majorité à 0, 3 et 6 intervalles
avec arrêt dès deux lectures concordantes. Le contrôle élargi inclut
les arrivées et les écarts à la prévision.

| Budget | Dérive | Immédiat | Arrivées | Élargi |
|---|---|---:|---:|---:|
| 12 | non | 84,46 % | 84,78 % | 76,43 % |
| 12 | oui | 84,46 % | 71,96 % | 64,82 % |
| 24 | non | 88,17 % | 90,45 % | 87,32 % |
| 24 | oui | 88,17 % | 73,62 % | 70,00 % |

Sans dérive à 12 unités, le contrôle des arrivées gagne 8,35 points
sur le contrôle élargi. Celui-ci consomme 4,51 unités d'attente contre
2,52 et échoue au plafond dans 16,52 % des trajets contre 7,81 %.
Même à 24 unités sans dérive, il reste sous l'immédiat, contrairement
à l'hypothèse. La dérive lui coûte 17,32 points à 24 unités. L'immédiat
n'attend jamais, donc ses résultats sont identiques avec ou sans dérive.

### E4i — graines 385 à 389

Une arrivée imprévue est une observation du but alors que le modèle
prévoyait une autre case. Si le budget le permet, relire une seule
fois après un ou trois intervalles. Retenir la dernière observation et
ne pas modifier la mémoire du bouton en cas de désaccord.

| Budget | Dérive | Immédiat | Toutes les arrivées | Imprévue, délai 1 | Imprévue, délai 3 |
|---|---|---:|---:|---:|---:|
| 12 | non | 85,27 % | 85,58 % | 85,89 ± 5,21 % | 85,98 % |
| 12 | oui | 85,27 % | 70,94 % | 85,36 ± 5,21 % | 85,04 % |
| 24 | non | 88,53 % | 90,13 % | 89,29 ± 2,86 % | 89,87 % |
| 24 | oui | 88,53 % | 72,54 % | 88,79 ± 2,86 % | 88,97 % |

À 12 unités sans dérive, le délai 1 réduit les faux arrêts de 66 à
48 sur 2 240 (−27,3 % relatifs). Il consomme 4,51 mouvements et 0,09
intervalle en moyenne. Avec dérive à 12 unités, il coûte 4,61 unités
au total contre 7,29 pour le contrôle de toutes les arrivées. Les
critères passent en moyenne. L'avantage de 0,09 point sur l'immédiat
dans ce cas représente deux trajets. Aucun gain général de réussite
n'est établi. À 24 unités sans dérive, vérifier toutes les arrivées
reste le meilleur des quatre sur cet échantillon.

### Coûts et suite

Secondes CPU moyennes par graine, entraînement puis évaluation complète :
E4h 0,875 et 0,387, E4i 0,970 et 0,599. Les unités simulées ne mesurent
ni une latence physique ni l'énergie. 133 tests locaux réussis et scores
reproduits hors chronométrage. E4j : isoler le rôle du déclencheur et
celui de la règle de décision en comparant une même relecture unique
à toutes les arrivées ou seulement aux imprévues. Tester une dérive
aussi pendant les mouvements. Réserver les obstacles pour validation.

## E4j à E4l — dérive et découverte d'obstacles

Base 4631cc2, Python 3.12.16, PyTorch 2.15.0+cpu, un fil. Commandes dans
le README, hypothèses dans RESEARCH.md, mesures par graine dans
reports/e4j.json, e4k.json et e4l.json. Quinze entraînements E3d fin de
500 pas puis poids gelés, 1 288 paramètres actifs. Les 60 codes visuels
restent distincts. Chaque condition comprend 56 couples de positions
réservées × huit tirages × cinq graines. Les 2 240 trajets partagent
cinq modèles. Moyennes équilibrées et écarts types entre graines.

### E4j — graines 390 à 394

Sons H2+H3 sans fondamentale au bruit 0,4. Dérive de 10 % par intervalle
attendu, avec ou sans déplacement aléatoire supplémentaire vers une
voisine après chaque commande (probabilité 0,1). Une relecture éventuelle
coûte une unité, le dernier rapport est retenu et un désaccord suspend
la correction de la mémoire. Seul le déclencheur change entre les deux
contrôles. Le succès mesure la position physique à l'arrêt.

| Budget | Dérive après commande | Immédiat | Chaque arrivée | Arrivée imprévue |
|---|---|---:|---:|---:|
| 12 | non | 80,18 % | 73,21 % | 80,13 % |
| 12 | oui | 76,65 % | 70,58 % | 76,56 ± 6,18 % |
| 24 | non | 85,18 % | 78,39 % | 85,27 % |
| 24 | oui | 83,39 % | 77,46 % | 83,71 ± 6,76 % |

La perte attendue de trois points pour l'immédiat apparaît à 12 unités
mais atteint seulement 1,79 point à 24. Les deux critères comparatifs
du contrôle ciblé passent aux deux budgets. Sous double dérive à 12,
les faux arrêts passent de 7,99 % avec vérification de chaque arrivée
à 2,77 % en ciblant les imprévues. Le coût moyen passe de 6,24 à 5,33
unités. L'écart de succès face à l'immédiat est inférieur à 0,4 point.

### E4k — graines 395 à 399

Grille 10 × 6, dix cases bloquées par carte. Les 40 cartes tirées
restent connexes. Départs et cibles sont libres. Le réseau prédit
les transitions à un pas sur la grille vide. Une recherche en largeur
programmée compose des commandes exactes de un ou deux pas, chacune
coûtant une unité. La position est observée exactement après chaque
commande, sans dérive. La mémoire repart de zéro à chaque trajet.
Un blocage désigne une commande dont la destination réelle diffère
de celle sur grille vide, même en cas d'avancée partielle. L'optimalité
est mesurée sur tous les essais par comparaison avec la carte réelle.

| Politique | Arrivée en 12 commandes au plus | Optimal | Blocages totaux |
|---|---:|---:|---:|
| Recalcul sans mémoire | 58,44 ± 6,72 % | 58,44 % | 10 421 |
| Correction locale | 87,63 ± 6,88 % | 58,44 % | 3 745 |
| Case déduite | 96,43 ± 3,25 % | 58,79 % | 1 782 |
| Masque fourni | 100 % | 100 % | 0 |

Les trois critères passent. La règle déduit la première case que le
point aurait dû traverser après son arrêt, puis reconstruit le graphe.
Aucune des 1 782 déductions n'est fausse sur ces cartes. Le contrôle
avec masque bénéficie de la connaissance intégrale des obstacles.

### E4l — graines 400 à 404

40 nouvelles cartes à dix cases bloquées et 40 à seize passages fermés
dans les deux sens. Aucun indice sur le type de carte. L'autre règle
mémorise seulement le passage entre la position observée et la case
déduite. Elle autorise l'accès à cette case depuis un autre côté.

| Carte | Mémoire | Succès | Optimal | Blocages |
|---|---|---:|---:|---:|
| Cases | Locale | 87,77 % | 56,38 % | 3 865 |
| Cases | Case entière | 96,61 % | 56,88 % | 1 856 |
| Cases | Passage | 94,24 ± 3,12 % | 56,88 % | 2 224 |
| Passages | Locale | 88,57 % | 52,72 % | 4 053 |
| Passages | Case entière | 81,83 % | 52,95 % | 1 911 |
| Passages | Passage | 97,14 ± 2,35 % | 53,21 % | 2 035 |

Les critères passent. Sur passages, les 1 911 exclusions de case
entière sont injustifiées. Leur faible nombre de blocages reflète aussi
des abandons précoces. La mémoire des passages gagne 15,31 points
sur ces cartes et perd 2,37 points sur les cartes à cases bloquées.
Sur les cartes à passages, elle coûte environ 123 µs CPU par trajet
contre 80 pour les cases entières et 56 pour la correction locale.
Les scores ne démontrent ni détection visuelle des obstacles ni
robustesse simultanée à la dérive et aux erreurs de commande.

### Ressources et suite

Secondes CPU moyennes par graine, entraînement puis évaluation :
E4j 0,904 et 0,505, E4k 0,895 et 0,107, E4l 0,908 et 0,252.
138 tests locaux réussis. E4i à E4l reproduits hors chronométrage.
E4m : combiner passages et cases sur une même carte, introduire des
blocages temporaires et comparer mémoire permanente, expiration et
réouverture sur observation. Mesurer les faux détours, le temps de
recalcul et la réussite avant de réintroduire les commandes sonores.

## E4m et E4n — passages temporaires sur cartes mixtes

Base d22d9ae, Python 3.12.16, PyTorch 2.15.0+cpu, un fil. Commandes dans
le README, hypothèses dans RESEARCH.md, mesures par carte dans
reports/e4m.json et e4n.json. Chaque expérience comprend cinq graines,
huit cartes connexes par graine et 56 couples de positions réservées
par carte, soit 2 240 trajets appariés par condition. Moyennes et écarts
types entre graines. Les 60 codes restent distincts après 500 pas E3d
fin par graine (1 288 paramètres actifs, gelés pendant la navigation).

Chaque carte comporte cinq cases bloquées et 18 passages fermés. Dans
la variante dynamique, douze de ces passages rouvrent après la deuxième
commande de chaque trajet. Le navigateur ignore la carte et le calendrier.
Il reçoit des positions et commandes exactes. La mémoire des passages
bloqués repart de zéro pour chaque trajet de douze commandes maximum.
La recherche, l'inférence des blocages et les règles de mémoire sont
programmées. Les contrôles locaux accèdent à une information supplémentaire
sur les seuls passages mémorisés adjacents à la position actuelle.

### E4m — graines 405 à 409

| Mémoire | Succès statique | Succès dynamique | Commandes en dynamique | Contrôles en dynamique |
|---|---:|---:|---:|---:|
| Permanente | 83,53 ± 5,90 % | 97,50 ± 1,92 % | 10 832 | 0 |
| Oubli après deux commandes supplémentaires | 66,43 ± 6,38 % | 89,20 ± 2,63 % | 11 193 | 0 |
| Vérification locale exacte | 83,53 ± 5,90 % | 98,08 ± 1,92 % | 9 935 | 3 177 |

En statique, l'expiration augmente les commandes bloquées de 4 533 à
6 250. En dynamique, la vérification locale gagne 13 arrivées, soit
0,58 point, sous le seuil de deux. Une décision sous-optimale après
réouverture ne réduit pas le nombre minimal de commandes restant dans
le graphe réel. Cette mesure inclut les blocages. Elle passe de 2 059
sur 6 606 décisions à 1 430 sur 5 709 (31,17 % à 25,05 %). Le critère
de réduction de moitié échoue. Les décisions sous-optimales avec au
moins un souvenir périmé passent de 1 195 à 217. Cette coïncidence
ne prouve pas que le souvenir cause le détour.

Une première version du capteur consultait toujours l'extrémité de
plus petit indice. Depuis une case occupée, elle pouvait signaler
une ouverture fictive. Le contrôle exige désormais un passage dans
les deux sens. Essais rejoués après correction et test dédié ajouté.

### E4n — graines 410 à 414

Le capteur inverse sa réponse avec probabilité 0,1. Après une réponse
positive seulement, demander une seconde lecture au même instant.
Les tirages sont appariés par trajet, commande et passage. Le contrôle
répété réutilise la même réponse. Une fausse réouverture est la suppression
d'un souvenir de blocage alors que le passage reste fermé.

| Mémoire en dynamique | Arrivées | Fausses réouvertures | Vraies réouvertures | Lectures |
|---|---:|---:|---:|---:|
| Permanente | 97,41 ± 2,13 % | 0 | 0 | 0 |
| Lecture unique | 98,13 ± 1,64 % | 240 | 496 | 2 893 |
| Confirmation indépendante | 98,66 ± 1,27 % | 19 | 444 | 3 416 |
| Réponse répétée | 98,13 ± 1,64 % | 240 | 496 | 3 629 |

La double lecture indépendante réduit les fausses réouvertures de
92,1 % face à la lecture unique, avec moins de vraies réouvertures
enregistrées. Ces comptes dépendent des chemins parcourus. Le gain
d'arrivée représente 12 trajets sur 2 240 face à la lecture unique.
En statique, les succès passent de 84,91 % en mémoire permanente à
83,66 % en lecture unique et 84,82 % avec confirmation indépendante.
Les deux critères passent en moyenne. En dynamique, la confirmation
demande 9 331 commandes contre 10 014 en mémoire permanente (−6,82 %).

### Coût et suite

Les lectures sont gratuites dans le plafond de douze commandes. Si
elles coûtaient chacune 0,20 commande, les 3 416 lectures absorberaient
les 683 commandes économisées face à la mémoire permanente sur ces
trajets. Ce calcul a posteriori ne simule pas de limite commune.
Temps CPU de navigation dynamique par trajet en E4n, incluant la
simulation et les recalculs : 136,5 µs en mémoire permanente, 125,8 µs
en lecture unique, 128,1 µs avec confirmation indépendante. Secondes
CPU moyennes par graine, entraînement puis évaluation : E4m 0,873 et
0,652, E4n 0,890 et 0,743.

143 tests locaux réussis. E4m et E4n reproduits hors chronométrage.
E4o : imposer un budget partagé et réserver les confirmations aux
passages dont la réouverture raccourcirait un trajet. Varier le moment
de réouverture et la corrélation des erreurs avant de réintroduire
les commandes sonores.

## E1e à E1g — perception à partir de chiffres manuscrits

Base 3250e8c. Retour à la perception en parallèle du programme E4o.
Python 3.12.16, PyTorch 2.15.0+cpu, scikit-learn 1.8.0, un fil.
Commandes et attribution UCI dans le README, hypothèses dans RESEARCH.md,
mesures par graine dans reports/e1e.json, e1f.json et e1g.json.
Ces lecteurs sont des prototypes séparés du modèle de navigation E4.

### Données et métriques

Dans la copie UCI de load_digits, 1 443 dessins de 0 à 7 pour
l'apprentissage, 174 dessins de 8 et 180 de 9 réservés. Aucun doublon
exact entre partitions. Les étiquettes servent à séparer les groupes
et à choisir les distracteurs. Le réseau ne reçoit ni étiquette de
chiffre ni coordonnées. Les scripteurs peuvent se retrouver dans les
deux partitions. Les dessins 8×8 divisés par 16 sont placés sur fond
nul 24×24. Bruit gaussien indépendant sur toute l'image, sans écrêtage.

256 requêtes par graine et niveau de bruit, avec remise. Huit candidats
mélangés, deux écritures d'un même chiffre à quatre positions. Le succès
conjoint exige le bon dessin à la bonne position, chance uniforme 12,5 %.
Plus proche code par distance euclidienne, crédit partagé en cas
d'égalité. Moyennes et écarts types entre cinq graines. La tâche ne
mesure ni la lecture du chiffre ni la génération de pixels.

### E1e — direction fournie, graines 415 à 419

250 mises à jour Adam de 32 paires, taux 0,01, bruit 0,05, déplacement
de trois pixels. Code cible détaché. Les codes sont de norme unitaire.
Le dense régularise variance et covariance. Le spatial appris pénalise
une somme des variances inférieure à 0,9. Les variantes spatiales
apprennent quatre noyaux 7×7, le spatial appris ajoute un encodeur
3×3 à quatre canaux puis 1×1. Les codes spatiaux ont 576 composantes
contre 32 pour le dense. Les architectures et régularisations diffèrent.

| Modèle | Paramètres | Bruit 0,05 | Bruit 0,20 | CPU entraînement |
|---|---:|---:|---:|---:|
| Dense | 22 528 | 91,41 ± 1,51 % | 63,13 ± 2,37 % | 0,312 s |
| Pixels fixes | 196 | 99,92 ± 0,17 % | 87,42 ± 0,58 % | 0,391 s |
| Spatial appris | 240 | 100 % | 97,11 ± 1,67 % | 1,855 s |

Le seuil de 90 % passe mais le gain sur le dense à bruit faible
reste à 8,59 points, sous les dix prévus. À bruit 0,20 le gain face
aux pixels fixes atteint 9,69 points. La direction est retrouvée à
100 % pour les trois modèles, les erreurs portent sur le dessin.
Permuter les actions donne 0 % de succès conjoint. La dispersion
moyenne du spatial vaut 0,875 et 0,902. Peu de paramètres ne garantit
pas un entraînement plus rapide.

### E1f et E1g — direction masquée, graines 420 à 424

Même entraînement avec actions. Au test, les deux premières images
seules déterminent lequel des quatre opérateurs explique le mieux la
deuxième. On le réapplique pour choisir la troisième. La variante fusion
moyenne le code de la deuxième image et sa prédiction avant ce dernier
pas. Le contrôle classique applique quatre translations exactes avec
remplissage nul. E1g réutilise les mêmes séquences pour une comparaison
exploratoire avec filtre binomial 3×3 et seuil facultatif à 0,15.

| Lecteur | Bruit 0,20 | Bruit 0,35 | Bruit 0,35 avec fusion |
|---|---:|---:|---:|
| Translation exacte | 89,92 ± 1,60 % | 70,08 % | 76,33 % |
| Pixels et opérateurs appris | 88,91 ± 0,76 % | 72,11 % | 76,02 % |
| Spatial appris | 97,50 ± 1,25 % | 82,03 ± 3,11 % | 85,70 % |
| Lissage seul | 80,55 ± 1,88 % | 65,16 % | 66,33 % |
| Lissage et seuil | 96,48 ± 0,92 % | 80,23 ± 2,00 % | 82,19 % |

Tous atteignent 100 % à bruit 0,05. Les trois critères E1f passent.
À bruit 0,35 le spatial retrouve le mouvement dans 98,52 % des cas.
Remplacer la cible par un virage non annoncé de 90 degrés ramène le
succès conjoint à 0,31 % et à 0 % aux deux autres bruits. Le lissage
seul échoue au critère E1g. Ajouter le seuil donne un résultat proche
du réseau à bruit 0,20, écart de 1,02 point sans fusion. La comparaison
ne démontre pas de supériorité générale de la méthode apprise.

E1f, CPU moyen d'entraînement 1,816 s pour le spatial et 0,385 s pour
les pixels fixes. Évaluation des trois bruits, génération et galerie
comprises, 0,487 s pour le spatial, 0,086 s pour les pixels, 0,113 s
pour la translation exacte et 0,143 s pour le lissage avec seuil.
Les méthodes fixes ne nécessitent aucun entraînement.

148 tests locaux réussis. E1e à E1g reproduits hors chronométrage.
E1h : ajouter un objet immobile et des fonds structurés, tester
l'inférence du mouvement local contre la translation de toute la scène.
Réserver des séquences filmées indépendantes pour la validation.
E4o reste ouvert sur les budgets de vérification des passages.

### E1h à E1j — où et quand extrapoler ?

Même source et dépendances que E1e. Voir [protocole](RESEARCH.md),
[scènes](../reports/e1h.json), [immobilité](../reports/e1i.json)
et [contraste](../reports/e1j.json). Chaque série réentraîne le spatial
E1e (240 paramètres, 250 pas sur un seul dessin à la fois). Les règles de
mouvement et de détection sont programmées, sans paramètres entraînés.
Moyennes ± écarts types entre cinq graines. Les dessins de test sont
réutilisés, les scènes sont simulées, aucune validation indépendante.

**E1h.** À bruit 0,20 avec texture, succès conjoint parmi huit suites
sur 5 × 256 scènes (hasard 12,5 %).

| Représentation | Copie | Translation globale | Différence déplacée |
|---|---:|---:|---:|
| Spatiale apprise | 12,73 ± 1,72 % | 48,67 ± 2,81 % | 99,84 ± 0,21 % |
| Lissage fixe et seuil 0,15 | 11,17 ± 1,55 % | 50,55 ± 2,35 % | 99,69 ± 0,17 % |

La translation globale apprise retrouve la direction dans 98,98 % des
cas mais le bon objet dans 48,98 %. L'extrapolation locale gagne
51,17 points de succès conjoint. Avec le lissage, l'erreur statique
passe de 0,000673 à 0,000238. Hypothèses atteintes. Avec le spatial,
l'erreur sur les zones qui changent augmente de 0,001549 à 0,002820.
Ces erreurs portent sur les codes normalisés aux positions définies
par la différence des images propres. Comparer les règles à encodeur
constant. Le classement masque une partie des erreurs de prédiction.

**E1i.** 256 paires par graine et niveau de bruit. Une scène immobile et
une en mouvement partagent leur deuxième image et leurs bruits. Aucun
candidat fourni au prédicteur. Le détecteur par pixels voisins ne donne
aucune fausse alerte observée mais le rappel vaut 77,19 ± 1,19 % à 0,20
et 5,39 ± 1,39 % à 0,35. À 0,20, l'erreur spatiale équilibrée passe de
0,001622 à 0,001131 (−30,2 %), proche de la copie (0,001151).
Le seuil de rappel de 90 % est manqué. Le bruit sur tout le fond
peut masquer un signal limité à quelques dizaines de pixels.

**E1j.** Nouvelles paires identiques entre détecteurs. À 0,20, le
rappel passe de 77,11 ± 2,27 % à 97,42 ± 1,19 %. À 0,35 il passe de
6,09 ± 1,34 % à 60,31 ± 3,81 %, avec 6 fausses alertes sur 1 280
scènes immobiles (0,47 ± 0,64 %) contre zéro. Les deux seuils
sont atteints en moyenne. Pourtant à 0,35 l'erreur spatiale équilibrée
augmente de 0,001761 à 0,002038, face à 0,001737 en copie. Même sens
pour le lissage (0,000394 à 0,000405). Détecter un déplacement ne suffit
pas pour extrapoler sa différence bruitée. La taille des blocs exploite
le pas connu de trois pixels, le bruit est blanc, le fond immobile.

Temps CPU cumulés par série sur un fil, apprentissage et évaluation,
hors chargement et initialisation, 14,53 s, 10,36 s et 12,35 s.
151 tests locaux réussis. Les trois séries sont reproduites hors temps.
E1k à tester sur de nouvelles graines, atténuer la différence selon
le bruit et la confiance directionnelle, avec copie et facteur fixe
comme témoins. Varier ensuite la vitesse et réserver des films réels.
E4o reste ouvert.

### E1k à E1m — réduire l'erreur sous bruit et vitesse inconnue

[Protocole](RESEARCH.md), [E1k et E1l](../reports/e1kl.json),
[E1m](../reports/e1m.json). Données et dépendances E1e, spatial à
240 paramètres réentraîné par graine, 250 pas. Deux observations
bruitées, aucune galerie en entrée. Moyenne de l'erreur quadratique
sur le code futur propre normalisé, pondération égale des scènes
mobiles et immobiles. Les tableaux donnent cette erreur multipliée
par un million, plus bas est meilleur. Cinq graines par série,
écarts types entre graines. Les dessins réservés restent les mêmes.

**E1k.** À 0,35, le produit des deux facteurs donne 1 557 ± 262 contre
1 801 ± 358 avec E1j (−13,6 %), 1 564 ± 261 en copie et 1 542 ± 285
à demi-amplitude. La marge seule atteint 1 515 ± 269. Le produit réduit
trop les corrections. À 0,05 il conserve 81,5 % du gain de E1j sur
la copie. Hypothèse partiellement satisfaite.

**E1l.** Comparaisons appariées sur de nouvelles graines.

| Bruit | Copie | E1j | Moitié | Produit E1k | Masque local |
|---|---:|---:|---:|---:|---:|
| 0,05 | 653 | 110 | 233 | 208 | 80 ± 22 |
| 0,20 | 1 140 | 1 131 | 928 | 1 067 | 801 ± 177 |
| 0,35 | 1 680 | 1 964 | 1 658 | 1 672 | 1 578 ± 279 |

À 0,20, le masque gagne 13,7 % face à la moitié (12,7 à 14,9 %
selon la graine) et 29,2 % face à E1j. Erreur mobile de 950 contre
1 607 pour E1j, immobile de 652 contre 655. Ajouter la marge donne
923, lisser le changement donne 953. Le masque aide aussi la référence
lissée (118 contre 154 à demi-amplitude dans son propre espace).
Le gain ne peut donc pas être attribué au seul apprentissage.
La dispersion moyenne des codes observés du spatial reste entre
0,76 et 0,91 sur E1k et E1l. Elle ne garantit pas la richesse du code.

**E1m.** L'entraînement ne voit que des pas de trois pixels. Les douze
translations sont programmées. Le modèle sélectionne celle qui aligne
le mieux les changements observés. Toutes les variantes utilisent le
même encodeur spatial et le même masque local, sauf la copie sans masque.

| Pas réel | Copie | Opérateurs appris | 4 translations | 12 translations | Rappel E1j |
|---|---:|---:|---:|---:|---:|
| 1 | 764 | 805 | 808 | 728 ± 206 | 31,4 % |
| 2 | 922 | 979 | 1 001 | 681 ± 188 | 87,9 % |
| 3 | 962 | 663 | 662 | 664 ± 175 | 98,4 % |

Aux pas 1 et 2 réunis, 704 ± 197 contre 904 ± 253 (−22,1 %)
et 843 ± 224 en copie. Hypothèse atteinte. Au pas 3, légère hausse
de 0,17 % face aux quatre translations. Temps CPU moyen par lot
de 256 aux pas 1 et 2, 41,5 ms contre 30,8 ms, toutes les variantes
de gain calculées ensemble par appel. Mesure indicative, ordre fixe.
Les trois séries prennent respectivement 11,70, 12,36 et 14,25 s CPU
sur un fil, hors chargement et initialisation.

E1n à tester sur de nouvelles graines, détecter les déplacements d'un
pixel avec plusieurs tailles de contraste, contrôler les fausses
alertes et mesurer le coût face à E1m. Réserver des films indépendants.
Les fonds sont encore immobiles et le bruit blanc. E4o reste ouvert.

155 tests locaux réussis. E1k, E1l et E1m reproduits hors chronométrage.

### E1v — deux vidéos filmées, transfert sans entraînement vidéo

[Protocole et provenance](RESEARCH.md), [résultats](../reports/e1v.json),
[contrôles](../reports/e1vb.json), reproduction dans le README.
Bikes (250 images, 56×24 après réduction) et Carphone pristine (120,
30×24). Poids spatiaux E1e à 240 paramètres gelés après 250 pas sur
chiffres, cinq graines. La banque essaie douze translations programmées.
Pour son changement proposé d, le gain au temps t est le rapport borné
entre 0 et 1 de la somme des produits scalaires de d avec les changements
réels et de la somme des normes carrées de d. Seules comptent les
prévisions dont la cible est déjà visible à t. Gain initial nul.

Variation en % de l'erreur quadratique latente face à la copie,
moyenne des ratios par graine ± écart type. Négatif si amélioration.
Chaque triplet compte autant que les autres, coupes incluses.

| Film et pas | Triplets | Opérateurs appris | Banque | Banque avec gain causal |
|---|---:|---:|---:|---:|
| Bikes 1 | 248 | +27,83 | +9,29 | −12,93 ± 0,87 |
| Carphone 1 | 118 | +69,09 | +50,71 | −2,60 ± 1,49 |
| Bikes 3 | 244 | +36,08 | +31,59 | −1,69 ± 0,33 |
| Carphone 3 | 114 | +72,45 | +34,68 | −6,15 ± 0,89 |

Hypothèse principale rejetée. La banque brute dégrade les deux scores.
Le réglage causal bat la copie en moyenne sur les deux films, avec
78,39 % et 53,90 % de victoires strictes par triplet au pas 1.
Dispersion moyenne des codes observés au pas 1 de 0,551 et 0,083.
Les poids restent fixes mais le gain s'adapte en cours de lecture.

**E1v-b.** Cinq autres graines, mêmes films. Au pas 1, la demi-amplitude
fixe fait légèrement mieux sur Bikes (−16,29 % contre −16,04 % pour
la banque adaptative) mais dégrade Carphone (+2,49 % contre −3,64 %).
À 0,1 fixe, variations respectives de −6,04 % et −2,75 %.
La différence temporelle ajustée sans translation gagne sur Carphone
(−10,18 %) et stagne sur Bikes (+0,03 %). Hypothèse de supériorité
sur tous les témoins rejetée. Les facteurs fixes ont été choisis après
E1v. Les triplets se chevauchent et cinq graines ne font pas cinq films.
Ces mesures portent sur les codes internes, sans décodage ni preuve de
compréhension sémantique ou de généralisation.

12,37 et 12,57 secondes CPU sur un fil pour les deux séries, hors
chargement, décodage et initialisation. Reproduction exacte hors temps.
157 tests réussis localement. Prochaine expérience E1v-c, combiner
causalement les deux propositions par moindres carrés régularisés,
puis tester sur d'autres films réservés, sans ajuster sur ces films.
E1n et E4o restent ouverts.

### E1v-c — deux coefficients ajustés pendant la lecture

[Protocole et sources](RESEARCH.md), [mesures par graine](../reports/e1vc.json).
Même encodeur que E1v, 240 paramètres entraînés sur chiffres, cinq
graines. Les deux coefficients se calculent avec cinq sommes de produits
sur les prévisions échues. La solution teste l'intérieur et les quatre
bords du carré unité. Aucun accès aux cibles à venir dans ces sommes.
Le script traite les vidéos en lots et conserve les tenseurs en mémoire.

Variation en % de l'erreur quadratique du code futur face à la copie
au pas 1, moyenne des ratios et écart type entre graines. Une valeur
négative indique une amélioration. Les deux premières vidéos étaient
connues, les deux dernières réservées à ce test.

| Vidéo | Triplets | Banque ajustée | Différence ajustée | Moyenne simple | Combinaison |
|---|---:|---:|---:|---:|---:|
| Bikes | 248 | −15,07 | +0,17 | −13,16 | −15,21 ± 1,94 |
| Carphone | 118 | −1,45 | −6,99 | −5,07 | −7,00 ± 2,96 |
| Piétons (vtest) | 793 | −3,32 | −25,16 | −21,06 | −27,14 ± 1,64 |
| Cacatoès | 278 | −20,94 | −3,86 | −18,35 | −22,28 ± 2,71 |

Hypothèse principale satisfaite. Face au meilleur témoin individuel
de chaque graine sur le film entier, l'erreur baisse de 2,65 ± 0,55 %
sur vtest et 1,70 ± 0,21 % sur le cacatoès. Gain sur les cinq graines
dans chaque cas. Au pas 3, ces écarts deviennent −0,55 % et +0,04 %.
L'avantage sur le meilleur témoin ne se maintient donc pas partout.
Les codes observés ont une dispersion moyenne de 0,078 et 0,353 au
pas 1 sur les deux nouvelles séquences. Pas de conclusion sémantique,
ni de généralisation à partir de deux films et de triplets chevauchants.

15,29 s CPU sur un fil pour les cinq entraînements et évaluations hors
décodage et initialisation. Calcul des coefficients seul au pas 1,
2,10 ms par film vtest et 1,07 ms par film cacatoès en moyenne.
160 tests locaux réussis, dont retard causal, colinéarité et contraintes
aux bords. Reproduction exacte hors temps. E1v-d à tester, comparer
l'historique complet à une mémoire décroissante lors des changements
de plan, puis valider sur de nouveaux films. E1n et E4o restent ouverts.

### E1v-d — faut-il oublier après une coupe ?

[Protocole](RESEARCH.md), [mesures](../reports/e1vd.json).
Six films ramenés à 32×24, 240 paramètres entraînés sur chiffres.
Raccords construits sans réentraînement, pas 1, cinq graines. La coupe
est inconnue du prédicteur. On mesure après l'apparition de la première
image du nouveau plan. Variations de l'erreur quadratique latente face
à E1v-c recalculé aux mêmes dimensions. Moyenne des erreurs sur les
raccords du groupe avant calcul du ratio par graine. Les valeurs
négatives indiquent une amélioration.

| Raccords | Prévisions | Copie | Demi-vie 8 | Remise à zéro |
|---|---|---:|---:|---:|
| 12 connus par leurs sources | 1 à 12 | −17,36 % | −10,44 % | −36,51 % |
| 12 connus par leurs sources | 13 à 47 | +27,55 % | −3,74 % | −4,62 % |
| 2 réservés | 1 à 12 | −20,33 % | +18,46 ± 20,14 % | −33,84 ± 17,53 % |
| 2 réservés | 13 à 47 | +22,46 % | −6,88 % | −13,82 % |

Les 14 coupes ajoutées sont détectées. Les films originaux ne sont
pas annotés. Quatre alertes sur Bikes, aucune sur les cinq autres.
Sur les deux nouveaux films intacts, la remise à zéro est donc identique
à la mémoire complète. Elle atteint le critère annoncé. La décroissance
échoue sur l'erreur précoce. Forte asymétrie des raccords réservés,
−6,72 % de tree vers david et −91,79 % en sens inverse pour la remise
à zéro. La copie seule donne déjà −91,80 % dans ce dernier sens.
Les deux raccords ne constituent pas une validation large.

### E1v-e — effet propre de la remise à zéro

[Contrôles](../reports/e1ve.json). Les cinq autres graines sur les
mêmes films donnent −17,90 % pour la remise à zéro sur les douze
premières prévisions tree/david, contre −10,43 % pour la copie limitée
à l'instant de détection et −11,60 % en excluant en plus les deux
triplets mixtes de l'ajustement. Rapport des baisses absolues moyennes
pour la copie ponctuelle et la remise à zéro de 58,71 %, sous les 80 %
attendus. Les trois méthodes donnent −78,78 % sur la première prévision.
Sur les onze suivantes, la remise à zéro apporte −8,61 % sur ces deux
raccords mais +9,49 % sur les douze autres. Sur ces derniers, la copie
ponctuelle gagne sur les douze premières prévisions (−41,85 % contre
−37,73 %). Aucun choix universel établi. Sur Bikes intact, remise à
zéro +0,32 %, copie ponctuelle −0,16 %.

CPU sur un fil hors initialisation et décodage, 16,24 s puis 15,92 s.
164 tests locaux réussis. Les deux séries sont reproduites hors temps.
E1v-f à tester, garder une mémoire de secours et la comparer en ligne
à la mémoire réinitialisée, avec copie ponctuelle comme témoin. Prévoir
des coupes naturelles annotées et des mouvements rapides sans coupe
pour mesurer les fausses alertes. E1n et E4o restent ouverts.

### E1v-f — mémoire longue de secours

[Protocole](RESEARCH.md), [scores](../reports/e1vf.json).
Le même encodeur E1e à 240 paramètres fournit deux changements de code.
La mémoire courte ajuste leurs coefficients depuis la dernière alerte,
la longue sur tout le film hors triplets traversant une alerte. On
ajuste ensuite le poids long entre 0 et 1 par moindres carrés sur les
prévisions échues depuis l'alerte, avec 0,5 par défaut. Les deux
mémoires copient lors de l'alerte. Le prédicteur ignore les annotations.

Variation en % de l'erreur quadratique du code suivant face à la remise
à zéro seule. Moyenne des erreurs des raccords avant le rapport, puis
moyenne et écart type sur cinq graines. Négatif si amélioration.

| Raccords | Prévisions | Copie ponctuelle | Mélange fixe | Double mémoire |
|---|---|---:|---:|---:|
| 14 anciens | 1–12 | −3,82 | −7,26 | −10,78 ± 3,51 |
| 14 anciens | 13–47 | +4,24 | +0,32 | +0,44 ± 0,34 |
| 10 nouveaux | 1–12 | +22,43 | +6,66 | +1,61 ± 1,05 |
| 10 nouveaux | 13–47 | +6,05 | +0,27 | −0,55 ± 0,16 |

Hypothèse principale rejetée. Les 24 raccords construits ont été
détectés. Sur Bikes, quatre des cinq coupes annotées ont été détectées,
sans alerte supplémentaire. La coupe à l'image 76 est manquée.
Sur les 55 prévisions disponibles après ces coupes, double mémoire
−2,00 %, copie ponctuelle −2,50 %. Sur dudek et faceocc2 sans montage
ajouté, zéro alerte aux deux cadences et scores identiques au témoin.
L'échantillonnage par quatre augmente le déplacement apparent. Il
ne suffit pas à caractériser tous les mouvements rapides.

### E1v-g — effet du poids initial et de la pénalisation

[Contrôles](../reports/e1vg.json), cinq nouvelles graines sur les
mêmes vidéos. Démarrage court seul, erreur initiale sur 12 prévisions
de −6,37 ± 3,99 % sur les anciens raccords et +1,72 ± 1,18 % sur les
nouveaux. Hypothèse rejetée. Sur la deuxième prévision, le mélange
initial à parts égales aidait déjà (−2,65 % sur les nouveaux).
Avec pénalisation, −3,62 ± 2,27 % sur les anciens et −0,008 ± 0,318 %
sur les nouveaux, soit essentiellement une égalité avec la remise
à zéro. Sur les 35 prévisions suivantes, +0,06 % et −0,29 %.
Conserver la remise à zéro comme référence. Le diagnostic utilise
les mêmes deux nouveaux films, les dix raccords ne sont pas dix films.

19,17 et 18,75 s CPU sur un fil hors décodage et initialisation.
Le champ cpu des scènes chronomètre le mélange adaptatif de base seul.
Les rapports contiennent les erreurs par graine et les indices des
alertes. 168 tests locaux réussis. E1v-h à tester, examiner les erreurs
du détecteur lors d'une coupe précédée d'un mouvement fort, puis
évaluer une référence robuste sur d'autres montages annotés.
E1n et E4o restent ouverts.

E1v-f et E1v-g reproduits à l'identique hors temps. Diagnostic de
l'image 76 de Bikes à 32×24, différence moyenne absolue 0,1926 après
0,0696. Le critère absolu 0,15 passe, mais le rapport 2,77 est
inférieur au seuil de 6. Ne pas calibrer sur cette seule coupe.

### E1v-h — détecter les coupes franches

[Protocole et sources](RESEARCH.md), [mesures](../reports/e1vh.json).
Détection déterministe sur les images 32×24. Prédiction par le spatial
E1e à 240 paramètres, mémoire réinitialisée E1v-d, cinq graines.
Le détecteur historique trouve 1/6 coupe sur le nouvel extrait.
La médiane seule avec les anciens seuils donne aussi 1/6. Le seuil
absolu abaissé seul et la règle robuste atteignent chacun 6/6 sans
alerte supplémentaire. L'erreur quadratique latente diminue de
32,07 ± 7,75 % face à l'historique sur les 72 prévisions après coupe
et de 4,87 ± 0,67 % sur l'extrait entier (écarts types entre graines).
Sur Bikes la règle robuste manque toujours la coupe 76, résultat 4/5.
Sur dudek et faceocc2, la règle robuste ne produit aucune alerte à
vitesse normale, mais trois au pas 4 contre 57 pour le seuil absolu
seul et zéro pour l'historique. Le critère de prédiction est atteint,
celui des alertes échoue. Deux alertes sur testvideo avec chaque règle,
sans score de rappel pour les fondus.

### E1v-i — changement local ou distribué

[Mesures](../reports/e1vi.json). Sur le même montage, un second extrait
précédemment inutilisé apporte six autres coupes dont deux séparées de
deux images. La règle hybride trouve 17/17 sur les trois extraits,
avec quatre alertes supplémentaires sur le second extrait (indices
relatifs 126, 128, 130 et 132). La règle large seule donne 16/17
et trois alertes supplémentaires. La règle hybride déclenche aussi
41 alertes aux pas 4 réunis et une à vitesse normale sur les contrôles.
Hypothèse rejetée. Variation de l'erreur précoce hybride face au témoin
historique de −3,97 % sur Bikes, −29,28 % sur le premier extrait et
0 % sur le second. Le coût des alertes hors de ces fenêtres peut être
masqué par cette mesure. Sur le second extrait entier, +0,03 ± 0,75 %.
Temps CPU E1v-h et E1v-i, 11,63 et 11,70 s pour les cinq entraînements
et évaluations de chaque série hors décodage et initialisation.

### E1v-j — vérifier la ressemblance avant de signaler la coupe

[Mesures](../reports/e1vj.json). Sur les mêmes candidats, la corrélation
centrée simple donne 16/17 coupes et manque l'image 1176. La variante
décalée donne 17/17 sans alerte supplémentaire sur les trois extraits.
Les deux filtres éliminent toutes les alertes sur les contrôles aux deux
cadences, dont les 41 au pas 4. Ils gardent les deux alertes non évaluées
de testvideo. Coût CPU indicatif total hors décodage, 9,52 ms pour
les candidats puis 1,92 ms en corrélation simple ou 5,95 ms avec
recherche de décalage. Aucun paramètre entraîné dans ces détecteurs.

Critères atteints sur données réutilisées. Le cadrage central change
aussi entre les variantes, impossible d'attribuer le gain au seul
décalage. Aucune mesure de prédiction E1v-j. Conserver la règle
historique comme référence. E1v-k à mener sur un montage indépendant
avec seuils gelés et contrôle à cadrage égal, mesurer l'effet sur la
prédiction et les fausses alertes en cas de panoramique. E1n et E4o
restent ouverts. 173 tests locaux réussis, trois séries reproduites
hors chronométrage.

## 16 décembre 2026 — E6, apprentissage continu sur vidéo

[Protocole](RESEARCH.md), [E6a/b](../reports/e6ab.json),
[E6c](../reports/e6c.json), [E6d](../reports/e6d.json). Base Git
8d9ecf3398e7d5891eeaf1a95bdc13057e04c3b9, AMD EPYC 9V74, un fil
PyTorch CPU. Sources identiques par SHA-256 aux vidéos antérieures.
Tree a été exclu avant entraînement faute d'images décodables.
Chaque série utilise cinq graines. Moyenne des variations relatives
d'erreur quadratique du code futur à poids égal par film, puis moyenne
et écart type entre graines. Une baisse traduit une amélioration.

**E6a.** Sur 102 prévisions évaluées par film après 16 mises à jour,
la régression en ligne réduit l'erreur de 28,04 ± 1,50 % face à la
copie, 16,34 ± 0,86 % face au gel (six films sur six en moyenne)
et 14,65 ± 1,06 % face au noyau seul. Face au mélange adaptatif E1v-c,
gain de 3,96 ± 0,48 %, sous la cible de 5 %. Dudek concentre le gain
(22,78 %), faceocc2 régresse de 1,38 %. La dispersion minimale observée
des codes est 0,049 environ. Seuls les dix coefficients changent pendant
la lecture. Le modèle spatial de 240 paramètres est gelé et la banque
de translations est programmée. L'état de régression comprend 110
nombres double précision, soit 880 octets hors tenseurs temporaires,
encodeur et données chargées en lots.

**E6b.** 94 prévisions par extrait réservé, sans mise à jour. Ajouter
les statistiques du second film dégrade le premier de 4,35 ± 2,27 %
contre 29,78 % si on le remplace entièrement. Sur le second film,
la fusion coûte 8,90 ± 1,63 % face à un apprentissage isolé. Les deux
seuils de 2 % échouent. Les sommes sont commutatives, on mesure ici
l'interférence entre sources. Les résultats après fusion restent
16,12 % meilleurs que la copie sur les extraits du premier film.

**E6c.** Deux mémoires distinctes, sélection par les entrées observées
sans consulter les cibles ni le nom du film. Erreur relative au
prédicteur associé à la source connue sur la même série.

| Position | Fusion brute | Sélection | Origine retrouvée |
|---|---:|---:|---:|
| Premier film | +3,66 % | +0,20 ± 0,32 % | 90,25 % |
| Second film | +7,88 % | +1,57 ± 2,83 % | 90,14 % |

Critères atteints en moyenne avec une variabilité importante sur le
second film. L'essai conserve deux états séparés, sans effacement
ni limite de capacité imposée, et démarre la sélection au début de
chaque extrait donné par le protocole.

**E6d.** Six mémoires. L'origine est retrouvée dans 74,18 ± 7,91 %
des prévisions, sous la cible de 75 %. De 35,53 % pour le cacatoès
à 100 % pour vtest et faceocc2. L'écart d'erreur est de +0,06 ± 1,87 %
face à l'origine connue, contre +10,25 % pour la fusion, +3,96 % pour
la fusion normalisée et +3,94 % pour la moyenne des coefficients.
Sur Dudek, d'autres mémoires aident même quand l'origine est mal
retrouvée. Le modèle du film connu ne minimise donc pas toujours l'erreur.

Les six états occupent 5 280 octets de données numériques, hors espace
de travail. Temps CPU des trois séries hors décodage et initialisation,
12,39 s, 11,37 s et 11,65 s. Coût moyen du flux E6a, 18,8 ms par film
pour la régression et ses deux scores, hors extraction des entrées.

Ces films sont connus et une seule fenêtre par film est réservée.
Les entrées peuvent refléter l'apparence du film autant que sa dynamique.
E6e à tester sur un flux sans frontières fournies avec budget de deux
états, choix de mise à jour causal et contrôle des interférences. Puis
évaluer le transfert sur de nouvelles vidéos et l'apport de l'audio.
E1v-k, E1n et E4o restent ouverts.

179 tests locaux réussis. Les trois séries sont reproduites hors temps.

### E6e — gérer deux mémoires sans frontières fournies

[Protocole](RESEARCH.md), [mesures E6e](../reports/e6e.json).
Base b0ef3d74b405470f8bb68905be88da75440785d2. Six films déjà vus,
deux ordres, deux passages sur des extraits disjoints de 96 images.
Le détecteur E1v-j marque 20 des 22 raccords ajoutés dans les deux
ordres réunis. Les autres alertes coïncident avec les quatre coupes
internes de Bikes dans chaque ordre. L'évaluation du retour retient les
94 triplets internes de chaque bloc. Le score global inclut les raccords.

Variation en % de l'erreur quadratique du code futur face à la mémoire
unique cumulative. Ratios moyennés sur les films et ordres, puis sur
cinq graines, écart type entre graines. Négatif si amélioration.

| Méthode | Au retour | 12 premiers triplets du retour | Flux entier |
|---|---:|---:|---:|
| Copie | +20,47 | +0,27 | +16,38 |
| Remise à zéro | −6,05 ± 0,89 | −4,56 | −3,56 |
| Décroissance | −5,29 ± 0,94 | −2,51 | −2,49 |
| Deux mémoires par proximité | −1,26 ± 1,41 | −0,19 | −0,11 |

Critère principal manqué malgré quatre films sur six en progrès moyen.
Les 162,2 changements de mémoire en moyenne par flux de 1 152 images
motivent un contrôle par erreur passée. Coût CPU moyen hors extraction
pour la sélection et la régression, 169 ms contre 123 ms pour la
décroissance. Deux états de 880 octets chacun au maximum, hors compteurs,
entrée et calculs temporaires. Le banc de test charge les films en mémoire.

### E6f — deux rythmes d'apprentissage

[Mesures E6f](../reports/e6f.json). Même flux, cinq autres graines.
Face à la remise à zéro, variation au retour de −1,65 ± 0,28 %
pour la moyenne fixe, −1,76 ± 0,27 % pour la pondération inverse des
erreurs et −1,94 ± 0,14 % pour le choix du meilleur passé.
Le dernier régresse sur deux films. Le mélange pondéré gagne sur
les six en moyenne, de 0,16 à 3,99 %. Sur les douze premiers triplets
du retour, il gagne 3,63 %, puis sur le flux entier raccords compris
1,03 % face à la remise à zéro. L'écart au retour est de −7,01 %
face à l'état cumulatif et de seulement −0,11 % face au mélange fixe.
L'hypothèse exploratoire est satisfaite mais l'apport spécifique de la
pondération est faible. Garder la moyenne fixe comme référence.

CPU AMD EPYC 9V74, un fil, 20,46 s pour E6e et 18,39 s pour E6f
hors décodage et initialisation. Les deux états et les trois modes
de combinaison prennent ensemble 237 ms par flux hors extraction.
Les ordres et les graines ne sont pas des films indépendants. Les
raccords assemblés ne représentent pas tous les changements naturels.
E6g à tester sur de nouveaux films, paramètres gelés, avec mesure du
coût et ablation du détecteur. L'audio et E1v-k restent ouverts.
184 tests locaux réussis.
Les deux séries sont reproduites hors chronométrage.

### E6g — transfert visuel sur cinq autres films

[Protocole](RESEARCH.md), [scores](../reports/e6g.json). Base
de09bd71fd0e543a415537591e7713d6184b0934. Les cinq extraits sont
inédits pour ce test, trois concernent des gyropodes. Réglages E6f
inchangés, deux ordres, cinq graines. Sur les 94 prévisions internes
de retour par film, la pondération réduit l'erreur quadratique du code
visuel de 2,20 ± 0,49 % face à la remise à zéro, de 0,91 ± 0,09 %
face à la moyenne fixe et de 15,46 ± 1,07 % face au cumul. Moyenne
des ratios à poids égal par film et ordre, puis écart type entre graines.
Objectif atteint. Sur le flux entier, le gain sur la moyenne fixe tombe
à 0,10 %. Les 18 raccords ajoutés sont détectés sur les deux ordres.
Quatre autres alertes, sans annotation des coupes internes. Désactiver
le détecteur dégrade le résultat, son activation réduit l'erreur de
8,40 ± 0,73 % au retour. CPU par flux de 960 images, 5,87 ms pour les
alertes et 197 ms pour les deux rythmes et les trois combinaisons,
hors extraction des entrées.

### E7a et E7b — premier essai audiovisuel sur ces quatre pistes réelles

[Apprentissage](../reports/e7a.json), [contrôle figé](../reports/e7b.json).
L'entrée sonore est une variation relative de volume. Elle module deux
entrées visuelles du prédicteur. L'encodeur spatial demeure figé.
Le témoin à retard d'une seconde a le même nombre de coefficients.
Le décodeur vérifie la continuité des dates audio. Les fenêtres sont
causales dans le média décodé. Aucune mesure de latence de capture.

Variation de l'erreur du code visuel suivant, son synchronisé face à
l'image seule. Un nombre négatif indique une amélioration.

| Extrait | En ligne E7a | Fin du clip E7b |
|---|---:|---:|
| R6llTwEh07w | +0,28 % | +0,24 % |
| SOX5yA1l24A | +0,48 % | +0,58 % |
| WUzgd7C1pWA | +0,04 % | +0,10 % |
| NASA | −13,36 % | +3,61 % |

E7a, 690 prévisions par graine. Gain moyen par film de 3,14 ± 0,39 %
face au visuel et 3,46 ± 0,53 % face au retard. Échec du critère de
trois films. Même sur NASA, la copie simple bat le son synchronisé
(erreur de ce dernier supérieure de 15,39 %). E7b, cinq autres graines.
Sur le préfixe NASA, retirer du score la seule cible 203 (base zéro)
réduit le gain de 14,70 à 0,23 %. Inspection des images 200 à 205,
une coupe est visible entre 201 et 202. Sur les 74 prévisions suivantes
par film, une fois les coefficients figés, aucun avantage face au visuel.
Le son synchronisé perd aussi face au retard sur les quatre fins de
clip. Ces essais ne montrent pas de bénéfice général du volume sonore.

### E7c et E7d — rôle de la coupe dans le gain apparent

[Double mémoire](../reports/e7c.json) et [contrôle manuel](../reports/e7d.json).
La pondération E6f avec détecteur automatique donne +0,36 %, +0,12 %,
+0,05 % puis −12,43 ± 2,69 % d'erreur pour le son face à la vision
dans l'ordre du tableau. E7c échoue, aucune alerte n'est émise sur
NASA. L'activation du détecteur ne modifie donc pas ce résultat.

À graines identiques, en indiquant manuellement le début du plan à
l'image 202, l'écart sur NASA devient +0,16 ± 0,08 %. Cette intervention
force la copie à la transition et empêche l'apprentissage des deux
triplets qui la traversent. Le gain disparaît. Il s'agit d'un diagnostic
sur le même extrait, sans preuve d'un lien causal son-mouvement.
Conserver la vision seule comme référence. Prochaine expérience E7e,
choisir avant mesure des séquences indépendantes avec événements
audiovisuels identifiables, comparer le niveau sonore à plusieurs
bandes de fréquences, avec contrôles temporels et métrique par événement.
Tester séparément les coupes sombres, sans ajuster sur cette seule scène.

Sur un fil CPU, E6g 24,16 s, E7a 12,68 s, E7b 13,44 s, E7c 15,06 s
et E7d 11,80 s, hors décodage et initialisation. Chaque série inclut
cinq entraînements E1e sur chiffres. Les mêmes graines E7c/d sont
appariées. 189 tests locaux réussis.
Cinq séries reproduites hors chronométrage.

## 16 décembre 2026 — contacts filmés et son réel

[Protocole, transformations et attribution](RESEARCH.md). Base
1f389e57f946659b4f45c43289b05861fb9e39f2. Six extraits débruités de
Greatest Hits, 160 impacts retenus. À chaque tour, le film évalué est
exclu de l'ajustement. Même corpus et même dispositif d'enregistrement
possibles, aucune preuve de transfert à d'autres environnements.

### E7e — prédiction visuelle après un contact

[Mesures](../reports/e7e.json). L'encodeur E1e est gelé. Les 10, 12
ou 16 coefficients de prédiction sont ajustés sans étiquette de frappe
sur les changements observés des autres vidéos. Les chiffres ci-dessous
sont des variations de l'erreur quadratique latente avec les trois bandes
sonores, moyennées par film puis par graine. Négatif si amélioration.

| Témoin | Trois prévisions après impact | Toutes les prévisions |
|---|---:|---:|
| Image seule | +0,47 ± 0,12 % | +0,22 % |
| Trois bandes retardées | +0,34 ± 0,21 % | +0,14 % |
| Volume seul avec image | +0,46 ± 0,05 % | +0,17 % |
| Copie | −24,27 ± 0,83 % | −32,64 % |

Hypothèse rejetée. Le gain sur la copie provient déjà de la vision.
Seuls deux films sur six battent à la fois la vision et le son retardé
après impact. Selon la graine, 52 à 99 impacts sur 160 progressent face
à la vision. Dispersion minimale des codes 0,0072, échelle variable
entre films. Temps CPU E7e 34,84 s sur un fil pour les cinq graines,
hors décodage et extraction des indices sonores (3,45 s pour ces derniers).

### E7f — reconnaître un contact dans une fenêtre

[Mesures](../reports/e7f.json). Diagnostic supervisé séparé du prédicteur
JEPA. Les six régressions par modalité comparent 160 fenêtres positives
et 154 intervalles. AUC moyenne ± écart type entre films, son seul
0,967 ± 0,022, fusion 0,965 ± 0,023, vision 0,627 ± 0,149, fusion
retardée 0,528 ± 0,120. Critères atteints mais la fusion ne surpasse
pas le son seul. Temps CPU 4,2 ms hors extraction et décodage.

### E7g — alerter pendant la lecture

[Mesures](../reports/e7g.json). Les fenêtres du film évalué ne sont plus
fournies au classifieur. Seuil et durée réfractaire identiques entre
méthodes, sans calibrage par méthode. Son seul, 141/160 frappes
appariées, 19 manquées et 159 autres alertes. Rappel global 88,1 %,
précision globale 47,0 %, F1 moyen par film 0,604 ± 0,090. Délai
médian des alertes appariées 54,5 ms sur la chronologie décodée.
Fusion, 132 frappes appariées et 144 autres alertes, F1 moyen
0,586 ± 0,107. Au même seuil, vision et fusion retardée n'émettent
aucune alerte. Ces scores dépendent du seuil. Critère F1 de 0,70 manqué.
La lecture est simulée par lots. Aucune mesure de latence matérielle.

Diagnostic des 159 autres alertes sonores, 52 proches d'un frottement,
93 proches d'une annotation sans type et 14 sans correspondance.
Aucune requalification en frappe. Pour la fusion, respectivement
48, 82 et 14. Les annotations peuvent provenir du son lui-même.
Le score ne démontre ni localisation visuelle ni causalité physique.
Coût CPU du classement et de l'audit hors extraction et décodage,
environ 6 ms. Les trois séries sont reproduites hors chronométrage.
199 tests locaux réussis. E7h à tester, apprendre à distinguer
frappes et frottements avec des exemples négatifs de même intensité,
choisir le seuil sur des films de validation séparés, puis évaluer
sur des enregistrements inédits. Conserver la vision seule pour E7e.

## 16 décembre 2026 — frappes et frottements

[Protocole](RESEARCH.md), [E7h](../reports/e7h.json). Base
566a031fd42616162cc90c66a7b62762f0de0c9c. Même collection Greatest
Hits, six films d'entraînement, trois de validation et six nouveaux
films de test. Classifieur supervisé distinct de JEPA. Le profil de
100 ms est normalisé pour comparer des formes d'enveloppe indépendantes
du gain sonore global. Le niveau acoustique physique est inconnu.

| Modèle | Seuil | Frappes sur 167 | Alertes en trop | Dont frottements | F1 moyen | AUC frappe/frottement |
|---|---:|---:|---:|---:|---:|---:|
| Initial recalibré | 0,200 | 147 | 181 | 36 | 0,572 | 0,513 |
| Négatifs supplémentaires | 0,125 | 152 | 174 | 34 | 0,592 | 0,564 |
| Profil normalisé | 0,225 | 137 | 161 | 21 | 0,549 | 0,686 |
| Profil et image | 0,175 | 141 | 219 | 27 | 0,506 | 0,644 |

AUC mesurée à 100 ms sur les deux types annotés. F1 calculé en lecture
continue, moyenne par vidéo. Écarts types du F1 entre les six films
respectivement 0,122, 0,114, 0,112 et 0,120. Au seuil historique
0,25, le témoin initial obtient 0,565. Ajouter les frottements sans
recalibrage donne seulement 0,297. Le profil réduit les alertes sur
frottement de 41,7 % et conserve 82,0 % de rappel mais manque le seuil
de gain F1. La fusion visuelle augmente les alertes sans annotation.
Aucune assimilation des événements sans type à des frappes.
CPU du classement, du réglage et des métriques E7h, 47 ms, hors
chargement et extraction. Un seul fil PyTorch.

### E7i — confirmation simultanée

[Mesures](../reports/e7i.json). Quatre films supplémentaires à l'écart
du développement E7h. Seuil de confirmation 0,20, choisi sur les
trois films de validation (F1 0,668 et rappel 83,1 %).

| Méthode | Frappes sur 130 | Alertes en trop | Dont frottements | Précision | Rappel | F1 moyen |
|---|---:|---:|---:|---:|---:|---:|
| Initial recalibré | 114 | 143 | 52 | 44,4 % | 87,7 % | 0,565 |
| Négatifs supplémentaires | 117 | 144 | 51 | 44,8 % | 90,0 % | 0,574 |
| Profil normalisé | 102 | 100 | 21 | 50,5 % | 78,5 % | 0,582 |
| Confirmation | 87 | 68 | 16 | 56,1 % | 66,9 % | 0,574 |

Précision et rappel agrégés, F1 moyen par vidéo. Écarts types du F1
entre films respectivement 0,181, 0,177, 0,162 et 0,129. La confirmation
réduit les alertes sur frottement de 69,2 % mais perd 27 frappes,
manque le rappel visé et ne gagne que 0,009 de F1. Parmi les 68 alertes
supplémentaires, 47 coïncident avec une annotation sans type, 16 avec
un frottement et 5 restent inexpliquées. Les annotations ne garantissent
pas l'absence de contact physique. CPU E7i hors extraction 15 ms.

Le classement des variantes change selon le lot. Garder les témoins
et écarter un remplacement systématique par le filtre. Pour E7j,
tester une confirmation avec un délai borné sur des enregistrements
séparés, en mesurant la latence et les frappes perdues. Comparer
également une confirmation par mouvement visuel localisé. Ces mesures
sur un seul corpus ne prouvent pas de généralisation hors collection.
204 tests locaux réussis. E7h et E7i reproduits hors chronométrage.


## 16 décembre 2026 — reprise E7j (protocole et implémentation)

PR 41 fusionnée, base ddca88bf43520aecfccc8ac0799f24cdd3a8c05d.
Le filtre E7i réduit les frottements mais perd 27 frappes sur 130.
E7j introduit une candidature temporaire et une confirmation causale
audio ou audiovisuelle. Voir [protocole](RESEARCH.md) et
[implémentation](../delayed_confirmation.py). Tests unitaires
d'invariance par préfixe, expiration, réfractaire et horodatage.
Aucune mesure E7j sur films à ce stade. Le réseau du runtime local
ne résout pas github.com et les vidéos ne sont pas accessibles via
le téléchargement web. Le diagnostic peut être exécuté avec les
médias E7i disponibles; validation indépendante ensuite. Ne pas
fusionner avant contrôles et ne pas annoncer un résultat expérimental
non mesuré. E1n et E4o restent ouverts.


### E7j — résultats exploratoires sur les quatre films E7i

[Rapport par film et latences](../reports/e7j.json).
[Exécution CPU](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49763812843).
Treize vidéos filmées Greatest Hits, six d'entraînement, trois de
validation et quatre de test E7i réutilisées. Les SHA-256 des 13 médias
correspondent à E7i; les empreintes des images décodées peuvent
différer selon FFmpeg. Les scores du témoin E7i (appariés, extras,
F1 par film) sont exactement reproduits. Python 3.11.18,
PyTorch 2.7.1+cpu, FFmpeg 8.0.1-3ubuntu2, scikit-learn 1.8.0.
Les deux modèles bornés choisissent 50 ms et un seuil de 0,20
sur validation seule. À délai nul, seuil de 0,20 pour le profil
et de 0,15 pour la fusion.

| Méthode | Frappes / 130 | Extras | Frottements | Précision | Rappel | F1 moyen | Délai médian (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initial | 114 | 143 | 52 | 44,4 % | 87,7 % | 0,565 | 46,7 |
| E7i / profil instantané | 87 | 68 | 16 | 56,1 % | 66,9 % | 0,574 | 83,4 |
| Profil borné | 97 | 75 | 17 | 56,4 % | 74,6 % | 0,617 | 82,1 |
| Fusion instantanée | 90 | 67 | 13 | 57,3 % | 69,2 % | 0,583 | 83,5 |
| Fusion bornée | 91 | 66 | 11 | 58,0 % | 70,0 % | 0,607 | 82,3 |

Profil borné: +0,052 de F1 face à l'initial et +0,044 face au
profil instantané, −67,3 % d'alertes sur frottement. Le rappel
manque le seuil préfixé de 75 % d'une frappe (98 nécessaires).
Fusion bornée: +0,043 de F1 face à l'initial et +0,024 face
à la fusion instantanée, −78,8 % de frottements mais rappel
70 %. F1 inférieur de 0,010 au profil borné; hypothèse d'un
bénéfice visuel rejetée sur ce diagnostic. Aucun des deux ne
satisfait tous les critères. Attente médiane et maximale des
alertes émises proches de 33,4 ms pour les deux, cadence native.
Le délai médian depuis l'annotation n'est pas la latence matérielle.
Les 130 frappes annotées sont séparées d'au moins 200 ms;
le réfractaire ne limite pas intrinsèquement le rappel sur ces
films, mais des alertes parasites peuvent bloquer des frappes.
Diagnostic post hoc sur les annotations, aucun changement de seuil.

CPU du classement, du calibrage et des métriques 65,0 ms;
somme du CPU Python de chargement/extraction 3,45 s
(hors CPU des sous-processus FFmpeg, hors téléchargements).
213 tests CI réussis, dont neuf nouveaux tests de causalité.
Contrôle local complémentaire sur 100 flux de scores synthétiques
de 1 200 instants (graines 0–99, cadence 30 Hz, deux suites
indépendantes uniformes sur [−0,5; 0,5], seuils 0,20):
équivalence à délai nul et 1 000 vérifications de préfixe
(coupures 1, 17, 100, 501, 1199 pour 50 et 100 ms),
0,245 s CPU indicatif. Ce contrôle n'évalue pas la perception.

Exécution GitHub bornée; le premier essai s'est arrêté sur
FFmpeg absent, corrigé avant toute mesure. Aucun média archivé;
le workflow temporaire est restauré à la version initiale.
Le rapport provient du second essai, réussi; une seule mesure
E7j, pas de reproduction indépendante. Les quatre vidéos étaient
connues, aucune preuve de généralisation ni de compréhension
causale. Conserver le profil instantané et le détecteur initial
comme témoins. Prochaine expérience E7k: tester les réglages
gelés sur des enregistrements inédits, puis comparer une
preuve visuelle localisée et un contrôle à visuel décalé à
modèle audio constant. Ne pas augmenter le délai ni abaisser
le seuil en fonction de ces quatre films.


## E7k — protocole de transfert gelé

Reprise PR 42. Implémentation de frozen_transfer.py et d'une sélection
déterministe d'exemples annotés (transfer_samples.py), tests de
duplication et d'intégrité. Protocole E7k inscrit avant les mesures.
Aucune mesure E7k à ce stade. Ne pas modifier les seuils E7j.


### E7k — résultat sur six enregistrements inédits

[Rapport complet](../reports/e7k.json), [annotations dérivées](../e7k_times.json),
[exécution CPU](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49765173253).
Sélection fixée avant mesure: six nouveaux films du même corpus,
166 frappes évaluables, six films d'entraînement historiques.
Empreintes des médias d'entraînement identiques, aucun doublon exact
des médias de test avec les 19 films E7h/i/j ni entre eux.
Des réencodages ou des scènes similaires restent possibles.
Les annotations sont dérivées des fichiers originaux *_times.txt,
CC BY 4.0, auteurs et provenance dans RESEARCH.md et le rapport.

| Méthode | Frappes / 166 | Extras | Frottements | Précision | Rappel | F1 moyen ± écart type | Délai médian (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initial | 127 | 186 | 37 | 40,6 % | 76,5 % | 0,524 ± 0,143 | 45,8 |
| Profil instantané | 107 | 93 | 7 | 53,5 % | 64,5 % | 0,544 ± 0,211 | 85,2 |
| Profil borné | 111 | 107 | 11 | 50,9 % | 66,9 % | 0,545 ± 0,197 | 85,2 |
| Fusion instantanée | 91 | 84 | 8 | 52,0 % | 54,8 % | 0,495 ± 0,203 | 86,1 |
| Fusion bornée | 80 | 81 | 9 | 49,7 % | 48,2 % | 0,449 ± 0,199 | 86,0 |

Hypothèses E7j non confirmées. Profil borné: +0,022 de F1 par
rapport au détecteur initial, +0,0013 par rapport au profil instantané,
−70,3 % de frottements; rappel insuffisant de 66,9 %. Fusion bornée:
−0,096 de F1 face au profil borné, −0,045 face à sa propre version
instantanée. Les deux variantes bornées échouent aux critères.
Le profil borné gagne sur quatre films face à l'initial, mais perd sur
deux; sur 2015-10-06-21-19-34-14, seuls 7/36 impacts appariés contre
13/36 pour l'initial (3/36 en fusion bornée). Il ne faut pas conclure
à une supériorité générale de la fusion ni de l'attente.
Délai maximum de candidature observé 33,4 ms pour les deux variantes
bornées. CPU de classement et métriques 9,64 ms; somme CPU Python
de chargement/extraction 3,85 s (hors sous-processus FFmpeg et réseau).
Python 3.11.18, PyTorch 2.7.1+cpu. 222 tests CI réussis.
Une exécution réelle, pas de reproduction indépendante.
Aucun média inclus; workflow temporaire restauré après mesure.

E7l à tester: isoler la contribution de l'image par un contrôle de
désynchronisation causale d'une seconde avec modèle audio et seuils
identiques. Pour la localisation, comparer la différence brute à un
résidu après compensation de translation globale, agréger les
changements par blocs et mesurer la concentration spatiale. Ajouter
des témoins sur mouvement de caméra, frottement et contact hors champ.
Utiliser les films E7k seulement pour diagnostic ou développement,
réserver de nouveaux films pour toute revendication de transfert.
Ne pas supprimer les méthodes audio ni retoucher E7k après coup.


## E7l — protocole de mouvement local

Reprise PR 43. Descripteurs de blocs sur support commun, compensation
de translation et intervention visuelle retardée à poids fixes.
Protocole avant mesure dans RESEARCH.md. Tests synthétiques du
mécanisme, pas de preuve de perception réelle. Aucune mesure E7l
à ce stade. Le diagnostic utilise les films E7k connus.


### E7l — résultat du diagnostic spatial et temporel

[Rapport](../reports/e7l.json),
[exécution CPU](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49767113827).
Mêmes douze enregistrements E7k, empreintes SHA-256 vérifiées,
six films d'entraînement et six films de diagnostic déjà connus,
166 frappes évaluables. Les trois témoins E7k (initial,
profil borné, fusion bornée) reproduisent exactement les appariements,
extras et F1 de chaque film. Aucune recalibration. Python 3.11.18,
PyTorch 2.7.1+cpu. Les modèles ont 6, 16 ou 20 coefficients
(son initial, profil, fusions). Aucun encodeur JEPA entraîné.

| Méthode | Frappes / 166 | Extras | Frottements | Rappel | F1 moyen ± écart type | AUC frappe/frottement |
|---|---:|---:|---:|---:|---:|---:|
| Initial | 127 | 186 | 37 | 76,5 % | 0,524 ± 0,143 | 0,341 |
| Profil borné | 111 | 107 | 11 | 66,9 % | 0,545 ± 0,197 | 0,755 |
| Fusion historique | 80 | 81 | 9 | 48,2 % | 0,449 ± 0,199 | 0,735 |
| Fusion historique, image retardée | 82 | 75 | 7 | 49,4 % | 0,460 ± 0,192 | 0,683 |
| Blocs bruts | 89 | 86 | 9 | 53,6 % | 0,476 ± 0,233 | 0,703 |
| Blocs compensés | 89 | 86 | 9 | 53,6 % | 0,476 ± 0,233 | 0,703 |
| Blocs bruts/compensés, image retardée | 86 | 77 | 8 | 51,8 % | 0,468 ± 0,211 | 0,686 |

Le descripteur par blocs gagne 0,0265 de F1 face à la fusion
historique mais perd 0,0696 face au profil sonore. Rappel sous 75 %.
La compensation sélectionne exclusivement (0,0) sur les douze
films aux instants retenus par le masque audio; les scores des
blocs bruts et compensés sont identiques. Impossible de conclure
à l'utilité de la compensation sur des mouvements de caméra réels;
cela ne prouve pas l'absence de tels mouvements dans les films.
Les tests synthétiques montrent que les translations entières
de faible amplitude sont compensées et qu'une modification locale
reste visible. Sur les films, le choix nul peut refléter la faible
résolution, les mouvements subpixel, le coût de déplacement ou
les propriétés des scènes. Ces causes ne sont pas isolées.

La synchronie des blocs gagne 0,0078 de F1 face au retard
d'une seconde, en deçà des 0,02 exigés. La fusion historique
retardée obtient même un meilleur F1 (+0,0107). Les AUC
synchronisées sont supérieures aux versions retardées, mais
cela ne suffit pas à démontrer l'utilité de la vision en flux.
Tous les critères conjoints échouent. Conserver les témoins.
Les alertes de frottement sont des appariements aux annotations,
pas une mesure exhaustive des contacts réels.

Coût CPU du classement et des métriques 15,0 ms; extraction
visuelle cumulée 0,530 s sur douze films (incluse dans
3,573 s de CPU Python d'extraction totale, hors FFmpeg et réseau).
230 tests CI réussis, huit nouveaux. Une seule exécution
E7l, sans reproduction indépendante. Aucun média inclus;
workflow temporaire restauré après mesure.

E7m proposé: séparer les voies audio et visuelle au lieu de
laisser une fusion linéaire rejeter systématiquement des frappes.
Tester une correction résiduelle bornée du score audio, avec
poids appris uniquement sur entraînement, éventuellement nul,
et comparer au score audio inchangé et à un visuel retardé.
Préfixer seuils et critère de sélection sur validation E7h,
puis tester sur un lot de films inédit. Le déplacement global
devra être évalué séparément sur des clips de caméra mobile
et des perturbations synthétiques de translation fractionnaire.


## E7m — correction résiduelle du score sonore

Reprise PR 44. Protocole avant mesure dans RESEARCH.md. Correction
visuelle à quatre coefficients, résidus audio hors film, borne choisie
sur validation avec repli exact sur audio. Nouveau lot sélectionné
sans scores et contrôlé par empreintes. Aucune mesure E7m à ce stade.


### E7m — résultat sur six nouveaux fichiers, repli audio sélectionné

[Rapport](../reports/e7m.json), [annotations](../e7m_times.json),
[exécution CPU](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49768207708).
Quinze vidéos: six d'entraînement et trois de validation historiques,
six fichiers de test nouveaux selon les identifiants et SHA-256,
101 frappes évaluables. Les empreintes des neuf fichiers historiques
sont identiques. Les six empreintes de test sont distinctes et
absentes des 25 médias E7h/i/k. Attention: deux nouveaux identifiants
partagent une date et seconde de capture avec des identifiants
historiques (2015-09-24-15-32-09 et 2015-09-23-16-13-51).
L'indépendance des scènes et des sessions d'enregistrement n'est
donc pas démontrée; ne pas qualifier ce lot de validation indépendante
au niveau des scènes. Même collection, annotations dérivées CC BY 4.0,
attribution/provenance dans RESEARCH.md et rapport.

Sur validation, les quatre bornes donnent:

| Borne | F1 moyen | Rappel |
|---:|---:|---:|
| 0 | 0,6819 | 85,7 % |
| 0,05 | 0,6742 | 81,8 % |
| 0,10 | 0,6742 | 81,8 % |
| 0,20 | 0,6772 | 81,8 % |

Borne zéro sélectionnée avant test; aucune amélioration de F1
et perte de rappel de 3,9 points pour toutes les bornes non nulles.

| Méthode | Frappes / 101 | Extras | Frottements | Précision | Rappel | F1 moyen ± écart type |
|---|---:|---:|---:|---:|---:|---:|
| Initial | 84 | 211 | 69 | 28,5 % | 83,2 % | 0,285 ± 0,257 |
| Profil audio / sélection | 77 | 98 | 27 | 44,0 % | 76,2 % | 0,378 ± 0,275 |
| Fusion par blocs | 72 | 88 | 25 | 45,0 % | 71,3 % | 0,380 ± 0,257 |
| Correction fixe 0,10 | 73 | 87 | 24 | 45,6 % | 72,3 % | 0,376 ± 0,274 |
| Correction fixe, visuel retardé | 71 | 90 | 23 | 44,1 % | 70,3 % | 0,372 ± 0,270 |

Les résultats sélectionnés et retardés à borne zéro sont exactement
identiques au profil audio par film (vérification du rapport).
Le profil audio réduit les extras de 53,6 % face à l'initial et
conserve le seuil de rappel de 75 %. La fusion directe gagne seulement
0,0029 de F1 face au profil audio et perd 4,95 points de rappel.
La correction fixe perd quatre frappes et ne gagne pas en F1.
Son avantage sur le visuel retardé est de 0,0048 de F1, sous le
critère 0,02. Hypothèse E7m de bénéfice visuel rejetée; le repli
vers l'audio fonctionne comme prévu. Le mécanisme choisit une
borne globale sur validation, non une confiance par événement.
Les quatre coefficients visuels sont non nuls mais leur correction
moyenne est négative sur les six films de test (voir rapport).
Cela motive un diagnostic de dérive, pas un ajustement sur ce test.
Le nombre de frappes par film varie fortement; le F1 macro donne
le même poids à un film avec une frappe qu'à un film avec beaucoup
de frappes. Ne pas comparer directement les F1 de lots différents.

Python 3.11.18, PyTorch 2.7.1+cpu; CPU de classement, ajustement
et métriques 27,3 ms, extraction visuelle 1,188 s cumulés,
CPU Python total d'extraction 6,531 s (hors FFmpeg et réseau).
238 tests CI réussis, huit nouveaux. Une exécution expérimentale,
sans reproduction indépendante. Aucun média inclus. Workflow
temporaire restauré après mesure.

Décision: conserver le profil audio et le mécanisme de repli comme
références, ne pas multiplier les variantes de fusion sur les mêmes
événements. Proposer E8a, apprentissage autosupervisé d'un petit
prédicteur intermodal: prédire un code audio futur à partir d'un
contexte visuel causal et/ou audio, avec cible fixe non effondrée,
témoin audio seul, visuel retardé et copie, séparation par session
de capture avant tout ajustement, métriques d'erreur et de dispersion.
Ce sera une expérience de prédiction distincte du classement E7,
sans hypothèse de compréhension physique déjà acquise. Réserver
des sessions réellement inédites et vérifier que les identifiants
de capture et les empreintes n'indiquent pas de recouvrement.


## E8a — protocole prédictif sans étiquettes

Reprise PR 45. Cible spectrale fixe, prévision à 100/300 ms,
témoins unimodaux et retardés, séparation par dates de capture.
Protocole avant mesure dans RESEARCH.md. Aucun résultat à ce stade.


### E8a — résultats de prévision sans annotations sur six dates inédites

[Rapport complet](../reports/e8a.json), [manifeste](../e8a_manifest.json),
[exécution CPU](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49769574124).
Six films historiques d'entraînement (cinq dates), six films de test
de six dates distinctes jamais utilisées par E7h/i/k/m. Aucune
date commune entre entraînement et test, empreintes des six fichiers
d'entraînement identiques, aucun doublon SHA-256 des douze films
ni des tests avec les médias E7h/i/k/m. Les dates ne prouvent pas
l'indépendance des objets, lieux ou appareils. Même collection
Greatest Hits, aucun média redistribué. 6960 fenêtres d'apprentissage
par horizon; 6328 fenêtres de test à 100 ms et 6316 à 300 ms.
Les fenêtres consécutives sont corrélées; le film est l'unité
de comparaison, pas chaque fenêtre. Aucune annotation d'événement
utilisée pour apprendre ou mesurer.

MSE sur les cinq dimensions spectrales standardisées exclusivement
sur entraînement, moyenne ± écart type entre les six films.

| Méthode | +100 ms | +300 ms |
|---|---:|---:|
| Moyenne d'entraînement | 0,910 ± 0,202 | 0,911 ± 0,203 |
| Copie du code courant | 1,061 ± 0,164 | 1,907 ± 0,555 |
| Audio seul | 0,722 ± 0,130 | 0,842 ± 0,150 |
| Vision seule | 1,022 ± 0,249 | 1,035 ± 0,313 |
| Fusion synchronisée | 0,828 ± 0,185 | 1,058 ± 0,372 |
| Fusion entraînée avec vision retardée | 0,819 ± 0,185 | 1,065 ± 0,292 |
| Fusion, intervention retardée à poids fixes | 0,831 ± 0,172 | 1,061 ± 0,381 |
| Vision, intervention retardée à poids fixes | 1,014 ± 0,223 | 1,048 ± 0,302 |

À 100 ms, l'audio seul réduit la MSE moyenne de 31,9 % face à
la copie et de 20,6 % face à la moyenne d'entraînement (rapports
des moyennes). À 300 ms, réductions respectives de 55,9 % et
7,6 %. La fusion accroît l'erreur relative moyenne par film de
13,96 % face à l'audio à 100 ms (un seul film gagnant sur six)
et de 23,17 % à 300 ms (aucun film gagnant). Face au contrôle
à poids fixes retardé, gains relatifs de 0,60 % et 0,13 %;
face au modèle entraîné avec retard, pertes de 1,51 % et
1,80 %. L'hypothèse principale de gain multimodal est rejetée.
La fusion bat la copie sur six films à 100 ms, mais pas le
meilleur témoin. Les comparaisons entre moyennes et moyennes
de ratios ne sont pas interchangeables.

Dispersion intra-film moyenne des cibles 0,7855 et 0,7869,
des prédictions audio 0,1937 et 0,0755, des prédictions de
fusion 0,2117 et 0,1504, pour les deux horizons. La fusion
atteint le seuil préfixé de dispersion de 5 % de la cible
(26,95 % et 19,11 %); cela ne prouve pas une bonne représentation
ni une absence de collapse d'un encodeur appris, car la cible
est fixe. La vision seule est moins dispersée (0,0620/0,0330)
et ne bat pas la moyenne. Paramètres ajustés par horizon:
80 audio, 485 vision, 560 fusion, intercepts inclus; les
statistiques de normalisation sont stockées séparément.
Ridge déterministe, pas de graines; aucun encodeur JEPA appris.

Python 3.11.18, PyTorch 2.7.1+cpu, un fil. CPU d'ajustement
et métriques 76,9 ms; somme CPU Python d'extraction 9,30 s,
hors FFmpeg et réseau. 244 tests CI réussis, six nouveaux.
Une exécution expérimentale, sans reproduction indépendante.
Workflow temporaire restauré après mesure.

Décision E8b: conserver E8a comme référence de prévision et
ne pas optimiser sur ces six films. Tester une cible relative
au code sonore courant plutôt que son niveau absolu, avec
un témoin de variation nulle et un témoin audio seul de même
capacité. Attention: une simple soustraction inversible
suivie d'une régression linéaire peut être équivalente à
la prédiction absolue; prévoir une ablation mathématique
et des caractéristiques visuelles temporelles, plutôt qu'une
simple reformulation du problème. Réserver de nouvelles dates
pour la validation finale; mesurer dispersion et coût. Ce
résultat ne démontre ni représentation commune ni causalité.


## E8b — protocole de dynamique relative

Reprise PR 46. Code de variation sonore, descripteurs temporels
sans apparence, témoin audio à même nombre de coefficients,
ablation d'équivalence affine. Protocole avant mesure dans
RESEARCH.md. Aucun résultat à ce stade.


### E8b — dynamique relative: résultats et ablation affine

[Rapport](../reports/e8b.json), [manifeste](../e8b_manifest.json),
[exécution CPU](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49770963585).
Six films historiques d'entraînement et six films de test de six
dates inédites par rapport à E7h/i/k/m et E8a. Aucune date commune
avec l'entraînement; empreintes des six films historiques conformes,
douze empreintes distinctes, aucun test déjà présent dans ces rapports.
Les dates ne prouvent pas l'indépendance des lieux ou objets.
Même collection Greatest Hits, sans annotations d'événements.
6960 fenêtres d'apprentissage par horizon, 5058/5028 fenêtres de
test à 100/300 ms; fenêtres corrélées, comparaison par film.

MSE de variation du code sonore, standardisée sur entraînement
seul, moyenne ± écart type entre les six films. Cette métrique
diffère de la MSE absolue E8a; ne pas comparer les valeurs entre
expériences. Tous les témoins E8b utilisent les mêmes cibles.

| Méthode | +100 ms | +300 ms |
|---|---:|---:|
| Variation nulle | 0,995 ± 0,412 | 1,083 ± 0,590 |
| Moyenne de variation | 0,995 ± 0,412 | 1,083 ± 0,590 |
| Audio absolu E8a, converti en variation | 0,703 ± 0,257 | 0,423 ± 0,149 |
| Audio relatif | 0,949 ± 0,432 | 0,683 ± 0,356 |
| Audio relatif à capacité égale | 0,858 ± 0,317 | 0,667 ± 0,315 |
| Mouvement seul | 1,003 ± 0,436 | 1,074 ± 0,590 |
| Fusion relative | 0,942 ± 0,429 | 0,680 ± 0,364 |
| Fusion entraînée avec retard | 0,953 ± 0,434 | 0,683 ± 0,355 |
| Fusion, intervention retardée | 0,967 ± 0,444 | 0,685 ± 0,354 |

À 100 ms, la fusion gagne seulement 0,79 % en moyenne relative
par film face à l'audio relatif (4/6 films), 1,15 % face au
modèle entraîné avec retard (4/6), 2,55 % face au contrôle
à poids fixes (5/6). Elle perd 7,46 % face à l'audio de même
capacité et 30,89 % face à l'audio absolu (0/6 films).
À 300 ms, gain relatif de 0,76 % face à l'audio relatif,
perte de 0,95 % face à l'audio de même capacité et de 56,31 %
face à l'audio absolu (0/6 films). Gains définis par
1 - MSE_fusion/MSE_témoin, moyennés par film. Aucun critère
conjoint de bénéfice visuel n'est atteint. Le meilleur témoin
garde le niveau audio absolu; retirer cette information nuit
ici aux prévisions. Le descripteur de mouvement seul ne dépasse
pas la variation nulle à 100 ms.

Ablation affine sans régularisation en float64: l'écart maximal
entre prévision directe et prévision de variation reconstruite
est inférieur à 7e-13 sur les deux horizons. Cela confirme
numériquement l'équivalence prévue avec le même espace d'entrées.
Le changement de caractéristiques et la régularisation, non la
seule reformulation de la cible, sont les différences pertinentes.
Les coefficients ajustés, intercepts inclus, sont 80 pour audio
absolu, 55 pour audio relatif, 65 pour mouvement seul, 115 pour
audio enrichi et chaque fusion. Dispersion cible 0,9947/1,0828,
fusion 0,1017/0,3425, audio absolu 0,3566/0,5751. Le seuil
de dispersion de fusion est atteint sans bénéfice prédictif.
Aucun encodeur appris, aucune preuve de représentation commune.

Python 3.11.18, PyTorch 2.7.1+cpu, un fil; CPU de l'ajustement
et des métriques (dont ablation affine) 50,2 ms, extraction
cumulée CPU Python 7,55 s hors FFmpeg et réseau. 250 tests CI
réussis, six nouveaux. Une seule exécution expérimentale,
sans reproduction indépendante. Workflow temporaire restauré;
aucun média stocké.

Décision E8c: ne pas poursuivre les variantes de caractéristiques
manuelles relatives seules. Conserver l'audio absolu comme
référence forte et tester un petit encodeur visuel temporel appris
sur une cible audio fixe, avec correction résiduelle du prédicteur
audio, contrôles audio à capacité égale et image retardée.
Tester d'abord l'information visuelle sur données synthétiques
contrôlées où elle est nécessaire, puis sur films réels avec
dates réservées et plusieurs graines. Ne pas optimiser sur
E8a/E8b; mesurer dispersion latente, coût et gains par film.
Cette proposition reste à implémenter et tester.


## E8c — protocole d'encodeur temporel appris

Reprise PR 47. Correction neuronale du résidu audio à cible fixe,
témoin de même nombre de paramètres, trois graines et contrôle
positif synthétique préalable. Protocole avant mesure dans
RESEARCH.md. Aucun résultat à ce stade.


### E8c — résultat synthétique, évaluation réelle bloquée

[Rapport synthétique](../reports/e8c.json),
[exécution CPU](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49776275217).
2048 trajectoires d'apprentissage (graine 100), 1024 de test (200);
trois initialisations 801, 802, 803 sur le même lot de test.
MSE standardisée sur entraînement, moyenne sur les trois graines:

| Méthode | MSE |
|---|---:|
| Moyenne | 0.998432 |
| Audio ridge | 0.788961 |
| Audio résiduel neuronal | 0.797487 |
| Vision résiduelle ridge | 0.020603 |
| Vision résiduelle neuronale | 0.009888 |
| Vision permutée à poids fixes | 1.597948 |

MSE vision neuronale par graine: 0.009372, 0.010283, 0.010010.
Gains relatifs face à audio ridge: 98.81 %, 98.70 %, 98.73 %.
Dispersion moyenne du latent par graine: 0.5687, 0.5372, 0.6499.
Huit dimensions actives sur huit pour chaque graine (écart type >0,05);
cela ne mesure pas leur indépendance ni le rang effectif.
Le contrôle positif préfixé passe. 2501 paramètres neuronaux
dans chaque résidu, plus les 80 du témoin audio gelé.
CPU total synthétique 1,203 s, Python 3.11.18, PyTorch 2.7.1+cpu,
un fil; les temps individuels incluent l'initialisation d'Adam.
Une seule exécution sur ce lot, pas une reproduction indépendante.

Limite majeure identifiée après écriture du protocole et avant
lecture des résultats: la position initiale horizontale est
dans [2,5]; après deux déplacements unitaires, la position finale
est dans [0,3] ou [4,7] selon la direction. Une seule image finale
suffit donc à déterminer le signe. Le contrôle démontre l'usage
d'un signal visuel, pas l'apprentissage nécessaire de l'ordre
temporel. Ne pas revendiquer une compréhension de la dynamique
sur cette base. Les graines modifient l'initialisation, pas le
lot de trajectoires de test. La permutation est un contrôle
de dépendance visuelle, pas un contrôle spécifique de l'ordre.

Premier essai CI arrêté avant toute mesure par une erreur de
fixture: écriture dans une vue expand de tenseur; corrigée par
clone sans modifier modèle, données ni critères. Second essai:
256 tests unitaires réussis et expérience de référence réussie,
contrôle synthétique réussi; téléchargement de la page source
Greatest Hits interrompu par URLError timeout de 20 s.
Aucun média réel chargé, aucun score réel E8c. Rapport synthétique
archivé; workflow temporaire restauré. Pas de relance répétée
sur une source indisponible. Le code réel reste disponible pour
une reprise ultérieure selon le protocole enregistré.

Prochaine étape E8d: contrôle temporel strict à positions
marginales uniformes (translation sur grille périodique ou
trajectoires appariées inversées), témoin image unique, témoin
ordre inversé et permutation, plusieurs graines de données.
Fixer un critère de gain sur le meilleur témoin d'image unique
avant toute mesure. Conserver E8c comme contrôle positif
limité. Reprendre le test réel à dates réservées lorsque la
source répond, sans changer l'échantillonnage selon les scores.
Aucun encodeur joint JEPA validé ni bénéfice visuel réel établi.


## E8d — protocole de contrôle temporel strict

Reprise PR 48. Paires temporelles inversées et marges statiques
exactement équilibrées; témoins image unique et moyenne; comparaison
MLP historique et relation antisymétrique apprise. Protocole avant
mesure dans RESEARCH.md. Aucun résultat à ce stade.


### E8d — résultats du contrôle temporel strict

[Rapport par graine](../reports/e8d.json),
[exécution CPU](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49789102994).
Trois jeux indépendamment générés (graines 9101–9103), chacun
3072 trajectoires d'entraînement et 1152 de test, groupes de
nuisances disjoints, mêmes 48 positions et deux directions.
Les contrôles unitaires vérifient les marges statiques exactes
à chaque instant, les paires inversées, l'audio apparié et la
moyenne indépendante du sens (à l'arrondi près). Pas d'évaluation
sur une géométrie ou une loi physique inédite.

| Méthode | MSE moyenne (3 graines) |
|---|---:|
| audio_ridge | 0.806134 |
| vision_linear | 0.806137 |
| audio_neural | 0.802787 |
| static_0 | 0.807004 |
| static_1 | 0.806814 |
| static_2 | 0.806635 |
| static_mean | 0.806958 |
| ordered | 0.012778 |
| ordered_reversed | 3.189165 |
| ordered_permuted | 1.564746 |
| relation | 0.009995 |
| relation_reversed | 3.198402 |
| relation_permuted | 1.570118 |

Les deux réseaux ordonnés satisfont tous les critères préfixés
sur les trois graines. La MSE relationnelle diminue de
98.76 % face au ridge audio et de
21.78 % face au MLP temporel E8c
(rapports des moyennes). Gain minimal face aux cinq témoins
du protocole, par graine, réseau relationnel:
98.57 %, 99.10 %, 98.61 %.
MLP ordonné:
98.26 %, 98.68 %, 98.29 %.
Tous les témoins statiques et le ridge visuel restent proches
de l'audio seul. La relation antisymétrique comporte 936 paramètres
contre 2501 pour le MLP, réduction de 62,57 % (hors ridge
commun de 80 coefficients). Avec ce ridge, totaux ajustés
1016 et 2581, hors statistiques de normalisation. La baisse
du nombre de paramètres n'établit pas à elle seule une baisse
de mémoire totale, de FLOPs ou de latence.

Dispersion latente relationnelle par graine:
0.6219, 0.6071, 0.7630.
Rang effectif entropique:
1.1215, 1.1142, 1.0136.
Huit coordonnées actives, mais rang proche de 1, cohérent
avec l'unique facteur directionnel de la cible. Ne pas
interpréter huit coordonnées actives comme huit concepts
indépendants. La corrélation des corrections après inversion
est -1 pour la relation, par construction; le MLP non
contraint apprend une corrélation proche de -1. Les scores
inversés élevés ne sont pas un test de robustesse à une
perturbation innocente: inverser l'ordre change ici le sens
réel. La permutation est un contrôle négatif à poids fixes.

Python 3.11.18, PyTorch 2.7.1+cpu, un fil, CPU cumulé des trois
essais 5.167 s (toutes variantes et métriques, pas de
mesure isolée par architecture). 262 tests CI réussis, six
nouveaux. Une exécution expérimentale, sans reproduction
indépendante. Le workflow temporaire est restauré après mesure.

Conclusion: usage de l'ordre temporel démontré sur cette
tâche synthétique appariée; la relation antisymétrique est
une hypothèse architecturale utile ici. Aucun résultat sur
vidéos réelles E8c/d, aucun encodeur JEPA joint validé.
La direction est un facteur binaire, le monde périodique
est connu, le modèle est supervisé par une cible fixe
générée automatiquement, et l'antisymétrie est imposée.
Ne pas extrapoler à des mouvements naturels, accélérations,
occlusions ou événements irréversibles.

Suite E8e proposée: éprouver une représentation temporelle
contenant une voie symétrique (état, vitesse absolue) et une
voie antisymétrique (sens), à budget contrôlé, avec cibles
qui ne changent pas toutes de signe par inversion, vitesses
et positions réservées, et témoins à image unique. Mesurer
le rang, les erreurs par facteur et l'efficacité réelle.
Reprendre E8c réel lorsque la source est accessible, en
gardant les dates et critères réservés. Aucun ajustement
des réglages E8d sur ces résultats.


## E8e — protocole de double parité temporelle

Reprise PR 49. Cible à cinq facteurs pairs/impairs,
positions centrales et vitesse réservées, réseau à deux voies
et témoin MLP presque identique en nombre de paramètres.
Protocole avant mesure. Aucun résultat à ce stade.


### E8e — résultats : double parité, transfert insuffisant

[Rapport par graine](../reports/e8e.json),
[exécution CPU](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49797746596).
Trois graines 9201–9203, chacune 3072 trajectoires d'entraînement,
1536 de test à centres impairs et vitesses connues, 768 de test
à centres impairs et vitesse 3 inconnue. Nuisances disjointes.
Le groupe est la source indépendante de nuisances; les trajectoires
appariées ne sont pas indépendantes. Les pixels des centres réservés
peuvent figurer dans les images extrêmes d'entraînement.

| Méthode | MSE centres réservés | MSE vitesse 3 |
|---|---:|---:|
| audio | 0.720015 | 2.638355 |
| static_0 | 1.132414 | 1.612488 |
| static_1 | 0.902473 | 3.159247 |
| static_2 | 1.131932 | 1.607190 |
| unordered | 0.957523 | 2.434849 |
| mlp | 1.418998 | 2.288978 |
| odd_only | 0.478904 | 2.147805 |
| dual | 0.657025 | 3.080560 |

Le critère conjoint échoue sur les trois graines. Sur centres
réservés, le réseau dual améliore le MLP à paramètres quasi égaux
de 53.70 % (rapport des moyennes), mais accroît la MSE face à
odd-only de 37.19 %.
Gains par graine face au meilleur statique:
25.32 %, 30.24 %, 22.52 %.
Gains face à odd-only:
-29.01 %, -39.35 %, -45.17 %.
La vitesse 3 est un échec d'extrapolation: dual fait moins bien
que l'audio seul et que le témoin odd-only. Ne pas choisir le
modèle dual sur ces résultats.

MSE par facteur sur centres réservés, moyenne des trois graines:

| Facteur | Audio | Odd-only | Dual | MLP |
|---|---:|---:|---:|---:|
| direction | 0.869395 | 0.146578 | 0.276881 | 1.316564 |
| signed_speed | 0.930983 | 0.436212 | 0.596301 | 1.399588 |
| speed | 0.610677 | 0.613088 | 0.540910 | 2.209383 |
| intensity | 0.551570 | 0.554357 | 0.856225 | 0.784084 |
| speed_intensity | 0.637452 | 0.644285 | 1.014807 | 1.385373 |

La vitesse absolue bénéficie modestement de la voie paire sur
centres réservés, mais l'intensité et l'interaction vitesse-intensité
se dégradent. L'augmentation du rang effectif ne suffit pas à
améliorer la prédiction. Rang effectif dual:
4.930, 5.705, 5.185.
Les 16 coordonnées actives ne sont pas 16 facteurs indépendants.
Erreur de parité maximale sur les deux lots:
6.553e-16.
La parité est garantie par architecture et ne démontre ni
compréhension physique ni apprentissage autonome des symétries.

Coût: 1523 paramètres dual, 1520 MLP, 936 odd-only, plus 80
coefficients ridge communs. CPU total des trois essais 3.705 s.
CPU moyen d'entraînement par modèle: dual 0.258 s,
MLP 0.120 s, odd-only 0.175 s.
Inférence moyenne sur 1536 exemples: dual
0.746 ms, MLP
0.184 ms,
odd-only 0.654 ms.
Mesures uniques par graine, sans échauffement séparé ni mesure de
mémoire; ratios de latence à considérer comme indicatifs.
Python 3.11.18, PyTorch 2.7.1+cpu, un fil. 268 tests CI réussis.
Une exécution, aucune reproduction indépendante, aucun média réel.
Workflow temporaire restauré.

Limites du protocole: la parité des positions centrales permet
un raccourci de vitesse aux extrémités, qui change de relation
entre entraînement et test. Ce biais est signalé avant mesure;
il interdit d'attribuer l'échec uniquement à la capacité du réseau.
La cible est artificielle, la géométrie périodique commune,
l'architecture E8d est contrainte à une correction impaire et ne
peut pas améliorer systématiquement les facteurs pairs équilibrés.
Le protocole n'isole pas le partage du projecteur de la voie paire
ni une éventuelle insuffisance d'optimisation.

Décision E8f: garder E8d comme référence pour la direction, ne
pas adopter dual comme architecture générale. Prévoir un encodeur
équivariant à la translation par convolution partagée ou par
corrélation circulaire entre codes spatiaux, avec ablations
de partage des voies et du mécanisme relationnel. Équilibrer
la distribution de position pour chaque vitesse et tester
des amplitudes et vitesses réservées, séparer interpolation et
extrapolation. Ajouter un témoin géométrique explicite pour
vérifier la difficulté intrinsèque. Préfixer les critères et
mesurer coûts/erreurs par facteur, sans réutiliser les graines de
test E8e pour sélectionner les réglages. Le réel E8c reste à
reprendre; aucune architecture JEPA jointe n'est validée.


## E8f — protocole et implémentation initiale

Corrélation spatiale partagée, ablation et témoin géométrique. Critères dans RESEARCH.md. Mesures non exécutées à ce stade. Prochaine action: tests et exécution CPU, puis archivage des résultats avant fusion.

### E8f — bilan CPU, critère rejeté sur 3/3 graines

[Rapport par graine et facteur](../reports/e8f.json) · [CI, 273 tests](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49810889961) · code ef8fcc72e6814740df7a77f7095e9f596080869d.
Commande `python spatial_correlation.py`. Python 3.11.18, torch 2.7.1+cpu,
un fil, 5,256 s CPU cumulées (initialisation Adam incluse). Une exécution.
Avant mesure, suppression du calcul inutile dans no_corr et ajout du
sous-ensemble 1,1 du mélange initial 0,55/1,1 (+30000). Les deux
évaluations sont dépendantes. MSE standardisées, moyennes simples.

| Modèle | Connues | Vitesse 2 | Mélange | 1,1 seule |
|---|---:|---:|---:|---:|
| audio | 0.93010 | 0.62421 | 1.06883 | 1.27936 |
| geometry | 0.21295 | 0.19774 | 0.23153 | 0.23295 |
| mlp | 0.83989 | 0.52813 | 0.91255 | 1.00584 |
| dual | 0.35540 | 0.64444 | 0.39280 | 0.40074 |
| odd | 0.62751 | 0.67654 | 0.77054 | 0.98648 |
| static_1 | 0.84436 | 0.53294 | 0.92616 | 1.01842 |
| corr | 0.82945 | 0.61660 | 0.94910 | 1.12560 |
| no_corr | 0.93646 | 0.62775 | 1.07187 | 1.28623 |

| Graine | corr | dual | rang corr | dimensions actives |
|---|---:|---:|---:|---:|
| 9301 | 0.83699 | 0.31883 | 3.271 | 0 |
| 9302 | 0.80465 | 0.23644 | 1.681 | 0 |
| 9303 | 0.84671 | 0.51092 | 2.052 | 3 |

Translation horizontale d'une case, erreur corr maximale < 6,1e-14
sur vitesses connues. Invariance insuffisante. 685 paramètres corr
contre 1523 dual, plus 80 pour le ridge audio commun. Le témoin
géométrique dispose explicitement de la règle de déplacement.
Chaque moitié de parité réutilise la même banque par construction.
4608 lignes train mais seulement 12 groupes audio indépendants
pour 15 entrées, six au test par lot. Les scores entre graines sont
donc sensibles au ridge. Le test connu conserve toutes les trajectoires,
seules les nuisances changent. La vitesse 2 active des décalages jamais
associés au signal en apprentissage. Aucune généralisation réelle établie.
Hypothèse suivante, tester l'amplitude et le centrage des corrélations.

### E8g — centrage et amplitude, succès limité aux vitesses connues

[Mesures](../reports/e8g.json) · [exécution E8g/h](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49811704276).
276 tests, E8g et E8h réussis techniquement avant l'arrêt réseau E8c
décrit ci-dessous. Python 3.11.18, PyTorch 2.7.1+cpu, un fil,
17,171 s CPU cumulées E8g. Même protocole que E8f avec nouveaux
tirages. Les moyennes comparent uniquement les modèles d'un même essai.

| MSE | Connues | Vitesse 2 | Mélange | 1,1 |
|---|---:|---:|---:|---:|
| audio | 0.87858 | 0.51138 | 0.99663 | 1.27071 |
| geometry | 0.15634 | 0.10298 | 0.12304 | 0.12811 |
| mlp | 0.79401 | 0.43570 | 0.81831 | 0.93293 |
| dual | 0.26973 | 0.76700 | 0.23764 | 0.25379 |
| odd | 0.59970 | 0.66926 | 0.71398 | 0.99124 |
| static_1 | 0.80757 | 0.44024 | 0.83504 | 0.95799 |
| corr | 0.72763 | 0.51644 | 0.81685 | 1.03891 |
| no_corr | 0.87722 | 0.51019 | 0.99574 | 1.27457 |
| raw_sum | 0.67676 | 0.51504 | 0.75665 | 0.97149 |
| centered_mean | 0.28191 | 1.02005 | 0.30867 | 0.44366 |
| centered_sum | 0.19617 | 1.66105 | 0.15354 | 0.17197 |

| Graine | Centré ×48 | Dual | Rang | Actives |
|---|---:|---:|---:|---:|
| 9401 | 0.15764 | 0.19781 | 3.316 | 16 |
| 9402 | 0.26142 | 0.35070 | 2.955 | 16 |
| 9403 | 0.16945 | 0.26068 | 3.108 | 16 |

Critère passé 3/3. Le centrage seul produit le plus gros gain,
le facteur 48 seul aide peu. Ensemble, baisse de 27,3 % face à dual
(rapport des moyennes). MSE direction 0,1335 contre 0,2498,
intensité 0,5026 contre 0,5038. Les 685 paramètres coûtent ici
1,010 s CPU d'entraînement moyen contre 0,293 s pour dual (1523).
La translation d'une case donne une erreur inférieure à 5e-15.
À vitesse 2 l'erreur augmente fortement, surtout sur intensité et
interaction. Ne pas adopter ce modèle pour une vitesse inconnue.
Rang effectif proche de 3 malgré 16 coordonnées actives.

### E8h — prévision causale sur quatre vidéos réelles

[Résultats et empreintes](../reports/e8h.json), même exécution.
1242 prédictions, FFmpeg 8.0.1, 0.077 s CPU Python
incluant la préparation mais excluant les processus FFmpeg.
Hashes des fichiers conformes à E1v-c, décodages différents de
l'ancien environnement. Les témoins utilisent les mêmes pixels.

| Film | Déplacements non nuls | MSE persistance | MSE mouvement | MSE inverse | Gain |
|---|---:|---:|---:|---:|---:|
| bikes.mp4 | 13/248 | 0.0044475 | 0.0049197 | 0.0052243 | -10.62 % |
| carphone_pristine.mp4 | 0/118 | 0.0001798 | 0.0001798 | 0.0001798 | 0.00 % |
| vtest.avi | 0/598 | 0.0003912 | 0.0003912 | 0.0003912 | 0.00 % |
| cockatoo.mp4 | 27/278 | 0.0035563 | 0.0037336 | 0.0050573 | -4.99 % |

Échec, gain moyen −3,90 %, zéro victoire. Seules 40 prévisions
changent. Le déplacement global entier est souvent nul à cette
résolution. Il bat l'inversion sur deux films mais y dégrade
la persistance. Ne pas en déduire que le mouvement local est inutile.

### E8c — reprise audiovisuelle réelle, critère rejeté

[Rapport par film et manifeste](../reports/e8c-real.json) ·
[exécution et 277 tests](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49812091453).
La page répond à nouveau. Premier essai arrêté au neuvième média
(2015-10-06-20-10-46-105.mp4, plus de 20 Mo) avant évaluation.
Même enveloppe totale de 240 Mo répartie entre douze fichiers,
maximum 60 Mo chacun. Aucun remplacement selon taille ou score.
Six films train (6960 fenêtres), six films test (6928 fenêtres)
de dates distinctes hors train, dont deux dates inédites et quatre
déjà rencontrées dans les expériences historiques. Contrôles de
doublons SHA-256 passés. Aucun média archivé. Même environnement
Python et torch, 4.628 s CPU Python hors FFmpeg.
MSE moyenne par film. Gains relatifs moyens par film de la correction
visuelle face à chaque témoin, avec victoires sur six.

| Graine | MSE visuelle | vs audio ridge | vs audio neuronal | vs retard 1 s | Dispersion |
|---|---:|---:|---:|---:|---:|
| 801 | 0.97537 | -25.74 % (1/6) | -21.84 % (1/6) | 0.52 % (5/6) | 0.01853 |
| 802 | 1.00551 | -31.35 % (2/6) | -24.06 % (1/6) | 0.48 % (5/6) | 0.01985 |
| 803 | 0.91037 | -17.82 % (3/6) | -11.15 % (3/6) | 0.06 % (4/6) | 0.01053 |

MSE audio ridge 0,79463, ridge visuel résiduel 0,99536.
Le faible avantage face au retard reste sous 1 % sur chaque graine.
Le résidu appris dégrade en moyenne l'audio seul sur chaque graine.
Trois initialisations sur les mêmes films, pas dix-huit films
indépendants. Les dates ne garantissent pas des lieux différents.
Conserver l'audio seul comme référence. Prévoir une validation
par film sur entraînement pour tester une pondération du résidu
avec possibilité de poids nul. Ces six films sont désormais utilisés,
les exclure de toute nouvelle confirmation indépendante.

### E8i — moments, interpolation réussie en synthétique

[Rapport par graine](../reports/e8i.json) · [280 tests et calcul](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49812403382).
Même environnement E8g. 27,334 s CPU cumulées, 365 paramètres
visuels plus 80 ridge, 1,812 s CPU d'entraînement moyen pour moment.
Moins de paramètres ne garantit pas une réduction du temps de calcul.

| MSE | Connues | Vitesse 2 | Mélange | 1,1 |
|---|---:|---:|---:|---:|
| audio | 0.85292 | 0.52662 | 0.91061 | 1.07881 |
| geometry | 0.16936 | 0.14753 | 0.13032 | 0.13034 |
| mlp | 0.77743 | 0.45826 | 0.78811 | 0.87898 |
| dual | 0.27600 | 0.51057 | 0.22931 | 0.23328 |
| odd | 0.58526 | 0.91180 | 0.64030 | 0.81315 |
| static_1 | 0.78818 | 0.46410 | 0.79807 | 0.88739 |
| corr | 0.72069 | 0.51271 | 0.75230 | 0.87027 |
| no_corr | 0.85326 | 0.52480 | 0.90511 | 1.06313 |
| centered_sum | 0.17716 | 1.45298 | 0.13163 | 0.13211 |
| moment | 0.16798 | 0.16203 | 0.13177 | 0.13692 |
| swap | 0.16401 | 0.16212 | 0.12540 | 0.12856 |

| Graine | Connues moment | Vitesse 2 moment | Vitesse 2 centré ×48 | Rang connu |
|---|---:|---:|---:|---:|
| 9501 | 0.19516 | 0.14869 | 1.24534 | 2.637 |
| 9502 | 0.20826 | 0.19210 | 1.46506 | 2.750 |
| 9503 | 0.10051 | 0.14529 | 1.64856 | 2.364 |

Succès 3/3, 16 actives par graine. Sur vitesse 2, baisse de 88,85 %
face au modèle centré et de 69,23 % face à audio (rapports des
moyennes). La géométrie explicite conserve la meilleure moyenne
sur cette vitesse. Le témoin swap est presque équivalent, ce qui
interdit d'attribuer le gain au seul ordre des distances. Le milieu
est préservé. Normalisation, énergie et tête changent aussi par
rapport à E8g. Le test porte sur un seul point périodique,
avec géométrie fournie et faible diversité de nuisances.
Aucune validation sur vidéo de ce modèle. Une exécution par protocole,
étendue inter-graines descriptive, aucune réplication indépendante.

Suite proposée E8j, dissocier énergie et moments, comparer à un
encodeur ponctuel gelé, varier la taille de grille et réserver
une vitesse hors milieu. Sur le réel, tester la pondération
du résidu E8c par validation interne séparée par film avant
une nouvelle confirmation. Maintenir le témoin audio et interdire
la réutilisation des tests E8c comme nouvelle confirmation.
Workflow standard restauré.

### E8j — transfert hors milieu, critère conjoint rejeté

[Mesures par graine et facteur](../reports/e8j.json) · [exécution CPU](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49830488072).
MSE standardisées, moyennes des graines 9601–9603. Train 1024 lignes,
tests 256 lignes chacun. Les groupes partagent leurs nuisances, les
lignes ne sont pas indépendantes. Décalages des graines de test
+10000, +20000, +30000, +40000 dans l'ordre des colonnes.

| Variante | 12 / v2 | 12 / v3 | 16 / v2 | 16 / v3 | Moyenne |
|---|---:|---:|---:|---:|---:|
| audio | 0.35132 | 0.49679 | 0.35633 | 0.49664 | 0.42527 |
| full | 0.03008 | 0.02676 | 0.03389 | 0.02782 | 0.02964 |
| swap | 0.20274 | 0.23311 | 0.17845 | 0.25017 | 0.21612 |
| no_energy | 0.08573 | 0.11217 | 0.08980 | 0.11331 | 0.10025 |
| no_moments | 0.30309 | 0.40371 | 0.30982 | 0.40269 | 0.35483 |
| frozen | 0.03032 | 0.02857 | 0.03320 | 0.03005 | 0.03053 |

Toutes les conditions sur les MSE passent dans 12/12 cas.
Le rang effectif à vitesse fixée varie de 1,261 à 1,581, sous 2
dans les douze cas. Critère global rejeté sur les trois graines.
MSE moyenne par graine du modèle complet 0,02630, 0,04138, 0,02123.
L'échange des coordonnées dégrade cette fois fortement la prédiction.
L'énergie et les moments contribuent tous deux. Ce résultat porte
sur la géométrie fournie et un point lumineux. Les tirages changent
entre largeurs, donc comparaison de largeur non appariée. Le modèle
gelé conserve presque toute la précision, ce qui limite ce qu'on
peut attribuer à l'apprentissage du projecteur.

Python 3.11.18, torch 2.7.1+cpu, un fil, 14,549 s CPU pour les
trois essais. 365 paramètres visuels dont 357 ajustés si gelé,
plus ridge 80. Première initialisation Adam comprise dans full.
Corrélation FFT vérifiée contre la somme directe. Les bras sans
énergie ou sans moments remplacent les entrées par zéro.

### E8k — réduire le poids du visuel aide face à E8c mais pas face à l'audio

[Résultats complets](../reports/e8k.json) · [exécution CPU](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49830174004).
Les douze fichiers, les pixels décodés et l'audio ont les mêmes
empreintes que dans E8c. Écart absolu maximal de MSE par film
sur les deux témoins communs inférieur à 0,000006. Cinq plis par date,
avec les deux films du 3 octobre 2015 toujours ensemble. Les poids
ont été recalculés indépendamment à partir des produits scalaires
et énergies archivés. MSE pondérée désigne ici la prédiction
audio corrigée par alpha fois le résidu visuel. Moyennes à poids
égaux par film, gains relatifs calculés avant agrégation.

| Graine | Alpha | MSE pondérée | vs audio | vs poids 1 | vs retard 1 s |
|---|---:|---:|---:|---:|---:|
| 801 | 0.06679 | 0.796831 | -0.282 % (3/6) | 13.408 % (5/6) | 0.042 % (5/6) |
| 802 | 0.18687 | 0.804847 | -1.662 % (2/6) | 15.384 % (4/6) | 0.089 % (4/6) |
| 803 | 0.19457 | 0.791541 | 0.015 % (4/6) | 10.498 % (3/6) | 0.029 % (4/6) |

MSE ridge audio 0,794625. Échec sur 3/3 graines. La pondération
globale atténue les dégâts de la fusion complète, sans établir
d'avantage du bon alignement temporel. Un poids par graine ne
peut pas choisir les instants utiles. Une date influence fortement
la calibration, notamment en graine 801. Six films test déjà
examinés, trois initialisations corrélées, aucune confirmation
indépendante. Conserver le ridge audio. 80 coefficients audio,
2501 visuels et un scalaire. Python 3.11.18, PyTorch 2.7.1+cpu,
un fil, 6.877 s CPU Python hors téléchargement et sous-processus
FFmpeg, y compris les réajustements. Aucune vidéo redistribuée.

### E8l — interventions et coût du cache

[Rapport](../reports/e8l.json) · [289 tests et mesures](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49830907158).
Graines 9701–9703. Changement de direction et d'intensité sur
512 trajectoires par graine, 256 paires pour la vitesse. Le ridge
audio s'annule dans les différences car l'audio est inchangé.
RMSE des variations divisée par l'amplitude de la variation cible.

| Graine | Encodeur | Direction | Vitesse | Intensité | Rang groupé |
|---|---|---:|---:|---:|---:|
| 9701 | full | 0.1585 | 0.1148 | 0.0304 | 1.513 |
| 9701 | frozen | 0.1540 | 0.1221 | 0.0401 | 1.393 |
| 9702 | full | 0.1946 | 0.0552 | 0.0445 | 2.014 |
| 9702 | frozen | 0.1781 | 0.0640 | 0.0387 | 1.786 |
| 9703 | full | 0.1574 | 0.0526 | 0.0411 | 1.892 |
| 9703 | frozen | 0.1457 | 0.0637 | 0.0495 | 1.715 |

Les deux modèles passent les trois interventions sur chaque graine,
avec 100 % de signes corrects. Le rang groupé reste sous 2 dans
cinq cas sur six. Ces réponses locales peuvent donc coexister
avec une variance très concentrée. Les sorties ne démontrent ni
trois dimensions indépendantes ni une compréhension causale du réel.
Le seuil de rang E8j reste échoué.

| Graine | Gelé (s) | Gelé avec cache (s) | CPU économisé | Écart max |
|---|---:|---:|---:|---:|
| 9701 | 0.5693 | 0.1396 | 75.47 % | 0 |
| 9702 | 0.5560 | 0.1313 | 76.39 % | 0 |
| 9703 | 0.5536 | 0.1312 | 76.30 % | 0 |

Trois mesures alternées par graine après échauffement, médianes.
Le cache de 1024 × 16 flottants 32 bits occupe 64 Kio, hors mémoire
de travail. Critère passé sur les trois graines. L'écart est mesuré
sur les sorties finales du dernier couple entraîné. Comparaison
à encodeur gelé identique, 357 paramètres entraînés. Coût CPU
total des essais 10,948 s hors échauffement, même environnement
que E8j. Gain limité à l'entraînement répété sur données fixes,
non mesuré en inférence vidéo. Pas de reproduction indépendante.

### Reprise E8m

Tester le cache sur une tâche avec distracteur et mouvement local
non périodique. Comparer à une règle géométrique fixe, conserver
le contrôle de rang et les interventions. Côté vidéo, tester d'abord
sur les dates d'apprentissage une pondération conditionnelle
causale (mouvement récent et évolution audio passée), avec contrôle
retardé et possibilité d'abstention. Ne réserver de nouveaux films
qu'après un gain interne reproductible, exclure tout le manifeste
E8c et l'historique antérieur. Workflow standard restauré.

### E8m — deux points mobiles, résultat négatif sur le rang

[Mesures par graine](../reports/e8m.json) · [295 tests et calcul](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49833512916).
Premier lancement arrêté avant mesure par collision de noms avec
le module et les tests local_motion d'E7l. Fichiers historiques
restaurés à l'identique, nouvelle expérience dans distractor_probe.
Corrélations sur recouvrement sans bouclage, train 1024 lignes,
test 256, un tirage par graine. Les ablations partagent les mêmes
trajectoires et groupes audio. MSE standardisées, erreur parasite
sur la direction en unités naturelles.

| Graine | Audio | Géométrie | Brut | Saillance | Rang | RMSE parasite brut / saillance |
|---|---:|---:|---:|---:|---:|---:|
| 9801 | 0.39186 | 0.01015 | 0.04869 | 0.02913 | 1.360 | 0.366 / 0.017 |
| 9802 | 0.39449 | 0.01559 | 0.06210 | 0.02675 | 1.366 | 0.450 / 0.020 |
| 9803 | 0.38508 | 0.01444 | 0.06522 | 0.03134 | 1.374 | 0.440 / 0.033 |

La MSE moyenne passe de 0,05867 à 0,02907 (−50,45 %), au-dessus
du témoin géométrique 0,01339. Le sens de la variation est correct
dans toutes les inversions de cible, y compris sans saillance.
Critère conjoint rejeté sur 3/3 graines uniquement pour le rang.
Le traitement suppose que le point utile est le plus lumineux.
La géométrie connaît cette règle et la correction du bruit pour
l'intensité. Aucun chevauchement ni mouvement vertical.

Même sortie mesurée avec et sans cache de 64 Kio. Temps CPU de
l'entraînement saillant 0,199 à 0,201 s avec cache contre 0,962
à 0,972 s sans cache, une mesure par graine, sans inclure la
construction des données. Total 5,079 s CPU (initialisation Adam
dans le premier bras brut). Python 3.11.18, PyTorch 2.7.1+cpu,
un fil. 365 coefficients visuels dont 357 ajustés, ridge audio 80,
témoin géométrique 30 coefficients supplémentaires.

### E8n — validation audiovisuelle imbriquée, échec sur trois graines

[Mesures, poids et statistiques internes](../reports/e8n.json) ·
[exécution CPU](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49833002853).
Six films train E8c de cinq dates. Chaque date est exclue à tour
de rôle de l'ajustement du réseau et de la calibration. Les deux
films du 3 octobre restent ensemble. 25 ajustements par graine.
Quatre poids ordonnés selon 2 × indicateur audio + indicateur
visuel (1 si au-dessus de la médiane). Vérification des poids
depuis les produits et énergies archivés, dates internes disjointes
de la date externe. Les six films test E8c et tout nouveau film
sont restés hors de cette expérience. Gains relatifs moyens par
film de la pondération conditionnelle et victoires sur six.

| Graine | Face à audio | Face au poids unique | Face au retard |
|---|---:|---:|---:|
| 801 | -2.581 % (4/6) | -1.402 % (4/6) | -0.088 % (3/6) |
| 802 | -0.247 % (3/6) | -0.904 % (3/6) | 0.077 % (2/6) |
| 803 | -3.825 % (4/6) | -1.948 % (3/6) | 0.141 % (4/6) |

Le film du 25 mars perd respectivement 5,52 %, 5,65 % et 29,35 %
face à audio, celui du 16 février perd 12,57 % sur la première
graine. Aucun retrait. L'écart au retard reste inférieur à 0,15 %
en valeur absolue en moyenne par graine. Les variations récentes
ne suffisent pas à sélectionner une correction fiable sur ce lot.
Les plis partagent des données et les graines les mêmes six films.
Comparaison au poids unique réajusté dans chaque pli, pas aux
scores externes E8k. Garder la référence audio, aucune confirmation
sur nouveaux films. 80 coefficients ridge, 2501 visuels, quatre
poids et deux médianes. Python 3.11.18, PyTorch 2.7.1+cpu, un fil,
8.657 s CPU Python, hors téléchargement et sous-processus FFmpeg.

### E8o et E8p — le distracteur devient dominant

[Rapport par facteur](../reports/e8op.json) · [297 tests et mesures](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49833953392).
Test synthétique, mêmes trajectoires entre variantes par graine.
Le distracteur passe de 0,55 à 1,15 après la première image.
Le générateur repère ses pixels par leur plage d'intensité avant
perturbation. Le prédicteur ne reçoit que les trois images.
MSE standardisées sans pénalité, rang sous ancrage initial.

| Graine | Normal | Perturbé | Ligne initiale | Ligne finale | Rang initial |
|---|---:|---:|---:|---:|---:|
| 9901 | 0.03349 | 0.77630 | 0.03181 | 1.01722 | 1.628 |
| 9902 | 0.03451 | 0.67623 | 0.03449 | 0.94341 | 1.343 |
| 9903 | 0.05962 | 0.63719 | 0.06022 | 0.94789 | 1.369 |

E8o échoue au rang sur 3/3 graines. La perturbation ne change
aucune sortie avec ligne initiale fixée, ce qui découle du masque
et des lignes disjointes. Le contrôle final sélectionne le mauvais
point. Ce n'est pas un suivi appris. Sur la perturbation sans
ancrage, le sens de variation de la sortie direction est correct
dans 100 % des paires malgré une forte erreur globale. Un signe
correct peut correspondre à un changement trop petit. Le rang
peut aussi augmenter quand la prédiction se dégrade.

E8p, effet de la pénalité sur le test normal.

| Graine | MSE témoin | MSE pénalisée | Rang témoin | Rang pénalisé | Dispersion pénalisée |
|---|---:|---:|---:|---:|---:|
| 9901 | 0.03349 | 0.02792 | 1.583 | 1.695 | 0.0679 |
| 9902 | 0.03451 | 0.03251 | 1.335 | 1.561 | 0.0881 |
| 9903 | 0.05962 | 0.05583 | 1.359 | 1.495 | 0.0996 |

La MSE baisse et le rang augmente trois fois mais reste inférieur
à 2. E8p rejeté sur les trois graines. La dispersion baisse, reste
au-dessus de 0,01. Toutes les inversions normales ont le bon signe.
Conserver ce résultat exploratoire sans choisir le coefficient sur
test. Même environnement et paramètres qu'E8m, 1.442 s CPU au total.
Initialisation Adam incluse dans le premier témoin. Une exécution
par expérience, aucune réplication indépendante.

### Reprise E8q

Faire varier la position verticale et autoriser les croisements
pour casser la règle de ligne. Comparer à une association géométrique
à vitesse constante et à une association apprise. Préfixer l'erreur
d'amplitude des interventions en plus du signe, le taux de suivi
de la bonne identité et le rang. Réserver les configurations ambiguës
pour mesurer séparément l'incertitude. Côté vidéo, avant de chercher
un autre poids, mesurer sur les seules dates train si les changements
visuels locaux apportent une information temporelle face à des
décalages multiples et au passé audio. Ne pas solliciter de nouveaux
films sur la base de ces essais. Workflow standard restauré.

### E8q — prédire la position après un croisement

[Résultats](../reports/e8q.json) · [303 tests et calcul](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49836756478).
82 paramètres, t0 et t1 associés par construction, t2 absent.
4096 exemples train puis 1024 croisements par graine. Les deux
préfixes sont évalués séparément sur les mêmes détections finales.
RMSE mesurée avant choix du candidat. NRMSE sur la variation
entre préfixes, par rapport aux déplacements sans bruit.

| Graine | Identité MLP | Géométrie | Deux corrects MLP | RMSE MLP | NRMSE MLP | Rang |
|---|---:|---:|---:|---:|---:|---:|
| 10001 | 0.9805 | 0.9951 | 0.9561 | 0.3347 | 0.2026 | 2.2017 |
| 10002 | 0.9785 | 0.9980 | 0.9551 | 0.3716 | 0.2218 | 2.2745 |
| 10003 | 0.9756 | 0.9990 | 0.9521 | 0.3625 | 0.2213 | 2.2929 |

Critère rejeté sur 3/3 graines. NRMSE supérieure à 0,15 partout,
écart supérieur à deux points face à géométrie sur 10003.
Identité moyenne 97,82 % contre 99,74 % pour vitesse constante
et 21,48 % pour persistance. Sur les entrées volontairement
contradictoires, exactitude forcément 50 %, confiance moyenne
du score MLP environ 96,4 %, Brier ≈0,475 (référence uniforme
0,25). Cette confiance dépend de la température choisie, aucune
incertitude calibrée. Les deux issues sont indiscernables dans
ces observations. CPU 0.834 s, initialisation Adam sur première graine.

### E8r — prévision audio +100 ms, mouvement local

[Résultats par film](../reports/e8r.json) · [exécution](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49837066480).
Premier essai interrompu par expiration réseau au premier film,
avant mesure. Deuxième essai, mêmes six fichiers train E8c,
empreintes vérifiées, 6960 fenêtres, cinq plis par date,
aucun film réservé consommé. Audio 80 coefficients, correction
locale 35, globale 15. CPU Python 2.615 s hors téléchargement
et processus FFmpeg. Gains relatifs moyens à poids égaux par film.

| Référence | Gain de la correction locale synchronisée | Victoires |
|---|---:|---:|
| Audio seul | -0.112 % | 4/6 |
| Mouvement global | -0.557 % | 3/6 |
| Retard 250 ms | 2.730 % | 5/6 |
| Retard 500 ms | 1.588 % | 6/6 |
| Retard 1000 ms | 1.060 % | 6/6 |

Échec. La désynchronisation dégrade souvent la correction locale,
mais cela ne démontre pas une valeur ajoutée sur l'audio. Face à
audio, gains de −6,41 à +6,01 %. Les films du 3 octobre partagent
une date, les fenêtres voisines et plis sont dépendants. Ne pas
passer à une confirmation sur de nouvelles dates.

### E8s — deux trajectoires sur images 32×32

[Rapport](../reports/e8s.json) · même exécution que E8r, 306 tests.
Une seule image marquée au départ, pas de suivi fourni à t1.
Le réseau prédit le déplacement. Le seuil, les détections,
le choix bijectif et le coût de mouvement sont explicites.
Le contrôle proximité mesure seulement l'identité finale, ses
choix intermédiaires sont à égalité. Crédit partagé en cas d'égalité.
Les taux sont des moyennes des six conditions graine × type.

| Graine et passage | Couverture | Identité sur visibles | Chemin visible | Total | Géométrie visible |
|---|---:|---:|---:|---:|---:|
| 10101 exact | 95.61 % | 93.56 % | 93.36 % | 89.45 % | 93.87 % |
| 10101 proche | 94.43 % | 94.21 % | 94.11 % | 88.96 % | 93.95 % |
| 10102 exact | 97.66 % | 92.20 % | 92.00 % | 90.04 % | 92.65 % |
| 10102 proche | 95.02 % | 92.86 % | 92.45 % | 88.23 % | 93.63 % |
| 10103 exact | 96.97 % | 92.45 % | 92.25 % | 89.65 % | 93.20 % |
| 10103 proche | 96.19 % | 94.21 % | 93.81 % | 90.63 % | 94.62 % |

Critère passé dans 6/6 conditions. Identité visible 93,25 % pour
l'association conjointe, 88,36 % avec le seul coût de la cible,
19,12 % pour proximité, 93,65 % avec vitesse constante.
247 abstentions sur 6144 scènes, taux total 89,49 % en les
comptant comme échecs. CPU 1.272 s, 82 paramètres appris.
Pas de supériorité sur la géométrie, pas de détection apprise,
pas de preuve sur des vidéos naturelles.

### E8t — quatre coefficients suffisent sur mouvement rectiligne

[Rapport par graine](../reports/e8t.json) · [308 tests et calcul](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49837384783).
Régression linéaire sans biais et MLP de 82 paramètres, mêmes
données au sein de chaque graine. Les graines diffèrent d'E8q.
Critère passé sur les trois graines en coordonnées.

| Graine | Identité linéaire | Deux corrects | RMSE linéaire | RMSE MLP | NRMSE linéaire | Identité vitesse changée |
|---|---:|---:|---:|---:|---:|---:|
| 10201 | 0.99512 | 0.99414 | 0.15829 | 0.41353 | 0.09315 | 0.90039 |
| 10202 | 0.99219 | 0.98926 | 0.16437 | 0.33740 | 0.10056 | 0.92090 |
| 10203 | 0.99707 | 0.99219 | 0.15997 | 0.38616 | 0.09444 | 0.90430 |

Diagonales ajustées entre 1,995 et 2,000, autres coefficients
de module <0,0025. La durée à extrapoler est le double de la
durée observée et le générateur impose une vitesse constante.
Le rang des sorties est entre 1,997 et 2. Identité moyenne
99,48 % en linéaire et géométrie, 96,97 % MLP. RMSE moyenne
0,16088 contre 0,37903. Cette loi simple est adaptée au générateur.
La perturbation de vitesse abaisse l'identité linéaire à 90,85 %.
Les paires contradictoires conservent 50 % d'exactitude et un
Brier proche de 0,479 contre 0,25 pour la prévision uniforme.

Sur les six conditions en pixels du même essai, taux total avec
abstentions 88,53 % en linéaire et 89,12 % MLP. Le gain continu
ne se retrouve pas sur les détections arrondies. Les scènes exactes
partagent les trajectoires continues. Comparaison descriptive.
Temps CPU total E8t 1,265 s. Ajustement linéaire 0,19 à 0,37 ms,
MLP 106 à 812 ms avec initialisation Adam au premier essai.
Mesures uniques, précision limitée pour ces durées courtes.
E8q–t sous Python 3.11.18, PyTorch 2.7.1+cpu, un fil CPU.
Une exécution par protocole achevé, pas de validation indépendante.

### Reprise E8u

Tester les changements de vitesse prévisibles avec une observation
supplémentaire avant le croisement, distinguer accélération passée
et choc futur indépendant. Comparer position, vitesse et accélération
constantes à un prédicteur appris, avec incertitude sur trajectoires
ambiguës. Séparer perte due aux détections fusionnées et erreur
d'association. Pour le réel, garder le ridge audio. Avant de
réserver de nouveaux films, tester sur train seulement une cible
de variation sonore locale avec contrôle de décalage et préfixer
les critères. Ne pas traiter une dégradation sous retard comme
une amélioration face à audio. Workflow standard restauré.

### E8u — accélération, prévision et choc

[Rapport par graine](../reports/e8u.json) · [318 tests, E8u et E8w](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49841035503).
Premier lancement E8u arrêté avant mesure par passage du couple
trajectoires/étiquettes au lieu des seules trajectoires à fit.
Correction de l'appel et ajout de tests de bout en bout.
Centres uniformes dans [-3,3]². Train 4096 scènes, 1024 tests
par graine et condition. Aucun accès aux étiquettes pour ajuster
les projections. Comparaison sur la première trajectoire.

| Modèle | RMSE normale | RMSE choc | Identité normale | Identité choc | Pixels, total normal |
|---|---:|---:|---:|---:|---:|
| Position | 3.24983 | 3.34566 | 0.22786 | 0.26465 | 0.22152 |
| Vitesse | 0.98495 | 1.26956 | 0.88249 | 0.82617 | 0.82568 |
| Accélération | 0.44387 | 0.92329 | 0.96940 | 0.88281 | 0.72038 |
| 2 observations | 0.94825 | 1.24071 | 0.86198 | 0.79818 | 0.80583 |
| 3 observations | 0.41974 | 0.91086 | 0.97298 | 0.88314 | 0.73633 |

| Graine | RMSE apprise | RMSE choc | Rayon 90 % | Couverture normale | Couverture choc |
|---|---:|---:|---:|---:|---:|
| 10301 | 0.41506 | 0.90930 | 1.18819 | 1.00000 | 0.83203 |
| 10302 | 0.42456 | 0.91441 | 1.17712 | 0.99902 | 0.80469 |
| 10303 | 0.41960 | 0.90888 | 1.17512 | 1.00000 | 0.81445 |

Critère passé 3/3. Pour une accélération constante sans bruit,
la règle est dernière position + 2 fois la dernière différence
+ 3 fois la seconde différence. Le prédicteur ajusté à huit
coefficients atténue cette extrapolation. Il bénéficie d'un point
supplémentaire, pas d'une connaissance du choc futur.
73 fusions de pixels sur 3072 scènes sans choc. L'identité passe
de 97,30 % en coordonnées à 75,42 % sur positions arrondies
visibles et 73,63 % en comptant les fusions comme échecs.
L'essentiel de la perte vient donc des erreurs sur cas visibles.
Les préfixes sont fournis, sans détection ni association apprise.

Température sélectionnée 0,5 sur chaque calibration. Le Brier
moyen baisse sous choc de 0,08949 à 0,07854 mais augmente sans
choc de 0,01876 à 0,02311. Sur les paires contradictoires, Brier
0,459 sans choc et 0,450 avec choc, contre 0,25 pour la prévision
uniforme. Le rayon marginal à 90 % couvre 99,97 % sans choc et
81,71 % avec choc. Ces chiffres concernent la position avant
observation des candidats. CPU total 0.0292 s.

### E8v — amplitude du changement sonore

[Rapport par film](../reports/e8v.json) · [310 tests et exécution](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49840430293).
Les six empreintes de fichiers, images décodées et pistes audio
correspondent à E8r. 6960 fenêtres, cinq plis par date, deux
films du 3 octobre maintenus ensemble. Gain relatif de la
correction visuelle synchronisée calculé par film avant moyenne.

| Référence | Gain | Victoires |
|---|---:|---:|
| Audio seul | -0.443 % | 2/6 |
| Mouvement global | 0.593 % | 4/6 |
| Retard 250 ms | 0.713 % | 4/6 |
| Retard 500 ms | -0.301 % | 4/6 |
| Retard 1000 ms | -0.533 % | 4/6 |

Échec. Face à audio, étendue de −2,68 à +2,44 %. Aucun bénéfice
moyen stable des mouvements locaux sur ces variations absolues.
Ne pas assimiler cette absence de gain sur six films à une absence
générale d'information visuelle. Conserver le ridge audio et les
films réservés. Coefficients audio 80, correction locale 35,
globale 15. CPU Python 3.027 s, téléchargement et processus FFmpeg
exclus. Une exécution déterministe, aucun média redistribué.

### E8w — ensembles d'identités après détection

[Rapport](../reports/e8w.json), même exécution que E8u.
Projection à huit coefficients et un seuil calibré, 4096 scènes
de calibration, 4096 autres scènes de test par graine. Sur le
mélange 50/50, couverture de l'ensemble, fraction de prédictions
uniques et erreur parmi les seules décisions uniques.

| Graine | Couverture | Uniques | Erreur si unique | Choix forcé correct | Couverture aléatoire |
|---|---:|---:|---:|---:|---:|
| 10401 | 94.36 % | 95.70 % | 5.89 % | 92.94 % | 93.25 % |
| 10402 | 95.73 % | 92.02 % | 4.64 % | 92.85 % | 93.42 % |
| 10403 | 95.14 % | 95.39 % | 5.09 % | 93.12 % | 93.43 % |

Critère passé 3/3. Couverture moyenne 95,08 % en autorisant
deux réponses dans 5,63 % des cas, contre 92,97 % de bonnes
réponses si choix forcé et 93,37 % de couverture avec abstention
indépendante au même taux. Le score normalisé secondaire donne
95,13 % de couverture. Pas de sélection entre variantes.
Sur les deux stress de 2048 scènes par graine, couverture
99,04 % sans choc et 91,62 % avec choc. Sur le mélange avec
étiquettes volontairement contradictoires, couverture 52,82 %.
L'ensemble est produit après observation des deux détections,
pas une prédiction d'un choc. CPU total 0.0352 s.

### E8x — correction analytique de l'arrondi

[Mesures et matrices](../reports/e8x.json) · [321 tests et calcul](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49841426448).
Même physique et mêmes effectifs qu'E8u, tirages indépendants.
RMSE sur détections non fusionnées, identité totale en comptant
les fusions comme échecs. L'association conjointe minimise le
coût des deux préfixes fournis. Une égalité vaut un demi-point.

| Ajustement | RMSE | Identité | Conjointe | RMSE choc | Identité choc | Conjointe choc |
|---|---:|---:|---:|---:|---:|---:|
| Continu | 1.96815 | 0.72624 | 0.79590 | 2.12493 | 0.69515 | 0.76693 |
| Train arrondi | 1.19985 | 0.77279 | 0.85677 | 1.45257 | 0.71794 | 0.81608 |
| Correction | 1.19943 | 0.77539 | 0.85775 | 1.45220 | 0.72152 | 0.81836 |
| Sans terme croisé | 1.20009 | 0.77995 | 0.85840 | 1.45230 | 0.72965 | 0.81901 |
| Vitesse constante | 1.25739 | 0.80924 | 0.87891 | 1.49854 | 0.75260 | 0.83789 |

| Graine | RMSE corrigée | Gain d'identité sur continu (points) | Écart à vitesse (points) |
|---|---:|---:|---:|
| 10501 | 1.21159 | 3.52 | -3.96 |
| 10502 | 1.19935 | 6.54 | -3.27 |
| 10503 | 1.18736 | 4.69 | -2.93 |

Échec conjoint 3/3. Les critères de RMSE passent, la correction
réduit l'erreur de position moyenne de 39,1 % face à l'ajustement
continu et se rapproche du réentraînement arrondi. Le gain de
cinq points d'identité n'est atteint que sur 10502 et la vitesse
constante garde plus de deux points d'avance partout. L'ablation
sans terme croisé donne une identité moyenne légèrement supérieure,
sans preuve d'une différence robuste. Une plus faible erreur de
position ne garantit pas une meilleure association. Les positions
sont arrondies, pas extraites d'une caméra. CPU total 0.0193 s.

E8u–x, Python 3.11.18, PyTorch 2.7.1+cpu, un fil. Une exécution par
protocole achevé. Mesures CPU courtes indicatives, valeurs par
graine dans les rapports. Les lots appariés ne constituent pas
des réplications indépendantes. Workflow standard restauré.

### Reprise E8y

Distinguer erreur de localisation et association. Sur de nouvelles
graines, comparer une fonction de coût d'identité directement
apprise sur paires de candidats à la distance géométrique et à
la vitesse constante. Éviter les raccourcis d'ordre des candidats,
contrôler l'inversion et les fusions, réserver les chocs pour
l'évaluation. Conserver le ridge audio pour les films. Avant un
nouveau lot réel, tester la localisation temporelle d'événements
sur train avec une référence audio et des contrôles de décalage.
Ne pas généraliser ces résultats à une JEPA jointe.

### E8y et E8z — choisir une identité après croisement

Reproduction depuis la racine avec Python 3.12.16, bibliothèque standard.
Exécuter `python pair_rank.py > reports/e8y.json` puis
`python pair_transfer.py > reports/e8z.json`. Temps processus cumulé
1,22 s et 3,30 s respectivement, un fil. Poids, scores conjoints,
fusions et mesures par graine dans [E8y](../reports/e8y.json) et
[E8z](../reports/e8z.json). Protocole dans RESEARCH.md.

| Identité totale (%) | Classement | Régression | Vitesse | Triple |
|---|---:|---:|---:|---:|
| E8y sans choc | 85,19 | 79,82 | 82,78 | — |
| E8y choc | 81,51 | 73,60 | 77,15 | — |
| E8z centre commun | 85,04 | 78,63 | 81,64 | 84,86 |
| E8z décalage 1 | 84,10 | 80,68 | 82,75 | 84,07 |
| E8z décalage 3 | 84,15 | 93,40 | 92,35 | 84,72 |

E8y passe 3/3 avec +2,73, +2,002 et +2,49 points sur vitesse.
Trois graines seulement. Le ratio du dernier poids à deux fois
l'opposé du premier donne une extrapolation de 3,14 à 3,34 pas
pour un horizon réel de deux. Le témoin triple post hoc reproduit
presque le score sur de nouvelles scènes. E8z échoue 3/3.
À trois unités, pertes de 8,28, 8,22 et 8,09 points sur vitesse.
Les erreurs standards du rapport sont conditionnelles aux poids,
les décalages et chocs sont appariés. Le décalage horizontal change
aussi les fréquences de fusion. Les deux concurrents géométriques
profitent de la séparation, le classement stagne. Aucun résultat
sur l'extraction vidéo ni sur une JEPA jointe.

### Reprise E9a

Entraîner sur des séparations et orientations variées, comparer
au témoin triple et aux deux références par strate sur graines
neuves. Tester si l'écart entre préfixes permet de moduler
l'extrapolation sans connaître le centre futur. Conserver le ridge
audio sur films et le projet de localisation temporelle sur train.

### E9a–b — séparation estimée et attribution conjointe

Python 3.12.16 standard, un fil. Depuis la racine lancer
`python adaptive_pairs.py > reports/e9a.json` puis
`python joint_pairs.py > reports/e9b.json`. CPU processus 3,45 s
puis 3,97 s. Seconde exécution identique hors temps, y compris
pour le contrôle E8y après extension du générateur. Voir [E9a](../reports/e9a.json)
et [E9b](../reports/e9b.json) pour les graines, effectifs, erreurs
standards appariées par rayon et poids. Les rayons partagent les
mêmes mouvements, les erreurs standards conditionnent sur les poids.

| Rayon | E9a global | E9a modulé | E9b individuel | E9b conjoint | Vitesse conjointe |
|---|---:|---:|---:|---:|---:|
| 0 | 83,57 | 84,84 | 83,76 | 90,14 | 88,25 |
| 1 | 84,85 | 84,11 | 84,60 | 90,15 | 89,75 |
| 2 | 87,47 | 87,17 | 87,08 | 91,94 | 92,37 |
| 3 | 91,85 | 93,04 | 91,69 | 95,21 | 96,05 |

Identité totale en %, sans choc, trois graines. Jeux distincts
entre E9a et E9b. E9a échoue 3/3 (+0,62, +0,47 et +0,63 point
sur rayons vus). Les extrêmes profitent du seuil, les distances
intermédiaires perdent en moyenne.

E9b passe 3/3 (+5,30, +4,71 et +5,23 points). Avec les mêmes trois
poids globaux, passage de 86,78 à 91,86 % et sous choc de 82,99
à 89,23 %. Le gain vient de l'exploitation des deux historiques
et de la contrainte bijective, déjà explorée dans E8. Vitesse
conjointe à 91,61 et 88,95 %, donc avantage appris incertain.
La modulation ajoute 0,24 point sans choc, sous le seuil secondaire.
Préfixes fournis, scènes synthétiques, aucune conclusion vidéo.

### Reprise E9c

Tester la fragilité de la bijection quand une détection manque
et qu'un distracteur la remplace. Distinguer cible absente et
concurrent absent. Calibrer un rejet sur des graines séparées,
mesurer couverture, erreurs et faux rejets face à vitesse conjointe.
Conserver le ridge audio pour les films et le test temporel sur train.

### E9c–d — disparition et remplacement

Python 3.12.16 standard, un fil. Depuis la racine exécuter
`python missing_pairs.py > reports/e9c.json` puis
`python partial_pairs.py > reports/e9d.json`. CPU processus 3,79 s
et 2,18 s, reproduction identique hors durée. [E9c](../reports/e9c.json)
et [E9d](../reports/e9d.json) détaillent effectifs, seuils et gains
appariés par graine. Les erreurs standards des différences sont
conditionnelles aux seuils. Aucune mise à jour des trois poids E9a.
Deux seuils en vitesse plafonnée, un en attribution partielle.
Les taux sont des moyennes à poids égal des trois graines, après
exclusion des fusions initiales, contrairement aux totaux E9b.

| Mesure en % | E9c vitesse avec rejet | E9c plafond concurrent | E9d plafond concurrent | E9d partielle |
|---|---:|---:|---:|---:|
| Faux rejets intacts | 3,75 | 3,77 | 3,67 | 4,66 |
| Identité correcte sans concurrent | 54,04 | 91,76 | 92,29 | 82,13 |
| Rejet sans cible | 75,45 | 59,87 | 59,70 | 79,41 |
| Identité correcte sans concurrent, proche | 89,32 | 88,24 | 88,01 | 86,81 |
| Rejet sans cible, proche | 6,72 | 6,62 | 6,39 | 7,69 |

Comparer les colonnes au sein de chaque expérience sur scènes
appariées. E9c passe 2/3. Rejet sans cible 58,49, 60,77 et
60,36 %. Plafonner évite qu'un intrus lointain impose l'attribution
de la cible, mais favorise les fausses acceptations en son absence.
Le classement appris plafonné donne 90,30 % d'identités correctes
sans concurrent et 58,18 % de rejets sans cible. Aucun avantage net.

E9d échoue 3/3. Gains de rejet de 19,34, 20,24 et 19,56 points
mais pertes de 10,15, 10,16 et 10,17 points sans concurrent.
À égalité des coûts plafonnés, on partage le crédit même si une
seule permutation rejette la cible. Un test supposait à tort un
choix déterministe à la frontière, corrigé selon la convention.
Les deux méthodes acceptent plus de 92 % des remplacements proches
sans cible. Ce stress utilise la vraie position pour construire un
leurre plausible, sans la communiquer au modèle. Ni apparition
visuelle ni vidéo réelle dans cette tâche.

### Reprise E9e

Tester un indice d'apparence synthétique persistant, bruité et parfois
indisponible. Comparer à mouvement seul, apparence seule et apparence
permutée avec taux de faux rejet calibrés sur scènes propres distinctes.
Réserver des niveaux de bruit et des objets d'apparence identique
au stress. Ne pas sélectionner sur les tests E9c–d. Garder la piste
de localisation temporelle audio sur train pour les films.

### E9e–f — mémoire d'apparence et fiabilité

Python 3.12.16 standard, un fil. Depuis la racine exécuter
`python appearance_pairs.py > reports/e9e.json` puis
`python reliable_pairs.py > reports/e9f.json`. CPU processus
6,88 et 8,44 s. [E9e](../reports/e9e.json) et [E9f](../reports/e9f.json)
contiennent seuils, effectifs et écarts de rejet avec erreurs standards
appariées conditionnelles à la calibration. Aucun poids entraîné,
deux seuils par méthode (avec et sans indice). Moyennes de trois
graines, hors fusions initiales. Conditions appariées dans chaque
essai, graines distinctes entre essais.

| E9e, en % | Mouvement | Apparence | Fusion | Fusion permutée |
|---|---:|---:|---:|---:|
| Rejet de la cible remplacée | 7,11 | 75,93 | 78,08 | 7,39 |
| Faux rejet intact | 4,05 | 4,00 | 4,35 | 0,44 |
| Bonne identité si concurrent remplacé | 87,76 | 85,40 | 93,10 | 67,14 |
| Rejet si remplaçant identique | 7,11 | 4,00 | 5,63 | 0,92 |
| Rejet sans indice disponible | 6,47 | 0,00 | 6,47 | 6,47 |

E9e passe 3/3 (+71,57, +70,02, +71,29 points de rejet sur mouvement).
L'essentiel vient de l'indice fourni. Sans indice, l'apparence seule
partage les choix et la fusion reproduit le mouvement avec le même
plafond. La permutation élargit aussi le seuil de calibration, donc
les faux rejets ne sont pas exactement égalisés. Avec bruit triplé,
la fusion rejette 80,45 % des remplacements mais aussi 68,31 % des
scènes intactes. Aucun encodage de pixels ni apprentissage JEPA ici.

| E9f, rejet en % | Fixe intact | Adaptatif intact | Fixe remplacé | Adaptatif remplacé |
|---|---:|---:|---:|---:|
| Bruit initial | 4,98 | 5,20 | 77,67 | 76,92 |
| Bruit fort constant | 69,44 | 10,68 | 79,89 | 34,70 |
| Hausse au dernier instant | 64,51 | 62,68 | 79,40 | 78,94 |

E9f passe 1/3. Faux rejets sous bruit fort constant de 10,49,
11,96 et 9,60 %. Le passé estime mal une rupture au dernier instant.
Une correction fondée sur le désaccord de la cible seule risquerait
de masquer une vraie disparition. Les canaux indépendants facilitent
artificiellement la séparation et ne garantissent rien sur films.

### Reprise E9g

Tester si plusieurs observations indépendantes de la même apparence
au dernier instant permettent d'estimer le bruit sans comparer à
l'identité mémorisée. À budget égal, ablation moyenne seule et
contrôle de bruit corrélé entre observations. Séparer rejet utile
et perte sur scènes intactes. Conserver la localisation temporelle
audio sur train comme piste réelle.

### E9g–h — lectures multiples et bruit soudain

Python 3.12.16 standard, un fil. Depuis la racine lancer
`python repeated_pairs.py > reports/e9g.json` puis
`python grouped_pairs.py > reports/e9h.json`. CPU processus
6,65 et 7,69 s. Reproduction exacte hors temps, E9e inclus.
[Rapport E9g](../reports/e9g.json) et [rapport E9h](../reports/e9h.json)
avec effectifs, seuils et erreurs standards appariées conditionnelles
à la calibration. Aucun poids entraîné, deux seuils par méthode
(selon disponibilité). Trois graines par expérience. Moyennes des
taux en %, hors fusions initiales, y compris les 15 % d'absence
en espérance. Une seule mesure par canal dans le passé à chaque
instant, quatre au dernier instant. Les lectures sont simulées.

| Condition et méthode | Faux rejet intact | Rejet si cible remplacée |
|---|---:|---:|
| E9g mouvement | 4,99 | 7,76 |
| E9g bruit initial, adaptatif | 5,08 | 83,96 |
| E9g hausse indépendante, moyenne seule | 51,51 | 83,95 |
| E9g hausse indépendante, adaptatif | 7,61 | 69,64 |
| E9g hausse corrélée, adaptatif | 69,54 | 83,06 |
| E9h bruit initial, deux groupes | 4,94 | 81,49 |
| E9h hausse, dispersion sur quatre | 19,76 | 69,18 |
| E9h hausse, deux groupes | 9,79 | 56,15 |
| E9h biais partagé entre groupes, deux groupes | 67,75 | 81,99 |

E9g passe 3/3. Baisses des faux rejets de 43,38, 44,25 et 44,06
points au prix d'une baisse du rejet utile. Un biais commun disparaît
du calcul de dispersion autour de la moyenne mais reste dans la
moyenne. La méthode sous-estime alors l'erreur.

E9h passe 1/3. Sur les mêmes lectures, baisses de 10,82, 9,47
et 9,61 points pour un seuil de 10. Perte moyenne de 13,03 points
de rejet utile. Aucun choix de méthode sur les tests. Les conditions
de calibration et graines diffèrent entre E9g et E9h. Aucune
validation sur pixels réels ou architecture jointe.

### Reprise E9i

Tester la valeur d'une nouvelle observation temporelle après une
décision incertaine. Comparer à coût égal quatre lectures immédiates
à deux maintenant et deux une étape plus tard. Mesurer délai,
faux rejets et remplacements manqués selon la persistance du biais,
avec un témoin sans future information. Ne pas fournir l'association
future. Conserver la localisation temporelle audio sur train.

### E9i–j — attendre une seconde observation

Python 3.12.16 standard, un fil. Depuis la racine exécuter
`python temporal_cues.py > reports/e9i.json` puis
`python wait_policy.py > reports/e9j.json`. CPU processus 11,72
et 9,90 s, deux exécutions identiques hors durée. [E9i](../reports/e9i.json)
et [E9j](../reports/e9j.json) donnent mesures par graine, seuils
et décisions. Quatre plafonds calibrés, E9j ajoute douze décisions
binaires. Aucune mise à jour neuronale. Les conditions sont appariées
par graine et les erreurs standards E9i par type sont conditionnelles
aux plafonds. Moyennes sur trois graines, en %, hors fusions initiales.

| E9i | Faux rejet immédiat | Faux rejet différé | Remplacement manqué immédiat | Remplacement manqué différé |
|---|---:|---:|---:|---:|
| Bruit initial | 5,29 | 4,81 | 20,97 | 19,33 |
| Hausse, biais renouvelé | 51,86 | 12,80 | 23,73 | 41,83 |
| Hausse, corrélation 0,5 | 51,86 | 30,67 | 23,73 | 30,10 |
| Hausse, biais persistant | 51,86 | 66,17 | 23,73 | 18,66 |

E9i passe 3/3 sous biais renouvelé. Score équilibré en hausse de
11,25, 8,70 et 10,49 points. Une baisse des faux rejets peut
s'accompagner d'une hausse des remplacements manqués. À biais
persistant le score baisse d'environ 4,19 points. Les mesures
futures n'ajoutent alors rien par rapport aux lectures immédiates
appariées, l'association et les plafonds peuvent changer le résultat.

| E9j | Attente | Utilité apprise | Immédiate | Différée | Aléatoire au même taux dans la ligne |
|---|---:|---:|---:|---:|---:|
| Ensemble | 32,57 | 68,25 | 67,35 | 65,69 | 66,81 |
| Bruit initial | 2,13 | 86,32 | 86,41 | 82,39 | 86,32 |
| Hausse, biais renouvelé | 42,72 | 66,16 | 61,00 | 66,17 | 63,20 |
| Hausse, corrélation 0,5 | 42,72 | 63,60 | 61,00 | 62,73 | 61,74 |
| Hausse, biais persistant | 42,72 | 56,93 | 61,00 | 51,47 | 56,93 |

E9j échoue 3/3. Gains nets sur le meilleur témoin de 0,980,
0,761 et 0,968 point. Le prix de 0,05 par pas est expérimental.
Score brut 69,88 %. Les mêmes premières lectures impliquent les
mêmes décisions dans les trois hausses. La règle ne peut savoir
si le biais va persister. Les deux candidats restent présents après
l'éventuel remplacement, sans évolution de leur apparence latente.
Rien ne valide ici le suivi sur film ni une JEPA multimodale jointe.

### Reprise E10a proposée

Relier la prédiction de mouvement sur pixels E8s au suivi E9,
sur deux objets synthétiques avec un seul marquage initial.
Extraire l'apparence des pixels, mesurer les erreurs de détection
et les fusions dans le total, comparer à vitesse constante et à
l'ablation sans apparence. Garder l'attente expérimentale désactivée
par défaut. Réserver des scènes inédites avant tout entraînement.
Conserver la piste de localisation audio sur les films train.

### E10a–b — mouvement appris et mémoire de couleur sur pixels

Depuis la racine, `python pixel_memory.py > reports/e10a.json` puis
`python -c "import json,pixel_memory as p; print(json.dumps(p.run(True), indent=2, allow_nan=False))" > reports/e10b.json`.
Python 3.11.18, PyTorch 2.7.1+cpu, un fil. Une exécution par protocole
sur GitHub Actions. [E10a](../reports/e10a.json) ([calcul](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49896213748))
1,49 s CPU et [E10b](../reports/e10b.json) ([calcul](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49896568078))
1,51 s, entraînement inclus, installation exclue. Les rapports donnent
les chemins, temps, résultats par graine et erreurs standards appariées
conditionnelles au réseau. Ordre des lots dans chaque liste, exact
puis proche. Les deux réseaux utilisent la même recette E8s à 82
paramètres. Détection, coût couleur et association restent explicites.

| Identité totale (%) | Réseau | Vitesse | Couleur | Réseau + couleur | Vitesse + couleur |
|---|---:|---:|---:|---:|---:|
| E10a stable | 88,83 | 89,60 | 94,21 | 95,56 | 95,70 |
| E10a identique | 88,83 | 89,60 | 48,26 | 88,10 | 88,70 |
| E10a échange | 88,83 | 89,60 | 1,64 | 29,28 | 30,96 |
| E10b stable | 89,40 | 89,88 | 94,04 | 92,37 | 92,99 |
| E10b identique | 89,40 | 89,88 | 47,77 | 88,49 | 89,68 |
| E10b échange | 89,40 | 89,88 | 1,89 | 84,34 | 84,90 |

6144 scènes par protocole, réutilisées entre les trois conditions
de couleur. Fusions comptées comme échecs (252 puis 266), aucune
autre erreur de détection. E10a passe 3/3 en couleur stable, mais
l'échange coûte 59,55 points face au réseau seul. E10b passe 2/3.
Gains stables de 3,13, 2,95 et 2,83 points. Sur 12002, pertes de
1,25 point en identique et 5,54 en échange. Lots distincts entre
protocoles, pas de comparaison appariée de la borne entre eux.

La vitesse avec couleur reste légèrement devant le réseau avec
couleur. Aucune supériorité neuronale démontrée ni apprentissage
joint. Deux points sur fond simple, intensité de marquage fournie,
couleurs synthétiques très informatives. Pas de vidéo réelle.

### Reprise E10c

Comparer sur les mêmes nouvelles scènes la version bornée, la
version brute et la vitesse avec couleur. Introduire des trajectoires
non rectilignes pour tester l'apport du mouvement appris avec un
historique plus long. Garder des contrôles de couleur trompeuse,
un témoin d'accélération et les fusions au dénominateur. Maintenir
l'attente désactivée et la piste de localisation audio sur train.

### E10c–d — trajectoires accélérées et huit chemins

Python 3.11.18, PyTorch 2.7.1+cpu, un fil. Depuis la racine
`python curved_memory.py > reports/e10c.json` et
`python ranked_memory.py > reports/e10d.json`. Une exécution par
protocole. [E10c](../reports/e10c.json) ([calcul](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49898301178))
2,07 s CPU. [E10d](../reports/e10d.json) ([calcul](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49898603849))
4,67 s CPU. Entraînement inclus, installation exclue. Les couples
de scores donnent identité finale et chemin entier sur toutes les
scènes. Les erreurs standards appariées concernent l'identité avec
couleur bornée, conditionnellement au réseau. Trois graines de 1024
scènes, variantes de couleur et chocs appariés dans chaque essai.
Réseau de 114 paramètres, régression linéaire de 8.

| E10c, identité en % | Vitesse | Accélération | Linéaire | Réseau |
|---|---:|---:|---:|---:|
| Sans couleur | 88,05 | 77,88 | 85,58 | 85,90 |
| Stable brute | 97,01 | 95,38 | 97,01 | 96,74 |
| Stable bornée | 91,21 | 80,40 | 90,14 | 89,78 |
| Identique bornée | 87,43 | 77,64 | 85,81 | 85,64 |
| Échange brut | 25,23 | 27,28 | 20,05 | 19,17 |
| Échange borné | 84,20 | 74,90 | 81,02 | 80,47 |
| Choc et stable bornée | 87,21 | 77,73 | 86,20 | 86,30 |

E10c échoue 3/3, écarts de −1,37, −1,27 et −1,66 point au
meilleur témoin. En revanche la borne récupère 61,33, 61,52
et 61,04 points pour le réseau en cas d'échange. Elle réduit
aussi le bénéfice de la couleur stable. 80 fusions sans choc,
72 avec choc, comptées à zéro. L'accélération calculée par
différences peut amplifier l'arrondi, à vérifier par ablation.

| E10d, identité en % | Vitesse | Régression neuronale | Classement neuronal |
|---|---:|---:|---:|
| Sans couleur | 87,47 | 84,54 | 84,57 |
| Stable bornée | 90,66 | 88,83 | 88,83 |
| Échange borné | 83,01 | 79,13 | 80,76 |
| Choc et stable bornée | 86,82 | 85,51 | 85,77 |

E10d échoue 3/3. Gains du classement sur régression de −0,49,
−0,10 et +0,59 point en stable bornée. Aucun avantage moyen
sur ce critère. 95 fusions sans choc. Les graines et l'entraînement
diffèrent entre E10c et E10d. Pas de preuve de supériorité
neuronale ni d'apprentissage conjoint de la perception. Le réseau
reçoit des différences de coordonnées, pas les images brutes.

### Reprise E10e

Garder vitesse constante et borne comme témoins. Isoler l'effet
de l'arrondi avec des scènes appariées rendues à plusieurs
résolutions, mêmes unités physiques et protocole distinguant
fusions, association et erreur de trajectoire sur historique
correct. Tester si l'avantage de vitesse subsiste quand la mesure
est plus précise avant d'augmenter le réseau. Conserver la piste
de localisation audio sur les films train.

### E10e–g — résolution et correction de vitesse

Python 3.11.18, PyTorch 2.7.1+cpu, un fil sur GitHub Actions.
Depuis la racine lancer `python grid_precision.py > reports/e10e.json`,
`python velocity_residual.py > reports/e10f.json`, puis
`python residual_shock.py > reports/e10g.json`. Une exécution par
protocole. Trois graines de 1024 scènes appariées entre conditions.
Dans les rapports, chaque paire donne sans couleur puis couleur
bornée. Les fusions valent zéro dans total. Les erreurs standards
sont conditionnelles aux modèles. delta et se comparent accélération
et vitesse sur scènes communes, net_delta_se compare les réseaux
sur le total E10f–g. Les trois tailles utilisent le même champ,
mais le coût des images augmente avec la surface. Les pixels
sont traités par lots de 16 scènes.

#### E10e — [rapport](../reports/e10e.json) et [calcul](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49900316786)

6,76 s CPU, entraînement inclus. Identité avec couleur bornée sur
les 2986 scènes visibles aux trois résolutions, moyenne des taux
par graine. RMSE d'accélération sur historique correct, en unités
physiques et sur toutes les scènes.

| Côté | Fusions | Vitesse | Accélération | Réseau gelé | Réseau adapté | RMSE accélération |
|---|---:|---:|---:|---:|---:|---:|
| 48 | 86 | 93,95 % | 83,79 % | 91,59 % | 91,59 % | 2,178 |
| 96 | 26 | 96,45 % | 94,98 % | 93,20 % | 94,64 % | 1,155 |
| 192 | 4 | 96,95 % | 99,40 % | 93,74 % | 95,91 % | 0,691 |

Succès 3/3. Les écarts accélération moins vitesse passent de
−11,19, −9,51 et −9,79 points à +2,61, +2,40 et +2,32.
Le renversement subsiste hors fusions. La précision des positions
explique une partie du problème mais le réseau direct reste derrière.

#### E10f — [rapport](../reports/e10f.json) et [calcul](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49900707523)

4,68 s CPU. Identité totale avec couleur bornée. Succès 3/3.
À 192, la correction gagne 4,59, 2,83 et 3,03 points sur le réseau
direct, à 114 paramètres identiques. La RMSE passe de 0,943 à 0,614.
À 48, le gain moyen se limite à 0,33 point. Une seule identification
nette sépare le réseau corrigé du linéaire à 192.

| Lot | Vitesse | Réseau direct | Réseau corrigé | Linéaire (8 coefficients) |
|---|---:|---:|---:|---:|
| E10f 48 | 90,69 % | 89,23 % | 89,55 % | 89,29 % |
| E10f 192 | 96,03 % | 95,87 % | 99,35 % | 99,32 % |
| E10g 192 | 95,88 % | 95,67 % | 99,09 % | 99,09 % |
| E10g 192 avec choc | 92,77 % | 92,35 % | 95,35 % | 95,35 % |

#### E10g — [rapport](../reports/e10g.json) et [calcul](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49901004387)

8,15 s CPU. Succès 3/3 sur nouvelles scènes, mêmes graines
d'entraînement. Sous choc, gains de 2,93, 2,64 et 3,42 points
sur le réseau direct. Sans couleur, le réseau corrigé et le
linéaire atteignent tous deux 91,93 % sous choc. Égalité en
moyenne, pas nécessairement les mêmes décisions. Pas de preuve
de supériorité neuronale. Les scènes sont des points synthétiques
à accélération constante avant choc, avec couleur stable et
détection explicite. Aucun transfert démontré sur vidéo réelle.

### Reprise E10h

Conserver le linéaire comme référence économique. Tester des
mouvements non linéaires prévisibles (traînée dépendant de la
vitesse) sur grilles appariées, avec et sans correction neuronale
et un témoin analytique adapté. Réserver une intensité de traînée
inédite et mesurer le coût d'inférence séparément de la génération
des images. Conserver la localisation audio sur train.

### E10h–j — freinage non linéaire et coût du prédicteur

Python 3.11.18, PyTorch 2.7.1+cpu, un fil. Depuis la racine
`python drag_memory.py > reports/e10hi.json` puis
`python drag_transfer.py > reports/e10j.json`. Une exécution par
protocole. [E10h–i](../reports/e10hi.json) ([calcul](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49902241496))
9,25 s CPU, [E10j](../reports/e10j.json) ([calcul](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49902559314))
6,86 s CPU, entraînement et rendu inclus. Les triplets de scores
donnent RMSE de position sur historique correctement associé,
identité totale sans couleur puis avec couleur bornée. Fusions
à zéro pour l'identité. Les erreurs standards appariées concernent
les différences de MSE, conditionnellement aux modèles. Chaque
moyenne utilise trois graines de 1024 scènes appariées par intensité.
Les graines d'entraînement sont réutilisées entre protocoles.

#### E10h–i — intensité réservée 0,14

| Méthode | RMSE 48 | RMSE 192 | Identité couleur 192 (%) | µs / 1024 prédictions à 192 |
|---|---:|---:|---:|---:|
| Vitesse constante | 1,1029 | 0,8350 | 99,48 | 7,4 |
| Linéaire, 8 coefficients | 0,5462 | 0,3346 | 99,48 | 10,7 |
| Réseau direct | 0,4567 | 0,2672 | 99,45 | 76,4 |
| Réseau corrigé | 0,5428 | 0,3355 | 99,48 | 87,7 |
| Deux poids communs aux axes | 0,5459 | 0,3345 | 99,48 | 13,4 |
| Quatre poids avec norme | 0,5144 | 0,2631 | 99,45 | 44,8 |
| Formule avec vrai k | 0,5779 | 0,1898 | 99,45 | 39,6 |

Temps indicatifs, médiane des trois médianes de lots préparés.
Les appels comprennent les calculs des normes mais excluent
génération, détection et association. Le modèle radial est plus
lent que le linéaire malgré ses quatre poids. Le témoin informé
connaît la traînée, mais extrapole une vitesse mesurée bruitée.

E10h échoue 3/3. Le bénéfice de la correction E10f sur le réseau
direct ne se retrouve pas au freinage intermédiaire. E10i passe
3/3. RMSE radiales 0,2601, 0,2654 et 0,2638 contre 0,3307,
0,3357 et 0,3372 sans termes de norme. La RMSE moyenne baisse
de 21,6 % face au réseau corrigé. Les identités avec couleur
sont proches du plafond, sans gain démontré. Les directions
rectilignes rendent ce test d'association particulièrement facile.

#### E10j — nouvelles scènes et autres intensités, 192 pixels

| k | Linéaire | Réseau direct | Réseau corrigé | Quatre poids | Formule k fixé à 0,14 | Vrai k |
|---|---:|---:|---:|---:|---:|---:|
| 0,09 | 0,3084 | 0,2384 | 0,3086 | 0,2574 | 0,3160 | 0,1984 |
| 0,19 | 0,3394 | 0,4148 | 0,3393 | 0,2759 | 0,2507 | 0,1802 |
| 0,34 | 0,3165 | 0,6961 | 0,3139 | 0,3065 | 0,4458 | 0,1626 |

RMSE moyenne. E10j passe 3/3. Baisse face au meilleur des deux
témoins prescrits (linéaire et réseau corrigé) de 14,5 à 16,9 %
à 0,09 et de 17,4 à 19,4 % à 0,19. À 0,34, hors intervalle,
le gain moyen s'amenuise et s'inverse sur 12502. Le réseau direct
gagne à 0,09 parmi les modèles appris. Aucun vainqueur universel.
Les points synthétiques suivent une loi commune, ce qui ne valide
ni le transfert vidéo ni une représentation multimodale apprise.

### Reprise E10k

Distinguer erreur sur la loi et bruit de mesure. Tester l'estimation
du freinage à partir de deux déplacements passés, avec stabilisation
à basse vitesse et référence à k connu. Comparer à quatre poids
et au réseau direct sur intensités continues, grilles appariées
et objets ayant des k différents. Garder un lot de trajectoires
changeant de direction en réserve et la piste audio sur films train.

### E10k–m — freinage individuel et correction de position

Python 3.11.18, PyTorch 2.7.1+cpu, un fil. Depuis la racine
`python individual_drag.py > reports/e10kl.json` puis
`python cross_speed.py > reports/e10m.json`. Une exécution par
protocole. [E10k–l](../reports/e10kl.json) ([calcul](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49904383372))
6,45 s CPU. [E10m](../reports/e10m.json) ([calcul](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49904733564))
5,99 s CPU. Trois graines de 1024 scènes appariées entre méthodes
et résolutions, nouvelles graines pour E10m. Dans les triplets
figurent RMSE de position sur historique correct puis identités
totales sans et avec couleur, fusions comprises. Les temps
d'inférence sont des moyennes de trois médianes de lots préparés
selon E10h, hors rendu et recherche des chemins.

#### E10k — RMSE du coefficient de freinage

| Observations | Constante | Inversion écrêtée | Stabilisée |
|---|---:|---:|---:|
| 48 pixels | 0,0574 | 0,0826 | 0,0527 |
| 192 pixels | 0,0574 | 0,0501 | 0,0368 |
| Continues bruitées | 0,0574 | 0,0409 | 0,0301 |
| Faible vitesse à 192 | 0,0578 | 0,1012 | 0,0570 |

Succès 3/3 à 192, RMSE stabilisée 0,0381, 0,0366 et 0,0358.
À faible vitesse le repli vers la moyenne évite les erreurs
extrêmes mais apporte peu face à la constante. Le support de k,
la loi de freinage et le niveau de bruit sont connus. Seul le
coefficient individuel est estimé. Les grandeurs physiques sont
mesurées avec les associations passées correctes.

#### E10l — RMSE de position à 192

Projection 0,2296 contre 0,2594 pour la même estimation de k
sans correction des mesures et 0,2516 pour quatre poids. Le témoin
projeté à k connu donne 0,1181, celui à k fixe 0,4497. Succès
1/3, la baisse face aux quatre poids atteint 7,9 %, 10,0 % et
8,3 % environ. Identité couleur de 99,71 % pour les deux méthodes.
La projection exige 253,9 µs contre 44,8 µs par lot de 1024.
À 48, le gain de position est faible (0,4943 contre 0,4963).

#### E10m — deux termes croisés sur de nouvelles scènes

| Méthode | RMSE 48 | RMSE 192 | Identité couleur 192 | µs / lot à 192 |
|---|---:|---:|---:|---:|
| Linéaire | 0,5370 | 0,2955 | 99,58 % | 12,0 |
| Réseau direct | 0,5424 | 0,4155 | 99,19 % | 78,8 |
| Réseau corrigé | 0,5329 | 0,3023 | 99,58 % | 92,6 |
| Quatre poids regroupés | 0,5020 | 0,2523 | 99,54 % | 46,8 |
| Six poids regroupés | 0,4992 | 0,2395 | 99,54 % | 55,8 |
| Projection physique | 0,4964 | 0,2314 | 99,58 % | 285,6 |

Succès 1/3. Les baisses de RMSE face aux quatre poids sont de
4,66 %, 5,69 % et 4,89 %. Le rapport inclut l'erreur standard
de la différence de MSE appariée conditionnelle aux poids. Les
six poids coûtent environ un cinquième du temps de la projection
mais davantage que les quatre. Pas de gain moyen en identité avec
couleur. Les termes croisés prédisent un déplacement sans expliciter k.
On ne peut déduire de ces croisements rectilignes synthétiques une
capacité à reconnaître des propriétés physiques sur film.

### Reprise E10n

Ouvrir un lot de virages avec rotation progressive du déplacement
et freinage individuel, signes de rotation opposés et direction
inconnue du modèle. Comparer à vitesse, quatre et six poids et
projection E10l. Isoler la contribution d'une estimation d'angle
sur deux déplacements et contrôler la dégradation en ligne droite.
Conserver une amplitude de virage inédite et la piste audio sur films.

### E10n–p — virages à freinage individuel

Python 3.11.18, PyTorch 2.7.1+cpu, un fil. Depuis la racine
`python turn_memory.py > reports/e10no.json` puis
`python soft_turn.py > reports/e10p.json`. Une exécution par protocole.
[E10n–o](../reports/e10no.json) ([calcul](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49906205683))
10,79 s CPU, [E10p](../reports/e10p.json) ([calcul](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49906571253))
10,48 s CPU. Trois graines de 1024 scènes appariées entre conditions,
nouvelles graines pour E10p. Les triplets donnent RMSE de position
sur historique correct, identité totale sans puis avec couleur
bornée (fusions comptées à zéro). Erreurs standards appariées sur
différences de MSE conditionnelles aux modèles. Comparer les temps
au sein d'une même exécution. Le calcul de variance a été mutualisé
après E10n et le prédicteur sans seuil le calcule aussi dans E10p.

#### E10n–o — 192 pixels, moyennes par graine

| Méthode | RMSE droite | RMSE 25° | Identité 25° sans couleur | Avec couleur |
|---|---:|---:|---:|---:|
| Vitesse constante | 0,804 | 1,912 | 67,79 % | 72,36 % |
| Réseau direct | 0,653 | 0,612 | 90,79 % | 97,75 % |
| Réseau corrigé | 0,695 | 0,612 | 92,35 % | 97,98 % |
| Quatre poids | 0,702 | 0,571 | 92,35 % | 98,37 % |
| Six poids | 0,702 | 0,504 | 92,97 % | 98,96 % |
| Projection sans rotation | 0,224 | 2,182 | 44,24 % | 48,83 % |
| Rotation estimée | 0,421 | 0,405 | 96,22 % | 99,38 % |
| Rotation avec seuil | 0,278 | 0,429 | 95,80 % | 99,19 % |

E10n passe 3/3, RMSE en virage 0,399, 0,414 et 0,403. Le modèle
connaît la forme de la loi physique. Angle et coefficient individuels
sont estimés. E10o échoue 3/3. Le seuil réduit l'erreur en ligne
droite, mais reste 24 % au-dessus de la projection sans rotation.
À 192, activation dans 3,65 % des lignes droites et 95,67 % des
virages. À 48, seuls 47,43 % des virages déclenchent la rotation,
RMSE 1,588 avec seuil, 1,095 sans seuil et 1,026 pour six poids.

#### E10p — pondération continue, RMSE sur un nouveau lot à 192

| Méthode | Droite | 10° | 25° | µs / 1024 prédictions |
|---|---:|---:|---:|---:|
| Six poids | 0,695 | 0,609 | 0,504 | 34,0 |
| Projection sans rotation | 0,227 | 0,931 | 2,169 | 172,3 |
| Rotation estimée | 0,416 | 0,412 | 0,402 | 305,3 |
| Seuil fixe et bruit | 0,275 | 0,578 | 0,426 | 315,0 |
| Pondération continue | 0,295 | 0,462 | 0,407 | 331,5 |

E10p échoue 3/3. En ligne droite, hausse de 7,53 %, 7,54 % et
7,25 % face au seuil. À 10°, la pondération réduit l'erreur de
20 % face au seuil mais reste derrière la rotation sans seuil.
Les temps excluent détection, construction des chemins et rendu.
La pondération coûte près de dix fois le modèle à six poids. Aucun
choix universel parmi ces variantes. Croisements synthétiques avec
rotation et freinage constants, couleur stable. Aucun résultat sur
un changement imprévu de direction ni sur des vidéos réelles.

### Reprise E10q

Comparer une correction angulaire économique du modèle à six poids
à la rotation explicite, à budget mesuré. Tester sur une distribution
continue d'angles avec un lot séparé de lignes droites. Réserver les
virages qui s'interrompent après la dernière observation pour le stress.
Mesurer séparément la RMSE, l'identité et le coût. Garder la piste
de localisation audio sur les films train.

### E10q–s — courbure compacte et futurs ambigus

Python 3.11.18, PyTorch 2.7.1+cpu, un fil. Depuis la racine
`python compact_turn.py > reports/e10qr.json` puis
`python dual_turn.py > reports/e10s.json`. Une exécution par protocole.
[E10q–r](../reports/e10qr.json) ([calcul](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49911559594))
12,33 s CPU, [E10s](../reports/e10s.json) ([calcul](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49911952670))
0,51 s CPU. Trois graines de 1024 préfixes chacune, nouvelles
graines pour E10s. Moyennes par graine. Les triplets E10q–r
donnent RMSE sur historique correct, identité totale sans puis avec
couleur bornée (fusions à zéro). Les erreurs standards concernent
les différences appariées de MSE huit moins six sur virage ou de
score d'énergie double moins milieu, conditionnellement au modèle.

#### E10q — prédiction à 192 pixels

| Modèle | RMSE droite | RMSE virage | Identité en virage avec couleur | µs / 1024 prédictions |
|---|---:|---:|---:|---:|
| Vitesse | 0,811 | 1,596 | 83,11 % | 5,8 |
| Réseau direct | 0,512 | 0,690 | 95,41 % | 34,0 |
| Six coefficients | 0,503 | 0,630 | 97,62 % | 41,1 |
| Huit coefficients | 0,403 | 0,429 | 99,32 % | 69,9 |
| Rotation explicite | 0,421 | 0,403 | 99,38 % | 380,8 |

Succès 3/3. Baisses de RMSE de 31,5, 33,0 et 31,2 % sur six
coefficients. Temps indicatifs hors rendu et recherche des chemins,
moyennes des médianes par graine. Le modèle à huit coefficients
coûte davantage que celui à six, mais environ 5,4 fois moins que
la rotation explicite. À 48, le gain de position se réduit
(1,018 contre 1,051). En virage interrompu à 192, l'erreur augmente
(1,155 contre 1,013). Le modèle exploite la continuité du virage.

#### E10r — une destination unique pour deux futurs

Succès 3/3 à 192. En mélange équilibré, la RMSE passe de 0,871
à 0,676 pour un plancher de 0,595. Sur les interruptions seules,
elle passe de 1,155 à 0,615. Sur les virages poursuivis, elle
monte de 0,429 à 0,733. À 48, la RMSE du mélange ne passe que
de 1,028 à 0,966. Le plancher dépend des paires construites et
ne constitue pas une limite pour d'autres distributions.

#### E10s — score d'énergie, plus faible est meilleur

| Part des virages poursuivis, 192 pixels | Milieu | Deux destinations | Poursuite seule |
|---|---:|---:|---:|
| 20 % | 0,541 | 0,385 | 0,828 |
| 50 % | 0,581 | 0,425 | 0,662 |
| 80 % | 0,621 | 0,464 | 0,496 |
| 100 % | 0,647 | 0,490 | 0,386 |

Succès 3/3. En 50/50, baisse relative de 27,2, 27,2 et 26,4 %
face au milieu. À 48, baisse moyenne de 13,4 %. Coût à 192 de
116,5 µs pour deux sorties contre 107,6 pour le milieu avec la même
construction explicite de caractéristiques, différente du calcul
regroupé E10q. Ces prédictions utilisent les historiques corrects.
Les deux branches sont entraînées avec les deux futurs simulés
par préfixe et les probabilités restent fixées à 50/50. Le modèle
ne devine pas la décision future. Si tous les virages continuent,
la poursuite seule gagne. Pas de validation sur vidéo réelle.

### Reprise E10t

Retirer les futurs appariés à l'entraînement. Une seule destination
observée par préfixe, sans étiquette de branche. Comparer deux
sorties apprises par score d'énergie à la moyenne et au témoin
supervisé E10s. Vérifier la séparation des hypothèses et le coût
sur scènes inédites. Garder les paires pour l'évaluation et
conserver la piste audio sur films train.

### E10t–u — une seule suite observée par préfixe

Python 3.11.18, PyTorch 2.7.1+cpu, un fil. Depuis la racine
`python single_future.py > reports/e10t.json` puis
`python forecast_axis.py > reports/e10u.json`. Le second script
peut aussi lire directement les coefficients archivés. Une exécution
par protocole. [E10t](../reports/e10t.json) ([calcul](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49913323640))
2,50 s CPU et [E10u](../reports/e10u.json) ([calcul](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49913656273))
0,020 s CPU. Moyennes sur trois graines, 1024 préfixes de test
par graine et par condition. Erreurs standards appariées du score
d'énergie conditionnelles aux modèles, face à la moyenne puis au
contrôle tourné. Pas de sélection de la meilleure destination.

#### E10t — score d'énergie sur les virages, plus faible est meilleur

| Côté | Moyenne | Deux sorties initialement identiques | Une cible par préfixe | Deux cibles étiquetées E10s |
|---|---:|---:|---:|---:|
| 48 | 0,8258 | 0,8350 | 0,6908 | 0,7107 |
| 192 | 0,5831 | 0,5880 | 0,4272 | 0,4241 |

Succès 3/3. À 192, baisse de 26,7 % face à la moyenne, score
environ 0,7 % au-dessus du témoin à deux cibles. Le témoin utilise
les moindres carrés et non la même perte, il ne constitue donc
pas une borne. Rapports des séparations moyennes prédites et
réelles 1,020, 1,072 et 1,026. Corrélations 0,931, 0,936 et
0,929. Sans perturbation initiale les sorties restent confondues.
Moyenne des temps médians de prédiction pour 1024 historiques
à 192, 152,3 µs contre 151,5 µs pour la moyenne avec les mêmes
caractéristiques. Les matrices 8×2 enregistrées incluent déjà
le changement de base. Elles suffisent pour prédire, mais ne
contiennent pas l'état Adam pour reprendre une optimisation.

#### E10u — orientation sur nouvelles scènes, sans réentraînement

| Côté | Score appris | Rotation 90° | Axe à moins de 20° | Écart ≥ 1 sur droites |
|---|---:|---:|---:|---:|
| 48 | 0,6943 | 0,7211 | 59,04 % | 30,57 % |
| 192 | 0,4281 | 0,5251 | 98,20 % | 0,03 % |

Succès 3/3 à 192. Les scores portent sur toutes les courbes.
L'orientation est mesurée seulement sur les 1384 paires sur 3072
dont les destinations réelles sont distantes d'au moins une unité.
L'erreur moyenne d'appariement y passe de 1,103 à 0,339.
L'axe ne distingue pas l'ordre des deux branches. Sur les droites,
l'écart réel est nul mais l'écart prédit moyen vaut encore 0,368
à 192 et 0,890 à 48. Il peut aussi refléter le bruit de mesure.
Aucune preuve de probabilités calibrées. Les deux sorties et leurs
poids égaux sont imposés, les trajectoires passées sont fournies
correctement associées. Aucune validation sur des vidéos réelles.

### Reprise E10v

Changer la fréquence des interruptions (20/80 et 80/20) sur des
graines inédites et vérifier si deux sorties à poids fixes se
confondent ou ignorent le futur rare. Comparer à une probabilité
apprise sur calibration distincte sans étiquette de branche.
Préserver l'invariance à la permutation et mesurer le coût des
erreurs sur le futur rare. Conserver la piste audio sur films train.

### E10v–x — que devient le scénario rare ?

Python 3.11.18, PyTorch 2.7.1+cpu, un fil. Depuis la racine
`python rare_future.py > reports/e10vw.json` (lit les poids E10t),
puis `python joint_future.py > reports/e10x.json`. Une exécution par
protocole. [E10v–w](../reports/e10vw.json) ([calcul](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49914860930))
1,88 s CPU et [E10x](../reports/e10x.json) ([calcul](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49915228404))
7,13 s CPU. Moyennes de trois graines de 1024 préfixes de test,
appariés entre régimes mais nouveaux pour E10x. Score d'énergie
plus faible préférable. Pondération exacte des deux pertes de test
par les fréquences du simulateur. Les erreurs standards des rapports
sont conditionnelles aux ajustements. Les trois graines ne suffisent
pas pour conclure à une généralisation large.

#### E10v–w — calibration séparée, grille 192

| Scénario rare | Entraînement initial | Global 50/50 | Global calibré | Rare 50/50 | Rare calibré | Séparation |
|---|---|---:|---:|---:|---:|---:|
| Poursuite | Déséquilibré | 0,3405 | 0,3397 | 0,8975 | 0,9057 | 66,23 % |
| Poursuite | Équilibré E10t | 0,3846 | 0,3393 | 0,4977 | 0,6966 | 98,58 % |
| Interruption | Déséquilibré | 0,4175 | 0,4075 | 0,5722 | 0,6566 | 92,06 % |
| Interruption | Équilibré E10t | 0,4694 | 0,4223 | 0,3564 | 0,5598 | 98,58 % |

50/50 désigne les poids prédits avant calibration. La séparation
mesure les préférences distinctes sur les paires éloignées, pas
la reconnaissance du futur réalisé. E10v échoue 3/3, le gain
global reste sous 5 %. E10w passe 2/3. Sur 13302 avec interruption
rare, le score global dépasse de 5,41 % le témoin calibré au lieu
des 5 % autorisés. La géométrie équilibrée conserve mieux les deux
destinations, mais sa calibration dégrade le score rare par rapport
à ses propres poids égaux.

#### E10x — optimisation conjointe, grille 192

| Rare | Poids | Global | Rare | Fréquent | Séparation |
|---|---|---:|---:|---:|---:|
| Poursuite | Fixes | 0,3398 | 0,8790 | 0,2049 | 67,80 % |
| Poursuite | Appris | 0,3348 | 0,7286 | 0,2364 | 96,57 % |
| Interruption | Fixes | 0,4170 | 0,5883 | 0,3742 | 89,43 % |
| Interruption | Appris | 0,4122 | 0,5674 | 0,3734 | 94,52 % |

E10x échoue au critère conjoint 3/3. En poursuite rare, baisses
du score rare de 17,54, 16,48 et 17,32 %, au prix d'une hausse
sur le cas fréquent. En interruption rare, seulement 4,01, 2,38
et 4,28 %. À 48, les scores globaux changent de moins de 0,001.
La plus petite masse moyenne à 192 vaut 0,323 ou 0,413 selon
le régime. Ce ne sont pas des fréquences d'événements identifiées.
Le modèle ajuste à la fois ses destinations et leur poids. Les
coefficients sauvegardés permettent l'inférence, pas la reprise
de l'optimiseur. Historiques simulés déjà associés.

### Reprise E10y

Distinguer déséquilibre et difficulté intrinsèque de chaque branche.
Comparer sur mêmes préfixes un train équilibré et déséquilibré,
avec une branche de poursuite plus incertaine ou de bruit égalisé.
Mesurer l'erreur par destination avant et après calibration. Réserver
les changements de régime temporels à un test inédit. Garder la
localisation temporelle audio comme piste sur films réels.

### E10y–z — fréquence, difficulté et adaptation temporelle

Python 3.11.18, PyTorch 2.7.1+cpu, un fil. Depuis la racine
`python frequency_noise.py > reports/e10y.json` puis
`python online_mass.py > reports/e10z.json`. E10z recharge les
coefficients enregistrés de E10y. Une exécution par protocole.
[E10y](../reports/e10y.json) ([calcul](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49916638134))
7,49 s CPU, [E10z](../reports/e10z.json) ([calcul](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49917038869))
0,090 s CPU. Moyennes de trois graines, grille 192, historiques
synthétiques fournis correctement associés. Score d'énergie plus
faible préférable. Les paires et flux appariés ne sont pas des
réplications indépendantes.

#### E10y — géométrie équilibrée, masses égales

| Bruit supplémentaire | Score poursuite | Score interruption | Distance minimale poursuite | Distance minimale interruption |
|---|---:|---:|---:|---:|
| Aucun | 0,4920 | 0,3652 | 0,3562 | 0,2453 |
| Poursuite | 0,6026 | 0,3616 | 0,5000 | 0,2450 |
| Interruption | 0,4856 | 0,5033 | 0,3533 | 0,4154 |

Succès 3/3. Sans bruit ajouté, écarts de score 0,1485, 0,1174
et 0,1145. La différence persiste même à fréquence équilibrée.
Ajouter du bruit à l'interruption inverse légèrement le classement
moyen. Le bruit est manipulé à la fois au train et au test. Cela
ne prouve pas qu'il explique seul l'asymétrie initiale. La distance
minimale est un diagnostic après observation. Les rapports donnent
les erreurs standards appariées conditionnelles aux ajustements.

À 20 % de poursuite, sans bruit supplémentaire, l'entraînement
équilibré puis calibré ramène le score rare de 0,9164 à 0,6889
(−24,8 %), mais le global de 0,3432 à 0,3441. À 20 % d'interruption,
le score rare passe de 0,6646 à 0,5621 et le global de 0,4134
à 0,4221. Préserver la destination rare n'implique pas de gain global.

#### E10z — ajustement causal d'une masse, prédicteur gelé

Moyenne des deux ordres des blocs pour les flux variables. Les
scores sont les espérances aux fréquences simulées. Les réalisations
observées et masses moyennes par bloc figurent dans le rapport.

| Pondération | Global variable | Rare | 64 premiers pas après bascule | Stationnaire 50/50 |
|---|---:|---:|---:|---:|
| Fixe 50/50 | 0,4252 | 0,4252 | 0,4113 | 0,4252 |
| Tout le passé | 0,4257 | 0,4615 | 0,4582 | 0,4256 |
| 64 derniers | 0,3885 | 0,5793 | 0,4284 | 0,4279 |
| 64 derniers, borné | 0,3881 | 0,5660 | 0,4276 | 0,4279 |

Succès 3/3 selon le critère global. Baisse de 8,24 à 8,92 %
sur les six combinaisons graine × ordre face à 50/50. Perte de
0,52 à 0,78 % en stationnaire. La fenêtre pénalise le scénario
rare (+36,2 %) et réagit en retard juste après les bascules.
La borne atténue peu cette perte. Aucune mise à jour des 16
coefficients, aucune détection explicite du changement ni accès
au taux réel. Calcul vectorisé causal, pas de mesure de latence
d'un système temps réel. Ne pas activer ce choix par défaut.

### Reprise E11a proposée

Tester un compromis explicite entre score moyen et protection
du futur rare. Fixer le budget de dégradation avant les essais,
calibrer sur des flux séparés, vérifier sur durées de blocs et
taux inédits. Comparer à 50/50 et à E10z. Distinguer une meilleure
prévision d'une préférence pour un risque plus faible. Garder la
piste de localisation audio sur vidéos réelles.

## E11a–b — protection du futur rare, 16 décembre 2026

[Protocole](RESEARCH.md) · [Mesures par graine](../reports/e11ab.json) ·
[Exécution](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49918382872).
Reproduction depuis la racine avec `python risk_mass.py`. Python 3.11.18,
PyTorch 2.7.1+cpu, un fil, 0,586–0,595 s CPU par graine avec calibration
(hors imports et chargement). Graines 13501–13503. Les 16 coefficients
de chaque modèle E10y et les deux positions restent gelés. E11a sélectionne
un seul facteur par graine, 0,30 dans les trois cas. E11b limite la masse
à environ [0,4756, 0,5244] sans ajustement.

Moyenne des variations relatives en % face à 50/50 sur 24 combinaisons
appariées (3 graines × 2 ordres × 2 durées × 2 fréquences). Un signe
négatif indique une amélioration. Colonne stable sur les trois témoins
séparés. La colonne bascule concerne les 64 observations suivantes.

| Méthode | Espéré | Réalisé | Rare | Bascule | Stable | Flux variables conformes |
|---|---:|---:|---:|---:|---:|---:|
| E10z | −5,74 | −5,90 | +28,14 | +3,11 | +0,66 | 0/24 |
| E11a | −3,16 | −3,21 | +7,01 | +0,30 | +0,06 | 11/24 |
| E11b | −1,50 | −1,52 | +3,10 | +0,12 | +0,09 | 6/24 |

**Échec sur le critère complet pour les trois graines** dans chaque méthode.
Tous les témoins respectent le plafond de 1 %. Détail des moyennes
par régime, variation du score espéré puis du score rare en %.

| Durée, minorité | E11a | E11b |
|---|---:|---:|
| 128, 15 % | −3,17 / +6,34 | −1,31 / +2,20 |
| 128, 30 % | −1,00 / +3,51 | −0,68 / +2,16 |
| 1024, 15 % | −6,40 / +11,70 | −2,60 / +4,06 |
| 1024, 30 % | −2,05 / +6,48 | −1,40 / +3,98 |

Avec 1024 scènes et 15 % de minorité, E11a dépasse systématiquement
le budget rare (+11,05 à +12,32 %). Le facteur calibré laisse encore
trop de poids au scénario dominant dans ces blocs longs. E11b atteint
les 2 % de gain uniquement dans ce régime (2,55 à 2,65 %). Sa garantie
ponctuelle porte exclusivement sur le score d'énergie à positions fixes.
Les flux réutilisent des scènes et tirages entre conditions, donc les 24
combinaisons ne sont pas 24 réplications indépendantes. Trois graines
seulement, aucune validation vidéo ni mesure de latence. Conserver 50/50
par défaut.

### Reprise E11c proposée

Estimer sur flux indépendants le meilleur gain accessible sous contrainte
avec un oracle connaissant la fréquence du bloc et une masse constante par
régime. Comparer à un oracle limité par la borne ponctuelle. Distinguer
la perte liée au délai d'estimation de celle imposée par le budget avant
de complexifier le détecteur de changements. Garder la piste audio réelle.

## E11c — ce que permet la fréquence connue, 16 décembre 2026

[Protocole](RESEARCH.md) · [Rapport](../reports/e11c.json) ·
[Exécution](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/49923986905).
Reproduire avec `python oracle_mass.py`. Python 3.11.18, PyTorch
2.7.1+cpu, un fil, 0,327–0,329 s CPU par graine (13501–13503),
calibration et évaluation vectorisées, hors imports et chargement.
16 coefficients gelés par modèle, table de cinq masses par oracle.
Le sens des sorties varie selon la graine, les distances de calibration
déterminent l'orientation. Aucun entraînement des positions.

Gain espéré moyen face à 50/50 et surcoût rare moyen en %, pour
chaque fréquence minoritaire. Douze flux par fréquence (deux ordres,
deux durées, trois graines). Les trois témoins stables passent pour
toutes les méthodes. Les flux sont appariés, pas indépendants.

| Information et contrainte | Gain 15 % | Rare 15 % | Gain 30 % | Rare 30 % | Flux conformes |
|---|---:|---:|---:|---:|---:|
| E11b causal | 1,97 | 3,15 | 1,06 | 3,12 | 6/24 |
| Taux connu, même borne | 2,74 | 4,26 | 1,51 | 4,26 | 12/24 |
| Taux connu, libre | 14,66 | 56,47 | 4,79 | 28,68 | 0/24 |
| Taux connu, moyenne 10 % | 5,76 | 10,00 | 2,98 | 10,00 | 12/24 |
| Taux connu, moyenne 9 % | 5,28 | 9,00 | 2,76 | 9,00 | 24/24 |

À 30 %, le majorant analytique sur les flux observés vaut 1,627 à
1,684 % (arrondi), sous les 2 % requis. Accélérer la détection seule
ne suffit donc pas pour une masse constante par taux dans l'intervalle
E11b. Ce calcul ne limite ni les masses dépendant du contenu de chaque
scène ni d'autres modèles. À 15 %, connaître le régime apporte 0,77
point en moyenne sous la même borne. L'écart inclut bruit, délai et
différence d'estimation.

Le réglage moyen à 10 % atteint +10,12 % de perte rare au pire et
échoue sur la moitié des flux. Avec la marge prévue à 9 %, la perte
rare varie de 8,91 à 9,11 %, les gains espérés de 5,21 à 5,39 % et
2,71 à 2,85 % respectivement. Gains réalisés moyens de 5,34 et 2,84 %.
Cette protection moyenne ne garantit rien par scène. Le taux fourni
est inaccessible au modèle en usage normal. Maintenir 50/50 par défaut.
Aucune extrapolation à la vidéo ou au coût énergétique en production.

### Reprise E11d proposée

Tester la marge de 9 % sans taux fourni. Calibrer hors test les deux
limites de masse selon la branche rare et borner la sortie causale
E10z. Comparer fenêtres 16 et 64, isoler les erreurs de sens après
bascule et vérifier le témoin stable. Nouveaux flux, mêmes seuils.
Mesurer séparément le temps de mise à jour par observation sur CPU.

## E11d — adaptation causale, 17 décembre 2026

[Protocole](RESEARCH.md) · [Rapport par graine](../reports/e11d.json) ·
[Exécution](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/50005543635).
Reproduire avec `python rolling_mass.py`. Python 3.11.18, PyTorch
2.7.1+cpu, un fil, 0,290–0,348 s CPU par graine (13501–13503),
hors imports et chargement. 16 coefficients gelés, deux bornes calibrées,
deux sommes et 16 ou 64 couples de scalaires mémorisés. Le test de
causalité modifie les observations à partir de t et vérifie que les
prévisions jusqu'à t inclus restent identiques. Concordance vérifiée
avec E10z vectorisé borné en double précision.

Moyennes des variations relatives par flux face à 50/50, en %.
Gains positifs pour les scores espérés et réalisés, surcoûts positifs
pour le score rare. Seuils inchangés. Tous les témoins stables
respectent 1 % (surcoûts moyens de 0,45 et 0,34 % pour 16 et 64).

| Méthode | Gain espéré | Gain réalisé | Surcoût rare | Flux variables conformes |
|---|---:|---:|---:|---:|
| E11b causal | 1,48 | 1,49 | 3,06 | 6/24 |
| E11d 16 | 3,26 | 3,23 | 7,25 | 14/24 |
| E11d 64 | 2,74 | 2,74 | 6,54 | 18/24 |
| Extrême choisi avec taux connu | 4,01 | 3,98 | 9,00 | 24/24 |

| Durée, minorité | Gain 16 (%) | Gain 64 (%) | Succès 16 et 64 sur 6 |
|---|---:|---:|---:|
| 128, 15 % | 4,38 | 2,39 | 6 et 6 |
| 128, 30 % | 1,66 | 1,12 | 0 et 0 |
| 1024, 15 % | 5,04 | 4,96 | 6 et 6 |
| 1024, 30 % | 1,97 | 2,50 | 2 et 6 |

Échec du critère complet pour les deux fenêtres sur les trois graines.
Les pertes rares maximales par flux restent à 8,91 et 8,72 %.
Seul le gain minimal de 2 % pose problème. À 128 et 30 %, les gains
vont de 1,46 à 1,81 % pour 16 et de 0,86 à 1,23 % pour 64.
Les 64 pas suivant une bascule donnent 17,03 % de mauvais choix
de branche pour 16 contre 52,67 % pour 64, par rapport au témoin à
taux connu. Hors de ces périodes, démarrage inclus, 5,81 % contre
0,30 %. Égalité au premier pas. La fenêtre courte réagit plus vite
mais fluctue davantage. Flux appariés, trois graines seulement,
protection moyenne sans garantie individuelle. Maintenir 50/50 par défaut.

Médianes CPU par graine de 629 à 635 ns par pas pour 16 et de 624 à
635 ns pour 64. Cinq passages de 4096 pas après chauffe sur le témoin
stationnaire, appels Python et stockage de la sortie inclus. Ces mesures
sur le runner excluent perception, prédiction des positions, conversion
et quantification. Elles ne mesurent ni l'énergie ni la latence complète.

### Reprise E11e proposée

Comparer sur de nouvelles scènes les deux fenêtres fixes à une mémoire
longue raccourcie temporairement quand les observations récentes
contredisent durablement la branche dominante. Fixer la règle sur
calibration séparée. Compter les fausses alertes en régime stable,
mesurer le délai après bascule et conserver les critères E11d.

## E11e — sélection entre mémoires, 17 décembre 2026

[Protocole](RESEARCH.md) · [Rapport](../reports/e11e.json) ·
[Exécution](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/50006437097).
Reproduction avec `python adaptive_mass.py`. Python 3.11.18,
PyTorch 2.7.1+cpu, un fil, 0,425 à 0,476 s CPU par graine hors
imports et chargement, calibration et évaluation comprises. Même
modèle à 16 coefficients gelés, deux bornes et deux historiques.
Persistance calibrée de 4, 4 et 2 pas pour 13501, 13502, 13503.
Simulation par relecture des deux sorties causales précalculées,
aucune mesure de latence en production.

Variations relatives moyennes face à 50/50 sur 24 flux appariés.
Les références fixes sont recalculées sur les mêmes scènes nouvelles.

| Mémoire | Gain espéré | Gain réalisé | Surcoût rare | Flux conformes |
|---|---:|---:|---:|---:|
| 16 | 3,24 % | 3,15 % | 7,12 % | 13/24 |
| 64 | 2,77 % | 2,64 % | 6,56 % | 18/24 |
| Adaptative | 3,28 % | 3,16 % | 7,33 % | 17/24 |

Gain adaptatif moyen par graine de 3,21 à 3,41 %, seulement 0,02
à 0,05 point devant 16. Trois graines ne suffisent pas à établir un
avantage robuste. Échec du critère complet sur chaque graine.
Surcoût rare maximal 8,96 %, témoin stable au plus +0,40 %.
Échecs du seuil de gain à 30 % de minorité, six sur six à 128 pas
(gain moyen 1,66 %) et un sur six à 1024 pas (2,14 %).

385 des 408 bascules sont suivies d'un déclenchement dans les 64 pas,
délai moyen conditionnel 12,18 pas. Aucune alerte dans ce délai pour
23 bascules. En stationnaire, 71, 64 et 92 fausses alertes par 4096
pas, soit 50 à 72 % du temps en mémoire courte. Un désaccord près de
50/50 suffit trop souvent. Le taux de déclenchement après bascule
surestime donc potentiellement la capacité à repérer un changement.
Conserver 50/50 par défaut et suspendre les réglages sur ce banc.
Si reprise, tester une amplitude minimale de désaccord hors test.

### Reprise proposée — comparaison vidéo

Priorité à une comparaison de représentations sur vidéos réelles,
voir le plan dans RESEARCH.md. Aucun modèle externe chargé ou testé
dans E11e. Les scores synthétiques ne démontrent aucun avantage sur
un encodeur vidéo préentraîné.

## E12a — anticipation à 200 ms, 17 décembre 2026

[Protocole](RESEARCH.md) · [Mesures et empreintes](../reports/e12a.json) ·
[Exécution](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/50007723133).
Après installation de PyAV 16.1.0, lancer `python anticipate.py`.
Le premier essai s'est arrêté avant mesure en l'absence de ffprobe.
PyAV lit désormais pixels et PTS ensemble. Images grises 42×24, 8
images strictement antérieures à la décision, aucun son ni annotation
dans les entrées. Horodatages croissants à origine nulle et empreintes
vérifiées. Aucun contrôle humain de l'alignement des annotations.

Les douze films E7k/m de Greatest Hits totalisent 11 808 images.
Ajustement sur 5 films (1531 fenêtres dont 241 positives), validation
sur 3 (937 dont 172), test sur 4 (1116 dont 121). Dates disjointes,
sans garantie de lieux ou objets distincts. Calcul déterministe sans
initialisation aléatoire. AP moyenne non pondérée entre films, rappel
et faux positifs calculés sur l'ensemble des fenêtres de test.

| Modèle | Coefficients avec biais | AP | Rappel | Faux positifs |
|---|---:|---:|---:|---:|
| Constante | 1 | 0,0876 | 0/121 | 0/995 |
| Mouvement global | 8 | 0,1227 | 24/121 | 141/995 |
| Mouvement local | 43 | 0,1239 | 35/121 | 168/995 |

**Critère rejeté.** Le mouvement local gagne 0,0363 d'AP face à la
constante mais seulement 0,0013 face au global. Il bat le global
sur trois films sur quatre, AP locale de 0,0243 à 0,2769. Le taux de
faux positifs atteint 16,88 % (plafond 15 %). Toutes les vraies alertes
locales viennent du même film du 6 octobre. Fenêtres chevauchantes,
plusieurs décisions possibles par frappe. Aucun résultat de détection
par événement ni généralisation hors corpus.

Python 3.11.18, PyTorch 2.7.1+cpu, un fil Torch et un fil de décodage,
61 606 629 octets de médias temporaires. CPU hors téléchargement
12,274 s pour décoder et extraire, 0,0057 s pour ajuster et évaluer
les trois modèles. Pic RSS du processus de tests partagé 457 620 Kio,
non attribuable au seul module. Pas de cache persistant.

## E12b — contrôle d'entrée, 17 décembre 2026

[Relevé](../reports/e12b.json) · [Exécution](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/50008012246).
`python video_preflight.py` reprend la première décision du premier
film d'ajustement à 2 s. Huit images RGB de 340×604 pixels aux mêmes
indices que E12a, de 1,7351 à 1,9686 s. Lecture partielle et conversion
en 0,067 s CPU, une mesure. Pas de redimensionnement modèle, aucun
encodage neuronal. La requête HEAD officielle répond 200 et annonce
1 664 223 428 octets. Aucun poids téléchargé. Aucun score V-JEPA.

### Reprise E12c

Vérifier la portée de la licence sur le fichier de poids et rechercher
une distribution officielle de l'encodeur seul avec empreinte publiée.
Éviter le téléchargement récurrent de 1,66 Go dans la CI ordinaire.
Prévoir un essai CPU unique avec poids vérifiés, sans exécuter de
code distant non relu. Mesurer temps et pic mémoire sur le premier
extrait, vérifier que huit images sont acceptées et que les sorties
sont finies avant toute extension. Si le coût est excessif, définir
un échantillonnage commun avant mesure, recalculer les témoins sur les
mêmes coupures et garder des sessions inédites pour la confirmation.

## E12c — premier encodage V-JEPA 2.1, 17 décembre 2026

[Mesures](../reports/e12c.json) · [Exécution CPU](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/50008919022).
Commande explicite `python video_probe.py` avec PyAV 16.1.0, Python
3.11.18, PyTorch 2.7.1+cpu sous Linux. Téléchargement temporaire des
poids officiels (1 664 223 428 octets), hors tests ordinaires. Aucun
poids ni film conservé. Pas de distribution officielle séparée de
l'encodeur avec empreinte trouvée lors de la recherche. SHA-256 du
premier transfert HTTPS enregistré dans le rapport et désormais exigé
avant chargement. C'est une empreinte de reproductibilité locale,
sans attestation indépendante de Meta. Taille et CRC ZIP vérifiés,
chargement restreint aux poids, correspondance stricte des clés EMA.
Cinq fichiers de la révision E12b vérifiés par empreinte, deux imports
inutilisés désactivés (audio et drop path nul). Licence du projet et
limites documentées en E12b. Aucune redistribution du modèle.

**Compatibilité confirmée sur un extrait** du 16 février 2015,
mêmes huit PTS que E12b. Encodeur gelé de 86 833 152 paramètres,
sans prédicteur. Sortie 1×2304×768 en float32 (6,75 Mio), finie,
écart type moyen entre jetons 0,5071. Écart quadratique moyen
racine 0,5492 face à la lecture inversée, à indices fixes. La simple
permutation des contenus peut suffire à produire cet écart. Aucune
preuve de compréhension temporelle ou de prédiction d'une frappe.

Xeon 6975P-C, un fil Torch. Premier passage chargé 3,913 s CPU,
puis 3,944 à 4,060 s, médiane 3,952 s. Pic RSS du processus isolé
1 147 Mio, incluant import, décodage, contrôle sur architecture
initialisée et chargement. Un seul film et trois répétitions, aucun
test GPU ou mesure électrique. À débit identique, extrapolation de
3,93 heures CPU pour 3584 fenêtres, 23,63 Gio pour conserver toutes
les sorties brutes. Ni l'une ni l'autre opération n'a été effectuée.

### Reprise E12d — comparaison pilote appariée

[24 coupures fixées](../reports/e12d_pairs.json), protocole dans
[RESEARCH.md](RESEARCH.md). Réutiliser une seule instance et réduire
chaque sortie par moyenne sur les jetons avant stockage. Comparer
aux deux témoins recalculés aux mêmes coupures, sans confondre ce
classement sur paires avec l'AP E12a en flux continu. Aucune décision
d'adoption à ce stade.

## E12d — comparaison appariée, 17 décembre 2026

[Plan fixé en PR 79](RESEARCH.md) · [Paires](../reports/e12d_pairs.json) ·
[Résultats par film](../reports/e12d.json) · [Exécution](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/50009637784).
Reproduction ponctuelle avec `python video_pairs.py` en environnement
E12c. Le SHA-256 mesuré en E12c a été vérifié avant chargement.
Dix exemples d'ajustement, six de validation et huit de test, une
paire par film. Même ridge déterministe avec biais, 8, 43 ou 769
coefficients. Aucun réglage des 86 833 152 paramètres de l'encodeur.
Score : nombre de films où la fenêtre précédant une frappe reçoit un
score plus élevé que la fenêtre témoin.

| Entrée | Validation | Test |
|---|---:|---:|
| Mouvement global | 2/3 | 2/4 |
| Mouvement local | 3/3 | 1/4 |
| V-JEPA 2.1, moyenne des jetons | 3/3 | 3/4 |

Critère pilote atteint exactement. Un seul film d'avance sur le global.
Les trois méthodes échouent sur 2015-10-06-21-19-34-14.mp4. Marges de
l'encodeur en test de −0,0144 à +0,0126, scores non calibrés.
**Biais temporel identifié après mesure** : dans 4/4 paires de test,
la fenêtre positive est la plus tardive (9/12 sur tout le corpus).
Un témoin choisissant systématiquement le dernier extrait réussirait
donc 4/4. L'heure absolue n'entre pas dans les modèles, mais l'évolution
du contexte peut suffire. Le petit nombre de films, leur réutilisation
et la sélection de négatifs éloignés interdisent toute conclusion
générale. Le classement ne mesure ni rappel en continu ni taux de
fausses alertes. Pas d'adoption par défaut.

Un fil Torch. CPU pour les 24 encodages et moyennes 145,39 s soit
6,06 s par fenêtre, plus 4,26 s de préparation RGB. Références légères
7,00 s sur les films complets avant sélection, donc charges de décodage
différentes. Ajustement et évaluation 0,0011 s. Pic RSS du processus
1 023 768 Kio. Hors téléchargement et initialisation dans ces durées.
Le temps par extrait dépasse l'estimation E12c de 3,95 s. Ne pas en
déduire une latence universelle ni une consommation électrique.

### Reprise E12e proposée

Sur des sessions réservées, fixer des triplets avant calcul, une frappe
et deux témoins à distances temporelles égales avant et après. Vérifier
l'éligibilité sans scores, compter les exclusions. Inclure les règles
chronologiques et une référence sur image fixe pour isoler l'apport du
mouvement. Comparer les deux ordres séparément et le classement moyen
par film. Limiter d'abord le coût avec les témoins légers, réserver
l'encodeur gelé aux essais ponctuels. Ne pas réutiliser les quatre films
pour confirmer l'avantage.

## E12e — contrôle de l'ordre, 17 décembre 2026

[Plan](RESEARCH.md) · [Manifeste, marges et mesures](../reports/e12e.json) ·
[Exécution](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/50013045139).
`python symmetric_hits.py` avec PyAV 16.1.0, Python 3.11.18,
PyTorch 2.7.1+cpu. Greatest Hits, Owens et coll., CC BY 4.0,
mêmes sources et attribution que E7k/m. Les ticks sont en dixièmes
de seconde, les marges valent score positif moins score témoin.
Le manifeste distingue les cinq paires d'ajustement des six triplets
d'évaluation par leur longueur. Sélection sur annotations avant calcul.
Parmi les treize candidats parcourus, six exclus pour historique,
un pour date, aucun pour manque de triplet. Six fichiers et secondes
de capture distincts de l'historique examiné. Dates disjointes de
l'ajustement, mais toutes déjà rencontrées ailleurs dans le projet.
L'indépendance des lieux, objets et sessions n'est pas établie.

| Représentation | Face au témoin antérieur | Face au témoin postérieur | Total |
|---|---:|---:|---:|
| Toujours le plus tardif | 6/6 | 0/6 | 6/12 |
| Toujours le plus précoce | 0/6 | 6/6 | 6/12 |
| Dernière image | 0/6 | 1/6 | 1/12 |
| Mouvement global | 2/6 | 3/6 | 5/12 |
| Mouvement local | 4/6 | 4/6 | 8/12 |

Seul le mouvement local passe son critère, exactement au seuil.
Il surclasse les deux témoins simultanément sur trois films sur six.
Le mauvais résultat de l'image seule ne prouve pas l'absence de signal
statique, notamment avec dix exemples d'ajustement seulement.
Ridge déterministe, 61, 8 et 43 coefficients avec biais pour image,
global et local. Un fil Torch, 9,11 s CPU hors collecte et sélection,
pic RSS 596 624 Kio. Les douze comparaisons sont corrélées par film.
L'ordre absolu ne suffit plus en comparaison par paire. La fenêtre
positive est toujours au centre du triplet, les notes sont donc
calculées indépendamment sans donner l'indice dans le triplet.

## E12f — encodeur gelé sur les mêmes triplets

[Mesures](../reports/e12f.json) · [Exécution](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/50013349146).
`python symmetric_encoder.py` reprend le manifeste figé E12e.
Même environnement, sources et empreintes de l'encodeur que E12c/d.
86 833 152 paramètres gelés, moyenne des jetons puis 769 coefficients
avec biais. Aucune optimisation sur le test. Même règle déterministe
et mêmes fenêtres que les témoins. Le critère de préférence a été
fixé après les résultats légers et avant l'encodage.

V-JEPA 2.1 réussit 5/6 contre le témoin antérieur et 3/6 contre le
postérieur, soit 8/12 comme le mouvement local. Il bat les deux
témoins simultanément sur 3/6 films. **Critère rejeté** sur les deux
conditions. Ne pas interpréter le dernier chiffre flottant des taux
comme un avantage. Les succès diffèrent sur quatre comparaisons,
deux en faveur de chaque méthode. Un seul film pèse un sixième du score.
Ni équivalence générale ni supériorité démontrée. Pas de mesure
d'anticipation continue. Conserver la référence locale légère.

Sur un fil, 189,06 s CPU pour les 28 encodages et moyennes, 193,76 s
avec préparation RGB et ajustement, hors acquisition et initialisation.
Pic RSS 1 028 940 Kio. Les temps E12e et E12f couvrent des décodages
différents, sans mesure électrique. Pas de téléchargement récurrent
dans les tests ordinaires.

### Reprise E12g proposée

Tester d'abord sur des films réservés si le mouvement local conserve
son avantage avec des témoins plus proches et un historique strictement
antérieur. Mesurer aussi la qualité en continu et les fausses alertes
à seuil calibré sur des dates séparées. Conserver la comparaison par
sens et un témoin statique. Éviter de régler une fusion sur ces six
films. Ne relancer le grand encodeur que pour une hypothèse ciblée.

## E12g — témoins proches et lecture continue, 17 décembre 2026

[Plan](RESEARCH.md) · [Mesures par film](../reports/e12g.json) ·
[Exécution](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/50015233937).
`python close_hits.py` avec PyAV 16.1.0, Python 3.11.18,
PyTorch 2.7.1+cpu. Greatest Hits, Owens et coll., CC BY 4.0, mêmes
sources E7k/m. Sur 32 candidats parcourus, 19 exclusions historiques
et 7 pour date. Six fichiers distincts, dates disjointes du train
et de la calibration mais déjà rencontrées ailleurs dans le projet.
Dans les six cas, le premier écart admissible était de 600 ms.
Les 5 paires train E12d et les 3 films de calibration E12a restent
séparés du test. Ridge déterministe, 8, 43 ou 61 coefficients avec
biais respectivement. Un fil Torch, 10,05 s CPU hors collecte,
pic RSS 394 408 Kio. Aucun encodage V-JEPA.

| Méthode | Avant | Après | AP macro | Rappel fenêtres | Faux positifs fenêtres | Alertes fausses / émises | Fausses/min |
|---|---:|---:|---:|---:|---:|---:|---:|
| Global | 4/6 | 4/6 | 0,1704 | 30,14 % | 23,23 % | 205/243 | 58,13 |
| Local | 4/6 | 1/6 | 0,1401 | 10,99 % | 8,78 % | 90/105 | 25,52 |
| Image fixe | 3/6 | 3/6 | 0,1378 | 8,16 % | 9,43 % | 46/52 | 13,04 |

**Hypothèses locales rejetées.** 5/12 contre 8/12 pour le global.
L'écart se concentre sur le témoin postérieur. Le mouvement après
une frappe pourrait tromper le modèle, à vérifier. Par rapport à E12e
les films et les distances ont changé ensemble. Impossible d'attribuer
la baisse à la distance seule. Six triplets, deux comparaisons liées
par film. AP locale de 0,0466 à 0,2423, moyenne à peine supérieure
à la prévalence macro de 0,1309.

2116 fenêtres chevauchantes dont 282 positives. Le local en signale
31 sur 282 et 161 sur 1834 négatives avant la pause de 500 ms.
Après cette pause, 15 alertes justes et 90 fausses en 211,6 s de
décisions. Les taux par fenêtre et par alerte ont des dénominateurs
différents. Le global dépasse le plafond de faux positifs de 15 %.
Aucune adoption. Cette relecture causale hors ligne ne mesure pas
la latence réelle ni le rappel par frappe.

### Reprise E12h proposée

Isoler l'effet de la distance à film et instant positif fixes. Pour
chaque centre admissible, exiger des témoins des deux côtés à 600 ms
et à une distance plus grande prédéfinie, publier les exclusions et
les écarts de score appariés par film. Séparer les témoins dont
l'historique contient une frappe récente des autres. Garder les
coefficients gelés. Traiter les mêmes films comme diagnostic,
réserver de nouvelles sessions pour confirmer toute modification.

## E12h — témoins à distance variable, 17 décembre 2026

[Plan](RESEARCH.md) · [Détail par film](../reports/e12h.json) ·
[Exécution](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/50016591012).
`python control_distance.py` reprend directement le manifeste E12g
après expiration de la requête catalogue initiale. Mêmes empreintes
et annotations Greatest Hits (Owens et coll., CC BY 4.0, attribution
E7k/m). Python 3.11.18, PyAV 16.1.0, PyTorch 2.7.1+cpu, un fil.
7,18 s CPU hors collecte, pic RSS 420 368 Kio. Ajustement déterministe
inchangé sur cinq paires, global 8, local 43, fixe 61 coefficients
avec biais. Aucun nouvel entraînement neuronal.

Sur 282 instants positifs, 23 hors limites et 162 avec une autre
frappe dans la cible d'au moins un témoin. Il en reste 97 dont
5 des 6 centres E12g. Le filtre strict en écarte encore 73, laissant
24 instants dont 4 des 6 centres initiaux. Toutes les distances sont
comparées sur les mêmes instants à l'intérieur de chaque filtre.
Moyennes non pondérées entre six films (2 à 8 instants stricts par film).
Les fenêtres chevauchantes ne sont pas des frappes indépendantes.

| Filtre et représentation | Avant 600 ms | Avant 1200 ms | Après 600 ms | Après 1200 ms |
|---|---:|---:|---:|---:|
| Strict, global | 38,2 % | 48,6 % | 80,6 % | 56,9 % |
| Strict, local | 49,3 % | 62,5 % | 57,6 % | 31,3 % |
| Strict, fixe | 56,3 % | 56,3 % | 41,0 % | 51,4 % |
| Cible seule, global | 47,5 % | 52,5 % | 52,1 % | 50,8 % |
| Cible seule, local | 44,1 % | 46,9 % | 40,5 % | 48,3 % |
| Cible seule, fixe | 59,8 % | 45,7 % | 59,8 % | 55,1 % |

**Hypothèse rejetée.** En strict, perte de 26,4 points face au
témoin postérieur éloigné, variation moyenne de marge locale −0,0527,
amélioration sur un film sur six. En secondaire, gain de 7,8 points
mais marge moyenne −0,0024, amélioration sur trois films sur six.
Aucun témoin strict avec frappe récente. En secondaire, en regroupant
les comparaisons, le local réussit 33/77 avec frappe dans l'historique
et 128/311 sans. Le champ history donne effectif et succès avec
frappe puis effectif et succès sans frappe. Pas de preuve qu'une
frappe récente explique les erreurs. Échantillon sélectionné,
observations liées et contextes différents à chaque distance.

### Reprise E12i proposée

Tester si le modèle exploite un rythme répétitif. Mesurer, à partir
de l'audio passé uniquement, le délai depuis le dernier pic détecté
et la régularité des intervalles. Comparer à l'audio seul sans rythme
et au mouvement local sur des films réservés, calibration séparée.
Interdire l'utilisation des annotations dans les entrées, contrôler
les fausses alertes en continu et le coût CPU avant toute fusion.

## E12i — rythme sonore, 17 décembre 2026

[Plan](RESEARCH.md) · [Mesures par film](../reports/e12i.json) ·
[Exécution](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/50018344005).
`python rhythm_hits.py`, Python 3.11.18, PyTorch 2.7.1+cpu,
PyAV 16.1.0, un fil Torch. Après expiration initiale du catalogue,
ajout d'une seule nouvelle tentative en cas de timeout. Greatest Hits,
Owens et coll., CC BY 4.0, attribution E7k/m. 26 exclusions historiques
et 5 pour date. Six fichiers distincts sur des dates hors ajustement
et calibration, déjà rencontrées ailleurs dans le projet. Même
découpage d'ajustement et de calibration qu'E12a, toutes les fenêtres
train contrairement aux cinq paires E12g. Pas de comparaison directe
entre scores des deux essais. Ridge déterministe, respectivement
43, 11, 12 et 15 coefficients avec biais.

AP moyenne non pondérée sur six films, prévalence macro 0,1212.
1754 décisions de test à 10 Hz, 211 positives et 1543 négatives,
aucune coupure raccourcie. Quatre pics disponibles pour 1667 fenêtres,
sans garantie de périodicité. Les alertes sont espacées de 500 ms.

| Entrée | AP | Fenêtres positives signalées | Négatives signalées | Alertes fausses / émises | Fausses/min |
|---|---:|---:|---:|---:|---:|
| Mouvement local | 0,1398 | 1 | 21 | 17/17 | 5,82 |
| Audio court | 0,2488 | 33 | 105 | 74/97 | 25,31 |
| Audio + délai | 0,2613 | 25 | 52 | 37/55 | 12,66 |
| Audio + délai + rythme | 0,2973 | 21 | 42 | 27/40 | 9,24 |

**Critère complet rejeté**. Le rythme gagne 0,0360 d'AP face au
délai seul, et le dépasse sur quatre films sur six. AP de 0,1530
à 0,4457. Faux positifs fenêtres 2,72 %, mais rappel de 9,95 %
contre 20 % exigés. La baisse des fausses alertes accompagne une
baisse des vraies alertes (23 à 13 face à l'audio court).
Douze des 21 fenêtres positives signalées viennent du dernier film.
Fenêtres chevauchantes, pas de rappel par frappe. Les signaux de
rythme ajoutent aussi des informations d'historique, ils ne prouvent
pas que la périodicité seule explique le gain. Aucune fusion activée.

Sur les 14 films, CPU hors acquisition : 10,36 s pour la vision,
3,06 s pour le décodage et les niveaux audio, 0,034 s pour les
caractéristiques sonores, 0,0094 s pour ajustement et évaluation.
Pic RSS 519 848 Kio. Relecture hors ligne, garde de 60 ms sur le
signal décodé, aucune mesure de latence de bout en bout.

### Reprise E12j proposée

Isoler l'apport de la phase prédite en comparant délai, statistiques
des intervalles seules puis ajout de la phase. Calibrer par budget
de fausses alertes par minute et comparer le rappel par frappe avec
appariement univoque, sans choisir le seuil sur le test. Réserver
des films supplémentaires pour confirmation. Ne pas ajouter la
vision avant d'avoir établi cette référence.

## E12j — la phase aide-t-elle à anticiper chaque frappe ? 17 décembre 2026

[Plan](RESEARCH.md) · [Mesures et seuils](../reports/e12j.json) ·
[Exécution](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/50020141658).
`python phase_hits.py` avec Python 3.11.18, PyTorch 2.7.1+cpu et
PyAV 16.1.0. Greatest Hits, Owens et coll., CC BY 4.0, sources E7k/m.
63 exclusions historiques et 7 pour date. Six fichiers distincts,
dates séparées de l'ajustement et de la validation, déjà rencontrées
dans le projet. Même ridge déterministe avec biais (11, 12, 14 et 15
coefficients). La phase est ici l'indicateur pondéré d'une attaque
prévue dans les 200 ms, pas un modèle de rythme appris séparément.

1790 décisions couvrant 104 frappes évaluables, aucune fenêtre
tronquée. Historique de quatre pics disponible à 1739 décisions.
AP moyenne des fenêtres par film, rappel et précision calculés
sur événements groupés après pause de 500 ms et appariement unique.

| Entrée cumulative | AP | Frappes anticipées | Rappel | Précision | Fausses alertes | Fausses/min |
|---|---:|---:|---:|---:|---:|---:|
| Audio court | 0,1925 | 4 | 3,85 % | 18,18 % | 18 | 6,03 |
| + délai | 0,1953 | 7 | 6,73 % | 26,92 % | 19 | 6,37 |
| + statistiques des intervalles | 0,2196 | 3 | 2,88 % | 25,00 % | 9 | 3,02 |
| + phase | 0,2361 | 5 | 4,81 % | 35,71 % | 9 | 3,02 |

**Hypothèse rejetée.** Gain de 1,92 point de rappel face aux
intervalles seuls, inférieur aux 5 points requis. Deux films en
progrès, trois égalités et une baisse. Toutes les vraies alertes du
modèle avec phase se concentrent sur deux films. Le plafond de 10
fausses alertes/min est respecté. Il ne garantit pas des taux réalisés
égaux entre méthodes. En validation, phase et intervalles seuls
anticipaient respectivement 25 et 16 frappes sur 86 pour 15 fausses
alertes chacun. Forte dégradation au transfert. La calibration sur
trois films peut être instable. Pas de comparaison directe avec le
rappel par fenêtre E12i. Aucune fusion activée.

Sur 14 films hors collecte, 9,63 s CPU pour le décodage vidéo et les
fenêtres communes E12i (aucune image en entrée du modèle), 1,69 s
pour les niveaux audio, 0,027 s de caractéristiques et 0,255 s pour
ajustement, calibration et évaluation. Un fil Torch, pic RSS
597 048 Kio. Pas de mesure de latence en production.

### Reprise E12k proposée

Distinguer manque de signal et instabilité du seuil. Sur les films
de développement, laisser une date de côté à tour de rôle pour
mesurer la dispersion du rappel et des fausses alertes avec seuil
commun. Comparer à une normalisation causale du niveau sonore sans
annotation à l'inférence. Garder délai seul et phase séparés et
réserver de nouveaux enregistrements à la confirmation.

## E12k et E12l — niveau sonore et seuil, 17 décembre 2026

[Plan](RESEARCH.md) · [E12k](../reports/e12k.json) · [E12l](../reports/e12l.json)
· [Exécution K](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/50021022762)
· [Exécution L](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/50021553633).
Commandes dans le README. Huit films de développement Greatest Hits
(E12a, Owens et coll., CC BY 4.0). 2468 décisions, 207 frappes.
Quatre dates avec 8, 29, 84 et 86 frappes. Régressions déterministes
à 12 coefficients avec délai et 15 avec phase, biais inclus.
AP moyenne des huit films, rappel moyen des quatre dates à poids égal,
décomptes et fausses alertes par minute regroupés au volume initial.

| Entrée | Frappes anticipées | Rappel par date | AP | Fausses/min |
|---|---:|---:|---:|---:|
| Délai brut | 17 | 14,08 % | 0,3082 | 9,97 |
| Délai normalisé | 17 | 12,35 % | 0,2940 | 10,70 |
| Phase brute | 47 | 23,96 % | 0,3334 | 13,86 |
| Phase normalisée | 17 | 8,38 % | 0,3049 | 10,70 |
| Phase, niveaux seuls normalisés | 34 | 21,32 % | 0,3316 | 10,70 |
| Phase, pics seuls normalisés | 18 | 8,69 % | 0,2954 | 9,48 |

**E12k rejetée pour les deux variantes.** Les décomptes regroupés
après normalisation complète restent à 17 vraies et 44 fausses alertes
pour chaque gain. Pour la phase brute, respectivement 52/81, 47/57,
34/40 vraies/fausses à ×0,25, ×1 et ×4. La stabilité au gain ne
suffit pas. À volume initial, la phase brute dépasse le plafond du test.
Le seuil transféré donne notamment 13/29 avec 14 fausses alertes en
29,5 s le 29 mars. Sur cette date, le meilleur seuil choisi a posteriori
sous plafond ne donne que 2/29. Le seuil oracle n'est pas une borne
du rappel lorsque la méthode dépasse le budget. Comparer les rappels
sans les taux d'erreurs serait trompeur.

**E12l exploratoire.** L'hypothèse directionnelle tient sur ces films.
Modifier les pics coûte davantage de rappel moyen que modifier les dix
niveaux seuls. Les modèles et seuils ont été recalculés pour chaque
variante. Aucun effet causal général établi, ni validation indépendante.
La première tentative E12l répétait les clés E12k et a été écartée.
Sélection corrigée puis vérifiée avant archivage. Ne rien activer.

Python 3.11.18, PyTorch 2.7.1+cpu, PyAV 16.1.0, un fil Torch.
CPU préparation puis évaluation hors téléchargement : 1,06 et 4,81 s
pour K, 1,94 et 2,91 s pour L. Pics RSS 421 572 et 418 784 Kio.

### Reprise E12m proposée

Conserver la détection de pics brute. Comparer sur les dates de
développement la calibration groupée à une calibration plafonnant
les fausses alertes par date. Rapporter le silence, les courbes rappel
contre fausses alertes et la variabilité selon la date. Fixer la
méthode avant confirmation sur enregistrements réservés.

## E12m–n — seuil commun sous contrainte par date, 17 décembre 2026

[Plan](RESEARCH.md) · [Développement](../reports/e12m.json) ·
[Confirmation partielle](../reports/e12n.json) ·
[Exécution M](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/50022568781) ·
[Exécution N](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/50022739940).
Commandes dans le README. Greatest Hits, Owens et coll., CC BY 4.0,
sources E7k/m. Python 3.11.18, PyTorch 2.7.1+cpu, PyAV 16.1.0.
Un fil Torch, ridge déterministe à 12 ou 15 coefficients avec biais.
Temps CPU préparation puis évaluation hors collecte : 0,53 et 1,41 s
pour M, 1,26 et 0,89 s pour N. Pics RSS 388 816 et 388 724 Kio.

### E12m — validation imbriquée sur quatre dates

Huit films, 2468 décisions, 207 frappes. Référence groupée à 10
reproduite pour chaque date et chaque modèle (seuil et décomptes).
Chaque cellule donne les détections correctes sur 207 puis les
fausses alertes/min observées hors calibration. Un plafond appliqué
en calibration ne garantit pas le même taux au transfert.

| Modèle et règle | Budget 5 | Budget 10 | Budget 20 |
|---|---:|---:|---:|
| Délai, groupé | 1 / 0,97 | 17 / 9,97 | 40 / 19,69 |
| Délai, par date | 0 / 0,73 | 1 / 0,97 | 1 / 1,22 |
| Phase, groupé | 10 / 3,65 | 47 / 13,86 | 73 / 28,69 |
| Phase, par date | 0 / 0,73 | 1 / 1,46 | 47 / 13,13 |

Au budget 10, phase groupée : 47/207 (22,7 %), une vidéo silencieuse,
deux dates au-dessus du plafond et maximum de 28,47 fausses/min.
Rappels par date 1/8, 13/29, 5/84 et 28/86. La contrainte par date
abaisse le maximum à 3,17 et ne dépasse le plafond sur aucune date
mais donne 0/8, 0/29, 1/84 et 0/86. Six films silencieux sur huit.
Le délai seul tombe aussi à une seule détection. La réduction des
erreurs s'accompagne d'une perte excessive de rappel.

### E12n — confirmation insuffisante

Le catalogue a donné seulement deux films éligibles sur 87 candidats
(77 exclusions historiques, 8 pour date). Dates du 28 et du 31 mars,
distinctes du développement mais déjà présentes ailleurs dans le
projet. 678 décisions, 10 et 16 frappes. Aucune détection correcte
dans les quatre conditions. La règle groupée produit deux fausses
alertes avec phase (1,77/min) et cinq avec délai (4,42/min).
La règle par date reste entièrement silencieuse. Aucun avantage
confirmé, minimum de quatre dates non atteint. Ne pas assouplir les
exclusions après observation. Aucun changement de modèle par défaut.

### Reprise E12o proposée

Le catalogue de démonstration ne suffit plus aux confirmations.
Vérifier la disponibilité, les licences, la taille et la possibilité
d'accès sélectif à d'autres enregistrements annotés, sans télécharger
un corpus massif. Fixer un lot de confirmation par session avant
mesure. En développement, contrôler d'abord si les frappes restent
mieux classées que les témoins à plusieurs horizons avant d'optimiser
d'autres seuils. Conserver les échecs et mesurer le silence.

## E12o — accès à l'archive Greatest Hits, 17 décembre 2026

[Manifeste](../reports/e12o.json) · [Exécution](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/50024508012).
`python hits_archive.py` a lu 740 074 octets utiles par plages
HTTP 206 sur 21 142 601 241 octets. L'index contient 977 identifiants
avec MP4 et annotations sur 28 dates. Ce nombre inclut des scènes
déjà rencontrées, plusieurs prises par date et des fichiers sans
garantie de frappe exploitable. Le tri prédéfini a fixé six films
de confirmation et six en réserve avant calcul des scores. Douze
dates distinctes, hors développement. Une seule date entièrement
nouvelle dans l'historique examiné, le 26 septembre 2015. Les secondes
de capture sont distinctes de cet historique. Aucun fichier média
archivé, uniquement des métadonnées et empreintes des annotations.
Sources, auteurs et licence CC BY 4.0 dans le [protocole](RESEARCH.md).

## E12p — classement et alertes à seuil gelé

[Rapport par film](../reports/e12p.json) · [Exécution](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/50024887051).
`python archive_horizons.py` a lu 7 186 976 octets de l'archive
officielle incluant l'index, six vidéos débruitées et leurs annotations,
en plus des huit films de développement historiques. Aucun média
de réserve lu. Même ridge déterministe à 12 ou 15 coefficients.
Python 3.11.18, PyTorch 2.7.1+cpu, PyAV 16.1.0, un fil Torch,
1,70 s CPU hors collecte, pic RSS 387 664 Kio.

AP moyenne par film. La référence constante égale la prévalence.
Les paires numériques du JSON indiquent prévalence et AP, les clés
1, 2 et 4 comptent des pas de 100 ms. Aucun film sans positif.
Les scores sont ceux du modèle ajusté à 200 ms, seules les cibles
d'évaluation changent. La hausse de prévalence interdit de conclure
qu'un horizon est meilleur par simple comparaison des AP brutes.

| Lot | Horizon | Constante | Délai | Rythme | Films où le rythme bat le délai |
|---|---:|---:|---:|---:|---:|
| Développement hors date | 100 ms | 0,0828 | 0,1651 | 0,2016 | 6/8 |
| Développement hors date | 200 ms | 0,1653 | 0,3095 | 0,3336 | 7/8 |
| Développement hors date | 400 ms | 0,3181 | 0,4045 | 0,4052 | 3/8 |
| Confirmation | 100 ms | 0,0432 | 0,0670 | 0,1310 | 6/6 |
| Confirmation | 200 ms | 0,0863 | 0,1320 | 0,2190 | 6/6 |
| Confirmation | 400 ms | 0,1726 | 0,2663 | 0,2824 | 4/6 |

**Critère de classement atteint à 200 ms. Échec des alertes.**
1709 décisions, 73 frappes. Aux seuils groupés E12n, chacun des deux
modèles produit une seule alerte, fausse (0,35/min), cinq films
silencieux. Aux seuils par date, silence sur les six films. Aucun
seuil modifié. Classer les instants d'un film et franchir un seuil
absolu sont deux propriétés distinctes. Le changement de fichiers
(démonstrations vers archive 256), de conditions sonores et de fréquence
des frappes peut jouer, sans cause établie. Six films ne suffisent
pas à établir une généralisation. Aucun modèle activé par défaut.

### Reprise E12q proposée

Tester sur le développement une décision fondée sur le rang du score
par rapport aux seules secondes précédentes, avec démarrage explicite
et contrôle du silence. Comparer aux seuils absolus à budget identique,
vérifier les fausses alertes sur les passages sans frappe et tester
l'absence de fuite temporelle. Ne pas régler sur E12p. Garder les six
médias de réserve E12o pour une méthode figée avant confirmation.

## E12q–r — rang causal, 17 décembre 2026

[Plan](RESEARCH.md) · [Développement](../reports/e12q.json) ·
[Confirmation](../reports/e12r.json) · [Exécution Q](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/50026079253)
· [Exécution R](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/50026291668).
Greatest Hits, Owens et coll., CC BY 4.0, sources E12o.
Ridge de phase déterministe à 15 coefficients, historique limité
à 50 scores. Validation imbriquée sur quatre dates E12k, référence
E12m reproduite pour chaque date. Seuils recalculés hors date puis
figés dans E12q avant accès aux médias E12r : brut 0,390079, rang
1 (record strict), départage 1,560670. La réserve E12o est utilisée.
Dates distinctes du développement mais déjà rencontrées historiquement.

| Lot et règle | Frappes anticipées | Rappel | Fausses alertes | Fausses/min | Films sans alerte |
|---|---:|---:|---:|---:|---:|
| Q brut | 47/207 | 22,71 % | 57 | 13,86 | 1/8 |
| Q rang | 21/207 | 10,14 % | 29 | 7,05 | 0/8 |
| Q départage | 20/207 | 9,66 % | 30 | 7,29 | 0/8 |
| R brut | 0/102 | 0 % | 2 | 0,63 | 4/6 |
| R rang | 13/102 | 12,75 % | 27 | 8,45 | 0/6 |
| R départage | 12/102 | 11,76 % | 22 | 6,89 | 0/6 |

**Critère principal atteint en confirmation, pas en développement.**
Le rang récupère des détections sur six films sur six, avec des rappels
de 1/27 à 4/16. Une date dépasse le plafond global prise isolément
(12/min). Le départage passe aussi son critère exploratoire mais
perd une détection pour cinq fausses alertes évitées. Sur 1050 des
1917 décisions R sans frappe annotée autour de la coupure, le rang
émet 15 alertes (8,57/min), le départage 13 (7,43/min), le brut zéro.
Sur Q, 1185 décisions de ce type sur 2468, respectivement 14, 14 et 21
alertes. Le rang peut réagir à un maximum local même en l'absence
d'événement. Précision du rang sur R : 32,5 %. Le gain face à une
référence quasi muette n'établit pas de supériorité à taux réalisé
de fausses alertes identique. Aucune activation par défaut.

Python 3.11.18, PyTorch 2.7.1+cpu, PyAV 16.1.0, un fil Torch.
CPU préparation puis évaluation hors collecte : 0,93 et 2,02 s
pour Q, 1,08 et 0,010 s pour R (seuils déjà fixés). Pics RSS
610 108 et 598 700 Kio. R a lu 9 043 133 octets de l'archive
en plus des huit films de développement. Pas de mesure temps réel.

### Reprise E12s proposée

Sur le développement, comparer les courbes rappel/fausses alertes
du brut et du rang à budgets communs et ajouter un témoin qui
déclenche sur des maxima locaux sans information de rythme.
Mesurer la concentration des erreurs en l'absence de frappe. Si le
gain subsiste, réserver par avance d'autres prises de l'archive
hors secondes et sessions déjà évaluées. Ne pas optimiser sur E12r.

## E12s — reprise : protocole et implémentation, 17 décembre 2026

[Plan](RESEARCH.md). Script `python rhythm_ablation.py` (PyTorch CPU
et PyAV, versions E12q recommandées) ; sortie JSON sur stdout.
Comparaison factorielle de trois entrées et deux règles à trois budgets,
sur les seules dates de développement E12q. Tests synthétiques de
calibration, silence et causalité ; contrôle exact de la reproduction
E12q au moment de l'exécution. Aucun score E12s mesuré ou revendiqué
dans cette modification. Ne pas utiliser E12r pour ajuster les seuils.
Prochaine étape : exécuter une fois sur CPU, archiver le rapport JSON,
analyser les taux réalisés et les erreurs calmes, puis décider si un
nouveau lot indépendant est justifié. Aucune activation par défaut.

### E12s — incident de collecte et correction

[Première exécution](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/50029401923) :
tests unitaires et expérience synthétique CI réussis, échec E12s au
premier téléchargement (URLError, connexion expirée après 20 s).
Aucun score E12s ni rapport produit. Une seule nouvelle tentative
par fichier en cas de timeout, sans changer l'URL, le lot, les
empreintes, les seuils ou le protocole. Les autres erreurs interrompent
la collecte. Budget des fichiers reçus inchangé ; les octets partiels
d'une connexion expirée ne sont pas mesurés. Test de cette limite
ajouté. Le rapport comptabilise les octets utiles et les retries.
Si l'accès échoue de nouveau, suspendre la collecte et envisager
une source vérifiable strictement identique, sans changer le lot.

### E12s — seconde collecte échouée, source alternative

[Exécution](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/50030489590) :
tests réussis, deux connexions expirées sur le premier fichier, aucun
résultat E12s. Suspendre les tentatives sur andrewowens.com.
L'inventaire E12o contient 977 entrées _denoised_thumb.mp4 dans
l'archive officielle CC BY 4.0 de l'université du Michigan. Essayer
uniquement les huit miniatures historiques par plages HTTP 206,
plafond de 100 Mo transférés, taille archive vérifiée (E12o), aucune
nouvelle session, aucun WAV ni MP4 de résolution différente en repli.
L'identité SHA-256 de chaque fichier est obligatoire avant évaluation ;
si elle échoue, interrompre sans produire de scores. L'équivalence
effective des miniatures n'est pas encore mesurée. Test ZIP synthétique
ajouté. Aucun changement de seuil, de support ou de critère scientifique.

### E12s — collecte suspendue

[Exécution](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/50031837772) :
tests réussis, expiration de la première requête de plage sur l'archive
universitaire après 30 s. Aucun résultat, identité non vérifiée.
Suspendre les accès automatiques aux médias ; reprise explicite
uniquement via workflow_dispatch sur la branche contenant E12s.
Aucune nouvelle tentative dans cette session.

## E12t — diagnostic synthétique, 17 décembre 2026

[Plan](RESEARCH.md) · [Rapport local](../reports/e12t_local.json).
Exécution dans le conteneur CPU isolé de ChatGPT, Python 3.13.5,
Torch 2.10.0+cpu, 1 fil, 0,144 s CPU hors import, pic RSS 265824 Kio.
Fonctions features/predict/ap recopiées du dépôt pour exécution locale ;
le script versionné importe les originales. Reproduction CI à vérifier
avec les versions du dépôt. Aucun média externe. AP macro, 10 graines
test indépendantes par régime, même multiensemble d'intervalles par paire.

| Régime | Constante | Audio | Délai | Rythme | Gain rythme-délai |
|---|---:|---:|---:|---:|---:|
| Régulier | 0,2060 | 0,2719 | 0,4289 | 0,6770 | 0,2481 |
| Permuté | 0,2068 | 0,3096 | 0,4325 | 0,4663 | 0,0339 |

Critère synthétique atteint localement : différence des gains 0,2143.
Le rythme gagne sur 10/10 graines régulières et 7/10 permutées.
Limites : pics idéalisés, pas de signal audio réel, modèles ajustés
séparément, aucune comparaison de rappel à fausses alertes égales.
Ce résultat n'est pas une validation E12s. Conserver les deux pistes
séparées. Prochaine étape : reproduction CI, puis retour E12s uniquement
si les médias exacts redeviennent disponibles, ou nouveau protocole
explicitement distinct sur données indépendantes.

### E12t — reproduction CI vérifiée

[Exécution](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/50033279892),
[rapport CI](../reports/e12t.json) : tests et diagnostic réussis.
Les scores par graine et les agrégats reproduisent le rapport local
exactement. Python 3.11.18, Torch 2.7.1+cpu, 0,145806 s CPU,
pic RSS 285612 Kio. Reproduction logicielle, pas validation indépendante
sur des données réelles.

## E12u — résistance aux pics manquants et parasites, 17 décembre 2026

[Plan](RESEARCH.md) · [Résumé local](../reports/e12u_local_summary.json).
Calcul local dans le conteneur CPU isolé de ChatGPT, mêmes fonctions
features/predict/ap recopiées que pour E12t, un fil Torch,
Python 3.13.5, Torch 2.10.0+cpu. Temps CPU 0,327839 s hors import,
pic RSS 266876 Kio. Script versionné important les fonctions originales ;
reproduction CI et archivage du rapport complet par graine à effectuer.

| Régime | Audio | Délai | Rythme | Gain rythme-délai |
|---|---:|---:|---:|---:|
| Propre | 0,2968 | 0,4026 | 0,6791 | 0,2765 |
| Pics manquants | 0,2815 | 0,3272 | 0,5754 | 0,2482 |
| Pics parasites | 0,2866 | 0,3742 | 0,5099 | 0,1357 |
| Deux corruptions | 0,2714 | 0,3108 | 0,4145 | 0,1037 |
| Intervalles permutés | 0,3135 | 0,4123 | 0,4455 | 0,0333 |

Critère synthétique atteint localement. Gain sur 20/20 graines dans
chacune des quatre conditions périodiques, 12/20 dans le témoin
permuté. Les parasites dégradent le rythme davantage que les omissions
dans ce générateur ; la combinaison réduit le score rythme de 0,2646.
Aucune validation de rappel à budget d'alertes constant ni sur sons
réels. Aucun modèle activé. E12s reste suspendu. Prochaine piste :
tester un estimateur de période robuste aux pics parasites, avec
même nombre de coefficients et nouvelles graines réservées, seulement
après reproduction E12u. Pas de réglage sur les graines 20–39.

### E12u — reproduction CI vérifiée

[Exécution](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/50034306705),
[artefact intégral](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/50034306705/artifacts/17105629373).
Rapport JSON effectivement téléchargé et lu. Agrégats et nombre de
graines à gain positif exactement identiques au résumé local.
Python 3.11.18, Torch 2.7.1+cpu, 0,258579 s CPU, pic RSS 292156 Kio.
Tous les tests réussis. Rapport complet disponible dans l'artefact
temporaire ; résumé permanent E12u dans Git. Pas de validation réelle.

## E12v — vote de période, résultat local

[Plan](RESEARCH.md) · [Résumé](../reports/e12v_local_summary.json).
Calcul dans conteneur CPU ChatGPT, fonctions de référence locales
identiques à celles utilisées pour E12u ; reproduction CI à vérifier.
Python 3.13.5, Torch 2.10.0+cpu, 0,453601 s CPU hors import,
pic RSS 268516 Kio. AP macro, 20 nouvelles graines par régime.

| Régime | Délai | Rythme initial | Vote huit pics |
|---|---:|---:|---:|
| Propre | 0,4231 | 0,6793 | 0,5639 |
| Omissions | 0,3400 | 0,5547 | 0,4261 |
| Parasites | 0,3880 | 0,5448 | 0,5600 |
| Combiné | 0,3166 | 0,4369 | 0,4132 |
| Permuté | 0,4127 | 0,4329 | 0,3681 |

Hypothèse rejetée localement. Gain parasites +0,0152 inférieur au
critère ; perte propre −0,1154, omissions −0,1286, combiné −0,0237.
Une mémoire plus longue peut conserver une période périmée après
changement de cadence ; le vote peut aussi sélectionner un multiple
ou sous-multiple. Ces causes sont des hypothèses non isolées.
Conserver le rythme initial. Prochaine piste : analyser les erreurs
en fonction de la distance à une transition et de l'accord entre
mémoire courte et longue, sans réglage sur 40–59. Aucun modèle activé.
E12s réel toujours suspendu. Rapport complet par graine à archiver
après reproduction CI.

### E12v — reproduction CI vérifiée

[Exécution](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/50036948505)
et [rapport intégral](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/50036948505/artifacts/17106373844).
Rapport JSON effectivement lu : agrégats et gains identiques au
résumé local, critère faux. Python 3.11.18, Torch 2.7.1+cpu,
0,712497 s CPU, pic RSS 288484 Kio. Tous les contrôles CI réussis.

## E12w — mémoire adaptative, résultat local

[Plan](RESEARCH.md) · [Résumé](../reports/e12w_local_summary.json).
Conteneur CPU ChatGPT, mêmes fonctions de référence locales que E12v,
1 fil Torch, Python 3.13.5, Torch 2.10.0+cpu, 0,571477 s CPU hors
import, pic RSS 268412 Kio. Vingt nouvelles graines par régime.

| Régime | Rythme initial | Adaptatif | Différence |
|---|---:|---:|---:|
| Propre | 0,6778 | 0,6744 | −0,0034 |
| Omissions | 0,5691 | 0,5503 | −0,0188 |
| Parasites | 0,5200 | 0,5917 | +0,0717 |
| Combiné | 0,4350 | 0,4559 | +0,0209 |
| Permuté | 0,4675 | 0,4655 | −0,0020 |

Critère global non atteint : gain combiné inférieur à +0,03.
Les trois autres contraintes sont satisfaites. Ne pas modifier
le seuil a posteriori ni activer la variante. Gain AP ne signifie
pas gain de rappel à fausses alertes constantes. Reproduction CI
et rapport intégral par graine à obtenir. E12s reste suspendu.
Prochaine piste : distinguer contributions d'un pic manquant et
d'un pic parasite par analyse causale des intervalles, fixer
un nouveau protocole sur graines réservées avant tout calcul.

### E12w — reproduction CI et archivage

[Exécution](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/50043234945),
[rapport permanent](../reports/e12w.json) extrait du JSON des logs
du job 154270542420. Agrégats identiques au résumé local, critère
faux, 20 graines par régime. CPU 0,504085 s, pic RSS 293696 Kio,
Python 3.11.18, Torch 2.7.1+cpu. Tests réussis.

## E12x — réparation d'intervalles, résultat local

[Plan](RESEARCH.md) · [Résumé](../reports/e12x_local_summary.json).
Calcul exécuté dans le conteneur CPU ChatGPT à partir des copies
locales des fonctions de référence précédentes ; script versionné
avec imports d'origine. CPU 0,923498 s hors import, pic RSS
269312 Kio, Python 3.13.5, Torch 2.10.0+cpu, 1 fil.
AP macro sur 20 nouvelles graines par régime.

| Régime | Rythme initial | Adaptatif E12w | Réparation E12x |
|---|---:|---:|---:|
| Propre | 0,6810 | 0,6684 | 0,6750 |
| Omissions | 0,5616 | 0,5262 | 0,5421 |
| Parasites | 0,5090 | 0,5858 | 0,5326 |
| Combiné | 0,4264 | 0,4492 | 0,4066 |
| Permuté | 0,4638 | 0,4476 | 0,4642 |

Critère rejeté localement : gain parasites +0,0236 et combiné
−0,0198. E12w reste plus efficace face aux parasites et au combiné
sur ce lot, sans que cela autorise son activation. Les heuristiques
de réparation exigent un historique stable et ne corrigent pas les
anomalies imbriquées ; mécanisme de l'échec non isolé.
Reproduction CI à vérifier. Après celle-ci, éviter de multiplier les
heuristiques sur le même générateur ; évaluer le compromis en
fausses alertes et tester un générateur indépendant (bruit variable,
parasites non centrés, changement progressif de cadence) avec
protocole fixé avant mesure. E12s réel toujours suspendu.

### E12x — reproduction CI et clôture de la série

[Exécution](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/50044240743) :
tests et expérience réussis. Agrégats identiques au résumé local,
critère faux, 0,683577 s CPU, pic RSS 294120 Kio, Python 3.11.18,
Torch 2.7.1+cpu. Les rapports complets CI E12u, E12v et E12x sont
archivés dans reports/e12u.json, reports/e12v.json et reports/e12x.json,
extraits des logs de leurs jobs respectifs. Aucun résultat E12s réel.
Clôture de la série sans activation d'une variante. Retrait du
déclenchement CI propre à E12x ; le script reste reproductible.
E12s demeure disponible par lancement manuel explicite depuis
une branche contenant le script, sans accès réseau automatique.
La prochaine série utilisera un générateur indépendant et les
budgets de fausses alertes ; ne pas optimiser sur les graines historiques.
Les améliorations AP ne démontrent ni rappel événementiel ni
généralisation réelle.

## E12y — préparation, 17 décembre 2026

PR distincte après fusion de la série E12s–x. Générateur et protocole
figés avant exécution ; tests unitaires et mesure CI à effectuer.
Aucun résultat disponible au moment de ce commit. E12s reste suspendu.

### E12y — résultat CI, 17 décembre 2026

[Exécution](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/50045396769)
· [rapport permanent](../reports/e12y.json) extrait du JSON du job
154277992628. Tous les contrôles ont réussi. Python 3.11.18,
Torch 2.7.1+cpu, préparation 0,486762 s CPU, évaluation 5,897602 s,
pic RSS 290184 Kio. 288 événements et 3404 décisions par régime.

| Rang / budget 10 | Propre TP / faux/min | Combiné TP / faux/min |
|---|---:|---:|
| Délai | 0 / 0 | 0 / 0 |
| Rythme | 77 / 7,93 | 39 / 9,17 |
| Adaptatif | 78 / 7,93 | 38 / 9,69 |

Critère faux : gain adaptatif combiné −0,00347 (IC bootstrap
descriptif [-0,01042,0]), propre +0,00347. Le témoin délai rang est
muet ; l'exigence de ne pas excéder ses fausses alertes rend le
critère particulièrement strict. Même hors cette contrainte,
le gain contre le rythme initial n'est pas atteint. Les seuils
bruts au budget 10 dépassent 13 faux/min en propre, quoique le
mélange des régimes soit calibré sous 10 ; rang à budget 5 muet.
Ne pas sélectionner un autre budget après observation. Conserver
la référence simple. E12z isolera les effets de normalisation et
calibration par régime avec nouvelles graines ; E12s reste suspendu.

## E12z — préparation

Protocole et code fixés avant mesure. Aucun score E12z à ce commit.

### E12z — résultat CI, 17 décembre 2026

[Exécution](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/50046451584)
· [rapport permanent](../reports/e12z.json) extrait du JSON du job
154281609996. Tous les contrôles réussis. Python 3.11.18,
Torch 2.7.1+cpu, préparation 0,270083 s CPU, évaluation 2,519144 s,
pic RSS 290800 Kio. 288 événements et 3382 décisions par régime.

| Budget 5 | Propre TP / faux/min | Combiné TP / faux/min |
|---|---:|---:|
| Brut | 78 / 8,16 | 19 / 3,37 |
| Rang | 0 / 0 | 0 / 0 |
| Record | 60 / 3,73 | 27 / 5,32 |
| Dépassement | 18 / 3,02 | 16 / 4,08 |

Critère faux : dépassement respecte les deux budgets test mais ne
gagne pas contre brut ni record en rappel combiné (−0,01042 et
−0,03819). Gain face au rang muet +0,05556. Le brut et le record
dépassent le plafond test dans un régime chacun, malgré la calibration
par régime. Le seuil de calibration n'est pas une garantie hors
échantillon. Tous les autres budgets et IC conservés dans le rapport.
Aucun seuil modifié après test, aucune activation. La prochaine piste
E13a isole l'exposition aux corruptions pendant l'ajustement, à nombre
de paramètres et d'exemples identique. E12s réel toujours suspendu.

## E13a — préparation

Protocole, code et tests fixés avant mesure. Aucun score E13a disponible.

### E13a — résultat CI, 17 décembre 2026

[Exécution](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/50047990744)
· [rapport permanent](../reports/e13a.json), extrait du JSON du job
154286847332. Tests et expérience réussis. Python 3.11.18,
Torch 2.7.1+cpu, préparation 0,234581 s CPU, évaluation 2,249471 s,
pic RSS 292232 Kio. Les deux apprentissages ont 20 séquences,
5822 fenêtres, 960 cibles positives, 15 coefficients.
288 contacts et 3330 décisions par régime test.

| Record / budget 5 | Propre TP / faux/min | Combiné TP / faux/min |
|---|---:|---:|
| Propre train | 74 / 4,86 | 24 / 5,95 |
| Mixte train | 68 / 4,86 | 19 / 2,34 |

Critère faux : gain combiné −0,01736 (IC bootstrap descriptif
[-0,03125,-0,00347]), propre −0,02083 ; le mixte respecte les deux
budgets mais anticipe moins. Le témoin dépasse le budget combiné,
donc ne pas conclure à une domination à faux égaux. Le mélange
réduit les faux de 33 à 13 dans ce bras. Aucun changement de seuil,
pas de sélection d'un autre budget, aucune activation.
Les scores audio seuls restent modestes sous corruption.
E13b explore la complémentarité d'une observation de mouvement
synthétique, sans revendiquer une validation multimodale réelle.

## E13b — préparation

Code, protocole et tests figés avant mesure. Aucun score disponible.

### E13b — résultat CI, 17 décembre 2026

[Exécution](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/50050150994)
· [rapport permanent](../reports/e13b.json), extrait du JSON du job
154294211010. Tests réussis. Python 3.11.18, Torch 2.7.1+cpu,
préparation 0,978402 s CPU, évaluation 5,038847 s, pic RSS 300408 Kio.
288 contacts, 3422 décisions par régime.

| Record / budget 10 | Propre TP / faux/min | Combiné TP / faux/min |
|---|---:|---:|
| Rythme (15) | 109 / 9,12 | 45 / 10,52 |
| Mouvement (4) | 12 / 9,29 | 13 / 9,99 |
| Fusion (18) | 92 / 7,54 | 58 / 7,36 |

Critère faux : gain combiné contre rythme +0,04514, inférieur
à 0,05, perte propre −0,05903, supérieure à la tolérance. Gain
combiné contre mouvement +0,15625. La fusion respecte les deux
budgets test. Le témoin rythme dépasse légèrement le budget
combiné ; pas de comparaison exacte à faux égaux. Le proxy de
mouvement est construit à partir des contacts latents.
Observation secondaire, non confirmatoire : fusion brute à budget
5 donne 161/288 propres et 48/288 combinés, 4,73 et 4,03 faux/min.
Mouvement seul, AP brute 0,4852/0,3731, mais 0 contact au budget 5 ;
un problème de chronologie des alertes est plausible et non démontré.
E13c testera un retard causal fixe sur de nouvelles graines.
Aucun modèle activé, E12s réel toujours suspendu.

## E13c — préparation

Code et protocole fixés avant mesure. Aucun score disponible.

### E13c — résultat du 17 décembre 2026

[CI, 440 tests réussis](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/50054413016)
· [rapport complet](../reports/e13c.json) · Python 3.11.18, Torch 2.7.1+cpu.
Préparation 1,033 s CPU, évaluation 15,011 s CPU, pic RSS 296044 Kio.
Douze séquences, 3418 fenêtres et 288 contacts par régime.

| Fusion, budget 5 | Seuil | Propre TP / faux par min | Combiné TP / faux par min |
|---|---:|---:|---:|
| Immédiate | 0,54433 | 172 / 6,67 | 45 / 5,79 |
| +100 ms | 0,88910 | 0 / 0,35 | 0 / 0,18 |

Critère rejeté. Écart de rappel combiné −15,63 points (bootstrap apparié
descriptif à 95 % [−19,44 ; −11,46]), propre −59,72 [−64,24 ; −54,17].
La référence dépasse le budget sur les deux régimes test. Au seuil retardé,
aucune alerte en calibration et seulement trois en test. Sans retard,
4/38 et 2/33 fausses alertes précèdent de 200 à moins de 400 ms le prochain
contact disponible. La comparaison mélange le délai et la recalibration.
Mouvement seul à ce budget, zéro vrai positif aux trois délais.
Aucune activation. E12s reste suspendu.

### E13d — protocole avant rejeu

Voir RESEARCH.md. Rejouer avec le seuil immédiat figé. Analyse exploratoire.

### E13d — résultat du 17 décembre 2026

[CI, 440 tests réussis](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/50096780905)
· [rapport par graine](../reports/e13d.json) · Python 3.11.18,
Torch 2.7.1+cpu, 0,748 s CPU, pic RSS 292756 Kio. Les comptes de
référence coïncident pour les 12 graines dans chaque régime.
Seuil unique 0,544328497148084. Chaque régime contient 288 contacts.

| Régime | TP immédiat → +100 ms | Faux/min immédiat → +100 ms | Δ rappel en points (bootstrap apparié 95 %) |
|---|---:|---:|---:|
| Propre | 172 → 73 | 6,67 → 24,05 | −34,38 [−42,01 ; −26,04] |
| Combiné | 45 → 15 | 5,79 → 11,06 | −10,42 [−14,24 ; −6,60] |

Les nombres totaux d’alertes restent égaux (210 en propre, 78 en
combiné). Le retard dégrade leur appariement même à seuil constant.
Le zéro détecté en E13c dépend donc aussi du seuil recalibré.
Aucun bras ne respecte les 5 faux/min. IC descriptifs sur séquences
réutilisées, AP calculée avant retard. Ne pas activer ce délai.
Les contacts synthétiques alimentent le proxy de mouvement. Ce test
ne mesure ni la vision réelle ni l’apprentissage JEPA. Prochaine
question : peut-on s'abstenir quand les indices divergent ?

### E13e — préparation

Protocole dans RESEARCH.md. Reproduction CPU avec `python motion_agreement.py`.

### E13e — résultat du 17 décembre 2026

[CI, 443 tests](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/50102161133)
· [rapport par graine](../reports/e13e.json) · Python 3.11.18,
Torch 2.7.1+cpu, 2,757 s CPU, pic RSS 297208 Kio. Un conflit de nom
avec agreement.py a été corrigé avant toute mesure. 17 poids plus
biais, seuil commun 0,43490337. Chaque régime comporte 3438 fenêtres,
288 contacts et 12 séquences. Aucune séquence entièrement silencieuse.

| Immédiat → accord | Vrais | Faux | Faux/min | Vrais conservés | Δ rappel en points (IC descriptif 95 %) |
|---|---:|---:|---:|---:|---:|
| Propre | 174 → 158 | 100 → 60 | 17,45 → 10,47 | 90,8 % | −5,56 [−7,64 ; −3,47] |
| Combiné | 87 → 68 | 91 → 37 | 15,88 → 6,46 | 78,2 % | −6,60 [−9,03 ; −3,82] |

Critère rejeté dans les deux régimes. En propre le budget de 10 faux/min
est dépassé. En combiné la rétention est inférieure à 90 %. La baisse
des faux (40 % et 59,3 %) touche respectivement 11 et 12 séquences sur 12.
Le seuil de référence respecte le budget en calibration mais le dépasse
dans les deux régimes test. Pas de comparaison à nombre d'alertes égal.
Le mouvement est dérivé des contacts simulés. Aucune conclusion sur la
vidéo réelle ou sur un encodeur JEPA. Aucun veto activé. Clore E13,
sans retoucher le seuil sur ces graines. E12s réel reste suspendu.

### E14a — préparation

Protocole avant mesure dans RESEARCH.md. Rejouer avec `python nova_sync14.py`.

### E14a — résultat du 17 décembre 2026

[CI, 445 tests](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/50104853291)
· [rapport par graine](../reports/e14a.json). Python 3.11.18, PyTorch
2.7.1+cpu, un fil, 4,420 s CPU pour l'expérience, pic RSS 374632 Kio.
Autoencodeur commun de 302 paramètres dont 246 pour l'encodeur gelé,
3350 par prédicteur. Exactitude en %, moyenne [min ; max] des cinq
graines, 2048 scènes par graine et niveau de bruit.

| Entrée ou règle | Standard | Bruit accru, exploratoire |
|---|---:|---:|
| Image et lumière | 17,46 [14,99 ; 20,75] | 18,28 [15,48 ; 21,19] |
| Son seul | 13,10 [12,45 ; 14,45] | 12,51 [12,30 ; 12,70] |
| Son décalé avec produit | 22,87 [18,26 ; 25,93] | 25,71 [22,27 ; 29,20] |
| Signaux alignés bruts | 99,79 [99,61 ; 99,95] | 81,96 [77,29 ; 85,16] |
| Alignés avec produit | 100 [100 ; 100] | 96,58 [96,09 ; 97,17] |
| Règle analytique | 100 [100 ; 100] | 98,84 [98,39 ; 99,27] |
| Persistance | 0 | 0 |

Critère primaire atteint 5/5. Gain minimal du produit sur le meilleur
témoin primaire +74,07 points. Rangs effectifs des cibles 3,97–4,37
et des prédictions 3,90–4,19, variance conservée 92,7–97,3 % en standard.
Les signaux bruts suffisent presque en standard. Dans le bruit, produit
contre concaténation +14,62 points, mais −2,26 points face à la règle.
Chronométrage indicatif par lot standard de 2048, environ 0,60 ms CPU
pour produit et recherche du gabarit contre 0,21 ms pour les deux
contrôles directs réunis. Appels uniques, pas un benchmark de latence.

Le générateur encode le sens via le signe du produit. La règle en
connaît la structure. Les gabarits couvrent les mêmes huit positions
qu'à l'apprentissage. Sans signe, choisir systématiquement un des deux
voisins de la position réelle donnerait 50 % en espérance. La MSE
latente peut viser une moyenne qui ne correspond à aucun voisin, ce
qui limite l'interprétation des témoins faibles. Succès sur ce problème
construit uniquement. Aucun avantage démontré d'un JEPA complet ou
sur médias réels. Pas d'activation. E12s reste suspendu.


### E14b — préparation, 17 décembre 2026

[Protocole](RESEARCH.md) fixé avant toute mesure. Script `python nova_lag14.py`,
tests `tests/test_nova_lag14.py`. Retard audio variable, témoins appariés,
corrélation analytique et hasard. E14a conserve son statut exploratoire ;
E12s demeure suspendu. Aucune mesure E14b à ce commit. Prochaine étape :
exécuter le script CPU et archiver le rapport par graine, sans modification
des critères ; vérifier les tests et la cohérence avant fusion.


### E14b — résultat local, 17 décembre 2026

[Résumé par graine](../reports/e14b_local_summary.json). Conteneur CPU
ChatGPT, Python 3.13.5, Torch 2.10.0+cpu, un fil, 10,918231 s CPU
hors import, pic RSS 328008 Kio. Blob Git du script local identique
au script versionné ; fonctions E14a recopiées localement (formatage
différent). Les contrôles CI de préparation ont réussi (run
[50130522125](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/50130522125)) ;
ils n'exécutent pas l'expérience E14b complète. Reproduction des
scores CI à obtenir. 4742 paramètres par prédicteur, encodeur gelé
246, autoencodeur 302. Cinq graines, 2048 scènes par graine/régime.

Exactitude du sens / destination libre (%), moyenne sur cinq graines :

| Bras | Standard | Bruit accru | Retard 4 inédit | Audio indépendant |
|---|---:|---:|---:|---:|
| Visuel | 49,71 / 19,80 | 49,66 / 21,72 | 49,40 / 19,71 | 49,94 / 19,56 |
| Concaténation | 86,87 / 64,18 | 74,14 / 49,44 | 65,90 / 42,20 | 49,86 / 29,52 |
| Instantané | 93,97 / 82,90 | 79,34 / 64,18 | 68,23 / 50,54 | 49,95 / 34,53 |
| Banque | 98,86 / 96,41 | 90,19 / 82,53 | 39,31 / 30,25 | 49,69 / 39,37 |
| Règle analytique | 99,99 / 99,99 | 94,77 / 94,77 | 100 / 100 | 50,13 / 50,13 |
| Hasard | 49,34 / 49,34 | 49,87 / 49,87 | 50,39 / 50,39 | 49,65 / 49,65 |

Critère rejeté 0/5 : la banque perd 4,20 à 5,18 points en sens
face à la règle (tolérance 2 points), malgré le gain sur les deux
réseaux, le contrôle indépendant proche de 50 %, le rang effectif
3,38–4,03 en bruit et la variance suffisante. Le retard inédit
est un diagnostic descriptif mais préoccupant : la banque est
pire que le hasard. Hypothèse non vérifiée : l'entrée de retard 4
n'a jamais porté le signal principal durant l'ajustement et
le MLP apprend une dépendance aux indices. Ne pas ajuster sur ces
graines. La règle connaît la structure du générateur.
Temps moyens exploratoires bruit par lot 2048 : banque 2,52 ms,
concaténation 1,21 ms, règle 1,18 ms. Le bras instantané calcule
les cinq retards avant masquage, donc son temps n'est pas celui
d'une véritable implémentation à un seul retard. Aucun benchmark
de coût répétitif ni mesure énergétique ; aucune activation.

Prochaine hypothèse E14c : partager les poids entre retards avant
agrégation, sans identité de retard, pour tester une invariance
structurelle plutôt qu'un MLP indexé. Nouveau protocole, graines
réservées et comparaison obligatoire à la règle analytique, au
modèle brut et à un agrégat invariant non appris. Le générateur
indépendant reste nécessaire pour toute généralisation. E12s
reste suspendu. Ne pas relancer E14b pour modifier ses seuils.


### E14b — rejeu local à sources identiques

Rejeu CPU ChatGPT des deux fichiers vérifiés par `git hash-object` :
`nova_lag14.py` = 18218340c554a4ef81ef274c6f338e46521960d3,
`nova_sync14.py` = 4919fbde9778764d6ccc1c0f1ffb6ce9e24ba07f.
Python 3.13.5, Torch 2.10.0+cpu, 1 fil, 8,310768 s CPU, pic RSS
328956 Kio. Les 32 agrégats direction/destination des quatre bras
et les quatre agrégats direction de la règle coïncident à deux
décimales avec le résumé local ; critère faux 0/5. Rejeu du même
protocole, non validation indépendante. [CI du code et du résumé](https://github.com/floiaassistant-design/JEPA-NOVA/actions/runs/50131129576)
verte ; elle ne rejoue pas le script E14b. Aucun changement de modèle.


### E14c — agrégation invariante, résultat local du 17 décembre 2026

[Protocole préalable](RESEARCH.md) · [Résumé par graine](../reports/e14c_local_summary.json).
Conteneur ChatGPT CPU, Python 3.13.5, Torch 2.10.0+cpu, 1 fil ;
8,284707 s CPU hors import, pic RSS 328828 Kio. Les trois sources
et le fichier de tests correspondent aux blobs Git ; trois tests locaux
réussis. Cinq graines inédites, 2048 scènes par graine et par régime.

| Bras (paramètres prédicteur) | Standard sens / destination (%) | Bruit | Retard inédit | Indépendant |
|---|---:|---:|---:|---:|
| Brut (4502) | 87,00 / 70,90 | 73,19 / 53,63 | 65,54 / 47,16 | 50,42 / 34,11 |
| Indexé (2438) | 99,25 / 98,04 | 91,30 / 86,29 | 39,26 / 31,84 | 49,71 / 40,91 |
| Maximum fixe (2246) | 100 / 100 | 94,79 / 94,09 | 100 / 100 | 50,13 / 44,77 |
| Agrégation apprise (2247) | 100 / 99,94 | 94,05 / 85,53 | 100 / 99,97 | 49,90 / 30,58 |

Règle analytique sens : 100 / 94,79 / 100 / 50,01 %.
Critère atteint 5/5 pour les deux agrégats. Gain minimal inédit
face à indexé +55,18 points ; écart sens bruit du maximum fixe à
la règle entre -0,049 et 0 point, partagé entre -1,563 et -0,293.
Le maximum fixe préserve mieux la destination libre en bruit et
coûte un paramètre de moins ; pas de bénéfice de l'apprentissage
de la température (4,19–4,36) sur ce banc. Rangs et variance
satisfont les contraintes. Préférer le maximum fixe comme référence
expérimentale E14 suivante. Les temps par lot uniques incluent
extraction et décodage, mais ne permettent pas une conclusion
énergétique. Pas de reproduction CI des scores à ce stade.

Le générateur encode précisément le sens dans le signe de la
corrélation dominante : le succès ne constitue pas une découverte
de mécanisme général. L'invariance est garantie par construction
à permutation des cinq valeurs près (test avec égalités), et n'est
pas une garantie de robustesse à tout décalage hors fenêtre.
La compression retire l'identité du retard et les informations
secondaires ; elle peut être délétère si plusieurs événements
coexistent. Prochaine expérience : nouveau générateur où le signal
dominant peut être un distracteur, préfixes réservés, comparaison
à règles non apprises et agrégat invariant, sans privilégier
le maximum fixe par construction. Aucun module activé. E12s suspendu.


### E14d — événements concurrents, résultat local du 17 décembre 2026

[Protocole préalable](RESEARCH.md) · [Résumé par graine](../reports/e14d_local_summary.json).
Conteneur ChatGPT CPU, Python 3.13.5, Torch 2.10.0+cpu, un fil,
11,483609 s CPU hors import (rejeu réussi), pic RSS 344292 Kio.
Trois tests locaux réussis ; blobs du script et du test vérifiés.
Le premier calcul a échoué lors de l'assemblage du rapport (KeyError,
ordre d'indexation des contrôles inversé) ; correction de cette seule
ligne, aucune précision observée ni seuil ajusté avant rejeu.
Les cinq prédicteurs sont réentraînés sur E14d, aucun transfert des
poids E14c. Cinq graines inédites, 2048 scènes par graine/régime.

Exactitude sens / destination libre (%), moyenne sur cinq graines :

| Bras (paramètres) | Propre | Un distracteur | Retard 4 inédit | Deux distracteurs | Indépendant |
|---|---:|---:|---:|---:|---:|
| Brut (9110) | 51,11 / 26,73 | 50,04 / 24,59 | 50,75 / 25,66 | 48,72 / 24,23 | 50,89 / 25,76 |
| Indexé (2918) | 99,99 / 99,90 | 75,11 / 63,27 | 55,89 / 43,98 | 1,73 / 0,77 | 49,62 / 44,93 |
| Maximum global (2246) | 26,95 / 7,28 | 76,04 / 30,02 | 76,35 / 30,32 | 76,59 / 30,98 | 50,20 / 18,50 |
| Médiane (2246) | 99,97 / 99,97 | 97,89 / 97,75 | 97,25 / 97,18 | 0 / 0 | 49,19 / 49,14 |
| Trié (2342) | 99,97 / 99,97 | 97,89 / 97,85 | 97,25 / 97,21 | 0 / 0 | 49,19 / 49,12 |
| Règle maximum | 99,85 / 99,85 | 0 / 0 | 0 / 0 | 0 / 0 | 49,64 / 49,64 |
| Règle médiane | 99,97 / 99,97 | 97,89 / 97,89 | 97,25 / 97,25 | 0 / 0 | 49,19 / 49,19 |

Critère médiane et trié atteint sur 5/5 graines. Gain moyen médiane
vs maximum entraîné +21,855 points (un distracteur), +20,898 points
(inédit); minimum +14,209 et +12,305 points. Médiane égale exactement
la règle médiane en sens sur chaque graine et régime. Trié n'apporte
pas les 2 points de destination libre exigés (environ +0,10 et +0,03).
Préférer la médiane comme référence expérimentale, sans activation.
Le maximum appris inverse fréquemment le signe dominant (hypothèse
compatible avec ses résultats, pas un mécanisme isolé), d'où son
échec en propre et sa meilleure précision en présence de distracteurs.
La concaténation brute est au niveau du hasard pour ce budget
d'apprentissage, pas une preuve d'infériorité générale.

Limite majeure : la majorité correcte est imposée dans train et dans
le test primaire; avec deux distracteurs, les deux agrégats échouent
à 0 % sur toutes les graines. Le générateur lie aussi bruit/gain au
statut du distracteur : risque de raccourcis. Le succès mesure une
robustesse conditionnelle, pas la fiabilité en général. Pas de preuve
de supériorité sur la règle analytique ni de mesure énergétique.
Les chronos incluent extraction et décodage (ainsi que diagnostic
de rang dans ce script) : comparaison indicative, pas de benchmark
de latence. Reproduction CI des scores non effectuée à ce stade.

Prochaine question : E14e, distinguer la fiabilité d'une source de
son amplitude et évaluer l'abstention en cas d'information ambiguë.
Prévoir un générateur avec signes/bruit/gains découplés, témoins
majorité, hasard et abstention, une information de fiabilité causale
apprise sur contexte indépendant et un compromis couverture/erreur
prédéfini. Ne pas ajuster sur les graines E14d. E12s reste suspendu.


### E14e — fiabilité historique et abstention, résultat local du 17 décembre 2026

[Protocole préalable](RESEARCH.md) · [Rapport par graine](../reports/e14e_local_summary.json).
Conteneur ChatGPT CPU, Python 3.13.5, Torch 2.10.0+cpu, un fil,
0,357077 s CPU hors import, pic RSS 266648 Kio. Trois tests locaux
réussis, blobs des sources identiques aux fichiers exécutés.
Cinq graines, 4096 scènes train, 2048 calibration et 4096 par
régime test et par graine. Deux coefficients appris ou aucun.

Précision sans abstention / couverture / erreur parmi réponses (%),
agrégats sur 20480 scènes par régime :

| Bras | Standard | Majorité trompeuse | Ambigu |
|---|---:|---:|---:|
| Majorité | 49,56 / 100 / 50,44 | 24,49 / 100 / 75,51 | 49,56 / 100 / 50,44 |
| Brut | 49,46 / 69,97 / 50,17 | 26,36 / 65,09 / 76,19 | 49,53 / 70,10 / 50,74 |
| Historique fixe | 92,23 / 70,45 / 2,42 | 91,97 / 69,87 / 2,67 | 49,86 / 1,79 / 46,32 |
| Historique appris | 92,09 / 70,01 / 2,34 | 91,78 / 69,67 / 2,68 | 49,82 / 1,72 / 46,74 |

Critères fixe et appris satisfaits 5/5. Gain fixe en précision face
à majorité trompeuse +67,48 points ; erreur sélective 2,67 %.
Aucun gain appris significatif revendiqué, écart d'erreur agrégée
+0,008 point et écart de précision -0,19 point en trompeur.
Préférer règle fixe selon critère préétabli. Le seuil du vote
majoritaire garde toutes les scènes à cause des égalités : les
couvertures ne sont pas strictement appariées, et ne permettent pas
de revendiquer une supériorité à couverture identique.
En ambigu, les rares réponses restent peu fiables (46,32 % d'erreur
pour fixe) : l'abstention ne garantit pas la détection de toute
information non exploitable. Le protocole fournit des résultats
passés exacts et une fiabilité stable ; le mécanisme utilise ces
informations, non une perception réelle. Il apprend à pondérer
des signes, pas des latents JEPA. Aucun déploiement. Rejeu CI du
score non effectué à ce stade.

Prochaine hypothèse E14f : tester un changement de fiabilité en cours
de séquence, avec retours différés ou manquants et sources corrélées
dans des diagnostics distincts. Comparer mémoire cumulative,
fenêtre récente et oubli exponentiel à coût et couverture comparables.
Fixer le générateur, les budgets, les seuils et les graines avant
mesure ; aucun ajustement sur E14e. E12s reste suspendu.


### E14f — mémoire de fiabilité causale, résultat local du 17 décembre 2026

[Protocole préalable](RESEARCH.md) · [Rapport par graine](../reports/e14f_local_summary.json).
Calcul CPU local, Python 3.13.5, Torch 2.10.0+cpu, un fil,
1,501861 s CPU hors import, pic RSS 266268 Kio. Trois tests locaux
réussis ; SHA des deux fichiers exécutés vérifiés après dépôt.
Cinq graines, 128 flux de 240 décisions par régime et graine.
Aucun paramètre appris. Précision globale / couverture / risque
parmi les réponses retenues (%), agrégation des comptes :

| Mémoire | Stable avant | Changement transition | Changement après | Différé transition | Différé après |
|---|---:|---:|---:|---:|---:|
| Cumulative | 93,47 / 71,31 / 2,65 | 6,30 / 63,29 / 99,00 | 10,81 / 12,55 / 99,36 | 5,85 / 66,74 / 98,52 | 10,03 / 16,77 / 99,44 |
| Fenêtre 12 | 91,88 / 69,81 / 2,50 | 69,26 / 48,72 / 19,25 | 92,33 / 70,10 / 2,35 | 36,75 / 42,14 / 73,72 | 92,23 / 70,03 / 2,42 |
| Exponentielle | 92,29 / 69,61 / 2,35 | 74,31 / 44,26 / 15,37 | 92,67 / 69,98 / 2,30 | 44,06 / 39,41 / 70,85 | 92,43 / 68,99 / 2,27 |

Fenêtre et exponentielle satisfont le critère 5/5. Récupération
(80 % dans un bloc de 12, mesurée à sa fin) : 24 pas après
inversion, 36 avec délai et pertes de retours, pour les deux
mémoires bornées sur toutes les graines. Cumulative censurée
à 120 pas sur toutes. Exponentielle préférée comme témoin
expérimental pour son état de quatre scalaires et sa précision
proche ou supérieure à la fenêtre, sans paramètre appris.
Le gain de 81,86 points face à cumulative dépend de l'inversion
simultanée et persistante imposée ; il ne mesure pas un gain
universel. Les taux de couverture ne sont pas strictement égaux.

Limite majeure : pendant les 24 premières décisions après
inversion avec retours différés, le risque sélectif de
l'exponentielle reste 70,85 %, malgré l'abstention. Sans
retour nouveau, le changement de fiabilité est invisible à
cette mémoire. Elle suppose les identités stables et les
résultats vérifiés externes. L'implémentation de banc stocke
les séquences entières : quatre scalaires désignent uniquement
l'état de l'estimateur par flux, hors file de retours, entrées,
sorties et temporaires ; aucune mesure de mémoire de production.
Aucune intégration ni validation JEPA, aucun rejeu CI du score.
Prochaine piste E14g : mesurer l'effet de sources redondantes
et corrélées sur la confiance, en séparant ce facteur du
changement temporel. Comparer indépendance supposée et
pondération de redondance causale, sous protocole fixé et
nouveaux flux. E12s reste suspendu.


### E14g — dépendance des sources, résultat local du 17 décembre 2026

[Protocole préalable](RESEARCH.md) · [Rapport par graine](../reports/e14g_local_summary.json).
Calcul CPU local, Python 3.13.5, Torch 2.10.0+cpu, un fil,
0,448941 s CPU hors import, pic RSS 277216 Kio. Trois tests locaux
réussis, SHA du script et du test vérifiés après dépôt. Cinq graines,
2048 scènes de calibration, 4096 scènes par régime et graine.
Aucun paramètre appris.

Précision / Brier (plus bas est préférable), agrégation des comptes
et moyenne des scores par graine :

| Fusion | Indépendant | Copies | Partiel | Dépendance nouvelle |
|---|---:|---:|---:|---:|
| Indépendance supposée | 88,39 % / 0,08810 | 76,20 % / 0,18298 | 79,86 % / 0,15287 | 75,94 % / 0,18035 |
| Souple | 88,25 % / 0,08961 | 83,01 % / 0,13042 | 83,46 % / 0,12373 | 76,07 % / 0,17099 |
| Seuil | 88,38 % / 0,08816 | 83,49 % / 0,12822 | 83,96 % / 0,12370 | 75,94 % / 0,18024 |
| Oracle | 88,39 % / 0,08810 | 83,51 % / 0,12824 | 84,16 % / 0,12254 | 75,94 % / 0,18035 |

Copies : couverture / risque au seuil calibré indépendant / risque
aux 2867 meilleures confiances (environ 70 %), respectivement :
indépendance 83,44 / 16,98 / 12,68 % ; souple 54,14 / 7,97 /
11,75 % ; seuil 50,36 / 6,61 / 11,70 % ; oracle 50,32 / 6,59 /
11,71 %. Ne pas attribuer toute la baisse de risque au changement
de méthode : l'abstention est plus fréquente. À couverture appariée
le gain du seuil est de 0,98 point. Brier et log-loss mesurent
la qualité des probabilités, pas à eux seuls leur calibration.

Les deux critères passent 5/5. Préférer le seuil selon le protocole
(Brier copies inférieur), sans intégration. Le régime de dépendance
nouvelle reste proche de 76 % pour les quatre bras : pas de détection
fiable d'une redondance absente de l'historique. Le groupe oracle est
un témoin construit, pas un modèle à déployer. Les historiques sont
fournis et vérifiés ; pas de JEPA latent ni de preuve sur des médias
réels. Le banc calcule les corrélations sur 48 événements en batch ;
les 16 compteurs de l'estimateur théorique ne sont pas une mesure
de mémoire de production. Une estimation de toutes les paires
coûte quadratiquement en nombre de sources. Pas de rejeu CI du score.
Prochaine piste E14h : revenir à la prédiction latente audiovisuelle
avec sources dépendantes et retours causaux, comparer un prédicteur
brut et des modules de fiabilité sous une même cible future. Tester
le bénéfice au-delà des signes simulés, sans utiliser les labels
courants comme entrée. Protocole et nouvelles graines avant calcul ;
E12s reste suspendu.


### E14h — prévision de mouvement, 29 décembre 2026

[Protocole](RESEARCH.md) fixé au commit 893c7f75b5b163a0184fe1b449775ec9dc25174e.
[Rapport complet](../reports/e14h_local_summary.json). Python 3.12.16,
NumPy 2.3.5, Linux CPU, 1,590 s hors imports, pic RSS 98 804 Kio.
Trois tests locaux réussis et second calcul identique par graine.
Reproduction depuis la racine avec NumPy installé :

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s tests -p test_nova_future14.py
python nova_future14.py
```

MSE moyenne sur cinq graines, plus bas est préférable.
48 coefficients pour le brut, 16 par régression agrégée, aucun
pour les deux règles fixes. Aucune estimation du coût par méthode.

| Méthode | Indépendant | Copies | Partiel | Surprise |
|---|---:|---:|---:|---:|
| Position seule | 0,501699 | 0,501844 | 0,498454 | 0,495979 |
| Position + moyenne fixe | 0,105293 | 0,223437 | 0,187063 | 0,219631 |
| Brut | 0,086847 | 0,168812 | 0,142884 | 0,164288 |
| Moyenne puis ridge | 0,086704 | 0,168785 | 0,142742 | 0,164133 |
| Précision | 0,080762 | 0,157135 | 0,133150 | 0,153027 |
| Précision corrigée | 0,080762 | 0,126201 | 0,117059 | 0,153025 |

Critères atteints 5/5, ratio de variance minimal 0,906 pour le bras
corrigé. Réductions relatives appariées, moyenne ± écart type entre
graines : copies 25,24 ± 0,61 % face au brut, 19,69 ± 0,59 % face à
la précision seule. Partiel 12,07 ± 1,56 % face à la précision seule.
Effet négligeable en indépendant et en surprise. Le contraste entre
les deux derniers bras isole la correction à historique égal.
Le brut ne reçoit pas cet historique. Les sources sont interchangeables,
les étiquettes audio et vidéo restent conceptuelles. Projection fixe
isométrique équivalente à une tâche 2D à facteur près, sans encodeur
appris. Retours parfaits, corrélation stable sauf surprise. Aucun
résultat sur médias réels ni preuve de gain énergétique. E14i proposé :
tester la détection immédiate à partir de plusieurs observations
courantes sans vérité future, avec témoin de mouvement commun légitime
et mesure des fausses alertes. Nouvelles graines et protocole préalable.

Premier contrôle GitHub (52619879746) en échec à l'import de NumPy,
absent de l'environnement PyTorch CPU. Ajout de NumPy 2.3.5 au
workflow pour exécuter les tests E14h. Le calcul complet reste local.


### E14i — rupture sans retour, 29 décembre 2026

[Protocole](RESEARCH.md) b976d8b7cc52af1904ca2efad6e8aacc724dc88b · [résultats par graine](../reports/e14i_local_summary.json).
Python 3.12.16, NumPy 2.3.5, 16 paramètres ridge et trois seuils
calibrés. 2,040 s CPU hors imports, pic RSS 85 672 Kio. Deux calculs
identiques par graine, quatre nouveaux tests réussis. Reproduction :
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python nova_sudden14.py`.

Moyennes à quatre instants. Gain relatif apparié ± écart type sur
cinq graines, exact sur toutes les scènes positives. Oracle = groupe
fourni, même division des poids (pas un optimum mathématique).

| Régime | MSE base | Détection | Oracle | Gain (%) | Alertes (%) | Exact (%) |
|---|---:|---:|---:|---:|---:|---:|
| Indépendant | 0,079598 | 0,079866 | 0,079598 | −0,33 ± 0,21 | 1,07 | — |
| Mouvement ×5 | 0,380670 | 0,380679 | 0,380670 | −0,00 ± 0,06 | 1,10 | — |
| Copies | 0,157057 | 0,125048 | 0,125029 | 20,38 ± 0,89 | 99,99 | 99,98 |
| Partiel | 0,134309 | 0,130495 | 0,117471 | 2,84 ± 0,75 | 31,31 | 27,74 |
| AR(1) | 0,080307 | 0,085099 | 0,080307 | −5,95 ± 0,98 | 18,33 | — |

Échec primaire 2/5 : gains partiels 2,53 / 2,14 / 2,32 / 3,23 /
3,95 % pour un minimum de 3 %. Ratio de variance minimal hors
stress 0,711. Un instant 0/5 (copies +1,36 %), huit instants 4/5
descriptif (partiel +9,48 %, fausses alertes AR 30,79 %).
Les écarts éliminent le mouvement commun mais les erreurs persistantes
réduisent le nombre d'observations indépendantes. Les préfixes visent
des instants différents. Rupture alignée, groupe de trois connu en taille,
aucun test sur médias réels. Pas d'intégration. Suite : isoler le rôle
de la persistance temporelle sans présumer un historique représentatif.


### E14j — calibration mixte, 29 décembre 2026

[Protocole](RESEARCH.md) 427e5673a6740c9e4a340042b7a499d9a794d5b2 · [résultats par graine](../reports/e14j_local_summary.json).
Python 3.12.16, NumPy 2.3.5, 16 paramètres ridge, un seuil par bras.
2,818 s CPU hors imports, pic RSS 88 188 Kio. Neuf tests locaux E14h–j.
Le test de rang du bruit partagé emploie une tolérance absolue 1e-10
après un faux échec numérique au seuil relatif par défaut. Aucun
changement de score ni de critère. Rejeu exact des deux séries par
graine après extension du générateur.
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python nova_persistence14.py`

Sur les mêmes scènes à quatre instants, MSE du ridge seul puis des
deux calibrations. Gain mixte relatif au ridge seul, moyenne ± écart
type entre graines. Alertes et identification exacte en pourcentage
des scènes, ordre initial / mixte.

| Régime | Base | Initial | Mixte | Gain mixte (%) | Alertes (%) | Exact (%) |
|---|---:|---:|---:|---:|---:|---:|
| Indépendant | 0,079535 | 0,079779 | 0,079533 | 0,002 ± 0,005 | 0,97 / 0,03 | — |
| Mouvement ×5 | 0,401119 | 0,401196 | 0,401119 | 0 ± 0 | 1,12 / 0 | — |
| Copies | 0,155415 | 0,123241 | 0,124713 | 19,75 ± 0,48 | 99,97 / 98,96 | 99,95 / 98,94 |
| Partiel | 0,133262 | 0,129308 | 0,132984 | 0,21 ± 0,34 | 30,41 / 2,33 | 27,14 / 2,11 |
| AR(1) | 0,081106 | 0,085553 | 0,081622 | −0,64 ± 0,16 | 17,42 / 1,76 | — |
| Copies AR(1) | 0,155648 | 0,123508 | 0,127105 | 18,32 ± 1,48 | 99,68 / 97,38 | 99,28 / 97,05 |

Critère spécifique E14j mixte 5/5, initial 0/5. Ratio minimal mixte
0,711. Le seuil prudent évite beaucoup de fausses alertes mais perd
presque tout le gain partiel (+2,95 % initial). E14i reste en échec.
Le mélange double la taille de calibration et inclut le coefficient
AR testé. Pas de preuve de transfert à une persistance inconnue, à
une fenêtre non alignée ou à des médias réels. Pas d'intégration.
E14k proposé : à budget de calibration égal et sur des persistances
inédites, comparer les différences temporelles des écarts au score
brut. Exiger ensemble sensibilité partielle et maîtrise des fausses
alertes. Fixer de nouveaux flux et critères avant calcul.


### E14k — différences temporelles, 29 décembre 2026

[Protocole](RESEARCH.md) 71a54eb1c1a9845755958bf7c77a89545704b033 · [mesures par graine](../reports/e14k_local_summary.json).
Python 3.12.16, NumPy 2.3.5, 16 paramètres ridge, 8 seuils scalaires
pour les quatre bras et deux fenêtres. 3,553 s CPU hors imports,
pic RSS 85 736 Kio. Rejeu exact des mesures par graine E14i/j/k,
13 tests locaux E14h–k. Reproduction :
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python nova_contrast14.py`.

Moyennes (%) du candidat. Exact = identification du triplet sur
toutes les scènes partielles. Gains MSE relatifs au ridge seul,
dispersion = écart type entre graines.

| Instants | AR | Fausses alertes | Exact partiel | Gain partiel | Gain copies |
|---:|---:|---:|---:|---:|---:|
| 4 | 0 | 1,37 | 15,05 | 2,11 ± 0,53 | 21,04 |
| 4 | 0,50 | 0,84 | 12,40 | 1,90 ± 0,64 | 20,92 |
| 4 | 0,95 | 0,53 | 12,20 | 1,50 ± 0,36 | 19,96 |
| 12 | 0 | 2,08 | 76,08 | 8,94 ± 0,57 | 20,96 |
| 12 | 0,50 | 0,82 | 79,13 | 10,04 ± 1,68 | 21,43 |
| 12 | 0,95 | 0,33 | 80,31 | 9,81 ± 1,33 | 19,85 |

Échec primaire 0/5. Partiel trop faible. Avantage d'au moins un
point face au brut relatif sur 1/5 seulement. Brut, relatif et
mélange passent respectivement 0, 0 et 2 graines sur 5 à quatre
instants. À AR 0,95 les fausses alertes du brut atteignent 9,96 %.
Douze instants exploratoires : différences 5/5, autres bras 0/5.
Les préfixes visent des cibles à des dates différentes. Vérifier
sur de nouvelles graines à date commune avant de retenir la fenêtre
longue. Maintenir les réserves sur le début connu de la rupture,
la persistance homogène et les caractéristiques synthétiques.


### E14l — date commune et nouvelles graines, 29 décembre 2026

[Protocole](RESEARCH.md) 3b0e957c2f5c608226611cd1f51edf787682f951 · [mesures par graine](../reports/e14l_local_summary.json).
Python 3.12.16, NumPy 2.3.5, 16 coefficients ridge et trois seuils.
4,660 s CPU hors imports, pic RSS 85 628 Kio. 15 tests locaux
E14h–l. Rejeu exact par graine E14k/l après ajout de la sélection
du bras à évaluer. Même instant 12 et même cible pour les trois bras.
Reproduction : `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python nova_suffix14.py`.

Moyennes (%) sur cinq graines. Exact = identification du triplet
parmi toutes les scènes partielles. Gains de MSE face au ridge seul.
Dispersion = écart type entre graines.

| Fenêtre et score | AR | Fausses alertes | Exact partiel | Gain partiel | Gain copies |
|---|---:|---:|---:|---:|---:|
| 4 différences | 0 | 1,40 | 13,16 | 1,64 ± 0,66 | 20,70 |
| 4 différences | 0,50 | 0,48 | 11,31 | 1,18 ± 0,48 | 20,12 |
| 4 différences | 0,95 | 0,47 | 10,55 | 1,23 ± 0,40 | 20,25 |
| 12 différences | 0 | 1,48 | 75,21 | 9,78 ± 0,99 | 20,95 |
| 12 différences | 0,50 | 0,66 | 77,26 | 9,88 ± 0,36 | 20,33 |
| 12 différences | 0,95 | 0,36 | 78,42 | 9,67 ± 0,64 | 20,39 |
| 12 brut relatif | 0 | 0,00 | 12,35 | 1,68 ± 0,59 | 20,95 |
| 12 brut relatif | 0,50 | 0,00 | 16,03 | 2,00 ± 0,96 | 20,32 |
| 12 brut relatif | 0,95 | 16,14 | 31,27 | 5,19 ± 1,15 | 20,26 |

Critère complet 5/5. Écarts appariés de gain partiel entre fenêtres
longue et courte, moyennes sur les trois AR par graine : 8,41 /
8,40 / 8,13 / 8,43 / 8,76 points. La fenêtre courte et le brut
relatif long échouent aux bornes E14k sur les cinq graines. Les
différences sur douze observations identifient les copies complètes
sur toutes les scènes testées. Sans dépendance entre capteurs,
la MSE augmente de 0,09 à 0,41 % selon AR. Les variations temporelles
suppriment une partie des effets de persistance, au prix d'un besoin
de plusieurs observations. Ce banc ne mesure pas un délai de détection.
Fausses alertes par scène, pas par flux. Les erreurs communes sont
présentes tout au long de la fenêtre, avec même coefficient temporel
pour tous et trois sources touchées. Pas de validation sur médias
réels. Garder comme témoin, aucune intégration. E14m proposé :
décaler le début de la rupture dans la fenêtre et mesurer le délai
de détection ainsi que les fausses alertes sur fenêtres glissantes.


### E14m — rupture en flux, 29 décembre 2026

[Protocole](RESEARCH.md) ea602f12e8a7487a77240bb5596ef3db1fd9f595 · [mesures par graine](../reports/e14m_local_summary.json).
Python 3.12.16, NumPy 2.3.5, 3,724 s CPU hors imports, pic RSS
71 884 Kio. Détecteur sans poids entraînés, un seuil. Rejeu exact
par graine et 19 tests locaux E14h–m. Reproduction :
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python nova_stream14.py`.

Moyennes sur cinq graines, alerte simple puis confirmation par trois.
Risque = flux négatifs avec au moins une alerte sur 85 décisions,
± écart type entre graines pour la confirmation. Délai = moyenne
des médianes de rang, première observation touchée comptée 1.
Identification correcte au moins une fois en 24 observations.

| AR | Risque (%) | Partiel à 24 (%) | Délai partiel | Délai copies |
|---:|---:|---:|---:|---:|
| 0 | 40,23 / 15,59 ± 2,36 | 97,23 / 92,81 | 10,6 / 12,8 | 8 / 10 |
| 0,50 | 17,85 / 5,04 ± 0,42 | 97,70 / 92,03 | 10,3 / 12,9 | 7,8 / 9,8 |
| 0,95 | 11,68 / 2,54 ± 0,77 | 97,46 / 91,99 | 10,2 / 12,6 | 7 / 9 |

Échec 0/5. À AR 0, le risque confirmé dépasse 10 % sur chaque
graine malgré seulement 0,51 % d'alertes par décision. Sur copies,
100 % identifiées à 24 pour les deux bras. Sur partiel, confirmation
à 12 dans seulement 45,23 à 49,73 % des cas. Fenêtres fortement
chevauchantes, trois confirmations ne sont pas trois preuves
indépendantes. Aucune mesure de qualité des prédictions ou de
l'effet d'une première alerte erronée bloquante. Suite : calibrer
directement sur les minima par flux, durée de surveillance fixe.


### E14n — calibration par flux, 29 décembre 2026

[Protocole](RESEARCH.md) 34f9b369f1b9f579161773f3be74eab28bdf1f80 · [mesures par graine](../reports/e14n_local_summary.json).
Python 3.12.16, NumPy 2.3.5, 6,996 s CPU hors imports, pic RSS
100 320 Kio. Aucun poids entraîné, trois seuils. Rejeu exact des
résultats par graine E14m/n, 21 tests locaux E14h–n. Reproduction :
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python nova_flux14.py`.

Moyennes appariées sur cinq nouvelles graines. Risque = au moins
une fausse alerte par flux négatif de 96 observations. Partiel =
triplet correctement signalé au moins une fois dans les 12 ou 24
premières observations touchées. Délai = moyenne des médianes de
rang. Dispersion = écart type entre graines.

| AR | Méthode | Risque (%) | Partiel à 12 (%) | Partiel à 24 (%) | Délai partiel | Délai copies |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Confirmation | 18,55 ± 3,14 | 46,95 | 91,84 ± 1,01 | 13 | 10 |
| 0 | Flux 12 | 5,86 ± 1,13 | 51,37 | 83,55 ± 2,13 | 12,4 | 8,8 |
| 0 | Flux 18 | 6,17 ± 1,48 | 16,95 | 91,09 ± 1,37 | 15,7 | 11 |
| 0,50 | Confirmation | 6,41 ± 1,22 | 49,38 | 94,02 ± 1,45 | 12,8 | 9,4 |
| 0,50 | Flux 12 | 1,64 ± 0,75 | 50,94 | 84,69 ± 1,18 | 12,4 | 8,4 |
| 0,50 | Flux 18 | 2,07 ± 0,98 | 16,80 | 94,30 ± 1,64 | 15,4 | 11 |
| 0,95 | Confirmation | 3,01 ± 0,82 | 52,19 | 93,75 ± 0,95 | 12 | 9 |
| 0,95 | Flux 12 | 0,35 ± 0,16 | 50,35 | 83,91 ± 2,31 | 12,6 | 8 |
| 0,95 | Flux 18 | 0,70 ± 0,64 | 14,77 | 94,22 ± 1,11 | 15,4 | 11 |

Échec du critère primaire 3/5 pour Flux 18, minimum requis 4/5.
À AR 0, graines 78673 et 78675 respectivement 460 et 459 succès sur
512 à 24 (89,84 et 89,65 %, minimum 90 %). Autres bornes respectées.
Confirmation et Flux 12 : 0/5. Copies identifiées à 24 dans 100 %
des flux testés pour les trois bras. Le risque diminue mais le délai
et la sensibilité précoce restent problématiques. La comparaison
change conjointement la calibration et la règle de confirmation.
Flux 18 observe six décisions de moins que Flux 12. Aucune garantie
sur horizon illimité, pas d'évaluation de la première décision seule,
de MSE ou de médias réels. Pas d'intégration ni de réglage sur ces
graines. E14o proposé : comparer une décision unique et deux fenêtres
combinées sur les mêmes dates, avec seuil commun calibré sur le
minimum conjoint par flux. Mesurer aussi la première alerte erronée.


### E14o — première alerte, 29 décembre 2026

[Protocole](RESEARCH.md) b32e4e092d68a1c3587132087d3cf16ab0eaca1f · [mesures par graine](../reports/e14o_local_summary.json).
Python 3.12.16, NumPy 2.3.5, 7,443 s CPU hors imports, pic RSS
112 828 Kio. Aucun poids entraîné, trois seuils. Rejeu exact par
graine, 25 tests locaux E14h–o. Reproduction :
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python nova_first14.py`.

Moyennes (%) sur trois AR équipondérés puis cinq graines ± écart
type entre graines. Risque = au moins une alerte sur flux négatif.
Succès = première alerte du flux au bon triplet après rupture,
dans le délai indiqué. Même calendrier de 79 décisions par bras.

| Fenêtre | Risque | Partiel à 12 | Partiel à 24 | Copies à 24 |
|---|---:|---:|---:|---:|
| 12 | 2,84 ± 0,47 | 51,33 ± 2,27 | 83,54 ± 1,61 | 98,35 ± 0,21 |
| 18 | 2,64 ± 0,73 | 16,45 ± 1,93 | 91,89 ± 1,13 | 98,41 ± 0,49 |
| Union | 2,60 ± 0,28 | 46,88 ± 2,22 | 90,18 ± 0,61 | 98,40 ± 0,35 |

Échec 3/5. Perte partielle à 24 >2 points face à la longue sur
79781 (AR 0,5 et 0,95) et 79783 (AR 0). Gain précoce moyen
+30,43 points. Union partielle : 0,73 % prématurées, 0,47 % mauvais
triplet, 8,62 % sans alerte à 24. En autorisant une correction
ultérieure, 91,15 % de succès à 24. Les risques moyens proches ne
prouvent pas une différence entre méthodes. Horizon fixe et groupe
persistant. Ne pas ajuster les seuils sur ce test. Suite : mesurer
la conséquence de la première décision sur l'erreur de mouvement.


### E14p — impact sur le déplacement, 29 décembre 2026

[Protocole](RESEARCH.md) 7833a4cfe32f2c900c73616cf1c8c6df95465615 · [MSE par graine](../reports/e14p_local_summary.json).
Python 3.12.16, NumPy 2.3.5, 9,598 s CPU hors imports, pic RSS
114 772 Kio. Quatre coefficients ridge et trois seuils. Rejeu
exact par graine E14o/p, 28 tests locaux E14h–p. Reproduction :
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python nova_impact14.py`.

Réduction relative de MSE (%) face au même ridge sans correction,
moyenne sur les trois AR puis sur cinq graines, ± écart type entre
graines pour l'union. Positif = réduction. Le témoin informé connaît
le triplet et la date de rupture. La période complète après rupture
pondère chaque instant également, donc les flux longs pèsent plus.

| Régime et période | 12 | 18 | Union | Informé |
|---|---:|---:|---:|---:|
| Indépendant, 79 décisions | −0,47 | −0,47 | −0,49 ± 0,19 | 0 |
| Partiel, 12 instants | 1,04 | 0,21 | 0,96 ± 0,37 | 7,20 |
| Partiel, 24 instants | 4,56 | 4,19 | 4,84 ± 0,43 | 9,46 |
| Partiel, après rupture | 8,77 | 8,93 | 9,18 ± 0,31 | 11,56 |
| Copies, 12 instants | 6,58 | 3,11 | 6,43 ± 0,28 | 14,95 |
| Copies, 24 instants | 13,19 | 11,32 | 13,12 ± 0,64 | 17,60 |
| Copies, après rupture | 17,39 | 16,57 | 17,35 ± 0,29 | 19,52 |

Critère E14p atteint 4/5. Gain partiel à 24 supplémentaire face
à la longue par graine : 0,713 / 0,608 / 0,725 / 0,700 / 0,510
point. La graine 80893 échoue à AR 0 par hausse de MSE de 1,60 %
sur négatifs. L'union ne surpasse pas systématiquement la courte.
E14o reste en échec. Il s'agit d'une estimation du déplacement à
un pas à partir d'indices bruités contemporains. Pas de vidéo ni
d'encodeur appris, un seul changement persistant, pas de mesure
énergétique. Garder les témoins. E14q proposé : tester une correction
réversible face aux alertes erronées et aux dépendances temporaires.
Comparer à la décision irréversible aux mêmes dates, mesurer la MSE
après retour à l'indépendance et le maintien du gain en régime stable.


### E14q — récupération après changement, 29 décembre 2026

[Protocole](RESEARCH.md) e998eae12bb0308b6051175c87f40c239f6f9b07 · [mesures par graine](../reports/e14q_local_summary.json).
Python 3.12.16, NumPy 2.3.5, 15,930 s CPU hors imports, pic RSS
115 048 Kio. Quatre coefficients ridge et trois seuils. Rejeu exact
E14p/q par graine, 32 tests locaux E14h–q. Reproduction :
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python nova_reversible14.py`.

Réduction de MSE (%) face au même ridge sans correction, moyenne
sur trois AR puis cinq graines ± écart type entre graines pour le
maintien six. Négatif = surcroît d'erreur. Rang 1 = première
observation avec innovations communes. Arrêt après le rang 24.

| Régime et rang | Définitif | Instantané | Maintien six |
|---|---:|---:|---:|
| Indépendant, 79 décisions | −0,43 | −0,04 | −0,09 ± 0,04 |
| Partiel arrêté, 25–36 | −15,26 | −3,03 | −8,65 ± 0,68 |
| Partiel arrêté, 37–48 | −19,41 | −0,03 | −0,21 ± 0,07 |
| Partiel arrêté, 25–48 | −17,14 | −1,52 | −4,45 ± 0,41 |
| Partiel continu, 25–48 | 11,68 | 9,48 | 10,76 ± 0,57 |
| Copies arrêtées, 25–36 | −13,49 | −6,81 | −12,06 ± 1,15 |
| Copies arrêtées, 37–48 | −19,91 | −0,05 | −1,25 ± 0,13 |
| Copies arrêtées, 25–48 | −16,28 | −3,32 | −6,53 ± 0,67 |
| Copies continues, 25–48 | 20,52 | 20,82 | 20,82 ± 0,46 |

Maintien six 5/5, instantané 1/5 (perte excessive en partiel
continu). Aux rangs 37–48 après arrêt, maintien actif sur 0,93 %
des décisions partielles et 5,49 % des copies. Les fenêtres du
détecteur peuvent renouveler une alerte après l'arrêt. Le maintien
borne la durée depuis la dernière alerte, pas depuis la rupture.
Le bras réversible permet aussi de remplacer le triplet. Effets
de remplacement et d'expiration non isolés face au définitif.
Pas de média réel. Suite : isoler le poids entre deux alertes,
à calendrier de remplacement et expiration inchangé.


### E14r — atténuation progressive, 29 décembre 2026

[Protocole](RESEARCH.md) 900968de099dabc117b1059454948e92799e6f31 · [mesures par graine](../reports/e14r_local_summary.json).
Python 3.12.16, NumPy 2.3.5, 12,566 s CPU hors imports, pic RSS
115 012 Kio. Quatre coefficients ridge et trois seuils. Rejeu exact
par graine et 34 tests locaux E14h–r. Reproduction :
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python nova_decay14.py`.

Réduction relative de MSE (%) face au même ridge sans correction,
moyenne sur trois AR puis cinq graines ± écart type entre graines
pour l'atténuation. Négatif = surcroît d'erreur. Comparaisons
appariées sur les nouvelles graines, distinctes de celles d'E14q.

| Régime et rang | Instantané | Maintien six | Atténuation |
|---|---:|---:|---:|
| Indépendant, 79 décisions | −0,03 | −0,07 | −0,04 ± 0,01 |
| Partiel arrêté, 25–36 | −2,80 | −8,25 | −3,76 ± 0,29 |
| Partiel arrêté, 37–48 | −0,03 | −0,25 | −0,08 ± 0,04 |
| Partiel arrêté, 25–48 | −1,41 | −4,24 | −1,88 ± 0,16 |
| Partiel continu, 25–48 | 9,63 | 11,00 | 10,84 ± 0,61 |
| Copies arrêtées, 25–36 | −6,44 | −11,75 | −7,53 ± 0,73 |
| Copies arrêtées, 37–48 | −0,05 | −1,31 | −0,25 ± 0,08 |
| Copies arrêtées, 25–48 | −3,16 | −6,44 | −3,77 ± 0,42 |
| Copies continues, 25–48 | 20,65 | 20,65 | 20,65 ± 0,21 |

Critères atteints 5/5. Après arrêt, gain supplémentaire face au
maintien six de 2,20 à 2,54 points en partiel et de 2,62 à 2,74
points en copies selon la graine. Perte de 0,08 à 0,27 point en
partiel continu. Le bras instantané récupère plus vite mais protège
moins en partiel continu. L'atténuation ne détecte pas elle-même
la fin de la dépendance. Chaque nouvelle alerte restaure la force
maximale. Une seule durée de perturbation et un seul triplet par
flux. Aucun apprentissage continu des paramètres, aucune intégration
au modèle multimodal. E14s proposé : changer de triplet à mi-flux,
avec un ou deux membres communs aux groupes, mesurer le délai
de réattribution, les pénalités sur les capteurs redevenus fiables
et la MSE. Conserver les témoins instantané, maintien et atténuation.


### E14s — transfert de dépendance, 30 décembre 2026

[Protocole préalable](https://github.com/floiaassistant-design/JEPA-NOVA/blob/749685db7ad3d4efc8c3db0003b28c4dcc45cd36/docs/E14s.md) repris dans RESEARCH.md · [mesures](../reports/e14s_local_summary.json).
Python 3.12.16, NumPy 2.3.5, 14,625 s CPU hors imports, pic RSS
115 068 Kio, quatre coefficients ridge et trois seuils.
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python nova_switch14.py`.
Premier lancement interrompu (masque sur la pénalité scalaire du témoin,
corrigée à zéro). Deux exécutions complètes identiques par graine.
33 tests locaux sur les dix modules E14 importés ou modifiés.

Réduction de MSE (%) face au ridge sur 24 décisions, moyennes sur
AR puis graines ± écart type échantillon. Dernières colonnes en %
des flux ayant eu au moins une alerte exacte aux rangs indiqués.

| Partage et membres communs | Instantané | Six | Atténué | ≤12 | ≤24 |
|---|---:|---:|---:|---:|---:|
| Partiel 1 | 2,10 | −2,05 | 0,74 ± 0,55 | 45,20 | 90,43 |
| Partiel 2 | 4,71 | 5,11 | 5,56 ± 0,27 | 49,74 | 91,41 |
| Copies 1 | 6,39 | 3,27 | 4,66 ± 0,50 | 100 | 100 |
| Copies 2 | 15,36 | 15,42 | 15,42 ± 0,82 | 100 | 100 |

Rang moyen plafonné à 25 dans le même ordre : 14,83 / 13,98 /
8,92 / 8,05. Pénalité brute moyenne des sortants, six vers atténué
(%) : 16,26 → 11,90 / 18,32 → 14,33 / 21,88 → 20,00 /
19,55 → 19,34. Ne mesure pas le poids après normalisation.
Négatifs sur 79 décisions : gain atténué −0,053 %.

Seuil atteint 4/5. Graine 83923, partiel 1 : gain −0,049 %.
Avec un seul membre commun, gains atténués aux rangs 1–12 puis
13–24 de −5,94 puis +7,43 % (partiel), −8,84 puis +18,10 %
(copies). L'instantané fait mieux sur 24 décisions dans ces deux
cas. Le retard est partagé par les bras, sa contribution causale
reste à isoler. Pas de sélection de bras sur ces données.
Simulation uniquement, une seule transition, mémoire AR conservée,
aucune validation de bout en bout de JEPA.

E14t : isoler le retard du détecteur de la mémoire de correction. Comparer à une attribution parfaite dès la bascule et à une remise à zéro à la date vraie, témoins diagnostiques inaccessibles en production. Mesurer aussi la stabilité après la première alerte sur de nouvelles graines.


### E14t — diagnostic du transfert, 30 décembre 2026

[Protocole](https://github.com/floiaassistant-design/JEPA-NOVA/blob/8599c7ff36f8442fcafc6fc944a5d4acc227943a/docs/E14t.md) · [rapport](../reports/e14t_local_summary.json).
Python 3.12.16, NumPy 2.3.5, 19,789 s CPU hors imports, pic RSS
116 192 Kio. Quatre coefficients ridge, trois seuils. Reproduction :
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python nova_attribution14.py`.

Échec 3/5 (partiel 1, graines 84932 et 84934). Décomposition
appariée du gain relatif au ridge aux rangs 1–12 en points,
moyenne sur AR puis graines ± écart type échantillon.

| Partage et membres communs | Vider B−A | Suspendre C−B | Combler attente D−C | Ensuite E−D |
|---|---:|---:|---:|---:|
| Partiel 1 | 0,56 ± 0,06 | 6,62 ± 0,52 | 3,06 ± 1,06 | −0,01 |
| Copies 1 | 0,00 ± 0,00 | 13,76 ± 0,30 | 4,78 ± 0,57 | 0,00 |
| Partiel 2 | −0,17 ± 0,05 | −0,39 ± 0,50 | 8,35 ± 0,58 | 0,00 |
| Copies 2 | 0,00 ± 0,00 | −2,98 ± 0,33 | 9,05 ± 0,32 | 0,00 |

Première alerte exacte au plus tard au rang 19 en partiel :
6 419 et 6 524 sur 7 680 avec un et deux membres communs,
dont 11 et 20 avec alerte concurrente aux cinq pas suivants.
Copies : 7 680/7 680 dans chaque cas, zéro et trois concurrences.
La stabilité sur cinq pas est mécanique sans concurrence (maintien
six), elle ne prouve pas une détection répétée. En partiel 1,
l'avantage moyen de D−C sur |B−A| ne garantit pas la marge par
graine. Les plus grands écarts à un membre viennent de C−B :
après remise à zéro, les alertes inexactes et leur prolongation
restent coûteuses. À deux membres, elles peuvent rester utiles.
B–E utilisent la vérité simulée, aucune politique déployable déduite.

### E14u — contrôle court, 30 décembre 2026

[Protocole](https://github.com/floiaassistant-design/JEPA-NOVA/blob/640cab9e3e595e152519f7a3f21cecf3e305ec65/docs/E14u.md) · [rapport](../reports/e14u_local_summary.json).
Même environnement et paramètres appris, seuil fixe supplémentaire
0,8. CPU 18,528 s hors imports, pic RSS 115 104 Kio.
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python nova_veto14.py`.
38 tests locaux. Résultats par graine reproduits pour les deux essais.

Gain de MSE (%) face au ridge sur les nouvelles graines.
Écart apparié face à l'atténuation ± écart type entre graines.
Suspensions parmi les décisions actives, effectifs regroupés.

| Cas et rangs | Instantané | Atténué | Contrôle court | Écart | Suspensions |
|---|---:|---:|---:|---:|---:|
| Partiel 1, 1–12 | −2,72 | −6,32 | −1,49 | +4,83 ± 0,58 | 66,02 % |
| Copies 1, 1–12 | −5,31 | −8,85 | 2,73 | +11,57 ± 0,60 | 53,91 % |
| Partiel 1, 1–24 | 2,42 | 1,10 | 3,29 | +2,19 ± 0,28 | 31,61 % |
| Copies 1, 1–24 | 6,19 | 4,43 | 10,19 | +5,76 ± 0,30 | 26,93 % |
| Partiel 2, 1–24 | 4,97 | 5,80 | 5,40 | −0,40 ± 0,10 | 23,93 % |
| Copies 2, 1–24 | 14,77 | 14,81 | 14,35 | −0,46 ± 0,22 | 13,65 % |

Critères atteints 5/5. Sur négatifs, gain moyen −0,032 %.
La suspension agit uniquement sur la décision présente. Le surcoût
initial persiste en partiel 1. À deux membres, perte mesurable.
Un seul transfert simulé, pas de validation multimodale.
E14v : tester sans réajuster E14u sur dépendance persistante, arrêt et durées variables. Vérifier si le coût en régime stable justifie ce contrôle avant intégration.


### E14v — durée et arrêt, 30 décembre 2026

[Protocole préalable](https://github.com/floiaassistant-design/JEPA-NOVA/blob/ae3f7fde90d5773222cbb4eb3ddaccbedcfb302c/docs/E14v.md) · [mesures par graine](../reports/e14v_local_summary.json).
Python 3.12.16, NumPy 2.3.5. Quatre coefficients ridge, trois
seuils calibrés et seuil court 0,8 inchangé. CPU hors imports
17,233 s, pic RSS 115 072 Kio. Rejeu identique par graine,
41 tests locaux. Reproduction :
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python nova_duration14.py`.

Réduction de MSE (%) face au ridge sur douze décisions après arrêt
ou aux mêmes dates en persistant. Moyennes uniformes sur trois AR,
trois durées et cinq graines. Écart contrôle moins atténuation en
points ± écart type échantillon entre graines.

| Régime | Instantané | Atténuation | Contrôle court | Écart |
|---|---:|---:|---:|---:|
| Partiel arrêté | −2,50 | −3,56 | −2,20 | +1,36 ± 0,23 |
| Copies arrêtées | −6,47 | −7,58 | −3,97 | +3,61 ± 0,34 |
| Partiel persistant | 8,91 | 10,03 | 9,48 | −0,55 ± 0,07 |
| Copies persistantes | 20,03 | 20,03 | 20,03 | ≈0,00 |

Écarts par durée (12 / 24 / 36), dans le même ordre :
+1,13 / +1,68 / +1,28, puis +4,10 / +3,66 / +3,07,
puis −0,46 / −0,55 / −0,64 et enfin moins de 0,001 point
en valeur absolue. Sur négatifs, gain moyen du contrôle −0,037 %.
Critères atteints 5/5. Après arrêt le contrôle réduit le dommage
mais reste moins bon que le ridge seul. En partiel persistant,
la suspension coûte de la précision. Ni temps exact de retour
à la normale ni bénéfice en tâche multimodale mesurés. Conserver
les deux variantes pour la comparaison suivante.

E15a proposé : clore les réglages E14 et tester une première intégration du contrôle dans une prédiction latente sur scènes synthétiques. Encoder des images de mouvement avec un petit encodeur appris puis gelé, fournir cinq estimations de déplacement bruitées et comparer ridge, atténuation et contrôle à encodeur et prédicteur identiques. Mesurer aussi erreur physique et dispersion latente, inclure une référence sans action, réserver des scènes et graines inédites. Ne pas assimiler cinq capteurs simulés à cinq modalités.


### E15a — premier couplage visuel des corrections E14, 30 décembre 2026

[Protocole préalable](https://github.com/floiaassistant-design/JEPA-NOVA/blob/2c965cfe4279a17f834aa742cbc4fb4dc71f1d5a/docs/E15a.md) · [mesures par graine](../reports/e15a_local_summary.json).
Python 3.12.16, NumPy 2.3.5. Reproduction :
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python nova_latent15.py`.
CPU hors imports 10,819 s, pic RSS 156 668 Kio. Premier lancement
interrompu avant mesure par incompatibilité des dimensions scène et
temps. Aplatissement commun vérifié par test. Deux exécutions complètes
identiques par graine et 45 tests locaux. 2 740 coefficients stockés
pour la chaîne principale (moyenne 144, base PCA 1 728, mouvement 4,
prédicteur 864), trois seuils calibrés et un seuil fixe. Témoin sans
action séparé de 144 coefficients. Flux 150 et 151 pour apprentissage
visuel et transitions, 152 avec indice de flux pour les positions test.
Les positions et vitesses vraies sont appariées entre persistance et
transfert. Aucune optimisation sur les résultats.

Gains relatifs de MSE (%) face au même prédicteur alimenté par
le ridge sans correction, moyennes sur trois AR puis cinq graines.
Écart type échantillon entre graines pour le contrôle court E14u.
La dernière colonne concerne le déplacement et non le latent.

| Régime simulé | Latent E14r | Latent E14u | Déplacement E14u |
|---|---:|---:|---:|
| Indépendant | −0,05 | −0,05 ± 0,03 | −0,06 |
| Partiel persistant | 10,08 | 9,50 ± 1,25 | 10,16 |
| Copies persistantes | 20,13 | 20,13 ± 0,57 | 21,31 |
| Partiel transféré | 0,08 | 2,10 ± 0,92 | 2,35 |
| Copies transférées | 3,85 | 9,41 ± 0,62 | 9,96 |

Critères atteints 5/5. Selon le régime, réduction latente moyenne
de 65,86 à 80,05 % face au prédicteur privé de déplacement, et
de 96,35 à 97,88 % face à la permutation des images courantes.
Rangs effectifs minimaux cible 9,68 et prédiction 9,54 sur 12,
ratio de variance minimal 95,62 %. Aucune preuve de supériorité
universelle du contrôle court : l'atténuation seule conserve un
avantage en partiel persistant et le ridge seul sur négatifs.

La tache unique est rendue à partir de positions simulées.
La prédiction reçoit à t cinq mesures bruitées du déplacement
t → t+1. C'est une transition conditionnelle, pas une anticipation
à partir du seul passé. L'encodeur PCA apprend la variance visuelle,
sans entraînement conjoint avec le prédicteur. Pas de vidéo réelle,
de reconstruction de pixels ni de validation générale multimodale.

E15b : passer à une prévision strictement temporelle. À l’instant t, n’utiliser que les images jusqu’à t et les mesures de déplacements terminés. Introduire une inertie et des changements de direction, comparer persistance, vitesse constante, vision seule et fusion à horizon identique, avec contrôle sans inertie. Vérifier l’absence de fuite en remplaçant le futur. Réserver les vidéos réelles à un test indépendant avec provenance et licences vérifiées.


### E15b — anticipation à un pas, 30 décembre 2026

[Protocole préalable](https://github.com/floiaassistant-design/JEPA-NOVA/blob/a3092c06646ee7a38a74ef125955438ac904e4ad/docs/E15b.md) · [rapport](../reports/e15b_local_summary.json).
Python 3.12.16, NumPy 2.3.5, 13,258 s CPU hors imports, pic RSS
157 124 Kio. Reproduction avec OPENBLAS_NUM_THREADS=1 et
OMP_NUM_THREADS=1 : `python nova_past15.py`. Le code réutilise
fit E15a pour sa PCA seulement, ses prédicteurs sont jetés.
Chaîne fusion : 144+1728 coefficients PCA, 8 pour le mouvement,
864 pour la prévision, trois seuils calibrés et un fixe.
Flux 160/161 d'apprentissage et 162/163 (avec indice de cellule)
pour dynamique et bruit visuel test. Images aux positions après
les pas t−1 et t, historique des capteurs jusqu'à t inclus.
Cible après t+1. Remplacer mesures et positions futures laisse les
sorties passées inchangées. Le début de perturbation sert à choisir
les rangs évalués. Aucun accès aux étiquettes de virage.

Critères atteints 5/5. Gain de MSE latente de la fusion corrigée,
moyenne des rapports par cellule puis graines ± écart type échantillon
entre graines. Un gain positif indique une réduction d'erreur.

| Référence avec inertie | Gain (%) |
|---|---:|
| Vision apprise | 16,38 ± 0,27 |
| Vitesse constante avec prédicteur commun | 59,20 ± 0,53 |
| Translation directe à vitesse constante | 58,70 ± 0,23 |
| Fusion sans correction | 0,91 ± 0,09 |
| Mouvement des capteurs sans correction | 0,34 ± 0,19 |

Gain physique face à la vision 35,89 ± 0,49 %. Rang prédit minimal
9,00 sur 12. MSE latente moyenne fusion 0,07080, dont 0,11152 sur
virages et 0,06634 hors virages. Sur virages, rester à la position
estimée fait mieux (0,08951). Sans inertie, erreur physique 58,31 %
plus haute que le déplacement nul. Le modèle appris avec inertie
extrapole même quand c'est inutile. La vitesse visuelle constante
est sensible au bruit. Tous les bras appris utilisent l'image
courante pour le latent, même quand les capteurs seuls fournissent
le mouvement. La comparaison à ces derniers confondait deux effets.

### E15c — ablation du mouvement visuel, 30 décembre 2026

[Protocole fixé après E15b](https://github.com/floiaassistant-design/JEPA-NOVA/blob/cd3b91e472b5f17dcd6e22bfca65bf2df6b7daf9/docs/E15c.md) · [rapport](../reports/e15c_local_summary.json).
Même environnement, `python nova_past15.py --ablation` avec les
mêmes variables. 10,900 s CPU hors imports, pic RSS 158 700 Kio.
Deux régressions latentes témoins supplémentaires de 864 coefficients
chacune. 49 tests locaux et rejeux identiques par graine pour b et c.

Échec 0/5, toujours sur le gain latent. À correction égale, fusion
face aux capteurs avec prédicteur dédié : gain physique +3,53 ± 0,17 %
mais gain latent −0,76 ± 0,12 %. Avec prédicteur commun, gain latent
−0,86 ± 0,11 %. Face à la vision avec prédicteur dédié, gain latent
+14,56 ± 0,34 %. Ajouter la vitesse visuelle ne se justifie donc
pas ici pour la seule prévision latente. Résultats synthétiques,
une tache périodique, pas de média réel ni de généralisation établie.
Hypothèse non vérifiée : la même image bruitée fournit la position
et une partie de la vitesse, ce qui pourrait amplifier l'erreur.

E15d proposé : isoler le bruit de position partagé. Comparer à bruit marginal égal une vue commune et deux vues bruitées indépendamment de la même scène pour le calcul du mouvement et du latent courant. Témoin diagnostique uniquement. Mesurer covariance des erreurs et effet sur la prévision sur graines inédites. Conserver les capteurs corrigés comme référence latente. Aucune sélection sur les graines E15b/c.


### E15d — bruit partagé, 30 décembre 2026

[Protocole](https://github.com/floiaassistant-design/JEPA-NOVA/blob/f06c08564894d2da3770df645cee5ff4f3a14907/docs/E15d.md) · [rapport](../reports/e15d_local_summary.json).
Python 3.12.16 et NumPy 2.3.5 pour E15d–f. Rejouer chaque script
avec OPENBLAS_NUM_THREADS=1 et OMP_NUM_THREADS=1. Temps CPU hors
imports, pic RSS du processus. Chaque essai reprend les neuf cellules
avec inertie E15c (96 flux, 24 prévisions), sans réutiliser les graines.
Gains relatifs moyens par cellule puis par graine ± écart type
échantillon sur cinq graines. Répétitions locales exactes par graine,
y compris E15d après extraction des paires d'entraînement. 55 tests
locaux. Les coûts incluent entraînement, témoins et évaluation.

`python nova_shared15.py` : 7,575 s, 156 848 Kio, poids E15c gelés.
5/5. Croiser les vues réduit la MSE latente de 1,77 ± 0,09 %,
à MSE physique strictement identique (0,46998). Covariance moyenne
0,05663 en partagé et 0,00093 en croisé. Face au témoin à mouvement
issu des capteurs corrigés, perte de 0,68 % en partagé et gain de
1,10 % en croisé. Cela montre un effet du couplage des bruits dans
ce simulateur. La covariance seule n'est pas une preuve de médiation.
Deux observations indépendantes de la même scène sont un diagnostic.

### E15e — dissocier vitesse et translation, 30 décembre 2026

[Protocole](https://github.com/floiaassistant-design/JEPA-NOVA/blob/ba968abaf0db7d66987076968b84b46c47742284/docs/E15e.md) · [rapport](../reports/e15e_local_summary.json).
`python nova_dual15.py` : 10,804 s, 156 672 Kio. Une vue, huit
coefficients supplémentaires pour la translation et remplacement
du prédicteur latent à taille constante. Échec 0/5. MSE de translation
réduite de 20,73 ± 0,36 % à vitesse physique inchangée, mais MSE
latente accrue de 4,70 ± 0,33 % face à la fusion et 5,52 ± 0,31 %
face aux capteurs. Ne pas retenir cette cible intermédiaire.

### E15f — prédiction directe, 30 décembre 2026

[Protocole](https://github.com/floiaassistant-design/JEPA-NOVA/blob/0d93517b9dd6fc27d138f894f2a1f3bb2398db30/docs/E15f.md) · [rapport](../reports/e15f_local_summary.json).
`python nova_direct15.py` : 9,443 s, 154 276 Kio. Une vue. 5/5.
Régression directe des 12 composantes sur 180 entrées, soit 2160
coefficients contre 864 (+1296, ×2,5 pour cette couche seulement).
La branche physique reste disponible séparément et n'intervient
pas dans le calcul de la sortie latente directe.

| Référence | MSE latente | Gain d'E15f (%) |
|---|---:|---:|
| Fusion compacte | 0,07069 | 2,36 ± 0,20 |
| Capteurs corrigés, prédicteur dédié | 0,07017 | 1,63 ± 0,16 |
| Même taille, vitesse visuelle remplacée par bruit | 0,07121 | 3,06 ± 0,11 |
| Direct | 0,06903 | — |

Tous les prédicteurs utilisent le latent visuel courant. Le témoin
aléatoire contrôle la taille, sans reproduire la structure temporelle
de la vitesse visuelle. Un seul objet synthétique et niveau de bruit,
capteurs simulés, aucune vidéo réelle. Les durées des trois essais
ne comparent pas les latences d'inférence des variantes.

E15g proposé : geler E15f et tester le transfert sans réentraînement à plusieurs niveaux de bruit visuel et lors des virages. Comparer les erreurs et le temps de prédiction apparié face aux capteurs dédiés et à la fusion compacte. Ne pas adopter le modèle plus lourd avant cette comparaison.


### E15g — transfert visuel et coût, 30 décembre 2026

[Protocole](https://github.com/floiaassistant-design/JEPA-NOVA/blob/f2fd47656d070e88438ed4a1b715581a0ca84203/docs/E15g.md) · [rapport](../reports/e15g_local_summary.json).
Python 3.12.16 et NumPy 2.3.5 pour E15g/h. Rejouer chaque script
avec OPENBLAS_NUM_THREADS=1 et OMP_NUM_THREADS=1. Les cinq jeux
de poids sont reconstitués par les graines d'apprentissage E15f
puis gelés. À chaque niveau de bruit, neuf cellules de 96 flux
et 24 pas. Gains relatifs moyens par cellule puis par graine ±
écart type échantillon entre graines. Aucun média réel.
Les 60 tests locaux passent. Les MSE et rangs par cellule sont
identiques au rejeu, les chronométrages varient.

`python nova_transfer15.py` : 10,991 s CPU hors imports, pic RSS
154 524 Kio. Échec 0/5. Gain latent du direct, positif si meilleur.

| σ | Face aux capteurs | Face à la fusion | Virages face aux capteurs |
|---|---:|---:|---:|
| 0,10 | −1,86 ± 0,19 % | −3,86 ± 0,19 % | −0,26 % |
| 0,25 | +1,57 ± 0,09 % | +2,26 ± 0,12 % | +1,03 % |
| 0,50 | −11,58 ± 0,79 % | −8,40 ± 0,83 % | −9,46 % |

Rang effectif direct minimal 8,54. La couche de 2 160 coefficients
contre 864 conserve son avantage à bruit nominal uniquement parmi
ces trois niveaux. CPU médian par lot de 96 en µs : capteurs 35,51,
fusion 37,47, direct 86,09. Médiane des rapports appariés direct
sur capteurs 2,42 (rejeux 3,36 puis 2,61 après refactorisation).
Toutes les variantes utilisent l'image courante. La référence
capteurs écarte seulement la vitesse extraite des images.

### E15h — choix entre prédicteurs compacts, 30 décembre 2026

[Protocole après E15g](https://github.com/floiaassistant-design/JEPA-NOVA/blob/1e273ffdcf019e9d9c71565b8f75aad218fa6fa5/docs/E15h.md) · [rapport](../reports/e15h_local_summary.json).
`python nova_choice15.py` : 15,871 s CPU hors imports, pic RSS
154 452 Kio. Deux couches de 864 coefficients conservées, projections
de mouvement 4 et 8, seuil heuristique unique 0,20 sans ajustement.
Le choix porte sur une paire d'images passées par prévision.

| σ | Part de fusion | Gain face aux capteurs | Gain face à la fusion |
|---|---:|---:|---:|
| 0,07 | 100 % | +2,36 % | 0 % |
| 0,15 | 98,48 % | +1,01 % | −0,02 % |
| 0,22 | 22,96 % | −0,05 % | +0,18 % |
| 0,32 | 0,09 % | ≈0 % | +1,63 % |
| 0,45 | 0 % | 0 % | +2,67 % |

Échec 0/5 sur le seul critère de coût. Gain moyen +0,66 ± 0,04 %
face aux capteurs, +0,89 ± 0,07 % face à la fusion. CPU médian
par lot en µs : capteurs 37,98, fusion 44,75, choix 293,78.
Rapport médian apparié 7,51 (rejeu 7,03), plafond 2. Calcul sur
entrées préparées, estimation et sélection incluses, hors encodage,
préparation des paires et correction commune. Ces rapports concernent
l'implémentation NumPy et le lot choisi, pas le système complet ni
l'énergie consommée. Bruit constant par flux, objet unique simulé.

E15i proposé : amortir l'estimation du bruit sur plusieurs pas par flux, avec un état causal et sans médiane par image. Tester des changements de bruit en cours de séquence sur de nouvelles graines. Chronométrer aussi la chaîne complète et mesurer le retard de bascule. Conserver le prédicteur compact à mouvement issu des capteurs comme référence, ne pas promouvoir E15f ou E15h.


### E15i — mémoire de qualité, 30 décembre 2026

[Protocole](https://github.com/floiaassistant-design/JEPA-NOVA/blob/61412af0f4e183ce097493bbbbbd7c4b813028a7/docs/E15i.md) · [rapport](../reports/e15i_local_summary.json) · [rejeu](../reports/e15i_timing_replay.json).
E15i et j : Python 3.12.16 et NumPy 2.3.5, OPENBLAS_NUM_THREADS=1
et OMP_NUM_THREADS=1. Les cinq jeux de poids des bras compacts
sont reconstitués par graine, sans adaptation aux nouveaux flux.
Deux prédicteurs de 864 coefficients et projections de mouvement
de 4 et 8 coefficients, un état scalaire supplémentaire par flux.
Moyennes uniformes des gains par cellule puis par graine ± écart
type échantillon. Les rejoués conservent temps et critères, les
métriques par cellule sont identiques aux premières exécutions.
65 tests locaux. La décision utilise le passé et le présent.
Test de remplacement du futur sur images et mesures. Simulations
uniquement. Le temps CPU en lot n'est pas une latence en ligne.

`python nova_memory15.py` : 17,347 s CPU hors imports, pic RSS
157 192 Kio. Première exécution 2/5, seconde 4/5. Seul le critère
de temps complet varie. Ne pas conclure à un succès stable.
Gain latent de la mémoire face aux capteurs +0,403 ± 0,023 %,
face à la fusion +1,751 ± 0,093 %, face à E15h +0,023 ± 0,009 %,
face au calcul instantané −0,009 ± 0,005 %. Choix conforme au seuil
simulé 97,38 % avec mémoire contre 100 % à l'arrondi sans mémoire.
Délai moyen de premier choix conforme après retour au clair 1,25
décision et après dégradation 0,006 décision. La mesure simplifiée
suffit sur ces niveaux bien séparés.

Médianes des rapports par graine : sélection et prédiction 3,75 fois
plus rapides que E15h (3,99 au rejeu), chaîne complète 1,48 fois
plus rapide (1,37 au rejeu). Coût complet face aux capteurs ×1,25
puis ×1,10 pour un plafond de 1,20. Les bras partent de pixels
et capteurs simulés, sans rendu ni calibration. Le bras capteurs
utilise l'image courante sans calculer sa vitesse visuelle.

### E15j — près du seuil, 30 décembre 2026

[Protocole après E15i](https://github.com/floiaassistant-design/JEPA-NOVA/blob/3a0060ab17f1a21bc69861205c127c3f46512c01/docs/E15j.md) · [rapport](../reports/e15j_local_summary.json) · [rejeu](../reports/e15j_timing_replay.json).
`python nova_memory15.py --near` : 16,820 s CPU hors imports,
pic RSS 158 348 Kio. Échec 0/5 aux deux passages. Tous échouent
sur le gain face à l'instantané, certains aussi sur le temps.
Gain latent moyen +0,033 ± 0,013 % face à l'instantané (seuil
+0,1 %), +0,272 ± 0,051 % face aux capteurs et +0,185 ± 0,025 %
face à la fusion. Virages : +0,012 ± 0,017 % face à l'instantané.

| Sélection | Accord au seuil | Délai clair | Délai dégradé |
|---|---:|---:|---:|
| Médiane E15h | 84,67 % | 0,62 | 0,70 |
| Instantanée | 87,80 % | 0,11 | 0,16 |
| Mémoire | 94,84 % | 0,72 | 0,61 |

Les délais sont en décisions jusqu'au premier choix conforme.
Le score stable des fichiers est le délai jusqu'au début d'une
série de trois choix conformes, plafonné à 16 si absente.
Coût complet médian apparié face aux capteurs ×1,12 puis ×1,11,
face à l'instantané ×1,04 puis ×1,04. L'accord avec le seuil
de bruit n'est pas l'optimalité pour l'erreur future. Conserver
le bras capteurs compact, sans activer la mémoire.

E16a proposé : préparer un banc de prévision visuelle sur des vidéos réelles indépendantes, avec provenance, licence et séparation par source vérifiées. Mesurer d'abord persistance et vitesse visuelle constante. Les cinq capteurs simulés ne sont pas disponibles sur une vidéo ordinaire. Ne pas les reconstruire à partir du futur ni présenter un changement de tâche comme une validation E15. Suspendre les réglages de sélection E15 sur la tache unique.


### E16a — deux références sur vidéos réelles, 30 décembre 2026

[Protocole préalable et sources MDN](E16a.md) (commit bfa51a417bae306ad2aeb7b035925072ad120a90)
· [mesures](../reports/e16a_local_summary.json). Télécharger les
deux fichiers originaux via les liens du protocole dans un même
dossier, conserver leur nom, puis exécuter
`python nova_video16.py DOSSIER` (option `--development` pour
la fleur seule). Les SHA-256 sont vérifiés dans le script.
Python 3.12.16, NumPy 2.3.5, FFmpeg 7.1.6-0+deb13u1. Aucun
paramètre appris. CPU Python 0,950 s hors décodage, pic RSS
Python 28 776 Kio hors processus FFmpeg. 69 tests locaux dont
quatre spécifiques. Deux exécutions complètes aux métriques
identiques. Aucun ajustement entre développement et test.

Gains de MSE face à la persistance, négatif si dégradation.
La dernière colonne donne la proportion de triplets où le mouvement
local bat strictement la persistance.

| Clip | Horizon | Triplets | Global | Local | Victoires |
|---|---:|---:|---:|---:|---:|
| Fleur, développement | 1 | 148 | 0 % | −0,03 % | 0 % |
| Fleur, développement | 3 | 144 | 0 % | −8,70 % | 0 % |
| Lapin, test | 1 | 232 | −28,96 % | −25,60 % | 24,14 % |
| Lapin, test | 3 | 228 | +15,34 % | +19,92 % | 62,28 % |

Échec du critère conjoint sur le lapin (30 images/s). À 100 ms,
MSE locale 0,003757 contre 0,004691, gains par tiers +7,88 %,
+24,21 % et +24,80 %. À 33 ms, 0,001374 contre 0,001094,
perte sur les trois tiers. L'arrondi au pixel entier à faible
résolution est une hypothèse explicative non isolée. Les triplets
se chevauchent. Un seul clip réservé, deux scènes courtes, centre
seul, aucune généralisation établie. Ces méthodes déterministes
ne valident ni le modèle latent E15 ni une combinaison audiovisuelle.

E16b proposé : tester l'hypothèse de quantification du mouvement à court horizon par une estimation sous-pixel et interpolation bilinéaire. Préenregistrer une comparaison à la persistance et aux deux témoins E16a sur de nouvelles sources réelles autorisées. Les deux clips E16a deviennent des données de développement. Ne pas ajuster sur un futur test.


### E16b — demi-pixels sur deux nouvelles vidéos, 30 décembre 2026

[Protocole et sources](E16b.md) (commit 0873e0849b3d77ba9f8ba898334d284dc14f1054)
· [mesures](../reports/e16b_local_summary.json) · [anciens clips](../reports/e16b_development.json).
Placer les deux MP4 sous les noms indiqués puis lancer
`python nova_half16.py DOSSIER`. Python 3.12.16, NumPy 2.3.5,
FFmpeg 7.1.6-0+deb13u1. Empreintes contrôlées. CPU Python
6,145 s hors décodage, pic RSS Python 44 428 Kio. Aucun paramètre
appris, calcul déterministe. 72 tests locaux. Rejeu exact des
métriques E16a puis deux évaluations E16b identiques.

Réduction relative de MSE (%) face à la persistance pour les trois
premières méthodes. Dernière colonne face au local entier seul.

| Clip et pas | Triplets | Global | Entier | Demi-pixel | Gain sur entier |
|---|---:|---:|---:|---:|---:|
| Insecte 1 | 201 | 0,00 | −3,67 | −5,31 | −1,58 |
| Insecte 3 | 197 | 0,00 | −18,86 | −15,28 | +3,01 |
| Fond vert 1 | 1463 | +68,03 | +69,68 | +78,69 | +29,72 |
| Fond vert 3 | 1459 | +45,00 | +43,58 | +48,97 | +9,55 |

Échec du critère conjoint sur l'insecte à un pas. Les signes face
à la persistance se retrouvent dans les trois tiers de chaque clip.
Ne pas agréger les triplets chevauchants comme des essais indépendants.
Un pas dure environ 33 ms pour l'insecte et 17 ms sur fond vert.
Contenu et cadence diffèrent, le mécanisme de l'écart reste ouvert.
Pas de validation de l'architecture apprise E15.

Après le test, relecture descriptive des anciens clips par
`evaluate(frames, h, refine=refine)` avec decode de nova_video16.
Sur le lapin le gain face à la persistance devient +7,02 % à un
pas et +34,89 % à trois, contre −25,60 % et +19,92 % en entier.
Sur la fleur +1,99 % et −7,12 %. Ce retour sur des clips connus
ne constitue pas une confirmation indépendante.

E16c proposé : tester si une vérification sur un pas passé permet de choisir entre persistance et demi-pixel sans accéder au futur. Mesurer le retard et le coût, comparer aux témoins fixes et contrôler la cadence. Utiliser les quatre clips connus en développement uniquement et réserver de nouvelles sources avant toute conclusion de transfert.


### E16c — sélection sur erreur passée, 30 décembre 2026

[Protocole préalable](E16c.md) (commit dc934d1fe2782728ba26d0f88f5942cbc6bbc1ee)
· [mesures](../reports/e16c_local_summary.json). Placer les cinq
clips locaux d'E16a/b/c dans un dossier et lancer
`python nova_feedback16.py DOSSIER` (option `--development` pour
exclure friday). Python 3.12.16, NumPy 2.3.5, FFmpeg 7.1.6-0+deb13u1.
CPU Python hors décodage 8,208 s, dont 0,216 s pour comparer les
erreurs des blocs et choisir la sortie. Pic RSS Python 43 412 Kio.
Aucun paramètre appris. 76 tests locaux dont remplacement du futur.
Deux exécutions complètes identiques hors chronométrage. La partie
développement reproduit aussi la première exécution sans friday.

Gains de MSE du choix local face aux références fixes et du mélange
égal face aux mêmes références, en %. Positif = réduction d'erreur.
Cadences proches de 30 Hz. Les fenêtres communes excluent les débuts
sans retour disponible. Les chiffres ne se comparent donc pas
directement aux scores précédents, notamment sur le fond vert décimé.

| Clip et pas | Choix / persistance | Choix / demi-pixel | Mélange / persistance | Mélange / demi-pixel |
|---|---:|---:|---:|---:|
| Fleur 1 | 1,18 | 0,00 | 2,12 | 0,95 |
| Fleur 3 | 0,08 | 3,31 | 1,69 | 4,87 |
| Lapin 1 | 4,30 | −2,96 | 24,11 | 18,36 |
| Lapin 3 | 28,42 | −10,29 | 39,40 | 6,63 |
| Insecte 1 | −4,86 | 0,44 | 4,64 | 9,46 |
| Insecte 3 | −8,99 | 5,02 | 6,54 | 18,56 |
| Fond vert 1 | 67,80 | −19,63 | 58,21 | −55,24 |
| Fond vert 3 | 1,89 | −4,80 | 21,11 | 15,73 |
| Friday 1 | −2,58 | 3,52 | 2,50 | 8,30 |
| Friday 3 | −2,05 | −3,12 | 14,13 | 13,24 |

Échec aux deux horizons sur Friday (182 et 176 prévisions). Retour
disponible après 33 ou 100 ms. Le choix local active le mouvement
sur 1,19 % et 12,03 % des blocs. Accord avec le meilleur bras
a posteriori sur les blocs sans égalité : 67,27 % et 49,13 %.
L'accord ne pondère pas l'amplitude des erreurs.

Constat exploratoire sur le témoin prévu : le mélange égal bat
simultanément les deux références fixes en MSE dans neuf des dix
couples clip-horizon, mais seulement six en erreur absolue moyenne.
Sur Friday, gain en erreur absolue face à la persistance −0,025 %
à un pas et +3,557 % à trois. Sur fond vert à un pas il augmente
la MSE de 55,24 % face au demi-pixel. Pas de conclusion générale :
quatre clips déjà étudiés, un seul réservé, horizons corrélés.
Pas de validation de l'architecture apprise E15.

E16d proposé : fixer le mélange égal comme témoin sur de nouvelles sources indépendantes avant toute optimisation. Mesurer aussi erreur absolue et préservation des contours pour distinguer lissage et prédiction utile. Garder les cinq clips E16a–c pour le développement. Ne pas adopter le choix binaire sur le dernier pas.


### E16d — contours et lissage, 30 décembre 2026

[Protocole et sources](E16d.md) (commit 27f3bb37e382b79ae7c705469bf9a9a85573f94c) · [mesures](../reports/e16d_local_summary.json).
`python nova_edges16.py DOSSIER` avec les quatre fichiers d'origine.
Python 3.12.16, NumPy 2.3.5, FFmpeg 7.1.6-0+deb13u1. Pour d et e,
aucun paramètre appris, CPU Python hors décodage, pic RSS Python
hors processus FFmpeg. Métriques identiques au rejeu. 81 tests locaux
après les deux essais. Le changement de calcul des déplacements en e
reproduit les métriques de d à l'identique.

Échec 2/4, seuil 3/4 dont bear. CPU 0,776 s, pic RSS 46 584 Kio.
Gains à une image du mélange face à la persistance en %, sauf TV
(variation totale de la prévision divisée par celle de la cible).

| Clip | Prévisions | MSE | MAE | MAE gradients | TV |
|---|---:|---:|---:|---:|---:|
| bear | 80 | 27,43 | 7,33 | 5,25 | 97,26 % |
| svc-L1T2 | 6 | 0 | 0 | 0 | 100,25 % |
| film_grain | 8 | −0,05 | −0,09 | 0,03 | 100,01 % |
| show_existing_frame | 8 | 22,41 | 12,47 | 7,13 | 95,11 % |

Sur bear, réduction de MAE des gradients de 50,26 % face au flou
spatial et de 4,68 % face au demi-pixel. Sur les seules arêtes
changeantes, gain de 11,46 % face à la persistance mais perte de
3,75 % face au demi-pixel. À trois pas, TV de 87,22 % sur bear
et 77,42 % sur show_existing_frame. Un lissage reste possible.
Les trois vecteurs AV1 sont très courts et les triplets se chevauchent.
Les gradients signés ne sont pas une mesure perceptuelle complète.

### E16e — direction, 30 décembre 2026

[Protocole après E16d](E16e.md) (commit cf734fee0a75ab15369f9208f2962ad52198d1e0) · [mesures](../reports/e16e_local_summary.json).
`python nova_direction16.py DOSSIER` sur les neuf fichiers des
protocoles a–d. CPU 8,656 s, pic RSS 173 392 Kio pour l'évaluation
en lot. Déplacements estimés uniquement sur les deux premières
images du triplet. Contrôle descriptif réussi sur 8/9 clips connus.
À un pas le mélange orienté bat les deux témoins directionnels
en MSE et MAE de gradients sur tous sauf svc-L1T2 (aucun bloc
déplacé, égalité). Gains de MAE des gradients à un pas en % :

| Clip | Face à l'inversion | Face au symétrique | Blocs déplacés |
|---|---:|---:|---:|
| Fleur | 0,75 | 0,21 | 5 |
| Lapin | 14,45 | 5,37 | 3015 |
| Insecte | 3,14 | 0,74 | 77 |
| Fond vert | 27,61 | 13,24 | 6784 |
| Friday | 3,56 | 1,21 | 237 |
| bear | 13,47 | 5,09 | 562 |
| svc-L1T2 | 0 | 0 | 0 |
| film_grain | 0,37 | 0,11 | 2 |
| show_existing_frame | 15,59 | 6,45 | 131 |

Le sens estimé aide sur ces clips. Le contrôle ne démontre ni
l'absence de flou ni la supériorité générale sur la persistance.
Deux succès reposent sur cinq et deux blocs déplacés. Aucun
nouvel échantillon indépendant en e, aucune validation JEPA E15.

E16f proposé : évaluer la prédiction de contours sur des séquences indépendantes plus longues avec mouvement varié, en fixant à l'avance une analyse par activité observée dans le passé. Comparer aux témoins orienté, symétrique, persistance et demi-pixel, conserver les scènes peu mobiles sans les écarter. Ne pas optimiser sur les neuf clips.


### E16f — activité et contours sur deux vidéos, 30 décembre 2026

[Protocole avant mesure et sources](E16f.md) (commit bd9e31caec81ada26b6878388eb39b9892529c33)
· [résultats par strate](../reports/e16f_local_summary.json).
`python nova_activity16.py DOSSIER`. Placer les deux fichiers
Chromium originaux dans le même dossier. Python 3.12.16, NumPy
2.3.5 et FFmpeg 7.1.6-0+deb13u1 pour E16f/g. Calculs déterministes
sans paramètres appris. CPU Python hors décodage 2,326 s, pic RSS
Python hors FFmpeg 67 384 Kio. Les deux expériences ont reproduit
les métriques à l'identique au rejeu. 85 tests locaux.

Échec 0/2. Gains relatifs du mélange orienté face à la persistance
en %, positifs si meilleurs. Contours = MAE des gradients signés.
TV = variation totale de la prévision rapportée à la cible.

| Scène | Hz | Pas | Triplets | Gain MSE | Gain contours | TV |
|---|---:|---:|---:|---:|---:|---:|
| Sphérique | 30 | 1 | 199 | 29,78 | −0,06 | 97,76 % |
| Sphérique | 30 | 3 | 195 | 33,90 | 5,91 | 96,04 % |
| Verrerie | 30 | 1 | 58 | −29,31 | −8,21 | 98,94 % |
| Verrerie | 30 | 3 | 54 | −10,56 | 2,56 | 97,16 % |
| Verrerie | 60 | 1 | 118 | −7,23 | −6,06 | 99,27 % |
| Verrerie | 60 | 3 | 114 | −22,89 | −5,26 | 98,53 % |

À 30 Hz et un pas, gain de contours face au symétrique +5,69 %
puis −2,08 %, face au demi-pixel +14,50 % puis +11,15 %.
Sur la vidéo sphérique seule la comparaison des contours à la
persistance échoue. Pour les groupes zéro/faible/fort définis
sur le passé, 83/43/73 décisions sphériques et 0/45/13 en verrerie.
En forte activité, gains MSE +37,25 % et −121,93 % respectivement.
La fraction de blocs déplacés ne suffit donc pas à prévoir le
signe du gain ici. Peu de décisions et fenêtres chevauchantes,
deux formats particuliers et un seul extrait par scène. Le test
ne mesure pas la qualité HDR perçue ni le modèle appris E15.

### E16g — contrôle de cadence, 30 décembre 2026

[Protocole après E16f](E16g.md) (commit 55ac604d63fd34a96f7ed5d1c3f56abe41797138)
· [résultats](../reports/e16g_local_summary.json).
`python nova_phase16.py DOSSIER`. CPU 0,602 s, pic RSS 49 340 Kio.
Diagnostic sur la même verrerie. À 33,3 ms, surcoût MSE du mélange
face à la persistance de 29,31 % sur les images paires et de 26,26 %
sur les impaires. Surcoût contours 8,21 % et 8,20 %. Aucune paire
adjacente strictement identique après réduction. En natif à deux
pas, surcoût MSE 27,79 %, contours 8,20 %. Les 116 décisions sont
exactement la réunion des deux lots de 58, vérification pondérée
pour toutes les méthodes à 1e−12 près. La phase de décimation ne
suffit pas à expliquer la perte. Ce n'est pas une réplication
indépendante ni une preuve de cause.

E16h proposé : isoler le rôle des changements de luminosité et des déplacements incohérents entre blocs sur les clips connus. Définir les indicateurs uniquement à partir du passé, comparer à des témoins à trajectoire et éclairage contrôlés avant tout nouveau test indépendant. Ne pas adopter le mélange fixe par défaut.


### E16h — lumière et cohérence spatiale, 30 décembre 2026

[Protocole préalable](E16h.md) (commit f57859c0c39a01a23766ff2715755d72518e43e1) · [mesures](../reports/e16h_local_summary.json).
`python nova_light16.py DOSSIER` sur les onze clips E16a–f.
Python 3.12.16, NumPy 2.3.5, FFmpeg 7.1.6-0+deb13u1. Pour h et i,
aucun paramètre appris, CPU Python hors décodage et pic RSS Python
hors processus FFmpeg. Métriques identiques au rejeu. 90 tests locaux.
Un test numérique utilise une tolérance pour la différence de moyennes
(23,999999999999986 au lieu de 24). Critères expérimentaux inchangés.

E16h : 11,038 s, 46 476 Kio. Succès synthétique 5/5, moyennes
± écart type échantillon entre graines. Sur 160 textures immobiles
éclairées, 46,04 ± 1,84 % des blocs déclarés en mouvement avant
alignement contre zéro après. Dans cette simulation le décalage
additif est exactement récupérable par construction. Gain de MSE
sur translation éclairée poursuivie 30,70 ± 1,44 %, variation nulle
sans changement de lumière. Même passé et demi-tour : perte de
5,86 ± 0,45 %. L'alignement ne résout pas l'imprévisibilité du futur.
Deux directions opposées poursuivies et éclairage modifié : gain
25,06 ± 1,75 %, MSE corrigée 0,001365 dans les deux colonnes de
blocs adjacentes à la séparation contre 0,000772 ailleurs. La
discontinuité circulaire entre moitiés limite l'interprétation.

Diagnostic sur 1 854 décisions connues, incidence de la correction
sur la MSE face au mélange brut : huit clips dégradés, deux inchangés
et un amélioré (show_existing_frame, +0,10 %). Notamment surcoût
de 1,26 % en verrerie et 2,23 % sur la vidéo sphérique. Sur 38
décisions avec saut ≥4 niveaux, surcoût agrégé de 0,41 %, contre
0,94 % sur les 1 816 autres. Désaccord ≥0,5 pixel sur 407 décisions,
dont 341 sur fond vert. Ces agrégats par décision sont dominés par
certains clips. Aucun diagnostic causal sur vidéos. Ne pas activer
la correction de lumière par défaut.

### E16i — un événement dominant, 30 décembre 2026

[Protocole après E16h](E16i.md) (commit 51ff8af379c6eae02f26f7f7fe7f838e3bed52a2) · [détail par décision](../reports/e16i_local_summary.json).
`python nova_event16.py DOSSIER` sur GlassBlowing2 (E16f).
CPU 0,475 s, pic RSS 27 280 Kio. Comparaison mélange brut contre
persistance à 33,3 ms. Indices natifs à partir de zéro.

| Phase | Prévision maximale en excès | Part nette | Part des excès positifs | Surcoût intégral | Surcoût des 57 autres |
|---|---|---:|---:|---:|---:|
| Paire | 0,2 vers 4 | 96,87 % | 92,47 % | 29,31 % | 0,93 % |
| Impaire | 1,3 vers 5 | 94,60 % | 91,47 % | 26,26 % | 1,44 % |

Les maxima couvrent la même coupe visible entre indices 1 et 2 :
gros plan du four puis plan large. Écart absolu moyen entre ces
deux images 52,92 niveaux, médiane des 119 écarts 1,14. Tous les
blocs produisent un déplacement aux deux maxima. La prévision
évaluée survient après la coupe. Le tableau conserve l'intégralité
des erreurs, le calcul sur le reste est descriptif. Le maximum pair
était déjà repéré dans E16h. Les deux phases ne sont pas indépendantes.
La concentration n'établit pas à elle seule une cause universelle.

E16j proposé : relire E1v-j/k puis évaluer un repli vers la persistance juste après une coupe observée. Fixer un montage indépendant à cadrage égal, avec contrôles sans coupe, éclairage, panoramiques et changements brusques. Mesurer l'erreur de prédiction et les fausses alertes, sans demander d'anticiper une coupe future. Ne pas régler sur GlassBlowing2.


### E16j — repli après coupe, 30 décembre 2026

[Protocole avant mesure](E16j.md) (commit 0f5d455f0eff90a4012bc186338e56a83b1f74e3) · [mesures](../reports/e16j_local_summary.json).
`python nova_cut16.py DOSSIER` avec les cinq clips E16a–c et la
verrerie E16f. Python 3.12.16, NumPy 2.3.5, FFmpeg 7.1.6-0+deb13u1.
CPU Python hors décodage 15,736 s dont 1,271 s pour l'ensemble des
détecteurs, pic RSS Python 77 192 Kio. Pour j/k, aucun paramètre
appris, métriques identiques au rejeu, 96 tests locaux. Gains relatifs
de MSE face au mélange E16e, moyenne ± écart type entre graines.
Port NumPy des règles de cut_history.py et cut_similarity.py, seuils
gelés, pas de vérification bit à bit PyTorch. Mesures de détection
sur les transitions ayant une cible suivante. Le coût inclut le
calcul des témoins, pas une mesure de latence en production.

Échec 0/5 sur la prédiction après raccord uniquement. Les trois
détecteurs trouvent les 115 coupes simulées. Hors raccords, 1315
alertes pour l'hybride et le centré contre zéro avec décalages.
Sur 1200 décisions par contrôle, le décalé ne déclenche jamais.
Le centré déclenche 1200 fois sur panoramique et 1200 sur inversion.
Le décalage évite ces fausses alertes à cadrage égal. Sur les
textures simulées, la persistance augmente pourtant la MSE après
coupe de 44,79 ± 0,51 %. Détection correcte et bénéfice de
prédiction sont deux critères distincts.

Diagnostic sur sources réutilisées, 64×48 pour tous les plans.
Les chiffres de verrerie ne sont pas directement comparables à
E16i en 64×36. Gains de la règle décalée face au mélange :

| Séquence | Raccords détectés | Autres alertes | Gain après raccord | Gain global |
|---|---:|---:|---:|---:|
| Montage, 638 prévisions | 17/19 | 0 | 83,38 % | 6,76 % |
| Verrerie paire | 1/1 | 0 | 94,00 % | 19,20 % |
| Verrerie impaire | 1/1 | 0 | 94,56 % | 18,44 % |

Les deux phases concernent une même coupe. Sur le montage réel,
les deux autres règles retrouvent 19/19, sans alerte supplémentaire.
Les raccords ajoutés sont connus, les transitions internes ne sont
pas annotées exhaustivement. La règle réagit après observation du
nouveau plan. La prévision de l'image de coupe elle-même reste dans
les métriques globales si elle est dans la fenêtre évaluable.

### E16k — même coupe et futurs divergents, 30 décembre 2026

[Protocole après E16j](E16k.md) (commit 3457588a7d41a0ad18ecaf28e71a00ea6303c1c0) · [mesures](../reports/e16k_local_summary.json).
`python nova_postcut16.py`. CPU 1,202 s, pic RSS 27 904 Kio.
Diagnostic réussi 5/5. Les 160 raccords sont détectés sur les deux
versions de texture. Gain du repli face au mélange selon la cible :

| Pixels par pas | Texture initiale | Texture lissée |
|---|---:|---:|
| 0 | 100 % | 100 % |
| 1 | −14,65 ± 1,32 % | +37,69 ± 1,01 % |
| 2 | −45,82 ± 1,14 % | −15,96 ± 1,21 % |
| 4 | −38,75 ± 0,15 % | −34,16 ± 1,31 % |

À deux pixels sur texture initiale, MSE du flou spatial 0,05695,
du mélange 0,06511 et de la persistance 0,09494. Le lissage peut
réduire la MSE même si la direction est sans rapport avec le futur.
Le gain à vitesse nulle est mécanique. Les observations jusqu'à la
coupe sont identiques pour les quatre futurs. On ne peut pas inférer
lequel a été tiré. Ne pas activer le repli systématique.

E16l proposé : tester après détection une prédiction d'incertitude à partir du seul nouveau plan (persistance et flou spatial fixe), avec erreur de contours et MSE, face au mélange et au repli. Utiliser de nouvelles scènes et inclure mouvements rapides et images statiques. Ne pas choisir d'après la vitesse future. E1v-k reste à confirmer sur sources réelles indépendantes.


### E16l et E16m — 30 décembre 2026, incertitude après coupe

[Protocole E16l](E16l.md) (89d96d2ea61b722a71dbcd003c53b44f991f6034) · [mesures](../reports/e16l_local_summary.json).
[Protocole E16m](E16m.md) (24d321cc3cb42b57b5036ac9948d6dd7e2e6b880, effectif rectifié avant mesure) · [mesures](../reports/e16m_local_summary.json).

Rejouer avec OPENBLAS_NUM_THREADS=1, python nova_uncertain16.py puis
python nova_transfer_cut16.py DOSSIER_CLIPS (sources E16j vérifiées par
empreinte, ffmpeg). Deux passages locaux identiques hors ressources.
Aucun entraînement. CPU processus hors imports et décodage, pic RSS
processus Python sous Linux. Scores énergie plus petits préférables.
Les sorties ponctuelles sont des distributions concentrées en un point.

| Banc | E16e | Copie pure | Copie si alerte | Flou si alerte | Moyenne | Distribution |
|---|---:|---:|---:|---:|---:|---:|
| E16l | 0,163332 | 0,154893 | 0,154893 | 0,147892 | 0,147445 | 0,109617 |
| E16m | 0,095348 | 0,017298 | 0,026838 | 0,050891 | 0,054791 | 0,036249 |

E16l : 5/5, 160/160 alertes, 1,69 s CPU, 33 232 Kio. Les 4 000
cibles sont groupées par scène, sans indépendance entre directions.
MSE moyenne 0,025605 contre 0,026400 pour le flou, erreur de gradient
0,084220 contre 0,089851. Attention au lissage : variation relative
0,532 contre 0,655. À vitesse nulle la copie est exacte et notre
moyenne perd (MSE 0,006951, flou 0,005858). À un pixel elle perd
encore (0,020205 contre 0,018938). À quatre pixels elle gagne
(0,042635 contre 0,045424, copie 0,059953). Le score probabiliste
ne garantit ni netteté de la moyenne ni identification du futur.

E16m : échec global et 0/5 sources au critère complet, 0,425 s CPU,
71 452 Kio. 17/19 raccords repérés, deux manqués vers friday.
Énergie supérieure de 35,1 % au repli copie, malgré un gain de
28,8 % sur le flou. Seul rabbit320 bat le repli copie en énergie,
mais MSE supérieure de 9,82 % au flou. Globalement MSE 0,003543
contre 0,003167 pour le flou, erreur de gradient 0,036039 contre
0,037229. Le faible résidu de copie suggère que les déplacements
de deux pixels reçoivent trop de masse. Cela reste une hypothèse.
Échantillon connu, 3 ou 4 points par source, aucun raccord naturel
annoté, aucun test de spécificité ici. Ne pas généraliser la copie
pure qui bénéficie de la sélection des raccords. Aucun changement
par défaut, aucune optimisation sur ce montage.

E16n proposé : mesurer sur de nouvelles vidéos continues la différence entre le premier et le deuxième pas après raccord imposé. Tester si le premier déplacement observé permet de choisir une amplitude au deuxième pas, contre persistance et E16e, sans regarder la cible. E1v-k reste à confirmer sur sources réelles indépendantes.


### E16n — 30 décembre 2026, deuxième pas après raccord connu

[Protocole](E16n.md) (0a5cdfef7daed948145ecfebf1676b3757ba69a1) · [rapport local](../reports/e16n_local_summary.json).
OPENBLAS_NUM_THREADS=1 python nova_second16.py DOSSIER, avec les cinq
clips E16m à la racine et les JPEG originaux de SAM2 sous bedroom/.
Empreintes contrôlées avant décodage. Deux passages identiques hors
ressources. 0,347 s CPU Python hors décodage pour 120 triplets,
54 644 Kio de pic RSS Python. Aucun paramètre entraîné. Chaque début
de triplet simule l'entrée dans un nouveau plan. Aucun détecteur
ni image du plan précédent. La première cible B devient observable
avant la prévision de C. Le poids module le mélange d'images, pas
la longueur géométrique du vecteur.

Écart MSE locale face aux témoins en %, négatif favorable.
Victoires strictes par triplet face au mélange fixe.

| Source | Copie B | E16e | Translation seule | Poids global | Victoires |
|---|---:|---:|---:|---:|---:|
| Bedroom (nouvelle) | −34,77 | −2,24 | +0,48 | −20,10 | 13/20 |
| flower | −10,37 | +0,75 | −3,43 | −9,49 | 1/20 |
| rabbit320 | −22,05 | +6,07 | −21,79 | +4,27 | 9/20 |
| bug | −9,35 | +0,26 | −7,44 | −5,39 | 4/20 |
| green | +0,08 | +0,46 | −0,15 | +0,22 | 4/20 |
| friday | −10,09 | −0,74 | −17,39 | −6,52 | 9/20 |

Critère atteint sur Bedroom. Copie A→B puis B→C : MSE 0,003020
puis 0,002947. Au second pas, MSE locale 0,001922 contre 0,001966
pour E16e, erreur de gradient −0,95 %. Poids moyen 0,200. La
translation seule fait légèrement mieux en MSE mais moins bien en
MAE et gradient. Sensibilité exploratoire après mesure : retirer
tour à tour un triplet des deux séries de MSE puis recalculer
1 − moyenne locale / moyenne E16e donne un gain de 0,91 à 3,23 %,
positif 20/20, ≥2 % dans 15/20. Ce n'est pas un intervalle de confiance.
Une seule scène nouvelle, dépendance temporelle, aucune garantie
de continuité même si le recalage explique le passé. Aucun des
cinq contrôles connus n'atteint le critère complet. Garder E16e
comme référence, sans modifier la prédiction par défaut.

E16o proposé : sur translations synthétiques à vitesse constante, arrêt et inversion après un même passé, séparer précision du recalage et continuité du mouvement. Comparer les poids E16n gelés à E16e et à la translation seule, avec analyse des blocs aux frontières. Réserver d'autres sources réelles avant toute généralisation. E1v-k reste à confirmer.


### E16o et E16p — 30 décembre 2026, mouvement et mémoire

[Protocole E16o](E16o.md) (7b0c093b74bd8dd3033e88a41c9aee292e875796) · [rapport](../reports/e16o_local_summary.json).
[Protocole E16p](E16p.md) (638920456028e3b025514f5388865afa277e7c1e) · [rapport](../reports/e16p_local_summary.json).
Rejouer avec OPENBLAS_NUM_THREADS=1, python nova_motion16.py puis
python nova_gain16.py. Deux passages locaux par expérience, métriques
par graine identiques hors ressources. CPU processus hors imports et
pic RSS Linux. Pas d'entraînement hors ligne. E16o : 0,655 s et
26 652 Kio. E16p : 2,240 s et 33 104 Kio, incluant la simulation,
le stockage pour permutation et les témoins.

**E16o** — 5/5, 240 scènes et 720 issues appariées. Moyennes
des MSE globales par graine. Les régions sont définies sur B.

| Issue | Copie | Mélange E16e | Translation | Local E16n | Écart local / E16e |
|---|---:|---:|---:|---:|---:|
| Poursuite | 0,026798 | 0,012763 | 0,010173 | 0,009481 | −25,72 % |
| Arrêt | 0 | 0,005723 | 0,022891 | 0,017001 | +197,08 % |
| Retour | 0,026814 | 0,021753 | 0,028138 | 0,025827 | +18,73 % |

Poids moyen intérieur 1,000, mixte 0,271. En poursuite, réduction
de MSE face à E16e de 84,43 % à l'intérieur et 7,33 % aux bords.
Un bloc intérieur sur B peut être découvert sur C. La reconstruction
du passé ne renseigne pas sur un changement arbitraire. Seuil de
poursuite à égalité E16n/E16e de 68,44 à 71,68 % selon la graine,
seulement pour ces textures, vitesses et parts égales arrêt/retour.

**E16p** — 4/5, 960 triplets simulés réutilisés pour le témoin
permuté. Deux scalaires évolutifs U,V pour la règle avec oubli.
Les lignes donnent les moyennes des MSE, scénarios appariés.

| Ordre | Oubli | Cumul | Demi-gain | E16n | E16e | Copie |
|---|---:|---:|---:|---:|---:|---:|
| Régimes | 0,012516 | 0,013457 | 0,013744 | 0,015524 | 0,013410 | 0,020430 |
| Permuté | 0,013582 | 0,013485 | 0,013744 | 0,015524 | 0,013410 | 0,020430 |

Dans l'ordre, −6,67 % face à E16e, −19,37 % face à E16n, −6,99 %
face au cumul. Graine 103102 : −4,74 % face à E16e, insuffisant
au seuil de 5 %. Avantage supplémentaire face au cumul lié à l'ordre
de 6,03 à 10,24 points selon la graine. Après permutation l'oubli
perd 1,28 % face à E16e. Sur les six premiers essais de chacun
des trois groupes après bascule, l'oubli perd aussi face à E16e
en moyenne sur les graines (MSE 0,016834 / 0,015396 / 0,016145
contre 0,014074 / 0,013316 / 0,013090). La mémoire suit une
régularité de population après retour, sans anticiper la rupture.
Le gain est un coefficient de régression, pas une probabilité.
Régimes imposés, une permutation par graine, pas de test réel ni
d'intégration au modèle par défaut.

E16q proposé : tester le transfert de la mémoire E16p gelée sur des séquences réelles continues inédites, avec et sans permutation des triplets, contre E16e, E16n et cumul. Mesurer aussi le coût des débuts de séquence. Ne pas régler sur les clips connus. E1v-k reste à confirmer.


### E16q et E16r — 30 décembre 2026, transfert et marge de la mémoire

[Protocole E16q](E16q.md) (c8155f62bf4626aec8eaf488cc476a067e27386e) · [rapport](../reports/e16q_local_summary.json).
[Protocole E16r](E16r.md) (e1839b9447ca1387058e8e54189a5192c95d63d3) · [rapport](../reports/e16r_local_summary.json).
Avec OPENBLAS_NUM_THREADS=1, python nova_real_gain16.py DOSSIER puis
python nova_ceiling16.py DOSSIER. Fichiers Intel IoT DevKit sous
leurs noms originaux (liens et licence dans le protocole). Gris
64×48 redimensionné sans conservation du rapport d'aspect. Versions
FFmpeg, Python et NumPy dans le rapport E16q. Deux exécutions par
expérience, résultats identiques hors ressources. CPU processus
hors décodage et pic RSS Linux : 1,247 s et 46 088 Kio pour E16q,
1,405 s et 39 428 Kio pour E16r. Ces mesures incluent les témoins
et ne représentent pas le coût marginal de la mémoire.

**E16q — 0/4.** 1 152 images, 384 triplets. Aucun signal du
détecteur décalé, sans garantie d'absence de coupe. Les quatre
bras fixes sont stables à la permutation. Écart de MSE de l'oubli
chronologique par rapport à chaque témoin, en %, négatif favorable.
Dernière colonne : comparaison au même algorithme après permutation.

| Clip | E16e | Local E16n | Cumul | Permuté |
|---|---:|---:|---:|---:|
| bottle | −14,13 | +0,03 | −0,02 | −0,19 |
| car | −31,45 | +4,38 | +0,58 | +1,82 |
| people | −7,08 | +3,82 | +1,99 | +1,87 |
| person-bicycle-car | −53,67 | +0,33 | −0,12 | −10,42 |

L'oubli bat le mélange E16e mais perd contre E16n sur les quatre
extraits. Sur les six premiers triplets, écart face à E16n compris
entre −0,33 % et 0 %, puis +0,03 à +4,38 % sur les 90 suivants.
Les débuts ont une erreur de copie très faible. Le gain moyen après
ces six essais vaut 0,896 à 0,984, très proche du bras local sur
certaines sources. L'avantage chronologique sur person-bicycle-car
ne suffit pas à battre E16n. Ne pas intégrer l'oubli par défaut.
Cadences et contenus différents, même dépôt, corrélations possibles.

**E16r — 2/4, hypothèse non confirmée.** Réduction maximale de MSE
en % face à E16n, avec connaissance de la cible. Dernières colonnes :
D nul et proportion de gains saturés parmi les triplets actifs.

| Clip | Par clip | Par image | Par bloc | Inactifs | Saturés |
|---|---:|---:|---:|---:|---:|
| bottle | 0,000 | 0,132 | 0,746 | 30,21 | 50,75 |
| car | 0,087 | 8,208 | 9,973 | 54,17 | 56,82 |
| people | 0,000 | 4,106 | 5,261 | 40,63 | 63,16 |
| person-bicycle-car | 0,000 | 0,178 | 0,737 | 10,42 | 80,23 |

MSE E16n reproduite à moins de 2 × 10⁻¹⁹ près. Une constante par
clip laisse très peu de marge. La projection par image laisse une
marge sur deux clips sans prouver qu'elle soit prévisible. Le
plafond ne vaut que pour la réduction du résidu E16n par un gain
entre 0 et 1. D nul ne signifie pas nécessairement image immobile.
Aucune cible n'a été utilisée pour régler E16q.

E16s proposé : expliquer les pertes ponctuelles sur les quatre clips désormais connus. Comparer les erreurs par quartile de cohérence entre deux déplacements successifs observés avant la cible, contre une séparation par simple amplitude. Contrôler les blocs sans déplacement et les images répétées. Ne pas régler l'oubli sur ces extraits. Réserver de nouvelles sources pour toute validation. E1v-k reste à confirmer.


### E16s et E16t — 30 décembre 2026, classement et coût des erreurs

[Protocole E16s](E16s.md) (b35f9fd5a287dbcb8866c9a6bd0295c3bb0f2c0b) · [rapport](../reports/e16s_local_summary.json).
[Protocole E16t](E16t.md) (9507508bc0483605a7ebe663453f4d015be2e00c) · [rapport](../reports/e16t_local_summary.json).
OPENBLAS_NUM_THREADS=1, python nova_consistency16.py DOSSIER puis
python nova_attenuate16.py DOSSIER, quatre fichiers Intel E16q.
Deux exécutions identiques hors ressources. CPU processus hors
décodage et pic RSS Linux : 2,161 s et 34 332 Kio puis 1,663 s
et 39 944 Kio. Aucun entraînement.

**E16s — 2/4.** 72 quadruplets par vidéo, 24 blocs par quadruplet,
aucune répétition exacte d'image adjacente. 1 254 blocs actifs
sur 6 912, dont 119 où E16n perd contre la copie. Les autres
blocs ont un déplacement courant nul. AUC pour détecter ces pertes,
puis fréquence de perte aux quartiles extrêmes de discordance.

| Clip | Pertes / actifs | Vecteurs | Amplitude | Variation de vitesse | Q1 → Q4 |
|---|---:|---:|---:|---:|---:|
| bottle | 35/153 | 0,690 | 0,521 | 0,610 | 8,70 → 41,69 % |
| car | 31/547 | 0,706 | 0,592 | 0,632 | 1,46 → 10,24 % |
| people | 29/235 | 0,700 | 0,481 | 0,684 | 6,56 → 24,72 % |
| person-bicycle-car | 24/319 | 0,609 | 0,481 | 0,672 | 2,41 → 8,56 % |

Car et person-bicycle-car manquent les dix points d'écart. Sur
ce dernier, avec deux déplacements non nuls, l'amplitude passe
devant la discordance (0,668 contre 0,588, seulement huit pertes).
Les blocs sont corrélés et la comparaison à position fixe peut
concerner deux objets différents.

**E16t — 0/4.** Écarts de MSE de l'atténuation vectorielle,
négatif favorable. Dernière colonne : blocs améliorés et dégradés
face à E16n. Les 72 cibles diffèrent du découpage E16q.

| Clip | vs E16n | vs E16e | vs variation de vitesse | Améliorés / dégradés |
|---|---:|---:|---:|---:|
| bottle | +2,04 % | −9,37 % | +0,43 % | 45 / 62 |
| car | −1,92 % | −36,61 % | +0,26 % | 134 / 341 |
| people | +2,70 % | −5,41 % | +1,42 % | 51 / 123 |
| person-bicycle-car | +10,74 % | −50,81 % | +7,17 % | 41 / 195 |

Sur car, les gains cumulés de MSE par bloc (0,06806) dépassent
les coûts (0,04904) malgré davantage de dégradations. L'AUC
ne mesure ni l'ampleur ni le coût des erreurs. La règle vectorielle
perd contre la variation de vitesse seule partout. Ne pas l'activer
ni ajuster sa force sur ces données déjà examinées.

E16u proposé : changer d'hypothèse. Isoler sur scènes synthétiques l'effet des occultations et des objets qui traversent la grille. Comparer les vecteurs au même endroit et le long de la trajectoire estimée, à vitesse constante, avec témoin sans occultation. Aucune optimisation sur les quatre clips Intel. E1v-k reste à confirmer.


### E16u et E16v — 30 décembre 2026, suivi et occultation

[Protocole E16u](E16u.md) (8f86b1f3d784cae08668eb32df44c24aab1abeff) · [rapport](../reports/e16u_local_summary.json).
[Protocole E16v](E16v.md) (616bdf2c89f44ce99e243abf97aef12fd3d30150) · [rapport](../reports/e16v_local_summary.json).
OPENBLAS_NUM_THREADS=1, python nova_follow16.py puis python
nova_follow16.py --masked. Deux passages identiques hors ressources.
CPU processus hors imports et pic RSS Linux : 2,118 s et 27 976 Kio,
puis 3,286 s et 28 652 Kio. Aucun entraînement.

**E16u — 0/5 au critère conjoint.** 240 scènes appariées, mêmes
textures et mêmes deux dernières images pour les deux trajectoires.
Faux changements cumulés sur les cinq graines. Seuls les blocs
contenant l'objet et dont le mouvement récent est correctement
estimé entrent dans le diagnostic. Ce filtre exploite le simulateur.

| Visibilité | Évalués / visibles | Fixe | Suivi | Signe opposé |
|---|---:|---:|---:|---:|
| Sans barre | 1 421 / 2 746 | 149 | 38 | 238 |
| Avec barre | 1 268 / 2 746 | 174 | 179 | 325 |

Sans barre, 10,49 % → 2,67 % de fausses alertes. Avec barre,
13,72 % → 14,12 %. Couverture respective 51,75 % et 46,18 %.
Tous les demi-tours retenus sont détectés par tous les bras.
Le retour exact à la même image rend ce contrôle facile. Les
couvertures varient entre conditions, les blocs sont corrélés.

**E16v — 0/5.** Fausses alertes avec barre, même sélection que
dans E16u. Le masque réel est fourni, le masque témoin est décalé.

| Pixels par pas | Évalués | Fixe | Suivi | Masque réel | Masque témoin |
|---|---:|---:|---:|---:|---:|
| 1 | 448 | 22 | 8 | 5 | 7 |
| 2 | 435 | 63 | 51 | 69 | 62 |
| 3 | 385 | 89 | 120 | 132 | 134 |

À trois pixels, retirer la barre des comparaisons antérieures
dégrade le suivi, malgré un rappel inchangé. Cela ne permet pas
de trancher entre manque de correspondances et mélange de textures.
Ne pas activer le suivi ou le masque par défaut. Aucun gain de
prévision vidéo réelle démontré.

E16w proposé : distinguer perte de texture visible et mélange objet/fond. Sur nouvelles scènes, mesurer le support commun des trois images le long du trajet réel et tester une abstention selon la marge entre les deux meilleures correspondances, avec couverture et rappel. Garder la vérité terrain hors décision. E1v-k reste à confirmer.


### E16w et E16x — 30 décembre 2026, abstention et détection de scène

[Protocole E16w](E16w.md) (00d3f45274b851feeedfb2c2c4bcccbfe43076cc) · [rapport](../reports/e16w_local_summary.json).
[Protocole E16x](E16x.md) (15c9a3e3f459f2a0b8aeec2026be710be7244397) · [rapport](../reports/e16x_local_summary.json).
OPENBLAS_NUM_THREADS=1, python nova_margin16.py puis python
nova_neighbors16.py. Deux passages identiques hors ressources.
CPU processus hors imports et pic RSS Linux : 1,933 s et 27 136 Kio
puis 1,938 s et 26 524 Kio. Pas d'entraînement.

**E16w — 0/5.** 240 scènes appariées. Comptages cumulés sur tous
les blocs contenant une partie visible de l'objet en C. Fausses
alertes rapportées aux décisions rendues en translation. Rappel
rapporté à tous les blocs visibles en demi-tour, abstentions comprises.

| Barre | Règle | Fausses alertes / décisions | Décisions en demi-tour | Rappel |
|---|---|---:|---:|---:|
| Non | Toujours | 120/2757 | 2757 | 53,28 % |
| Non | Récente | 61/2617 | 2617 | 49,95 % |
| Non | Deux marges | 37/2533 | 2550 | 48,17 % |
| Oui | Toujours | 401/2757 | 2757 | 52,77 % |
| Oui | Récente | 202/2424 | 2424 | 42,66 % |
| Oui | Deux marges | 73/2204 | 2313 | 39,28 % |

Avec barre, deux marges : couverture 79,94 % et 83,90 %, faux
positifs 14,54 → 3,31 %, perte de rappel 13,49 points contre 5
autorisés. Le rappel initial sur les seuls déplacements récents
exacts atteint 1279/1280, ce qui explique l'écart avec E16u.
Sur fond seul en C, 30 → 9 alertes sur 3003 blocs de translation.
Sans abstention, lorsque l'objet est majoritaire avec barre,
99/455 fausses alertes si des pixels visibles en C étaient masqués
en A ou B, contre 2/349 sinon. Objet minoritaire : 139/612 contre
161/1341. Les deux facteurs semblent intervenir, sans isolation
causale. Ne pas adopter la règle d'abstention.

**E16x — 5/5.** Autres graines, 240 scènes, chaque fois avec
et sans barre. Détection après le mouvement, grille complète.
Chaque cellule indique fausses alertes en translation puis
demi-tours détectés, sur 240 par situation. Zéro alerte au repos.

| Règle | Sans barre | Avec barre |
|---|---:|---:|
| Changement quelconque | 100 / 240 | 174 / 240 |
| Une inversion exacte | 0 / 240 | 3 / 240 |
| Deux inversions quelconques | 0 / 240 | 0 / 240 |
| Deux voisines concordantes | 0 / 240 | 0 / 237 |

Les trois omissions de la règle adjacente arrivent à trois pixels
par pas. L'adjacence n'apporte rien ici. Retenir deux inversions
comme témoin simple pour le prochain essai. E16x juge la scène
entière, sans localisation ni identité, donc son rappel ne se
compare pas directement à E16w. Un seul objet, déplacement entier
et retour C,B,C exact : répétition artificielle très favorable.
Aucune intégration par défaut ni validation sur vidéo réelle.

E16y proposé : tester la règle des deux inversions E16x gelée avec retour non exact, amplitudes différentes et bruit indépendant par image. Inclure arrêt et traversée de deux objets sans demi-tour. Comparer les règles sans modifier les seuils. Réserver des vidéos inédites avant généralisation. E1v-k reste à confirmer.


### E16y à E17c — 30 décembre 2026, cinq tests de demi-tour

[Protocoles communs](E16y-E17c.md) (e5b2e5fb636f2a07638765aca0f799b1b0912c44), enregistrés
avant les mesures. Rapports : [E16y](../reports/e16y_local_summary.json), [E16z](../reports/e16z_local_summary.json), [E17a](../reports/e17a_local_summary.json), [E17b](../reports/e17b_local_summary.json), [E17c](../reports/e17c_local_summary.json).
OPENBLAS_NUM_THREADS=1 python nova_turn17.py E16y, puis remplacer
l'identifiant par E16z, E17a, E17b ou E17c. Deux passages identiques
par graine hors ressources. Python et NumPy dans les rapports.
Aucun entraînement. CPU processus hors imports et pic RSS Linux.

Chaque ligne principale porte sur 240 scènes de base, cinq graines
de 48 scènes. Chaque issue est évaluée séparément sur ces mêmes
scènes. Les trois nombres comptent les alertes sur 240 demi-tours,
240 poursuites et 240 arrêts. Seule la première colonne d'alertes
correspond à de vraies détections. Décision après trois images.

| Test et règle principale | Demi-tour | Poursuite | Arrêt | Graines validées | CPU s | Kio |
|---|---:|---:|---:|---:|---:|---:|
| E16y, deux inversions exactes | 0 | 0 | 0 | 0/5 | 1,812 | 29 140 |
| E16z, angle | 240 | 0 | 0 | 5/5 | 1,157 | 29 068 |
| E17a, angle, bruit 24 | 240 | 0 | 0 | 5/5 | 3,151 | 29 300 |
| E17b, angle, croisement | 214 | 7 | 2 | 1/5 | 2,372 | 29 128 |
| E17c, paire répétée, cumul | 127 | 2 | 0 | 0/5 | 1,427 | 29 340 |

- E16y : le témoin de retour exact conserve 240/240. La condition
  u = −v impose la même amplitude et rejette même un mouvement
  correctement estimé si la vitesse change.
- E16z : sur de nouvelles graines, deux inversions à 135° ou plus
  récupèrent les 240 événements contre zéro pour le témoin E16x.
  Les trajectoires réelles simulées restent axiales, le seuil
  angulaire lui-même n'est pas validé sur des virages obliques.
- E17a : résultats identiques à 0, 8 et 24 niveaux de bruit.
  Textures fortement contrastées, aucune compression ni caméra mobile.
- E17b : témoin solo 240/0/0. Avec second objet, rappel de 89,17 %,
  sous les 90 % visés. Répéter le même couple donne 210/2/2.
  Un vote de scène peut venir de l'autre objet, sans identification.
- E17c : face à l'angle seul (177/45/17), exiger deux couples
  identiques supprime 60 des 62 fausses alertes nettes mais perd
  50 détections, soit 20,83 points de rappel. La barre, le bruit
  et le croisement sont combinés, sans attribution causale isolée.

Conserver l'angle comme témoin. Aucune modification par défaut,
aucune mesure sur vidéo réelle ni prédiction avant le demi-tour.

E17d proposé, non lancé : isoler le rôle de la superposition des objets en faisant varier leur séparation latérale à mouvement et texture appariés. Comparer les votes gelés avant toute nouvelle règle. Réserver des vidéos inédites pour le transfert. E1v-k reste à confirmer.


### E17d à E17m — 30 décembre 2026, séparation et réassociation

[Protocoles communs](E17d-E17m.md) (dd045ece8117b6f98e7c8b12cc8121728a5417b2). Exécuter
OPENBLAS_NUM_THREADS=1 python nova_identity17.py E17d puis remplacer
l'identifiant par la ligne voulue. Deux passages identiques hors
ressources par graine. Cinq graines par expérience. CPU processus
hors imports et pic RSS Linux, incluant la simulation et les témoins.
Total premier passage 6,17 s CPU. Aucun entraînement.

| Rapport | Résultat et critère | CPU s | Kio |
|---|---|---:|---:|
| [E17d](../reports/e17d_local_summary.json) | 0/5. À 12 pixels, 240 retours détectés mais 35 fausses alertes en poursuite. | 4,244 | 29384 |
| [E17e](../reports/e17e_local_summary.json) | 5/5. Grille 6×6 à 100 % contre 50,39 % pour la moyenne. | 0,155 | 35676 |
| [E17f](../reports/e17f_local_summary.json) | 0/5. Éclairage : égalité à 100 % avec la MSE brute. | 0,166 | 35672 |
| [E17g](../reports/e17g_local_summary.json) | 5/5. Grille 3×3 à 99,14 % sous bruit. | 0,212 | 35672 |
| [E17h](../reports/e17h_local_summary.json) | 0/5. Bande cachée : égalité à 100 % avec la grille 6×6. | 0,193 | 35652 |
| [E17i](../reports/e17i_local_summary.json) | 5/5. Miroir à 100 % contre 42,58 % sans réflexion. | 0,230 | 35664 |
| [E17j](../reports/e17j_local_summary.json) | 0/5. Motifs proches : écart 7,58 points, seuil 10. | 0,226 | 35800 |
| [E17k](../reports/e17k_local_summary.json) | 5/5. Clones : 50 % forcé, abstention totale. | 0,169 | 35660 |
| [E17l](../reports/e17l_local_summary.json) | 5/5. 739 décisions correctes sur 739, couverture 57,73 %. | 0,215 | 35792 |
| [E17m](../reports/e17m_local_summary.json) | 0/5. 254/256 correctes, couverture 20 %. | 0,359 | 35808 |

**E17d.** Scènes horizontales appariées, 240 cas par issue. Alertes
du vote angulaire sur demi-tour / poursuite / arrêt : 1/2/0 à
écart nul, 170/22/1 à 6 pixels, 240/35/8 à 12, 240/0/0 en solo.
L'écart augmente le rappel mais ne garantit pas la spécificité.
Le vote ne localise pas l'objet ayant causé l'alerte.

**E17e à E17k.** Chaque expérience compte 640 paires et 1 280
issues équilibrées. La position et la poursuite forcées produisent
50 % par construction. L'extraction est facilitée par deux carrés
isolés de taille connue sur fond noir. La grille 6×6 correspond
exactement à la résolution de création des motifs. E17e : la MSE
brute atteint aussi 100 %. E17f et E17h : aucun avantage mesurable
contre un témoin déjà au plafond. E17g : 9 valeurs contre 36,
99,14 % contre 100 %, sans mesure de coût isolée du descripteur.
E17i : la réflexion correspond au changement simulé. E17j :
97,97 % contre 90,39 %, gain sous les dix points exigés. E17k :
les deux suites sont identiques pixel par pixel entre mondes, le
contrôle vérifie que la règle sait s'abstenir. Aucune reconstruction
de la trajectoire cachée.

**E17l et E17m.** Résultats cumulés, 320 issues par groupe.
Bonnes décisions / décisions rendues. Les abstentions ne sont
pas comptées comme bonnes réponses.

| Groupe | E17l | E17m |
|---|---:|---:|
| Distincts | 320/320 | 99/99 |
| Proches | 99/99 | 41/41 |
| Clones | 0 décision | 1/3 |
| Réfléchis | 320/320 | 113/113 |

E17l : miroir forcé 86,80 %, sélectif 100 % conditionnel, rendement
739/1280 (57,73 %). E17m : miroir forcé 82,19 %, sélectif 99,22 %
conditionnel, rendement 254/1280 (19,84 %). Les deux erreurs
sélectives concernent les clones. Dans E17m les motifs de base
identiques peuvent subir des transformations différentes, contrairement
à E17k. Couverture par graine entre 42/256 et 60/256, toujours sous
40 %. Le seuil rejette aussi de nombreux cas résolubles. Conserver
les témoins, aucune modification par défaut ni validation réelle.

E17n proposé, non lancé : mesurer le coût des erreurs de localisation des objets, en décalant les fenêtres après disparition sur de nouvelles graines. Comparer les règles 6×6 et miroir gelées, avec couverture, précision conditionnelle et rendement. Réserver des vidéos inédites avant généralisation. E1v-k reste à confirmer.


### Revue après E17m — 30 décembre 2026

[Bilan scientifique](BILAN-E17m.md). Aucune nouvelle expérience.
Sur E17m, miroir forcé : 228 erreurs. Mode sélectif : 2 erreurs
et 1 024 abstentions. À coût d’erreur unitaire, équilibre à
226/1 024 par abstention. Conserver les deux témoins. Prochain
jalon proposé : mesurer la localisation puis l’apport conjoint
du mouvement et de l’apparence sur les mêmes séquences.


### E17n et E18a — 30 décembre 2026, assemblage visuel

[Protocole avant mesure](PHASE1.md) (9d175ee0caf8158d546e0d1106d5be16bbc0836d) · [Prototype et reproduction](VISUAL.md).
Deux passages par banc, scores par graine et décisions identiques
hors ressources. NumPy CPU, un thread OpenBLAS. Pas de paramètres
entraînés. Les deux rapports contiennent les versions et les graines.

**[E17n](../reports/e17n_local_summary.json) — 5/5, fragilité confirmée.**
320 paires, 640 issues. Décalages 0/1/2 pixels : bonnes associations
forcées 6×6 466/479/354, miroir 560/538/391. Mode sélectif :
390/390, 10/11 et zéro décision (précision indéfinie), chaque
fois sur 640 issues possibles. Le décalage coupe 12 ou 24 pixels
par objet et ajoute du noir. Il ne supprime aucun objet entier.
CPU 0,229 s, pic RSS processus Linux 32 124 Kio.

**[E18a](../reports/e18a_local_summary.json) — 0/5 au critère conjoint.**
Le détecteur voit uniquement les pixels. Les objets initialement
rangés gauche/droite s'approchent sans se croiser avant le trou.
Aucune étiquette ni position future dans le suivi. Critère de
localisation appliqué au retour. Pour les deux lots, 40 objets
absents sur 1 280 attendus, tous programmés, aucune perte supplémentaire.
Sur les 600 paires détectées par lot, la combinaison échange les
identités 68 puis 136 fois contre 84 puis 72 pour l'apparence.
Rendement combiné moins apparence : +2,50 points (seuil +3,
atteint 2/5), puis −10 points sur contrôle (plancher −3, 0/5).
Le mouvement aide surtout les clones sur le premier lot (112
contre 80 bonnes réponses) et pénalise les motifs proches sur
le contrôle (95 contre 149). Les résultats forcés et sélectifs
sont détaillés dans le [bilan](VISUAL.md). En classant après mesure
par marge, les 300 premières réponses de chaque mode visuel sont
correctes sur chaque lot. Ce classement rétrospectif n'est pas
une politique en ligne.

Erreur moyenne par identité en pixels sur les paires détectées,
affectation forcée, erreurs d'identité comprises. Copie → prévision :
apparence 10,06 → 8,22 puis 9,10 → 7,12. Combinaison 8,79 → 6,78
puis 14,17 → 12,79. Cette mesure dépend de l'association et de la
dynamique favorable du simulateur. Pas de gain universel de fusion.

CPU du banc complet 4,572 s hors imports, pic RSS 34 480 Kio
(y compris données et évaluateur). Sur le lot principal, moyennes
des cinq médianes / p95 muraux par séquence de dix images : position
0,451 / 0,863 ms, vitesse 0,442 / 0,919, apparence 0,612 / 1,238,
combinaison 0,580 / 1,030. Sur contrôle, apparence 0,633 / 1,361,
combinaison 0,635 / 1,313. Budget CPU relatif principal respecté
5/5 aux deux passages. Mesures successives non randomisées, sans
preuve de supériorité de vitesse. Aucun gain énergétique revendiqué.

E18b proposé, non lancé : tester la localisation et la réassociation avec les règles gelées sur séquences réelles annotées inédites. Vérifier les droits, la disponibilité des boîtes et la compatibilité du détecteur. Distinguer erreurs d'extraction et d'identité. E1v-k reste à confirmer.


## E18b–d • 30 décembre 2026 • Premier suivi sur trois aperçus réels

[Protocole E18b/c](E18b-c.md) (891600115be60c1f8f098056e3285d8a2b8e0cc0) puis
[contrôle exploratoire E18d](E18d.md) (343fc5131ef08fb246d8b7a8c5b78f11e4685758)
après les premiers résultats. [Rapport complet](../reports/e18b_local_summary.json)
et [reproduction](VISUAL.md). Annotations ponctuelles maison, pas de boîtes
certifiées. Quatre pistes, cinq observations corrélées par piste, aucune
graine ni optimisation sur les contrôles. Les valeurs par piste illustrent
la dispersion, sans intervalle fiable de généralisation.

E18b. Détecteur original sur images entières à résolution native, 0/20
repères à 12 px. Son hypothèse géométrique est inadaptée. Sur les deux
vestes recadrées manuellement, la décision forcée par apparence est
correcte 10/10 contre 5/10 pour l'ordre fixe, mais 0/10 acceptée.
Cinq paires seulement, chacune présentée dans les deux ordres.
Aucun échange réel des positions.

E18c. Erreur moyenne en pixels et nombre à 12 px inclus après initialisation.

| Piste | Copie | Figé | Adaptatif |
|---|---:|---:|---:|
| Casque (développement) | 124,20 · 0/5 | 12,64 · 3/5 | 14,63 · 3/5 |
| Col (contrôle) | 92,98 · 0/5 | 3,28 · 5/5 | 0,68 · 5/5 |
| Veste brune (contrôle) | 3,00 · 5/5 | 5,14 · 4/5 | 4,30 · 4/5 |
| Veste verte (contrôle) | 19,55 · 0/5 | 18,16 · 0/5 | 10,63 · 3/5 |
| Ensemble | 59,93 · 5/20 | 9,81 · 12/20 | 7,56 · 15/20 |

Les deux variantes battent la copie en moyenne. La copie gagne sur la
veste peu mobile. Tout le gain adaptatif en nombre sur le figé vient de
la veste verte. Le casque se dégrade en distance. Le suivi local impose
une réponse même en cas de perte. Il requiert une initialisation manuelle.
Sur les deux suivis, 10/10 associations correctes et acceptées, avec
risque de circularité car le suivi sélectionne déjà par ressemblance.

E18d. Rayonnages fixes seuls, 10/10 correctes et acceptées aussi.
Aux coordonnées initiales des vestes maintenues fixes, 8/10 forcées
correctes et 2/10 acceptées, toutes deux correctes. Décalages des
annotations futures de six pixels gauche/droite/haut/bas, respectivement
10/0/10/10 bonnes réponses forcées sur dix et 4/0/0/0 acceptations.
Le décor suffit sur les zones témoins. Sa contribution exacte dans les
cadrages des vestes reste inconnue. La sensibilité au cadrage interdit
de conclure à une reconnaissance robuste. Conserver le suivi adaptatif
comme option expérimentale distincte du détecteur.

CPU local Linux, Python 3.12.16, NumPy 2.3.5, FFmpeg 7.1.6.
0,161 s processus Python hors imports, 0,594 s enfants dont décodage,
pic Python 26 716 Kio hors enfants. Sur 155 mises à jour par variante,
55,5 ms figé et 51,8 ms adaptatif, hors initialisation et décodage.
Mesure unique indicative, sans gain de vitesse ou d'énergie établi.
Zéro paramètre entraîné, 144 flottants par gabarit. Deux passages finaux
identiques hors ressources, mesures communes à E18b/c reproduites.

E18e proposé. Sur une nouvelle scène avec permutation spatiale réelle, comparer fond masqué, fond seul et image entière à centres identiques. Mesurer aussi la dérive lors d'une occlusion. E1v-k reste à confirmer.


## E18e–i • 30 décembre 2026 • Un croisement réel, deux voies distinctes

[Rapport](../reports/e18e_local_summary.json) · [reproduction](VISUAL.md).
Protocoles successifs enregistrés avant chaque série sur la branche de recherche.

- [E18e–g](E18e-g.md) f715c374a5d57ee91171b4eb86ee5095232bdfd4
- [E18h](E18h.md) a6b18458e0c9601612f413c598822bcd7f9c5d66
- [E18i](E18i.md) a071c49ec5231586117e27428e7dd3d723283a90

E18e. Sur les trois paires manuelles, vue entière et masque donnent
chacun 3 décisions forcées correctes, dont une seule acceptée. Pas de
gain du masque selon le critère annoncé. Le fond seul donne une bonne
réponse forcée et deux erreurs acceptées. Le remplissage gris des
bords tronqués peut fournir un indice de position. Copier l'ordre
vertical échoue 3/3, conserver la voie horizontale réussit 3/3.
Ces paires proches décrivent un événement unique.

E18f, h, i. Succès si exactement deux régions et deux erreurs ≤12 px.
Tri horizontal pour évaluer la localisation dans ces voies séparées.
Les décisions d'apparence reçoivent les régions triées verticalement.

| Localisation | Six principales | Quatre annexes | Paires disponibles | Acceptées sur vue entière |
|---|---:|---:|---:|---:|
| Écart absolu | 3/6 | 1/4 | 0/3 | 0/3 |
| Avec densité | 3/6 | 1/4 | 1/3 | 0/3 |
| Écart positif | 6/6 | 3/4 | 3/3 | 0/3 |

La projection brute fusionne les deux pistes en 209–211. La densité
les sépare en 211 mais avec 26,87 px d'erreur sur la rouge. La variante
positive franchit le seuil de 5/6 après examen des échecs. Seul échec
annexe en 203 à 12,04 px, indiscernable du seuil à la précision des
annotations. Le rôle exact des ombres reste hypothétique. L'écart positif
peut perdre toute cible plus sombre sur les trois canaux. Avec ces
centres, les décisions forcées sont correctes 2/3 en vue entière et
3/3 avec masque, mais toutes s'abstiennent aux seuils gelés. Conserver
la variante pour réplication, sans remplacer le détecteur par défaut.

E18g. Après démarrage manuel, distances moyennes sur six points au
retour avec LocalTrack adaptatif. Sans interruption 8,29 px (6/6),
avec trois images de décor vide 8,24 px (6/6), avec gel complet
pendant ces images 17,26 px (3/6). Le gel échoue, surtout sur la
voiture claire. La différence de 0,05 px ne démontre aucun bénéfice
de la coupure. Pas de mesure pendant la disparition, ni d'occultation
naturelle. Cette expérience est distincte du détecteur automatique.

Linux, Python 3.12.16, NumPy 2.3.5, FFmpeg 7.1.6. Analyse 0,102 s CPU
sur les images sélectionnées, Python 0,123 s hors imports, enfant
FFmpeg 0,535 s, pic Python 30 824 Kio hors FFmpeg. Zéro paramètre
entraîné, aucune graine nécessaire. Deux exécutions finales identiques
hors ressources, mesures antérieures reproduites. Pas d'estimation
énergétique, de débit caméra ou d'incertitude inter-scènes. E18h et i
sont des corrections sur données déjà observées.

E18j proposé. Geler les deux détecteurs par différence et tester leur transfert sur fond clair avec cible sombre et sur fond sombre avec cible claire, caméra fixe, référence vide. Réserver un croisement où la voie ne suffit plus. E1v-k reste à confirmer.

## 30 décembre 2026 • E18j–n, transfert et identité

[Protocole initial](E18j-m.md) · [Contre-épreuve](E18n.md) · [Mesures par graine et par image](../reports/e18j_local_summary.json) · [Reproduction](VISUAL.md)

E18j–k. Chaque cellule donne les paires réussies sur 60, sauf la ligne vide (fausses régions sur 120 images). Résultats identiques pour les cinq graines.

| Scène | Absolu 35 | Positif 35 | Absolu 70 |
|---|---:|---:|---:|
| Sombre propre |60|0|60|
| Claire propre |60|60|60|
| Sombre avec bande |0|0|60|
| Claire avec bande |0|60|60|
| Sombre faible |60|0|0|
| Claire faible |60|60|0|
| Bande seule |120|0|0|

Les deux hypothèses ciblées passent. Le seuil 70 écarte mécaniquement le parasite de 45 et les objets de contraste 50. Une élévation de seuil ne résout donc pas la séparation générale. Les intervalles d'intensité sont disjoints par construction. Aucun changement dans le prototype.

E18l et n. Comptes correctes / erronées / abstentions sur le total, aucune paire perdue. Les deux témoins géométriques ont les mêmes totaux mais choisissent des permutations opposées.

| Lot | Ordre ou vitesse | Fenêtre large | Locale |
|---|---:|---:|---:|
| E18l motifs fixes |30/30/0|0/0/60|60/0/0|
| E18l motifs identiques |30/30/0|0/0/60|0/0/60|
| E18n stables |15/15/0|0/0/30|19/0/11|
| E18n tournés |15/15/0|0/0/30|0/0/30|

E18l passe, y compris le contrôle ambigu (identité physique indécidable). Mêmes motifs 6×6 que la grille, aucun bruit, deux positions symétriques et interruption imposée. Sur 60 décisions locales, prévoir par déplacement moyen réduit l'erreur de 20,03 à 10,72 px contre maintien. Le centre arrondi vers le bas décale les carrés pairs d'un pixel. La vitesse moyenne est favorable aux traversées, nulle au rebond. Les témoins géométriques, erreurs d'identité comprises, donnent 80,01 px par maintien, 80,01 (ordre) et 80,71 (vitesse) par extrapolation.

E18n échoue sur le total (19 < 30). Sur 6 scènes stables par graine, 3, 4, 4, 6, 2 réussites. La rotation appariée fait disparaître les 19 décisions. Sur ces seuls 19 cas stables acceptés, maintien 20 px, prédiction 8,42 px (moyenne pondérée par les décisions). Témoins sur 60, 80 px dans les deux modes. L'écart entre E18l et n stables ne sépare pas texture et échelle. Pas de comparaison à couverture égale ni d'estimation de fiabilité réelle.

E18m. Sur les huit vues avec bouteilles, absolu 35, positif 35 et absolu 70 donnent respectivement 0, 0 et 2 succès. Correction après calcul et inspection à 384×216, les bouteilles sont encore en mouvement en 30 et partiellement visibles en 33. Le comptage initial de 2, 0 et 1 vues avec faux positifs est invalide. Conserver les coordonnées avec succès nul (JSON null, non évalué) sur ces deux vues. Aucune fausse région sur les deux vues réellement vides 36 et 39. Le contrôle prévu sur quatre vues est incomplet. Aucun ne passe. Le seuil 70 fournit deux régions sur les huit vues mais leurs hauteurs dérivent dès l'image 6 en présence des mains. Le positif ne produit aucune région. Les vues sans bouteilles peuvent contenir des changements d'ombre. Référence future et cadrage manuel, une vidéo nouvelle dans cette série, même fournisseur. Aucun test de réidentification réelle ici.

Linux Python 3.12.16, NumPy 2.3.5, FFmpeg 7.1.6. Une exécution complète, hors imports, 8,56 s CPU Python et 0,31 s FFmpeg, pics RSS séparés 43 020 et 43 056 Kio. Deux exécutions complètes identiques hors ressources, en plus des essais j–m. Zéro paramètre entraîné. Pas de consommation électrique mesurée. E18o proposé, voir mémoire.

## 30 décembre 2026 • E18o–t, recadrage et transfert sur tapis

[Protocole o–r](E18o-r.md) · [E18s](E18s.md) · [E18t](E18t.md) · [Rapport o–s](../reports/e18o_local_summary.json) · [Rapport t](../reports/e18t_local_summary.json)

**E18o et p.** Sur 60 paires par case, à 36, 60 et 78 px, la fenêtre fixe donne respectivement 0, 60 et 60 bonnes décisions, pour les grilles comme pour les vagues. À 36 px les 60 échecs par famille sont des abstentions. Le recadrage sur masque donne 60/60 partout. Les deux critères passent. Compatible avec une dilution par le fond, sans isoler la contribution du rééchantillonnage. Seuls trois côtés multiples de six et des masques propres ont été testés. Pas de changement d'échelle pendant le trou. Ces essais ne répliquent pas exactement E18n.

**E18q et r.** Deux scores sur la même grille recadrée. Comptes correctes / fausses / abstentions, aucune perte. Une ligne regroupe cinq graines de douze, les angles d'une série réutilisent les mêmes motifs.

| Série et angle | Miroir | D4 |
|---|---:|---:|
| q stable |60/0/0|60/0/0|
| q 90° |1/0/59|60/0/0|
| q 180° |1/0/59|60/0/0|
| q 270° |0/0/60|60/0/0|
| r 15° bruité |44/0/16|45/0/15|
| r 30° bruité |1/1/58|5/1/54|
| r 45° bruité |0/0/60|3/0/57|

E18q passe. D4 s'abstient sur les 60 paires identiques et les 60 paires de jumeaux tournés, ainsi que sur les 60 jumeaux bruités de r. Le miroir retrouve les 60 jumeaux tournés de chaque série quand leur orientation est conservée. L'invariance supprime donc aussi de l'information utile. E18r échoue à chaque angle. Bonnes décisions D4 par graine à 15° de 7 à 12, à 30° de 0 à 3, à 45° de 0 à 2. Angle et bruit changent entre q et r. La cause exacte de la perte ne peut être séparée entre séries. Sur 960 comparaisons synthétiques par méthode, temps CPU cumulé du score recadré 16,2 ms miroir contre 117,5 ms D4 (×7,25), hors extraction. Ordre fixe d'exécution, pas un benchmark de latence.

**E18s.** Tapis Intel inédit dans cette série. La référence 53 est future pour le premier passage et passée pour le second. L'image 0 contient déjà un bord de pomme. Absolu 35, positif 35, absolu 70 donnent 2, 0 et 2 paires à 12 px sur six. Tous échouent. En ordre x, sur quatre centres futurs, l'erreur moyenne passe de 18,00 à 14,44 px (absolu 35) et de 13,79 à 8,40 px (70). Les critères moyens de prévision passent pour ces deux méthodes mais l'absolu 35 atteint 36 px sur l'orange, et le positif ne fournit aucune prévision complète. Comparaisons première→dernière, une bonne décision et une abstention pour la fenêtre fixe, deux bonnes pour chaque méthode recadrée comme pour l'ordre x. Aucune preuve de maintien d'identité après croisement.

**E18t.** Six vues supplémentaires de la même vidéo. Nombre de paires correctes sur six et erreur verticale absolue moyenne sur douze points.

| Estimateur | 8 px | 12 px | 16 px | Erreur verticale |
|---|---:|---:|---:|---:|
| Mi-hauteur |2|2|4|7,42 px|
| Moyenne pondérée |4|6|6|4,50 px|
| Médiane pondérée |4|5|6|4,25 px|

La médiane passe le critère principal, pas celui de préférence à la moyenne. À 12 px le résultat change pour un seul centre près du seuil. Les coordonnées sont manuelles et approximatives. Le gain sur le brocoli masque une dégradation pour le chou-fleur. Pas de validation indépendante ni d'usage par défaut.

**Ressources.** Linux Python 3.12.16, NumPy 2.3.5, FFmpeg 7.1.6, zéro paramètre entraîné. Une passe o–s puis t, 7,943 + 0,035 s CPU Python, 0,254 + 0,350 s FFmpeg. Pics séparés maximaux Python 33 800 Kio et FFmpeg 41 524 Kio. Trois passes o–s dont une après mutualisation du décodage, deux t, scores identiques hors ressources, environ 24,01 s CPU cumulé des bancs hors imports, tests et CI. Pas de mesure électrique. Suite E18u proposée dans KNOWLEDGE.

## 30 décembre 2026 • E18u–z, transfert et limites des symétries

[Plan u–v](E18u-v.md) · [Mesures u–v](../reports/e18u_local_summary.json) · [Plan w–x](E18w-x.md) · [Mesures w–x](../reports/e18w_local_summary.json) · [Plan y–z](E18y-z.md) · [Mesures y–z](../reports/e18y_local_summary.json)

### E18u • Échec des deux remplacements

Succès à 12 px sur six vues, puis erreurs moyennes en pixels dans l'ordre des objets. Sur le boulon, six vues complètes et quatre prévisions. Sur les voitures, quatre vues complètes, puis fusion des deux régions en 32 et 33. Trois prévisions sur quatre disponibles, dont celle de 32, calculée avant la perte. Les deux estimateurs pondérés échouent aux critères. Même sur le boulon où la moyenne améliore la hauteur, elle augmente légèrement l'erreur de prévision. L'écart de 0,08 px est inférieur à la précision des annotations.

| Scène et calcul | Succès | Hauteur absolue | Maintien | Vitesse |
|---|---:|---:|---:|---:|
| Boulon, mi-hauteur |6|1,67|20,56|4,03|
| Boulon, moyenne |6|1,17|20,57|4,11|
| Boulon, médiane |6|3,17|20,91|5,58|
| Voitures, mi-hauteur |3|5,25 / 5,00|4,71 / 15,87|5,70 / 14,59|
| Voitures, moyenne |0|11,25 / 12,25|4,66 / 23,00|10,60 / 20,81|
| Voitures, médiane |0|12,25 / 14,50|5,38 / 24,92|11,50 / 22,34|

La scène des voitures est connue, l'encodage et la référence diffèrent de E18e. Ne pas comparer directement aux scores MP4. Conserver la mi-hauteur comme témoin. Une correction verticale ne sépare pas les régions fusionnées.

### E18v • Effet de l'angle

Bonnes décisions D4 sur 60, angles 0°, 15°, 30°, 45°, 90° dans cet ordre. Sans bruit 60, 48, 4, 8, 60. Avec bruit 60, 48, 4, 7, 60. Une erreur à 45° par condition, autres échecs par abstention. Hypothèse soutenue à 30° et 45° pour cette seule amplitude de bruit. La perte existe déjà sans bruit. Pas de conclusion sur des images naturelles.

### E18w–x • Tours de cercle

Bonnes décisions / erreurs / abstentions. Cinq graines de douze essais par ligne, géométries et textures appariées entre méthodes. Aucune perte de détection. Les mêmes motifs sont réutilisés entre angles.

| Lot | Grille D4 | Polaire |
|---|---:|---:|
| w 0° |60/0/0|60/0/0|
| w 15° |51/0/9|60/0/0|
| w 30° |2/1/57|60/0/0|
| w 45° |2/0/58|60/0/0|
| w 90° |60/0/0|60/0/0|
| w identiques |0/0/60|0/0/60|
| w jumeaux tournés |0/0/60|0/0/60|
| x angles indépendants |27/0/33|60/0/0|
| x angles et taille variables |28/0/32|60/0/0|
| x coins distinctifs |60/0/0|0/0/60|

Critères principaux w et x atteints sur les vagues binaires. Le disque ignore les coins, donc perte totale sur ce contrôle. Il ne faut pas interpréter le succès sur les vagues comme une invariance générale. Les deux méthodes conservent 36 valeurs par objet. Sur 1 200 vues et 600 paires, 628 et 82 ms CPU pour extraire et comparer D4, 439 et 27 ms pour le polaire avec index réutilisés. Temps du code NumPy, ordre fixe, détection exclue. Les transformations temporaires et le cache ont aussi un coût mémoire.

### E18y–z • Le gain ne se transfère pas aux quatre extraits

Bonnes associations sur dix par paire, toutes les autres décisions sont des abstentions. Numéros des extraits 0 pomme, 1 brocoli, 2 chou-fleur, 3 orange.

| Méthode | 01 | 02 | 03 | 12 | 13 | 23 | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| D4 centré |0|5|0|9|8|4|26/60|
| Polaire centré |0|10|0|10|1|2|23/60|
| D4 décalé |0|5|0|8|6|1|20/60|
| Polaire décalé |0|8|0|10|0|1|19/60|

E18y échoue dans les deux conditions. Les répétitions ne représentent que quatre textures recadrées incluant du fond. Les mouvements et contrastes sont artificiels. Le témoin ordre x atteint 30/60, avec 30 erreurs. Aucune justification pour remplacer la grille. E18z satisfait seulement le critère de non-régression sur trois comparaisons réelles, D4 et polaire 3/3, comme l'ordre x. Aucune permutation effective, aucun avantage démontré. Ces décisions ne garantissent pas la précision des centres.

### Coût et décision

Linux Python 3.12.16, NumPy 2.3.5, FFmpeg 7.1.6. Une passe complète des trois bancs 11,11 s CPU Python et 0,97 s CPU FFmpeg. Pics RSS séparés sur les passes publiées 33 012 et 43 204 Kio. Deux exécutions u–v, trois w–x dont une après ajout du fond réel optionnel, deux y–z, résultats identiques hors ressources. Total mesuré 30,84 s CPU hors imports, tests et CI, zéro paramètre entraîné. Aucune énergie mesurée. Phase 1 ouverte. Clore les variantes de hauteur et d'orientation sur ces lots. Voir KNOWLEDGE pour E19a.

## 31 décembre 2026 • E19a–h, trois inversions réelles et trois témoins

[Plan a–d](E19a-d.md) · [Rapport initial](../reports/e19a_local_summary.json) · [Plan e–g](E19e-g.md) · [Rapport six épisodes](../reports/e19e_local_summary.json) · [Plan h](E19h.md) · [Rapport de suivi](../reports/e19h_local_summary.json)

### E19a–b et E19e–f • Association sur points fournis

Les quatre premiers épisodes incluent deux inversions filmées dans une foule, un témoin dans le même plan et un autre dans un couloir. Puis une inversion partielle et un témoin en magasin. Mêmes vêtements réutilisés, pas six scènes indépendantes. Les deux positions du départ sont déjà appariées à l'amorce pour le témoin vitesse. Au retour les positions sont triées par x, sans étiquette. Les 360 perturbations représentent six épisodes répétés chacun 60 fois (cinq graines), jamais 360 événements.

| Association | Bonnes sur 4 initiales | Bonnes sur 2 magasin | Décalage de 8 px, bonnes / erreurs / abstentions |
|---|---:|---:|---:|
| Ordre x |2|1|180 / 180 / 0|
| Position |2|2|240 / 120 / 0|
| Vitesse |4|2|337 / 23 / 0|
| Miroir |3|1|50 / 0 / 310|
| D4 |2|0|41 / 0 / 319|
| Polaire |2|2|60 / 3 / 297|
| Médiane RGB forcée |4|2|360 / 0 / 0|

Sur points exacts, toutes les non-réponses des trois signatures sont des abstentions. Sans abstention les trois atteignent 6/6 puis respectivement 297, 284 et 248 succès sous perturbation. E19a échoue au critère de supériorité sur la vitesse, déjà au plafond. E19b, la médiane RGB passe, la vitesse descend à 53/60 sur C2, les signatures sélectives ne passent pas. E19e confirme 60/60 sur C3 et T3 pour RGB, contre 47 et 57 pour la vitesse. E19f échoue : la luminance de la médiane et les proportions de canaux donnent également 240/240 puis 120/120. Le choix de vêtements distincts et les biais de cadrage peuvent suffire. Le test ne démontre ni l'utilité spécifique des trois canaux ni une reconnaissance générale.

### E19c–d • Localisation sans centres de retour

Différence à six images sans fond vide, 0/8 vues d'épisodes réussies au départ ou retour sur le lot initial (0/6 vues uniques), puis 0/4 en magasin (0/2 uniques). Aucune paire entièrement disponible. De une à sept régions, présence de tiers, référence occupée, pas de compensation caméra. Impossible d'attribuer l'échec à une seule cause. Le critère strict de deux régions ne mesure pas un rappel multi-objet.

LocalTrack initialisé à l'amorce sur les quatre premiers épisodes : 0/4 paires au retour pour le gabarit fixe, 1/4 pour l'adaptatif (couloir). Erreur moyenne à +6 images, maintien puis vitesse, 63,09 → 69,87 px fixe et 88,98 → 100,99 px adaptatif. Critère de préférence adaptative rejeté. Avec positions et identités manuelles au départ et au retour, 18,86 → 5,74 px. Ces derniers chiffres sont un diagnostic privilégié, pas une performance automatique. Sur les six épisodes, la version adaptative garde seulement 1/6 et le diagnostic manuel passe de 17,67 à 8,58 px. Le suivi continu dispose des images intermédiaires.

### E19g–h • Recherche et dérive

Nombre de paires dont les deux pistes sont correctes au retour sur six épisodes, seuil principal 12 px. Recherche sur image entière avec amorce et départ fournis, puis suivi local à partir de la seule amorce. Ces budgets d'information diffèrent.

| Méthode | 8 | 12 | 16 | 24 |
|---|---:|---:|---:|---:|
| Maintien du départ |0|0|0|0|
| Vitesse exacte non bornée |0|1|1|3|
| Grille de recherche, RGB |0|0|1|2|
| Grille de recherche, mouvement |0|0|1|3|
| Grille de recherche, somme |0|0|2|2|
| Suivi local fixe gris |0|0|0|0|
| Suivi local médiane RGB |0|0|0|0|
| Suivi local grille RGB |0|0|1|1|

E19g échoue. La somme atteint une erreur maximale de 12,0416 px sur C1 et T1, au-delà de 12 mais sans signification au centième de pixel vu les annotations. Une même piste grise est comptée deux fois. Aucun succès de la somme en magasin même à 24 px. Les six recherches complètes coûtent environ 31 ms CPU cumulées hors décodage, sans réglage de pondération.

E19h échoue également. Au seuil de 12 px, gris fixe 5/12 pistes, médiane 0/12, grille RGB 5/12. Aucune collision à moins de 24 px au retour. Erreurs moyennes maintien → extrapolation en pixels de 58,67 → 68,31, 103,27 → 117,84 et 45,54 → 56,34 respectivement. La grille réduit l'erreur face au gris mais sa propre extrapolation dégrade le maintien. Les images intermédiaires seules ne préviennent pas la dérive. Moyennes sensibles aux échecs extrêmes et aux pistes partagées.

### Coût et décision

Linux Python 3.12.16, NumPy 2.3.5, FFmpeg 7.1.6. Banc a–d 0,66 s CPU Python et 2,59 s FFmpeg. Banc e–g incluant la reprise des quatre épisodes 0,91 et 2,19 s. Banc h 0,81 et 5,17 s. Deux exécutions de chacun, environ 23,82 s CPU cumulées hors imports, tests et CI. Pics RSS séparés maximaux 52 080 Kio Python et 62 532 Kio FFmpeg. Zéro entraînement. Scores et positions identiques entre répétitions, y compris les résultats communs entre bancs. Aucun calcul de consommation électrique. Les annotations sont manuelles et les épisodes trop peu nombreux et corrélés pour estimer un taux de réussite en population.

Maintenir la phase 1. Conserver la médiane et la vitesse comme témoins quand les régions sont fournies. Aucun changement de Tracker. Priorité à la disponibilité et à la qualité des régions avant toute nouvelle signature.

### E19i • Borne haute de localisation

[Plan](E19i.md) · [Rapport](../reports/e19i_local_summary.json). Huit vues uniques, 20 centres distincts et 27 propositions. Même avec choix optimal des régions par les annotations et sans rejet des vues encombrées, 1, 2, 3 et 5 centres couverts à 8, 12, 16 et 24 px contre 0, 0, 1 et 1 pour la grille de même budget. Aucune vue entièrement couverte à 12 px. Critère de 75 % manqué (10 %). La sélection seule ne peut pas suffire. Les centres des régions de mouvement ne correspondent pas nécessairement aux repères sur les torses. Ce résultat porte sur cette définition de la cible. Deux lectures du rapport identiques, 0,038 s CPU Python et 23 644 Kio sur la passe publiée, sans vidéo.

## 31 décembre 2026 • E19j–t, localisation de torses visibles

[Plans j–m](E19j-m.md) · [n–p](E19n-p.md) · [q–r](E19q-r.md) · [s](E19s.md) · [t](E19t.md). [Reproduction et rapports](VISUAL.md).

Un succès de couverture signifie qu'un candidat est à 12 px au plus du centre manuel. L'appariement optimal utilise chaque candidat une fois. Sauf pour le premier pic, ces comptes ne signifient pas que le système sait choisir la cible. Les vidéos sont courtes, les annotations approximatives et les vues d'un même extrait corrélées. Pas de graines pour ces calculs déterministes.

### E19j–m • Différences entre images

[Rapport](../reports/e19j_local_summary.json). Les 16 translations artificielles sont récupérées exactement. Sur huit vues réelles, six translations nulles et deux de 1 px. L'écart plafonné sur points réservés passe de 6,27 à 5,83 niveaux, la fraction active moyenne de 10,61 à 9,53 %. Ces translations ne sont pas une vérité terrain de mouvement de caméra. Avec toutes les régions, 3/20 après alignement (29 propositions) contre 2/20 (27). À budget égal de 27, les deux donnent 2/20. E19j échoue au critère de localisation.

E19k, les boîtes occupent en moyenne 31,65 % de l'image. Elles contiennent 17/20 points, mais seulement 12 peuvent recevoir chacun une boîte distincte. En laissant libre la hauteur des centres on passe à 4/20, contre 10/20 en laissant libre l'abscisse. Ces diagnostics ne sont pas des prédictions. L'hypothèse verticale est rejetée. Les boîtes larges englobent parfois plusieurs cibles.

E19l, à plafond identique, pics de masse bruts, alignés et grille donnent chacun 0/20 à 12 px, même à huit propositions par vue. E19m, 0/9 pour chaque méthode sur les trois vues du nouveau couloir, y compris les régions, avec sept propositions brutes au total. Les pics alignés à huit atteignent seulement 2/9 à 24 px. Aucun changement de détecteur.

### E19n–p • Score supervisé à faible coût

[Rapport](../reports/e19n_local_summary.json). Chaque source de développement est exclue à tour de rôle. Les témoins utilisent les mêmes plafonds de huit. Le contrôle réajusté inclut les images évaluées et ne mesure aucune généralisation.

| Vidéo | Centres | Complet | Sans mouvement | Étiquettes décalées | Positions moyennes | Réajusté |
|---|---:|---:|---:|---:|---:|---:|
| Couloir H |4|2|1|0|0|4|
| Foule P |10|0|0|0|0|8|
| Magasin S |6|0|0|0|0|0|
| Pause W |9|0|0|1|2|1|
| Total |29|2|1|1|2|13|
| Classe K |12|0|0|0|3|—|
| Duo D |6|0|0|0|0|—|

Développement à 8/12/16/24 px, complet 1/2/4/5, réajusté 9/13/19/21. Grille et mouvement seuls à 12 px, 0/29. E19n et o échouent, bénéfice du mouvement de seulement un centre. E19p échoue aussi, 0/18 hors développement pour les deux variantes, contre 1/18 pour le mouvement et 3/18 pour les positions moyennes. Changement de taille et de posture, peu de scènes, étiquettes incomplètes, aucune attribution unique. Régression ajustée par statistiques pondérées, standardisation pondérée intégrée aux coefficients. Le filtre 16×16 est approché par pondération séparable 1:2:1 des moyennes de cellules de 8 px, pas une intégration exacte des demi-cellules. Le modèle complet contient 126 coefficients, la variante statique 101.

### E19q–s • Apprentissage sur la première vue

[Rapport q–r](../reports/e19q_local_summary.json) · [Rapport s](../reports/e19s_local_summary.json). Onze vues ultérieures et 30 points. Les 17 points proches sont à ≤12 px d'au moins un repère initial, indépendamment de l'identité. Les 13 autres sont éloignés.

| Méthode | Jusqu'à huit | Proches / éloignés | Budget des points initiaux | Distance moyenne au plus proche à budget égal |
|---|---:|---:|---:|---:|
| Maintien |17|17 / 0|17|24,25 px|
| Hors source |1|0 / 1|0|83,65 px|
| Première vue seule |17|11 / 6|13|48,08 px|
| Première vue ajoutée au modèle global |6|5 / 1|5|66,28 px|

Maintien inchangé sans remplissage. E19q et r échouent. Par vidéo D,H,K,P,S,W, les succès du modèle local à huit sont 4,1,6,3,2,1 contre 4,0,8,3,0,2 au maintien. La distance au plus proche ne pénalise pas deux cibles utilisant le même point.

E19s atteint le critère exploratoire. En conservant les positions initiales puis en complétant par les pics locaux, 22/30 dont cinq éloignés, contre 18 avec le modèle hors source et 17 avec la grille. Chaque combinaison émet 88 propositions. À 8/12/16/24 px, combinaison locale 17/22/23/24. Cette combinaison a été décidée sur le même lot.

### E19t • Transfert à des scènes mobiles

[Rapport](../reports/e19t_local_summary.json). Une seule cible annotée en image 7 de chaque source, puis six vues par source. Extraits hors E19j–s mais connus en E18b. Aucune mise à jour. Succès à 8/12/16/24 px pour le premier pic local, les huit pics et la combinaison, identiques : atelier 5/6/6/6, table 0/2/3/6. À 12 px, maintien, maintien + grille et maintien + mouvement donnent zéro. La combinaison échoue au critère de gain. Le premier pic seul donne 8/12, piste intéressante mais fragile. Près de la table il répète (396,132) sur quatre vues consécutives, décalé des annotations. Comparer à un gabarit simple et mesurer la prévision sur des trajectoires inédites avant intégration.

**Ressources.** Linux Python 3.12.16, NumPy 2.3.5, FFmpeg 7.1.6. Deux passes de chacun des cinq bancs : environ 18,87 s CPU cumulées Python et FFmpeg, hors imports, tests et CI. Pics RSS séparés maximaux 78 192 Kio Python et 70 000 Kio FFmpeg. Scores et propositions identiques hors ressources. Aucun poids sauvegardé, aucune mesure électrique. Les temps de résolution des systèmes linéaires excluent la construction des statistiques. Le coût total inclut plusieurs décodages des mêmes sources. Phase 1 ouverte, aucun changement de Tracker, aucun apprentissage JEPA revendiqué.

## 31 décembre 2026 • E19u–z, localisation et prévision après une annotation

[Protocole u–x](E19u-x.md) · [Données u–x](../reports/e19u_local_summary.json) · [Protocole y–z](E19y-z.md) · [Données y–z](../reports/e19y_local_summary.json)

### E19u • Comparaison à accès identique

Les douze positions de la ridge globale sur A et B reproduisent E19t (8 succès contre 6 pour chacun des gabarits). Le reste porte sur trois autres trajectoires fixées avant mesure. Gilet et sac partagent les mêmes images. La voiture change de direction. Les sources étaient connues et les centres approximatifs. Une seule annotation initiale par trajectoire, 24 images suivantes, une mesure toutes les quatre. Les coûts diffèrent malgré le même flux.

| Méthode | Gilet / sac / voiture à 12 px | Succès à 8 / 12 / 16 / 24 px sur 18 | Erreur moyenne | Dernier point moyen |
|---|---:|---:|---:|---:|
| Maintien initial |2 / 3 / 0|3 / 5 / 7 / 12|42,02|65,89|
| Gris fixe |5 / 5 / 2|11 / 12 / 15 / 16|10,43|23,03|
| Gris adaptatif |6 / 6 / 2|11 / 14 / 16 / 18|8,53|11,16|
| Grille fixe |6 / 5 / 4|11 / 15 / 16 / 17|9,64|21,80|
| Grille adaptative |4 / 6 / 3|9 / 13 / 16 / 18|9,31|10,32|
| Ridge globale |5 / 6 / 5|7 / 16 / 17 / 17|13,95|9,76|
| Ridge locale |5 / 6 / 5|7 / 16 / 17 / 17|10,00|9,76|

Critère de supériorité rejeté. Une réussite de plus que la grille fixe à 12 px, mais seulement 7 à 8 px et davantage d'erreur moyenne. Le modèle global confond la cible du gilet à +16, (228,212) au lieu de (124,173), seule erreur >48 px des suiveurs hors maintien. Le modèle local atténue cette erreur. Les gabarits n'utilisent pas les six images antérieures disponibles, la ridge compare à t−6. Aucun contrôle d'identité autonome.

### E19v–x • Prévision, rupture et distracteur

Erreur moyenne en pixels sur 15 prévisions à +4 (maintien du dernier centre → vitesse constante), puis succès sur les neuf vues à partir de +16 en continu et avec interruption simulée.

| Méthode | Maintien → vitesse | Continu → coupure |
|---|---:|---:|
| Gris fixe |12,32 → 13,31|5 → 5|
| Gris adaptatif |13,36 → 12,44|6 → 6|
| Grille fixe |12,62 → 13,01|7 → 5|
| Grille adaptative |15,20 → 14,02|7 → 6|
| Ridge globale |20,63 → 35,37|8 → 7|
| Ridge locale |15,87 → 20,47|8 → 6|

E19v échoue. Le point aberrant détériore deux prévisions successives de la ridge globale. E19w passe de justesse, 7/9 après coupure contre 6/9 au mieux pour les gabarits, perte d'un succès face au flux continu. Très peu de cas. E19x échoue pour la ridge globale : à +24 la voiture passe de (100,92) à (636,196) dans le panneau. Aucun changement pour les autres suiveurs sur ces trois pistes. Sur B, les deux variantes ridge changent quatre sorties, le contexte de droite peut atteindre le panneau à x=432. Le montage teste une distraction artificielle et ne simule pas un changement de fond derrière l'objet.

### E19y • Calcul limité à la fenêtre locale

Sur cinq trajectoires et trois régimes, 325/325 positions exactement identiques à la ridge locale intégrale, y compris les pas non annotés. Contrôle unitaire supplémentaire sur les caractéristiques au bord et au centre. Temps CPU cumulé (apprentissage initial inclus, décodage exclu) de 8,901 à 1,341 s puis de 8,830 à 1,311 s au second passage. Réduction de 84,9 % puis 85,2 %. Le gabarit gris adaptatif prend 0,178 puis 0,177 s. Garder la version accélérée pour les comparaisons locales, environ 7,5 fois plus coûteuse que ce témoin. Aucun gain attribué à la recherche globale. La généralisation de la fonction features aux dimensions multiples de huit conserve les opérations d'E19n sur le format initial.

### E19z • Prévision robuste

La médiane des pentes échoue pour la ridge locale. Erreur moyenne 22,84 px contre 20,47 en vitesse simple et 15,87 en maintien. Par trajectoire, vitesse simple → robuste : gilet 33,53 → 40,17, sac 8,42 → 6,90, voiture 19,47 → 21,46. Sur la ridge globale 35,37 → 37,33. Sur le gabarit adaptatif 12,44 → 12,13 en moyenne mais deux pistes sur trois régressent. Pas de remplacement. Diagnostic après consultation des scores u–x.

### Ressources et décision

Linux Python 3.12.16, NumPy 2.3.5, FFmpeg 7.1.6. Deux exécutions de chacun des deux bancs, positions et erreurs reproduites à l'identique. Environ 87,31 s CPU cumulées Python et FFmpeg, hors imports, tests et CI. Pics RSS séparés maximaux 75 316 Kio pour Python et 75 316 Kio pour les processus enfants, sans addition. Les bancs conservent les images décodées pour les comparaisons et ne mesurent pas la mémoire minimale en flux. Pas de mesure électrique. Régression supervisée à 126 coefficients par amorce, aucune mise à jour après initialisation pour la ridge. Aucun entraînement JEPA. Ne pas promouvoir le modèle global, ne pas ajuster de nouvelles variantes aux trois pistes. Phase 1 ouverte.

## 31 décembre 2026 • E20a–h, quand faut-il se taire ?

**E20a–d** · [plan](E20a-d.md) · [mesures](../reports/e20a_local_summary.json). Sur chaque ligne, absences détectées et alertes en présence. Les intervalles de sortie partielle sont parcourus sans entrer dans ces comptes.

| Cible | Adaptatif simple | Initial simple | Adaptatif confirmé | Initial confirmé |
|---|---|---|---|---|
| Vis |0/10, 2/16|10/10, 15/16|0/10, 1/16|10/10, 13/16|
| Pomme |0/10, 0/23|0/10, 0/23|0/10, 0/23|0/10, 0/23|
| Bouteille |4/10, 0/29|10/10, 23/29|3/10, 0/29|10/10, 22/29|
| Voiture rouge |2/2, 0/8|2/2, 0/8|2/2, 0/8|2/2, 0/8|
| A, présence |0/24|0/24|0/24|0/24|
| B, présence |3/24|24/24|2/24|23/24|

E20a et b échouent. La confirmation réduit les fausses alertes de l'amorce de 15 à 13 sur 39, rappel 10/20. E20c, retard zéro sur les deux sorties avec l'amorce confirmée, mais alerte déjà fréquente sur la bouteille. E20d conserve les six points justes de A et supprime les six erreurs de B, au prix d'une alerte quasi permanente sur B où le gabarit gris initial est uniforme. Les deux objectifs divergent. Le maintien initial réussit 2/24 points au total, le suivi adaptatif 11/24, tous deux manquent les 32 absences. Toujours absent refuse les 124 présences. Le cosinus initial reste proche de 0,81 après le départ de la pomme, compatible avec une confusion avec la ligne du tapis.

**E20e–g** · [plan](E20e-g.md) · [mesures](../reports/e20e_local_summary.json). Réemploi exploratoire après analyse. Bons points à 12 px avant filtre, puis absences signalées sur 32 et fausses alertes sur 124 présences.

| Modèle | Vis | Pomme | Bouteille | Rouge | A | B | Absences | Fausses alertes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gris adaptatif sans filtre |0|1|2|2|6|0|0|0|
| Gris ±20 |0|1|0|2|6|0|27|15|
| Gris ±40 |4|3|0|1|6|0|27|0|
| RVB ±20 |0|1|0|2|6|0|31|15|
| RVB ±40 |4|3|0|2|6|1|29|1|

E20e satisfait en gris et RVB, même plafond de 441 candidats, pas doublé, effectif réel variable aux bords. E20f rejeté. RVB large signale 10/10 sur la pomme contre 8/10 en gris, 10/10 sur la vis et 2/2 sur la voiture dès la première absence. Sur la bouteille seulement 7/10, retard trois images, aucun des trois points correct. Sur A une bonne position supprimée et sur B cinq erreurs émises. Le filtre laisse passer 15 bonnes positions sur les 16 obtenues. E20g satisfait en moyenne. Sur les 12 points des sorties, RVB large passe de 83,63 à 35,95 px avec extrapolation, contre 144,59 à 118,35 pour le gris adaptatif. Sur les 12 points témoins, 24,64 à 23,83 contre 25,46 à 25,15. Dégradation sur B et sur la bouteille.

**E20h** · [plan](E20h.md) · [mesures](../reports/e20h_local_summary.json). RVB large après filtre contre gris adaptatif brut, puis erreur prédictive RVB en px.

| Cible | Bons points RVB | Gris adaptatif | Alertes en présence | Maintien | Vitesse |
|---|---:|---:|---:|---:|---:|
| Chou-fleur |1/3|1/3|0/17|102,7|44,0|
| Orange |3/3|0/3|0/15|111,4|42,5|
| Gilet |6/6|6/6|0/24|9,9|10,1|
| Sac |5/6|6/6|4/24|4,5|6,9|
| Voiture grise |2/6|2/6|1/24|25,3|22,1|

17/24 contre 15/24, mais les quatre variantes à erreur absolue manquent les dix images sans chou-fleur. Le sac dépasse aussi 10 % de fausses alertes. L'extrapolation réduit l'erreur de 36,67 à 20,58 px sur les 24 points, surtout grâce au tapis. Les deux objets du tapis partagent le décor, les autres scènes étaient déjà connues. Une seule nouvelle sortie, points manuels approximatifs, images corrélées, aucune estimation fiable d'un taux en population.

**Coût et décision.** [Reproduction](VISUAL.md), Python 3.12.16, NumPy 2.3.5, FFmpeg 7.1.6. Aucun entraînement statistique ni graine, gabarit absolu de 144 ou 432 valeurs int16. Deux exécutions identiques par banc hors ressources. CPU Python + FFmpeg en secondes sur un passage, 0,239 + 2,043 puis 0,664 + 2,302 puis 0,613 + 4,285. Pics RSS séparés au plus 36 076 et 62 320 Kio. Sur e–g, mises à jour seules RVB large 0,136 s contre 0,073 s adaptatif, hors conversion et décodage. Aucun changement par défaut. E20i devra séparer contraste avec le décor et qualité de localisation. Phase 1 ouverte, aucun apprentissage JEPA intégré démontré.

## 31 décembre 2026 • E20i–o, prévoir une sortie et vérifier une absence

**E20i–k** · [plan](E20i-k.md) · [rapport](../reports/e20i_local_summary.json). Les 308 positions et coûts historiques RVB large sont reproduits exactement. À 36 points conservés sur 48, A laisse 11 erreurs, D en laisse 9 et max(A,D) en laisse 10. Hors tapis, respectivement 10, 7 et 8 sur 29 conservés parmi 39. Le gain exigé du maximum échoue sur le total. Aucune des 14 amorces ne franchit le seuil de fragilité, donc ce mécanisme reste non évalué sur cas positif.

| Lot et règle | Absences signalées | Fausses absences | Incertitudes en présence | Bons / mauvais points émis |
|---|---:|---:|---:|---:|
| Onze pistes, A |29/42|6/228|0|32 / 13|
| Maximum |29/42|32/228|0|28 / 10|
| Bord seul |41/42|16/228|0|30 / 14|
| Trois états |29/42|0/228|32|28 / 10|
| Trois pistes réservées, A |0/6|9/66|0|10 / 1|
| Maximum |0/6|10/66|0|10 / 1|
| Bord seul |6/6|6/66|0|9 / 1|
| Trois états |0/6|0/66|10|10 / 1|

E20j et k rejetés. Trois états continue à émettre les 13 positions manquées en absence sur les onze pistes et les six sur le haut bleu. Le bord seul signale déjà l'absence pendant les six images positives du haut bleu. L'incertitude sur le bonnet coûte une bonne localisation par rapport au suivi brut. Les pistes J et S ne comportent aucune absence.

**E20l–m** · [plan](E20l-m.md) · [rapport](../reports/e20l_local_summary.json). Sur 14 pistes désormais connues, toutes les positions restent internes au même suivi. Préfixes des montages identiques aux originaux.

| Règle | Absences | Fausses absences | Bons / mauvais émis | Fausses alertes sur montages |
|---|---:|---:|---:|---:|
| Bord seul |47/48|22/294|39 / 15|48/144|
| Prévision persistante |47/48|0/294|45 / 16|38/144|
| Annulation au retour |24/48|0/294|45 / 16|27/144|

L'annulation principale échoue sur la vis (5/10), la pomme (7/10), la bouteille (2/10) et le haut bleu (0/6). Le suivi peut retourner vers l'intérieur après avoir perdu la cible. La persistance échoue sur quatre montages, arrêt et retour de la vis et du haut bleu. Les quatre autres cibles ne sollicitent pas le bord dans ces montages.

**E20n** · [plan](E20n.md) · [rapport](../reports/e20n_local_summary.json). Les six premières prévisions sont confirmées. La recherche tangentielle donne les mêmes décisions. Aucune prévision sur les huit témoins continus. Les alertes sur les montages E20m passent de 38 à 16/144, les deux montages du haut bleu échouent encore (8/12 chacun). Sur les arrêts et retours au déclenchement, 116/144 deviennent 0/144. Les six cibles sont encore au moins partiellement visibles au déclenchement, la bouteille est réduite à un fragment au bord supérieur. Les deux montages de la vis sont partagés avec E20m. Un arrêt exactement au déclenchement fournit une copie identique, contrôle artificiel favorable. Aucun gain prouvé sur des arrêts naturels.

**E20o** · [plan](E20o.md) · [rapport](../reports/e20o_local_summary.json). Indices des images, le signe négatif signifie une alerte en avance sur la première absence certaine. Décalages par rapport aux annotations conservatrices, pas à une vérité physique parfaite.

| Cible | Alerte | Absence certaine | Écart | Images absentes signalées | Alertes si arrêt après confirmation |
|---|---:|---:|---:|---:|---:|
| Vis |23|24|−1|10/10|12/12|
| Pomme |33|34|−1|10/10|12/12|
| Bouteille |36|35|+1|9/10|exclue|
| Voiture rouge |49|60|−11|2/2|9/12|
| Chou-fleur |87|89|−2|10/10|12/12|
| Haut bleu |11|17|−6|6/6|7/12|

À la première alerte, la voiture, les deux aliments et le haut sont encore partiellement visibles, la vis en limite de champ laisse une trace ambiguë. La bouteille de gauche est déjà sortie à la confirmation. Le décompte primaire excluait 48 images de transition dont 21 avec alerte. Sur les cinq arrêts tardifs admissibles, 52/60 alertes déduites de la persistance. Le score de 47/48 porte sur des images corrélées de six sorties, il ne mesure ni précision temporelle ni capacité de réapparition. Critères rejetés. Aucune intégration par défaut.

**Ressources.** [Reproduction](VISUAL.md), CPU Python 3.12.16 et NumPy 2.3.5, FFmpeg 7.1.6. Aucun poids entraîné ni tirage aléatoire. Deux exécutions identiques par banc hors ressources. Un passage, CPU Python + FFmpeg en secondes, i 0,956 + 8,164 dont 0,471 de suivi et vérification, l 0,554 + 1,858, n 0,060 + 1,090, o 0,001 + 0. RSS maximal observé séparément 36 168 et 61 868 Kio. Les temps de relecture de traces ne mesurent pas une inférence autonome. E20p devra mesurer la visibilité résiduelle jusqu'au bord et tester le retour de la cible. Phase 1 ouverte.

## 31 décembre 2026 • E20p–w, visibilité résiduelle et rentrée

**Rectificatif E20o.** Les [mesures originales](../reports/e20o_local_summary.json) donnent 12 + 12 + 9 + 12 + 7 = 52 fausses alertes sur 60, et non 50. Somme corrigée dans le journal, la mémoire et le rappel du plan p. Aucun seuil, score individuel ou verdict changé.

**E20p–r** · [plan](E20p-r.md) · [rapport](../reports/e20p_local_summary.json). Les six échéances sont reproduites. Les huit autres pistes restent sans prévision. Nombre d'images déclarées absentes, donc une valeur basse est souhaitée sur les arrêts, inversions et présences. Transitions conservées séparément.

| Vérification | Absences /48 | Présences /294 | Transitions /48 | Arrêts /60 | Inversions tardives /60 | Retour complet /105 | Pomme absente, suite /37 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Persistance |47|0|21|52|52|105|37|
| Changement |45|0|4|0|45|77|28|
| Couleur |35|0|8|0|29|50|33|
| Jointe |41|0|9|0|40|74|33|

E20p échoue malgré moins d'alarmes en transition. La règle jointe détecte vis 10/10, pomme 10/10, bouteille 9/10, voiture 2/2, chou-fleur 10/10, haut bleu 0/6. Le repli sur la couleur près du bord confond le haut et le fond. Le changement seul perd une des deux images de la voiture. E20q réussit sur arrêts et réagit pendant cinq traversées inverses sur six après une absence détectée. Elle perd ensuite la cible revenue à l'intérieur. Les cinq arrêts répètent des pixels identiques, sans bruit ni variations d'éclairage. E20r échoue de peu, 33/37 soit 89,2 %, seuil 90 %.

**E20s** · [plan](E20s-u.md) · [rapport](../reports/e20s_local_summary.json). La première correspondance suffit pour supprimer toutes les alertes au retour mais ne laisse que 22/48 absences détectées. Exiger un mouvement intérieur conserve les 41/48 et 33/37, aucune alerte sur les arrêts, 1/60 sur les inversions tardives et 1/105 après retour complet. Six déclenchements sur les six retours inversés, quatre sur les cinq inversions tardives. Les deux erreurs restantes concernent la vis. Critère relatif satisfait. Le haut bleu a un déclenchement au retour complet sans alarme préalable, donc aucune preuve de récupération pour lui. Réutilisation des mêmes images à rebours. La levée définitive ne teste pas une seconde sortie.

**E20t–u.** Dans la région du gilet jaune, toujours visible accepte 16/16 présences et les 9 masquages, l'erreur moyenne rejette tout. La fraction colorée accepte 6/7 et 9/9 présences, rejette les 4 et 5 images masquées, réagit à 277 et 315. Elle répond aussi sur 24/25 images de la région concurrente. La visibilité locale est mesurable, l'identité reste indéterminée. Sur le nouveau témoin M, les deux tests d'apparence acceptent 61/61 images du tissu et 0/61 du mur. Aucun déplacement hors champ sur M.

**E20v** · [plan](E20v.md) · [rapport](../reports/e20v_local_summary.json). Les trois entrées en temps direct avec symétrie spatiale sont signalées à t3, t4 et t59. La première correspondance accepte deux leurres sur quatre et la direction seule un sur quatre. Le passage du brocoli déclenche un faux retour du chou-fleur à t19, avec des candidats dans le décor clair. Critère rejeté.

**E20w** · [plan](E20w.md) · [rapport](../reports/e20w_local_summary.json). Sur le faux retour t18–19, erreur moyenne 0,1875 sans déplacement contre 0,4444 avec déplacement. Le contrôle élimine ce déclenchement. Bilan 3/3 et 0/4, mêmes instants positifs, 41/48 et 33/37 absences, 0/60, 1/60 et 1/105 alertes sur les trois montages. Critères locaux satisfaits sur les cas ayant motivé la correction. Les images d'amorce sont postérieures aux entrées dans le film source. Aucune mesure indépendante de réidentification, aucune séquence continue avec sortie puis rentrée réelle de la même cible. Le prototype par défaut reste inchangé.

**Ressources.** [Reproduction](VISUAL.md). Déterministe sans entraînement, Python 3.12.16, NumPy 2.3.5, FFmpeg 7.1.6. Deux passages identiques hors ressources pour chacun des quatre bancs. CPU Python + FFmpeg en secondes par passage, p 0,662 + 8,816, s 0,643 + 5,339, v 0,169 + 2,322, w 0,158 + 2,295. Pics séparés 37 040 et 62 612 Kio. Les temps comprennent relectures et montages, sans prétention de débit en production. E20x devra évaluer une rentrée naturelle avec distracteur et erreur de position. Phase 1 ouverte.

## 1er janvier 2027 • Rentrée naturelle avec deux manches semblables

**E20x** · [plan et source](E20x-z.md) · [mesures](../reports/e20x_local_summary.json). Film inédit pour le banc, repère distal d'une manche, 56 images consécutives dont l'amorce. Huit images de sortie partielle ou ambiguë et treize de rentrée partielle ou ambiguë. La personne reste en partie visible. Le nouvel assemblage en flux reproduit les décomptes E20w sur les six sorties connues (10, 10, 9, 2, 10, 0) et la même absence de déclenchement de retour sur celles-ci. Contrôle de concordance des totaux et événements, sans comparaison de chaque pixel.

| Règle | Présence avant /11 | Sortie partielle /8 | Absence /17 | Rentrée partielle /13 | Présence finale /6 |
|---|---:|---:|---:|---:|---:|
| Alertes persistantes |0|4|17|13|6|
| Alertes après contrôle de bande |0|0|9|5|1|
| Alertes après vérification E20w |0|0|9|5|1|

Prévision à 118 vers la gauche, confirmée pour 130. Le contrôle de bande réduit les fausses absences finales mais manque huit absences. Ni le premier candidat, ni le mouvement, ni sa vérification ne donnent de retour. La première erreur de localisation après récupération est donc indisponible. Le suivi RVB forcé réussit 4/5 avant, erreur moyenne 8,94 px, puis 0/6 et 226,18 px. Le maintien donne 0/5 et 0/6 avec 30,39 et 89,14 px. L'absence de confusion déclarée ne mesure pas une capacité d'identification quand le système ne répond jamais.

**E20y–z.** Avec le vrai bord et la date 134, aucun retour et 0/6 candidat correct aux deux hauteurs fournies. Aux deux centres annotés, la distance RVB préfère la bonne manche 6/6 et la couleur moyenne aussi 6/6, aucune égalité. À 25,5, aucune acceptation de la cible par la distance RVB et 3/6 par la moyenne, aucun leurre accepté. Les deux critères conjoints échouent. Centres exacts fournis uniquement à ces diagnostics, bornés à x ≥ 24.

**E21a–b** · [plan](E21a-b.md) · [mesures](../reports/e21a_local_summary.json). Analyse exploratoire du même film. Le meilleur point sans seuil est évalué sur les six présences finales.

| Grille | Candidats par image | Cible accessible à 12 px | Bon point | Sur le leurre | Erreur moyenne |
|---|---:|---:|---:|---:|---:|
| Locale |675|3/6|0/6|0/6|97,02 px|
| Toute hauteur |2 133|6/6|1/6|0/6|47,72 px|

À 164 le meilleur point large est à 12,37 px, légèrement au-delà du critère, à 165 à 8,06 px puis à plus de 53 px sur les quatre suivants. La grille large modifie aussi la phase verticale d'un pixel. Aucun retour validé par le mouvement sur la grille large, même sans seuil. Le meilleur coût de présence est inférieur à celui d'absence sur 96/102 paires en local et 102/102 en large. Ces paires partagent les mêmes 23 images, excluent les transitions et ne sont pas indépendantes. Cette séparation rétrospective ne donne ni position fiable ni seuil transférable. Critères rejetés, arrêt des réglages sur cet extrait.

**Coût et limites.** [Exécution](VISUAL.md), Python 3.12.16, NumPy 2.3.5, FFmpeg 7.1.6. Aucun poids entraîné ni tirage aléatoire. Deux exécutions identiques hors ressources. Sur un passage CPU Python et FFmpeg, 1,230 + 5,728 s pour E20x–z avec les six contrôles, 0,514 + 1,124 s pour E21a–b. Pas de LiveExit seuls 0,130 s pour 55 images après amorce, hors décodage et initialisation. Pics RSS séparés 30 464 et 67 228 Kio. Annotations manuelles approximatives, une seule rentrée, vêtement déformable. Aucun changement de comportement par défaut. E21c sur d'autres films, phase 1 ouverte.
