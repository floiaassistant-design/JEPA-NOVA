# JEPA-NOVA · Bilan scientifique du 30 décembre 2026

**Décision : passer à un petit prototype visuel évalué de bout en bout.**
Conserver les témoins simples. Suspendre les séries de variantes isolées
jusqu'à ce que le prototype permette de mesurer la contribution de
chaque composant. Aucun entraînement à grande échelle à ce stade.

## Où en est le projet ?

Le [prototype 0.1](../README.md) prédit déjà une représentation
visuelle à partir d'une image et d'une commande discrète. D'autres
expériences ont assemblé des composants par paires. Il manque encore
une démonstration commune sur des entrées réelles inédites, avec
un avantage mesuré sur la qualité **et** le coût. Aucun résultat
actuel ne permet de donner un pourcentage d'achèvement, de conclure
à une supériorité générale ou de chiffrer une économie d'électricité.

| Question | Ce que les essais établissent | Décision |
|---|---|---|
| Peut-on prévoir plusieurs pas ? | [E1c](../reports/e1c.json) passe de 97,74 % à un pas à 46,90 % à quatre sur la grille simulée. | Mesurer séparément chaque horizon. Garder la copie et la vitesse constante comme témoins. |
| Le son et l'image se complètent-ils ? | E7k ne confirme pas E7j. Pour [E12r](../reports/e12r.json), 13 anticipations sur 102 coûtent 8,45 fausses alertes par minute. | Conserver la voie audio seule. Comparer à budget de fausses alertes égal. E12s reste suspendu. |
| La fusion est-elle déjà testée ? | [E15b](../reports/e15b_local_summary.json) combine vision et capteurs simulés. Avec inertie, erreur de représentation réduite de 16,38 % face à la vision, mais de 0,91 % seulement face à la fusion non corrigée. | Conserver les deux comparaisons. Ne pas attribuer les 16,38 % à la correction. |
| La mémoire aide-t-elle sur du réel ? | [E16p](../reports/e16p_local_summary.json) gagne 6,67 % face au mélange fixe sur régimes simulés. Sur [quatre vidéos](../reports/e16q_local_summary.json), elle perd de 0,03 à 4,38 % face à la règle locale sans mémoire. | Garder E16n comme candidat visuel léger. Ne pas activer la mémoire par défaut. |
| Peut-on repérer un demi-tour ? | [E17d](../reports/e17d_local_summary.json) : 240/240 détections à 12 pixels d'écart mais 35 fausses alertes sur 240 poursuites. | Un signal de scène ne dit pas quel objet a tourné. Ne pas en déduire une identité. |
| Peut-on retrouver un objet ? | [E17i](../reports/e17i_local_summary.json) réussit la réflexion simulée. [E17m](../reports/e17m_local_summary.json) montre la limite d'une décision sélective. | Tester la description spatiale avec des positions estimées. Les carrés isolés sur fond noir simplifiaient l'extraction. |

Les commandes d'E2, les sons d'E3 et les cartes d'E4 restent
artificiels. La compréhension du langage naturel, la planification
dans un environnement ouvert et l'apprentissage audiovisuel conjoint
restent à démontrer. La [carte scientifique](KNOWLEDGE.md) conserve
les pistes écartées et les conditions de réouverture.

## Quelle valeur donner à une abstention ?

Recalcul sur les cinq graines de chaque rapport. La décision forcée
utilise la même comparaison miroir et tranche sur tous les cas.

| Banc | Bonnes réponses forcées | Bonnes réponses sélectives | Erreurs sélectives | Abstentions |
|---|---:|---:|---:|---:|
| [E17l](../reports/e17l_local_summary.json) | 1 111 / 1 280 | 739 | 0 | 541 |
| [E17m](../reports/e17m_local_summary.json) | 1 052 / 1 280 | 254 | 2 | 1 024 |

Sur E17m, 99,22 % des réponses rendues sont justes, soit 19,84 %
des demandes résolues correctement. Sur les 1 024 cas écartés,
la règle forcée aurait eu 798 bonnes réponses et 226 erreurs.

Si une erreur coûte 1, une bonne réponse 0 et une abstention un
coût constant c, le mode sélectif est préférable quand
**c < (erreurs forcées − erreurs sélectives) / abstentions**.
Les points d'égalité observés sont 169/541 = 31,24 % sur E17l et
226/1 024 = 22,07 % sur E17m. Ce sont des calculs rétrospectifs
sur deux distributions synthétiques. Le coût réel dépend de la
possibilité de demander une nouvelle image et du retard induit.
Conserver les deux modes tant que ce coût n'est pas défini.

## Prochain jalon proposé, non lancé

1. **E17n, localisation.** Mesurer d'abord la réassociation avec
   fenêtres exactes puis décalées, à textures et mouvements identiques.
   Geler les règles 6×6 et miroir. Mesurer aussi la perte d'objets.
2. **Assembler un essai visuel commun.** Sur les mêmes séquences,
   extraire des régions à partir des pixels, proposer les associations
   par mouvement, puis comparer mouvement seul, apparence seule et
   combinaison. Produire une identité ou une abstention après
   réapparition. Réserver la vérité terrain à l'évaluation. Évaluer
   la prévision de la prochaine position séparément du suivi.
3. **Décider sur un lot réservé.** Fixer les seuils avant mesure.
   Compter les identités échangées, objets manqués, bonnes réponses
   sur le total, couverture, erreur de position et latence médiane
   et au 95e centile, décodage compris. Rapporter le pic mémoire et
   le CPU sur la même machine. Comparer à couverture et coût égaux.
   Confirmer ensuite sur des vidéos inédites annotées, séparées
   par source. Si la combinaison n'aide pas, conserver le meilleur
   témoin simple et consigner la cause avant toute nouvelle variante.

Ce jalon teste l'utilité des briques visuelles. Pour relier ensuite
ce travail à JEPA, comparer une prédiction de représentation future
avec et sans ces indices sur le même lot réservé. Mesurer la diversité
des représentations et le bénéfice sur une tâche observable avant
d'introduire une autre modalité.

## Portée de la revue

État après [PR 130](https://github.com/floiaassistant-design/JEPA-NOVA/pull/130).
Relecture du [journal](EXPERIMENTS.md), des [protocoles](RESEARCH.md)
et de la synthèse historique. Lecture structurée des 39 rapports locaux
E16a–z et E17a–m, ainsi que d'E15b, E15g et E15j. Sur les 39,
15 portent un verdict positif, 22 un verdict négatif et 2 n'ont
pas de verdict global (E16g et E16i). Ces verdicts portent sur des
hypothèses différentes, dont certains diagnostics de défaillance.
Ils ne mesurent pas la précision globale du système. Aucun nouveau
score expérimental et aucune reproduction intégrale des anciens bancs
dans cette revue.
