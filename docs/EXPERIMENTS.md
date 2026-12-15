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
