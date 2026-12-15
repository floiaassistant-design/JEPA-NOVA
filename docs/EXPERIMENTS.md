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
