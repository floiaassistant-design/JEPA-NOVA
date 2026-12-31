# E20a–d • Perte de cible, plan du 31 décembre 2026

E18b–d et E19u ont montré les risques de réponse forcée et de dérive. Hypothèse nouvelle, une mémoire intacte de l'amorce peut révéler l'absence même lorsque le suivi adaptatif apprend le décor. Contexte méthodologique sur les disparitions, [Lukežič et al., 2019](https://arxiv.org/abs/1906.08675). Métriques propres, aucune reprise de code ou données de l'article.

Extraits réels des [aperçus Intel](https://github.com/intel-iot-devkit/sample-videos/tree/master/preview), [CC BY 4.0](https://github.com/intel-iot-devkit/sample-videos/blob/master/LICENSE). Noms suivis de -detection.gif. Indices depuis zéro à 640×360. Annotation visuelle avant scores. La présence signifie identifiable dans le champ même si une main couvre une partie. Exclure du décompte l'amorce et l'intervalle de transition entre dernière présence retenue et première absence certaine, garder toutes les images pour le calcul. Ignorer les ombres. Réserve interne au protocole, médias inspectés, aucune validation externe.

| Lot | Cible | Amorce t et xy | Présente jusqu'à | Absente de…à | Contrôles xy successifs |
|---|---|---|---|---|---|
| développement | bolt-multi-size, tête |5 (115,44)|21|24–33|pas 4 (240,44) (355,44) (480,44) (606,44)|
| développement | fruit-and-vegetable, pomme |6 (558,226)|29|34–43|pas 6 (435,226) (306,226) (175,226)|
| transfert | bottle, gauche corps |0 (98,210)|29|35–44|pas 7 (98,210) (98,210) (98,210) (90,186)|
| transfert | car, rouge centre |30 (330,218)|38|60–61|pas 4 (325,169) (320,113)|
| témoins | A et B de E19t |7|31|aucune|[E19u](E19u-x.md), pas 4|

**E20a.** LocalTrack adaptatif 0,25 inchangé. Sur ses positions comparer le cosinus gris centré avec le modèle précédent et avec l'amorce. Alerte sous 0,60, abstention en sortie uniquement. Références toujours présent (suivi et maintien initial) et toujours absent. La mémoire fixe doit améliorer le rappel d'absence à taux de fausses alertes ≤10 %.

**E20b.** Exiger deux faibles scores consécutifs pour réduire les fausses alertes, reprise immédiate dès score suffisant. Retenir comme candidat principal fixé à l'avance la mémoire initiale à deux images. Exiger moins de fausses alertes que sur une image et au moins 80 % de rappel sur développement.

**E20c.** Transférer toutes les règles sans ajustement. Critère pratique par sortie, rappel ≥80 %, fausses alertes ≤10 %, première alerte en absence sous deux images (retard 0 ou 1, nul si alerte déjà active, manquant si aucune). La voiture offre seulement deux images absentes. Aucune moyenne ne doit masquer cet effectif.

**E20d.** Sur chaque témoin exiger ≤10 % de fausses alertes de présence. Séparément sur les points annotés de chaque lot compter positions à ≤12 px conservées, mauvaises positions émises et supprimées, erreurs moyennes avant filtre face au maintien. Pour retenir le filtre, préserver tous les bons points et supprimer au moins la moitié des mauvais sur les témoins en plus des critères de sortie. Mesurer CPU et RSS. Calcul déterministe sans entraînement, répéter pour vérifier les sorties. Aucun réglage après lecture.
