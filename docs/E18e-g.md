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