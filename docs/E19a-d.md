# E19a–d • Deux croisements horizontaux réels et deux témoins

31 décembre 2026, plan figé après inspection visuelle et avant scores. Objectif limité à des trajectoires locales anonymes de vêtements. Aucun visage utilisé comme repère, aucun média redistribué.

- P, [vidéo de démonstration de ByteTrack](https://github.com/FoundationVision/ByteTrack/blob/main/videos/palace.mp4). Dépôt sous [MIT](https://github.com/FoundationVision/ByteTrack/blob/main/LICENSE) pour le logiciel, licence autonome de la vidéo non établie. Source publique consultée pour évaluation locale uniquement. [Zhang et al., ByteTrack, arXiv:2110.06864](https://arxiv.org/abs/2110.06864) motive la distinction détection/association, sans reproduction du modèle ni comparaison de performances.
- H, [Intel IoT DevKit, couloir](https://github.com/intel-iot-devkit/sample-videos/blob/master/preview/face-demographics-walking.gif), [CC BY 4.0](https://github.com/intel-iot-devkit/sample-videos/blob/master/LICENSE). Les autres aperçus Intel consultés n'ont pas fourni de croisement horizontal aussi net. Une inversion partielle en magasin est réservée.
- FFmpeg RGB 640×360, images depuis zéro, temps en images. Centres approximatifs du vêtement sur le torse (x,y). Ordre des colonnes fixé par la vue de départ, à trier par x avant chaque comparaison. C1 et T1 partagent une trajectoire. Les deux croisements utilisent le même vêtement brun. Les résultats ne sont pas indépendants. Choix visuel de paires lisibles, sans optimisation des seuils.

| Épisode | Images (amorce, départ, retour, futur) | Piste gauche au départ | Piste droite au départ |
|---|---|---|---|
| C1 P |234,240,264,270|brun 423,195 428,195 431,192 431,192|gris 508,198 475,198 343,196 315,185|
| C2 P |282,288,312,318|brun 430,193 431,194 438,195 438,196|marine 592,244 553,244 302,243 251,242|
| T1 P |234,240,264,270|ocre 79,224 87,222 119,204 126,200|gris 508,198 475,198 343,196 315,185|
| T2 H |2,8,26,32|clair 359,222 337,227 271,244 249,248|foncé 436,207 423,209 402,230 394,232|

**E19a.** Deux vues seulement pour l'apparence. Centres manuels, carrés de 48 px, gris, miroir E18b, D4 et polaire E18w sur le même carré entier. Seuils 0,60 et 0,15 gelés. Témoins ordre x, position euclidienne (somme des carrés), vitesse constante depuis amorce et départ. Hypothèse utile si une apparence accepte ≥3/4 dont les deux croisements, sans erreur, et bat la vitesse sur le total. Rapporter choix forcés, abstentions, erreurs, y compris si le mouvement suffit. Contrôle simple de couleur, médiane RGB par canal sur le carré, affectation minimisant la somme des distances euclidiennes, forcée, égalité en faveur de l'ordre. Aucune identité ni coordonnée absolue dans les signatures.

**E19b.** Même protocole avec décalage indépendant des centres départ/retour de 8 px dans une direction cardinale, graines 1901–1905, 12 essais par épisode et graine. Garder l'amorce exacte. Robustesse si ≥90 % de succès sur chaque épisode et ≤5 % d'erreurs sur le total. Sensibilité aux annotations, pas de scènes supplémentaires.

**E19c.** Sans point manuel ni fond vide, contrôle de détection par différence absolue 35 contre image t−6 à chaque départ et retour, regions inchangé, image entière. Exiger exactement deux centres à ≤12 px chacun sur ≥7/8 vues d'épisodes et deux vues complètes dans les deux croisements. Rapporter les vues uniques et l'association si disponible. Des personnes supplémentaires sont présentes, ce test strict mesure l'aptitude à fournir directement la paire ciblée et non la précision d'un détecteur généraliste. La référence contient des objets et la caméra peut bouger.

**E19d.** Avec amorce manuelle uniquement, deux LocalTrack E18b (α=0 et 0,25), toutes les images jusqu'au retour. Comparer les erreurs par piste au départ et au retour, réussite si les deux points sont à ≤12 px de leurs cibles respectives. Prévoir à +6 par vitesse des six dernières images, contre maintien. Préférer l'adaptation si plus de paires réussies au retour et prévision moyenne meilleure que le gel et le maintien adaptatif. Rapporter aussi une extrapolation manuelle départ→retour, pour distinguer dérive et limite du mouvement. Le suivi continu reçoit plus de vues que E19a.

Aucun apprentissage. Publier les échecs et le coût CPU/mémoire. Phase 1, aucun changement par défaut.
