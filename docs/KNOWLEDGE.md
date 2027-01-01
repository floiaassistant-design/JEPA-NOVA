# Mémoire scientifique — JEPA-NOVA

**Dernière revue documentaire : 1er janvier 2027, jusqu'à E21b (mesure locale) inclus.**
Source de cette synthèse : [journal](EXPERIMENTS.md) (blob `82f168068476daf70774c817d6afe9a9b1237cbe`, 6 404 lignes lors de la revue E14a), [protocoles](RESEARCH.md), [rapports](../reports/) et [README](../README.md). Synthèse sélective par familles, non exhaustive essai par essai ; E14b mesuré localement, sans reproduction CI de ses scores. Le journal et les rapports font foi en cas de divergence.

## 1. Objectif et état réel

Explorer une perception prédictive multimodale sobre, capable à terme de traiter des flux continus, de garder les informations utiles et de prévoir plusieurs futurs possibles. **Aucune architecture JEPA-NOVA intégrée, générale ou supérieure à l'état de l'art n'est validée.** Des modules et des références légères ont été étudiés séparément. Ne pas confondre un résultat obtenu sur un simulateur, une relecture de vidéo réelle, une reproduction CI, une validation indépendante, un système temps réel et une mesure énergétique.

Statuts : **mesuré** = résultat dans le protocole indiqué ; **rejeté** = critère prédéfini non atteint, pas impossibilité universelle ; **prometteur** = piste à confirmer ; **bloqué** = pas de résultat utilisable ; **proposé** = hypothèse non testée dans ce cadre.

## 2. Carte des acquis et des limites

| Famille / références | Ce que les essais ont appris | Portée et décision |
|---|---|---|
| E0–E1d, [E0c](../reports/e0c.json), [E1c](../reports/e1c.json) | E0c : encodage périodique appris 99,69 %, fixe 98,13 %, matrices libres 3,44 % sur trajets réservés. E1c : diagonale 97,74 % à un pas, 46,90 % à quatre. | Mesuré en grille synthétique ; géométrie fournie. Séparer identifiabilité, apprentissage et accumulation d'erreurs. Pas de généralisation visuelle. |
| E2a–o, [E2f](../reports/e2f.json), [E2k](../reports/e2k.json) | Contexte, masquage et démonstrations permettent certains transferts de commandes ; la vérification sélective E2k économise environ 27 % d'exemples face à neuf vérifications pour 0,28 point de précision perdu. | Commandes artificielles et règles fournies ; pas de modèle de langage général. Les erreurs corrélées peuvent rendre l'accord trompeur. |
| E3a–r, [E3i](../reports/e3i.json), [E3o](../reports/e3o.json) | Les candidats harmoniques et les contrôles de fréquence améliorent certaines lectures de tons ; E3o privilégie 80 échantillons fixes : la sélection plus coûteuse ne justifie pas son gain. | Sons synthétiques et conventions de déplacement imposées ; pas de validation sur parole naturelle. |
| E4a–n (journal, section E3r/E4) | Exploration de navigation, observation de retour, vérifications, obstacles et passages temporaires. E4f : +4,87 points de réussite sélective, sous le seuil de +5. | Cartes et règles simulées ; le budget, le délai et la dérive comptent. Ne pas assimiler à la robotique réelle. |
| E1e–m, E1v–j, [E1vj](../reports/e1vj.json) | Perception sur chiffres et transfert exploratoire à des vidéos ; E1v-j filtre les fausses coupes sur les contrôles et retrouve 17/17 coupes sur trois extraits réutilisés. | Critères locaux atteints mais cadrage modifié ; aucune mesure de prédiction E1v-j, validation indépendante nécessaire. |
| E6, journal section apprentissage continu | Deux mémoires par proximité insuffisantes (E6e). E6g : deux rythmes et détecteur, baisse de 8,40 % de l'erreur au retour avec détecteur, seulement 0,10 % de gain global face à la moyenne fixe. | Relecture de films et raccords construits ; pas de latence complète ni généralisation universelle. |
| E7a–m, journal sections contacts réels | Les gains apparents du son peuvent provenir d'une seule coupe (E7b). E7k ne confirme pas E7j ; E7m rejette le bénéfice visuel et conserve un repli audio. | Référence audio et repli à conserver ; pas de fusion visuelle par défaut. |
| E8a–r, journal E8 | Ordre temporel exploitable sur tâche synthétique appariée (E8d). Corrélations centrées utiles à vitesses connues (E8g). Les modèles audiovisuels réels ne démontrent pas un gain robuste face à l'audio. | Ne pas généraliser à une JEPA jointe. Contrôler ordre, raccourcis, vitesse, distracteurs, coût du cache et témoins simples. |
| E8s–z, E9a–j, E10a–p, journal E8 à E10 | Association d'identités et prédiction compacte de trajectoires ; E8w : couverture 95,08 % en autorisant deux réponses dans 5,63 % des cas, contre 92,97 % de bonnes réponses uniques. Les corrections physiques ont des compromis bruit/résolution/coût. | Scènes simulées, historiques parfois correctement associés, hypothèses de mouvement fournies ; pas de modèle universel. |
| E10q–y, [E10u](../reports/e10u.json), [E10y](../reports/e10y.json) | Deux futurs possibles et petit prédicteur : E10t/u apprennent une séparation sur préfixes synthétiques avec une seule suite observée à l'entraînement ; E10y montre le compromis futur rare / score global. | Deux sorties et poids égaux imposés ; aucune probabilité calibrée ou décision future devinée. |
| E10z–E11e, [E11c](../reports/e11c.json), [E11e](../reports/e11e.json) | Adapter la masse peut améliorer le score moyen mais pénaliser le futur rare. Les fenêtres fixes/adaptatives ne satisfont pas l'ensemble des contraintes. | **50/50 par défaut** ; réglages suspendus sur ce banc. Les 24 flux appariés ne sont pas 24 réplications indépendantes. |
| E12a–h, [E12c](../reports/e12c.json), [E12f](../reports/e12f.json) | V-JEPA 2.1 gelé testé sur CPU : 86,8 M de paramètres, médiane 3,952 s CPU par passage sur un extrait E12c. Le pilote E12d est biaisé par l'ordre ; E12f : 8/12 pour V-JEPA et mouvement local. | Pas de supériorité ni équivalence générale ; référence locale légère. Pas de comparaison énergétique, pas de réentraînement du grand encodeur. |
| E12i–r, [E12p](../reports/e12p.json), [E12r](../reports/e12r.json) | Rythme prometteur pour classer les instants : AP moyenne 0,219 contre 0,132 délai seul à 200 ms, six films E12p. Mais seuils gelés : aucun vrai positif. Rang causal E12r : 13/102 anticipations, 8,45 fausses/min, contre 0/102 et 0,63/min pour brut. | Classement ≠ alerte utilisable. Gain non établi à taux de fausses alertes réalisé identique ; pas d'activation. |
| E12s, journal section collecte suspendue | Protocole factoriel et tests écrits ; plusieurs collectes réelles expirées. | **Bloqué, aucun score E12s.** Pas de relance automatique ni de changement de lot/seuil. |
| E12t–z, [E12u](../reports/e12u.json), [E12x](../reports/e12x.json) | Le rythme aide sur pics périodiques idéalisés, y compris certaines corruptions. Vote de période, mémoire adaptative, réparation, normalisation et règles d'alerte ne franchissent pas les critères complets. | Conserver la référence simple. Succès synthétique ne valide pas E12s réel. |
| E13a–e, [E13d](../reports/e13d.json), [E13e](../reports/e13e.json) | Ajustement avec corruptions, proxy de mouvement, délai et veto par accord ne passent pas les critères. E13d à seuil fixe : retard +100 ms dégrade l'appariement. E13e : faux réduits, mais rappel/budget insuffisants. | **E13 clos ; aucun délai ni veto activé.** Mouvement dérivé de contacts simulés, pas de perception vidéo. |
| E14a, [rapport](../reports/e14a.json) | Produit audiovisuel aligné : 100 % standard, 96,58 % sous bruit accru ; concaténation alignée 99,79 % / 81,96 % ; règle analytique 100 % / 98,84 %. Critère primaire 5/5 graines. | Prometteur pour étudier une interaction explicite, mais problème construit pour le produit ; pas de gain sur la règle ni de preuve d'une JEPA complète. Aucun déploiement. |

| E14b, [résumé local](../reports/e14b_local_summary.json) | Banque de corrélations à retards variables : sens 90,19 % sous bruit, concaténation 74,14 %, règle 94,77 %. Retard inédit : 39,31 % contre 100 % règle. Critère 0/5. | Mesure locale, contrôles CI de préparation réussis, reproduction des scores non effectuée. Ne pas activer. Hypothèse E14c : partage des poids entre retards. |

| E14c, [résumé local](../reports/e14c_local_summary.json) | Maximum fixe et agrégation apprise : 100 % sens retard inédit contre indexé 39,26 %, critère 5/5. Maximum fixe 94,79 % sens bruit, 94,09 % destination, 2246 poids. | Préférer le maximum fixe comme référence de test, non activée. Générateur construit pour la corrélation dominante ; tester un distracteur dominant sur nouveau générateur. |

| E14d, [résumé local](../reports/e14d_local_summary.json) | Nouveau générateur à trois fenêtres : médiane 97,89 % avec un distracteur, maximum entraîné 76,04 %, 2246 poids chacun ; 97,25 % en retard inédit ; critère 5/5. Deux distracteurs : 0 %. | Préférer médiane au trié comme témoin, pas d'activation. Majorité correcte imposée, gain/bruit confondus avec distracteur ; pas de gain sur règle. |

| E14e, [rapport local](../reports/e14e_local_summary.json) | Fiabilité historique fixe : 91,97 % en majorité trompeuse contre 24,49 % vote ; couverture 69,87 %, erreur sélective 2,67 %. Ambigu : couverture 1,79 %. Fixe et appris 5/5. | Préférer fixe, aucun paramètre appris ; historiques exacts et fiabilité stable fournis. Diagnostic de décision, pas JEPA entraîné. Pas d'activation. |

| E14f, [rapport local](../reports/e14f_local_summary.json) | Après inversion : exponentielle 92,67 %, cumulative 10,81 %, fenêtre 92,33 % ; après retours différés 92,43 %, risque sélectif 2,27 %. Deux variantes passent 5/5. | Exponentielle préférée comme témoin (4 scalaires hors file), mais risque 70,85 % pendant transition différée. Retour externe nécessaire, aucune intégration. |

| E14g, [rapport local](../reports/e14g_local_summary.json) | Copies : seuil 83,49 % vs indépendance 76,20 % ; Brier 0,12822 vs 0,18298 ; risque à couverture 70 % 11,70 vs 12,68 %. Deux variantes passent 5/5. | Seuil préféré comme témoin. Dépendance nouvelle non détectée ; historique vérifié requis, estimation par paires quadratique, aucune intégration. |
| E14h, [rapport local](../reports/e14h_local_summary.json) | MSE copies −19,69 % face à la précision seule, partiel −12,07 %, critères 5/5. | Aucun gain utile en surprise. Caractéristiques synthétiques, projection fixe, historique vérifié. |
| E14i, [rapport](../reports/e14i_local_summary.json) | Échec 2/5 à quatre instants. Copies +20,38 %, partiel +2,84 %, fausses alertes AR 18,33 %. | Début aligné, une observation insuffisante. |
| E14j, [rapport](../reports/e14j_local_summary.json) | Mixte 5/5 sur critère de robustesse, fausses alertes AR 17,42 → 1,76 %. | Triplets partiels identifiés 27,14 → 2,11 %. AR connu en calibration. Aucune intégration. |
| E14k, [rapport](../reports/e14k_local_summary.json) | Différences relatives sur quatre instants 0/5. Douze instants exploratoires 5/5. | Échec primaire conservé. Préfixes à dates distinctes. |
| E14l, [rapport](../reports/e14l_local_summary.json) | À date commune, douze observations 5/5, identification partielle 75,21–78,42 %, gain MSE partiel 9,67–9,88 % face au ridge. | Dépendance présente sur la fenêtre entière, persistance homogène, données synthétiques. |
| E14m, [rapport](../reports/e14m_local_summary.json) | Confirmation triple 0/5. À AR 0, risque cumulé de 40,23 à 15,59 %. | Faible risque par décision insuffisant sur 85 décisions. |
| E14n, [rapport](../reports/e14n_local_summary.json) | Flux 18 échoue 3/5. À AR 0, risque 6,17 %, identification partielle à 24 de 91,09 % en moyenne. | Deux graines sous 90 %. Délai accru, horizon fixe, aucune intégration. |
| E14o, [rapport](../reports/e14o_local_summary.json) | Échec 3/5. Union, première alerte partielle correcte à 12 : 46,88 % vs longue 16,45 %. À 24 : 90,18 vs 91,89 %. | Perte >2 points dans certains régimes. |
| E14p, [rapport](../reports/e14p_local_summary.json) | 4/5, union à 24 : MSE −4,84 % partiel, −13,12 % copies face au ridge seul. | Indépendant +0,49 % d'erreur. Correction irréversible, déplacement synthétique. |
| E14q, [rapport](../reports/e14q_local_summary.json) | Maintien six 5/5, instantané 1/5. Après arrêt partiel, surcoût MSE 4,45 % vs 17,14 % définitif. | Renouvellement possible après arrêt, récupération retardée. |
| E14r, [rapport](../reports/e14r_local_summary.json) | Atténuation 5/5. Après arrêt partiel, surcoût 1,88 % vs 4,24 % maintien. Gain en continu 10,84 % vs 11,00 %. | Un seul triplet, durée fixe, simulations. Instantané préférable pour la seule récupération. |
| E14s, [rapport](../reports/e14s_local_summary.json) | Transfert 4/5. Un seul membre commun, partiel : gain 0,74 %, instantané 2,10 %. | Surcoût initial 5,94 %, première alerte ne garantit pas la stabilité. |
| E14t, [rapport](../reports/e14t_local_summary.json) | Diagnostic 3/5. En partiel 1, vider apporte 0,56 point, suspendre ensuite 6,62 points. | Témoins avec vérité simulée. |
| E14u, [rapport](../reports/e14u_local_summary.json) | Contrôle court 5/5, +4,83 points en partiel 1 aux rangs 1–12. | Surcoût résiduel, perte à deux membres communs. |
| E14v, [rapport](../reports/e14v_local_summary.json) | 5/5. Après arrêt, contrôle vs atténuation +1,36 point en partiel et +3,61 en copies. | Partiel persistant −0,55 point. Après arrêt, le ridge seul reste meilleur. |
| E15a, [rapport](../reports/e15a_local_summary.json) | PCA visuelle et corrections E14, 5/5. Gain latent persistant 9,50 % en partiel et 20,13 % en copies. | Transition conditionnée par des mesures du déplacement à venir, une tache simulée. |
| E15b, [rapport](../reports/e15b_local_summary.json) | Passé seul, 5/5. Gain latent 16,38 % face à la vision. | Surcoût physique de 58,31 % sans inertie face au mouvement nul. |
| E15c, [rapport](../reports/e15c_local_summary.json) | 0/5. Mouvement visuel ajouté aux capteurs corrigés : gain physique 3,53 %, perte latente 0,76 %. | Conserver les deux références selon la cible. |
| E15d, [rapport](../reports/e15d_local_summary.json) | Croisement 5/5, gain latent 1,77 %. | Deux vues diagnostiques uniquement. |
| E15e, [rapport](../reports/e15e_local_summary.json) | 0/5. Translation améliorée mais erreur latente +4,70 % face à la fusion. | Cible intermédiaire écartée. |
| E15f, [rapport](../reports/e15f_local_summary.json) | Direct 5/5, gain latent 1,63 % face aux capteurs. | Couche ×2,5, transfert à vérifier. |
| E15g, [rapport](../reports/e15g_local_summary.json) | 0/5. Gain nominal 1,57 %, perte 11,58 % à bruit fort. | Couche directe plus coûteuse, écartée par défaut. |
| E15h, [rapport](../reports/e15h_local_summary.json) | 0/5. Gain 0,66 % sur les capteurs, coût ×7,51. | Sélection par paire trop coûteuse. |
| E15i, [rapport](../reports/e15i_local_summary.json) | 2/5 puis 4/5, coût instable. | Pas de gain propre de mémoire à bruit très contrasté. |
| E15j, [rapport](../reports/e15j_local_summary.json) | 0/5 deux fois, gain de 0,033 % face à l’instantané. | Meilleur accord au seuil, gain prédictif insuffisant. |
| E16a, [rapport](../reports/e16a_local_summary.json) | Lapin réel, gain local 19,92 % à trois images mais perte 25,60 % à une image. | Critère conjoint manqué. Un seul clip test, références sans apprentissage. |
| E16b, [rapport](../reports/e16b_local_summary.json) | Demi-pixel à un pas face à la persistance : +78,69 % sur fond vert et −5,31 % sur insecte. | Critère conjoint manqué. Cadences différentes. |
| E16c, [rapport](../reports/e16c_local_summary.json) | Échec de la sélection locale sur Friday aux deux horizons. Mélange égal meilleur que les deux bras fixes en MSE dans 9/10 cas exploratoires. | Un seul clip réservé, avantage moins net en erreur absolue. |
| E16d, [rapport](../reports/e16d_local_summary.json) | 2/4, critère manqué. Sur bear, erreur de gradient −5,25 % face à la persistance. | Trois clips très courts, lissage possible. |
| E16e, [rapport](../reports/e16e_local_summary.json) | Sens estimé supérieur aux témoins inversé et symétrique sur 8/9 clips. | Diagnostic sur clips connus, peu de blocs mobiles sur certains. |
| E16f, [rapport](../reports/e16f_local_summary.json) | 0/2. À 30 Hz et un pas, gain MSE +29,78 % puis −29,31 %. | Activité forte insuffisante pour décider. |
| E16g, [rapport](../reports/e16g_local_summary.json) | Verrerie à 33 ms : perte sur les deux phases de décimation. | Diagnostic sur même extrait. |
| E16h, [rapport](../reports/e16h_local_summary.json) | Synthétique 5/5, correction de lumière défavorable sur 8 des 11 clips. | Ne pas activer par défaut. |
| E16i, [rapport](../reports/e16i_local_summary.json) | Une coupe concentre 96,87 % et 94,60 % du surcoût net en verrerie. | Deux phases du même événement. |
| E16j, [rapport](../reports/e16j_local_summary.json) | Repli 0/5 malgré 115/115 coupes simulées. Gain global 6,76 % sur montage connu. | Détecteur décalé candidat, sans repli systématique. |
| E16k, [rapport](../reports/e16k_local_summary.json) | 5/5, effet du mouvement et des détails après coupe. | Futurs indiscernables au temps de décision. |
| E16l, [rapport](../reports/e16l_local_summary.json) | 5/5 synthétique pour cinq hypothèses. | Moyenne lissée, perte sur les plans fixes. |
| E16m, [rapport](../reports/e16m_local_summary.json) | 0/5 sources sur montage réel connu. | Conserver le défaut, 17/19 raccords repérés. |
| E16n, [rapport](../reports/e16n_local_summary.json) | Bedroom −2,24 % MSE face à E16e au deuxième pas, 13/20. | Critère manqué sur les cinq contrôles connus. |
| E16o, [rapport](../reports/e16o_local_summary.json) | 5/5, poursuite −25,72 % et arrêt +197,08 % face à E16e. | Le recalage ne prédit pas la rupture. |
| E16p, [rapport](../reports/e16p_local_summary.json) | 4/5, mémoire −6,67 % face à E16e sur régimes simulés. | +1,28 % après permutation, retard aux bascules. |
| E16q, [rapport](../reports/e16q_local_summary.json) | 0/4 clips Intel. L’oubli perd de 0,03 à 4,38 % face à E16n. | Conserver E16n comme témoin local. |
| E16r, [rapport](../reports/e16r_local_summary.json) | Marge par image sous 2 % sur 2/4 clips. | Optimum après accès à la cible, diagnostic seul. |
| E16s, [rapport](../reports/e16s_local_summary.json) | 2/4 pour le classement des pertes locales. | Blocs fixes, changements d’objet possibles. |
| E16t, [rapport](../reports/e16t_local_summary.json) | 0/4 pour l’atténuation vectorielle. | Conserver E16n, séparer fréquence et coût. |
| E16u, [rapport](../reports/e16u_local_summary.json) | 0/5 conjoint. Sans barre 149 → 38 fausses alertes, avec barre 174 → 179. | Couverture partielle. |
| E16v, [rapport](../reports/e16v_local_summary.json) | 0/5. À trois pixels, masque fourni 132 contre 120. | Diagnostic synthétique seulement. |
| E16w, [rapport](../reports/e16w_local_summary.json) | 0/5. Avec barre, perte de rappel de 13,49 points. | Abstention rejetée. |
| E16x, [rapport](../reports/e16x_local_summary.json) | 5/5, 237/240 avec barre pour deux voisines, 240/240 pour deux quelconques. | Retour exact simulé, détection de scène. |
| E16y, [rapport](../reports/e16y_local_summary.json) | 0/5. Retour exact 240/240, vitesse modifiée 0/240. | Simulation, détection de scène. |
| E16z, [rapport](../reports/e16z_local_summary.json) | 5/5. Angle 240/240, zéro fausse alerte. | Simulation, détection de scène. |
| E17a, [rapport](../reports/e17a_local_summary.json) | 5/5. Même bilan avec bruit 8 et 24. | Simulation, détection de scène. |
| E17b, [rapport](../reports/e17b_local_summary.json) | 1/5. Croisement 214/240, neuf fausses alertes. | Simulation, détection de scène. |
| E17c, [rapport](../reports/e17c_local_summary.json) | 0/5. Paire répétée 127/240 contre 177/240 pour l'angle. | Simulation, détection de scène. |
| E17d, [rapport](../reports/e17d_local_summary.json) | 0/5. À 12 pixels, 240 retours détectés mais 35 fausses alertes en poursuite. | Simulation, décision de scène. |
| E17e, [rapport](../reports/e17e_local_summary.json) | 5/5. Grille 6×6 à 100 % contre 50,39 % pour la moyenne. | Réassociation synthétique, objets isolés. |
| E17f, [rapport](../reports/e17f_local_summary.json) | 0/5. Éclairage : égalité à 100 % avec la MSE brute. | Réassociation synthétique, objets isolés. |
| E17g, [rapport](../reports/e17g_local_summary.json) | 5/5. Grille 3×3 à 99,14 % sous bruit. | Réassociation synthétique, objets isolés. |
| E17h, [rapport](../reports/e17h_local_summary.json) | 0/5. Bande cachée : égalité à 100 % avec la grille 6×6. | Réassociation synthétique, objets isolés. |
| E17i, [rapport](../reports/e17i_local_summary.json) | 5/5. Miroir à 100 % contre 42,58 % sans réflexion. | Réassociation synthétique, objets isolés. |
| E17j, [rapport](../reports/e17j_local_summary.json) | 0/5. Motifs proches : écart 7,58 points, seuil 10. | Réassociation synthétique, objets isolés. |
| E17k, [rapport](../reports/e17k_local_summary.json) | 5/5. Clones : 50 % forcé, abstention totale. | Réassociation synthétique, objets isolés. |
| E17l, [rapport](../reports/e17l_local_summary.json) | 5/5. 739 décisions correctes sur 739, couverture 57,73 %. | Réassociation synthétique, objets isolés. |
| E17m, [rapport](../reports/e17m_local_summary.json) | 0/5. 254/256 correctes, couverture 20 %. | Réassociation synthétique, objets isolés. |
| E17n, [rapport](../reports/e17n_local_summary.json) | 5/5, zéro réponse sélective à deux pixels de décalage. | Fenêtres synthétiques. |
| E18a, [rapport](../reports/e18a_local_summary.json) | 0/5. Combinaison +2,50 points puis −10 face à apparence. | [Prototype](VISUAL.md) : garder apparence sélective. |
| E18b–d, [rapport](../reports/e18b_local_summary.json) | Détection 0/20, suivi adaptatif initialisé 15/20 à 12 px contre copie 5/20. Décor seul également accepté 10/10. | Garder le suivi en option. Identité non démontrée. |
| E18e–i, [rapport](../reports/e18e_local_summary.json) | Écart positif 6/6 + 3/4 sur un croisement, associations automatiques acceptées 0/3. Densité et gel en échec. | Exiger un test de transfert, fond vide nécessaire. |

## 3. Registre anti-répétition (décisions à respecter)

| Ne pas reprendre à l'identique | Pourquoi / condition de réouverture |
|---|---|
| Matrices libres/liées seules E0c ; entraînement plus long sans contrôle E1d | Échec de transfert ou avantage non établi à coût comparable. Nouvelle structure ou hypothèse isolée. |
| Moyenne bidirectionnelle E2h, compression des inconnus E2i, confiance fondée sur le seul accord E2l–o | Perte de l'ordre ou d'information, sources corrélées. Mesurer collisions ou introduire une référence réellement indépendante. |
| Écoute sélective E3o ; seuil spectral E3q universel | Surcoût ou dégradation sous bruit. Réutilisation effective des calculs et comparaison à budget égal. |
| Multiplication des mémoires E6e ; fusion son/vision E7 et E8 sur les mêmes films | Gains insuffisants ou confondus. Nouveau protocole, contrôle des coupes et lot indépendant, référence unimodale forte. |
| Accumuler des corrections de trajectoire E10 sans contrainte de calcul | Aucun gagnant universel. Comparer à règle simple, bruit et dynamique inédits, coût total. |
| Refaire E11 avec une autre fenêtre sur les mêmes flux | Échecs sous contrainte rare ; E11e suspendu. Nouvelle variable explicative et données réservées. |
| Relancer V-JEPA 2.1 de façon systématique ou conclure depuis E12d | Coût et biais temporel. Réserver un essai ciblé à une hypothèse discriminante, contrôles symétriques et mêmes fenêtres. |
| Ajuster les seuils sur E12p/r ; réutiliser la réserve E12o comme test indépendant | Réserve déjà consommée par E12r, seuils figés. Nouveau lot défini avant score. |
| Relancer automatiquement E12s ou substituer des médias non identiques | Échec réseau, identité non vérifiée. Suivre la reprise explicite prévue, empreintes et budget documentés ; aucune boucle de retries. |
| Continuer à régler le vote, les seuils, le retard ou le veto E12v–E13e sur les mêmes graines | Critères rejetés, série E13 close. Nouvelle hypothèse causale et nouvelles graines indispensables. |
| Qualifier E14a de découverte ou de gain d'efficacité d'une JEPA générale | Tâche construite, règle analytique plus performante sous bruit. Concevoir un test où la loi du générateur ne donne pas directement la solution. |

Ne pas retoucher E14b sur les mêmes graines : l'avantage du MLP sur les réseaux plus simples ne compense pas son retard sur la règle ni son échec de transfert. La prochaine expérience doit tester une invariance structurelle et conserver un témoin non appris.

Ne pas assimiler E14d à une fiabilité générale : médiane échoue lorsque deux indices sont faux. Réouverture seulement avec un protocole découplant fiabilité, amplitude et bruit, et permettant l'abstention.

Ne pas assimiler E14f à une détection instantanée de changement : la transition sans nouveau retour reste dangereuse. Comparer des sources corrélées séparément avant d'interpréter la confiance.

Ne pas assimiler E14g à une détection générale de la dépendance : le bénéfice exige un historique représentatif. Comparer risques à couverture appariée avant toute revendication.

Les échecs restent des connaissances ; ne pas effacer les rapports. Une reproduction du même protocole peut être justifiée par une anomalie, un changement de code ou un contrôle ciblé, à documenter.

## 4. Pistes prometteuses et questions ouvertes

Ce sont des **propositions**, pas des résultats acquis ; vérifier les dernières PR et le journal avant de choisir une expérience.

- **Interaction audiovisuelle compacte (E14a)** : isoler le bénéfice du produit explicite sur un générateur différent, où le signe d'un produit n'est pas la règle de vérité. Comparer concaténation, produit, règle analytique et modèle appris à paramètres et coût comparables ; contrôler décalage temporel, bruit et modalité absente. Réserver le test avant calcul.
- **Rythme réel (E12s)** : une fois la collecte explicitement autorisée et vérifiable, isoler rythme, délai et règle de rang, à budgets communs et taux réalisés rapportés. La série synthétique ne remplace pas ce test.
- **Futurs multiples** : tester des observations moins idéalisées et des probabilités calibrées, sans sacrifier les scénarios rares ; conserver 50/50 tant que le critère complet n'est pas satisfait.
- **Perception continue** : confirmer le détecteur de coupes sur montage indépendant, cadrage égal (E1v-k) ; E1n et E4o restent signalés comme ouverts dans le journal historique, vérifier leur statut avant reprise.
- **Architecture globale** : étudier une représentation latente commune, les modalités manquantes, l'abstention et une mémoire bornée, en comparaison à des références unimodales et analytiques. Ne pas confondre l'intégration de modules avec un avantage démontré d'une architecture.
- **Sobriété réelle** : mesurer latence causale bout en bout, débit, mémoire maximale, coût de décodage/extraction/cache et nombre de paramètres sur le même matériel. Des microbenchmarks CPU hors extraction ne démontrent pas une économie électrique. Aucun GPU utilisateur, service payant ou calcul permanent sans autorisation applicable.
- **Validation externe** : prévoir données/licences vérifiées, séparation par session, nouveaux lots non consommés et réplication indépendante avant toute revendication générale.

## 5. Routine de reprise et de maintenance

1. Lire [AGENTS.md](../AGENTS.md), cette synthèse, le dernier protocole dans [RESEARCH.md](RESEARCH.md), les dernières entrées du [journal](EXPERIMENTS.md) et les PR ouvertes.
2. Choisir une question falsifiable et rechercher dans le journal **et les rapports** les essais similaires (y compris les résultats négatifs). Si le sujet figure déjà dans le registre, préciser l'information nouvelle attendue ; ne pas recommencer uniquement pour accumuler des résultats.
3. Inscrire avant exécution : ID, hypothèse, témoins, variables, seuil de succès, données/graines réservées et budget CPU/mémoire. Séparer train/calibration/test ; audit de fuite et causalité si nécessaire.
4. Après chaque série, ajouter au journal les mesures positives/négatives, les limites, le lien du rapport et l'exécution, puis actualiser cette carte si une décision, un acquis, un blocage ou une piste change. Reporter explicitement les échecs de collecte sans score. Garder la date et le dernier ID couverts à jour.
5. Pour une reprise longue, identifier au plus trois pistes discriminantes, privilégier la valeur informative à coût modeste et arrêter une série qui ne produit plus de nouvelle information. Ne pas arrêter toute exploration parce qu'une variante échoue : changer l'hypothèse, pas le seuil après observation.
6. Conserver les contraintes et la procédure de PR d'AGENTS.md. Cette synthèse n'autorise ni fusion, ni entraînement coûteux, ni changement de visibilité, ni nouvelle collecte interdite.

## 6. Dernier état de reprise

[Bilan après la PR 130](BILAN-E17m.md) : privilégier une comparaison de bout en bout entre mouvement, apparence et combinaison. E17n et E18a sont exécutés. Les seuils de coût de l’abstention sont rétrospectifs.

- Dernier résultat revu : E19u–z locaux, 31 décembre 2026. E19j–t fusionnés (PR 139).
- E13 clos ; E12s réel suspendu.
- Références à garder : audio avec repli, mouvement local léger, rythme simple comme témoin, masses 50/50 sur le banc E11.
- [E18j–n](E18j-m.md) · [rotation](E18n.md) · [rapport](../reports/e18j_local_summary.json). Le positif manque les objets sombres. Le seuil 70 rejette la bande et le faible contraste. Sur les bouteilles avec mains, au mieux 2/8, deux contrôles vides invalidés après inspection. La fenêtre locale passe de 60/60 sur motifs alignés à 19/30 sur motifs stables décalés de la grille, 0/30 après rotation (abstentions). Garder les témoins, aucun changement par défaut. Phase 1 ouverte.
- [E18o–r](E18o-r.md) · [rapport o–s](../reports/e18o_local_summary.json). Le recadrage récupère les deux lots de petits objets sur masques propres. Huit symétries réussissent les quarts de tour mais perdent les distinctions d'orientation et échouent aux angles intermédiaires bruités. Coût du score ×7,25 face au miroir.
- [Tapis E18s](E18s.md) · [E18t](E18t.md) · [rapport](../reports/e18t_local_summary.json). Au mieux 2/6 sur le premier lot. Moyenne pondérée 6/6 contre 2/6 mi-hauteur sur vues adjacentes, sensible au seuil. Aucune promotion. Phase 1 ouverte.
- [E18u–v](E18u-v.md) · [rapport](../reports/e18u_local_summary.json). Le gain de hauteur E18t ne se transfère pas aux voitures. Garder la mi-hauteur. D4 perd déjà à 30° et 45° sans bruit.
- [E18w–x](E18w-x.md) · [rapport](../reports/e18w_local_summary.json). Trois couronnes × douze secteurs, 60/60 sur vagues à rotations et tailles variables, 0/60 si seuls les coins distinguent les cibles. [E18y–z](E18y-z.md) · [rapport](../reports/e18y_local_summary.json). Polaire 23 puis 19 bonnes décisions sur 60 contre D4 26 puis 20 sur extraits vidéo tournés. Sur trois paires réelles stables, égalité avec ordre x. Conserver les deux comme témoins expérimentaux, aucune promotion.
- [E19a–d](E19a-d.md) · [e–g](E19e-g.md) · [h](E19h.md). [Résultats détaillés](EXPERIMENTS.md). Trois inversions réelles et trois témoins corrélés. Centres manuels, vitesse et médiane RGB 6/6. Sous décalage, luminance de la médiane aussi bonne que RGB. Détection stricte 0/6 épisodes, suivi local adaptatif 1/6 au retour. Recherche globale couleur + mouvement 0/6 à 12 px et 2/6 à 16 px. Aucune promotion.
- [E19i](E19i.md) · [rapport](../reports/e19i_local_summary.json). Même appariement optimal à 12 px, 2/20 centres couverts sur huit vues uniques pour 27 propositions. Améliorer la localisation avant la sélection.
- [E19j–m](E19j-m.md) · [rapport](../reports/e19j_local_summary.json). À budget égal compensation 2/20 comme brut, maxima de masse 0/20. Les régions englobent souvent plusieurs cibles. Ne pas ajuster la hauteur seule.
- [E19n–p](E19n-p.md) · [rapport](../reports/e19n_local_summary.json). Ridge supervisée 126 coefficients, 13/29 sur vues apprises contre 2/29 hors source puis 0/18 sur deux autres scènes. Échec de généralisation.
- [E19q–r](E19q-r.md), [s](E19s.md), [t](E19t.md) · [journal](EXPERIMENTS.md). Première vue annotée seule + maintien 22/30 à huit propositions sur développement. Gain non confirmé sur deux extraits mobiles, le premier pic local suffit pour 8/12 (6/6 et 2/6). Aucun changement par défaut.
- [E19u–x](E19u-x.md) · [rapport](../reports/e19u_local_summary.json). Après une annotation, ridge globale 16/18 contre 15/18 grille fixe à 12 px, mais erreur moyenne 13,95 px contre 8,53 pour le gris adaptatif. La recherche globale se trompe face au distracteur. Reprise après interruption simulée 7/9 contre 6/9 au mieux pour les gabarits.
- [E19y–z](E19y-z.md) · [rapport](../reports/e19y_local_summary.json). Extraction locale accélérée, 325/325 positions inchangées et environ 85 % de CPU en moins contre le calcul intégral local. Le gris adaptatif reste nettement plus léger. Médiane des pentes rejetée.
- Plan historique E20a proposé, toujours phase 1. Tester une indication de perte et l'abstention lors de sorties réelles du champ avec témoin de présence, puis sur source réservée. Mesurer fausses alertes, retard, erreurs et coût face au gabarit adaptatif et au maintien. Ne pas ajuster les seuils sur E19u. E1v-k reste à confirmer.
- [E20a–d](E20a-d.md), [e–g](E20e-g.md), [h](E20h.md) · [journal](EXPERIMENTS.md) · [transfert](../reports/e20h_local_summary.json). Le cosinus initial à deux images détecte 12/12 absences du transfert E20c mais alerte 22/29 fois avant la sortie de la bouteille. À budget de candidats constant, étendre la portée fait passer la vis de 0 à 4/4. RVB large détecte 29/32 absences sur quatre sorties déjà consultées puis 0/10 sur le chou-fleur. Prédiction linéaire surtout utile sur tapis. Ne pas adopter ce filtre.
- Plan historique E20i proposé en phase 1. Comparer le centre au pourtour pour mesurer le contraste propre à la cible dès l'amorce et pendant le suivi. Distinguer une amorce inutilisable, la perte de localisation et l'absence. Réserver une autre scène avant tout réglage, garder les témoins et comparer aussi hors tapis. E1v-k reste à confirmer.
- [E20i–k](E20i-k.md), [l–m](E20l-m.md), [n](E20n.md), [o](E20o.md) · [journal](EXPERIMENTS.md) · [audit](../reports/e20o_local_summary.json). Contraste insuffisant à couverture égale. La vitesse sortante vérifiée donne 47/48 images absentes signalées, mais 21 alertes dans 48 images de transition exclues et 52/60 sur arrêts artificiels juste après confirmation. Prévision de sortie, aucune preuve d'absence. Garder le suivi par défaut.
- Plan historique E20p proposé en phase 1. Estimer l'occupation résiduelle au bord sur une bande indépendante du centre, avec référence de fond causale si disponible. Distinguer prévision, visibilité partielle et absence. Inclure les arrêts tardifs, une rentrée réelle et une autre source avant toute conclusion. E1v-k reste à confirmer.
- [E20p–r](E20p-r.md), [s–u](E20s-u.md), [v](E20v.md), [w](E20w.md) · [journal](EXPERIMENTS.md) · [contrôle](../reports/e20w_local_summary.json). Correction E20o, 52/60 et non 50. La bande jointe supprime ces alertes mais perd le haut bleu. Le mouvement intérieur ramène les alertes sur retours inversés de 74 à 1/105. Vérifier le mouvement des pixels écarte un faux retour sur le décor, sur les mêmes données. Le gilet réapparaît après deux occultations, la couleur répond aussi à l'autre gilet. Pas de preuve d'identité ni de rentrée naturelle par le bord.
- Plan historique E20x proposé, phase 1. Geler E20w, réserver une scène continue avec sortie puis rentrée naturelle et un leurre ressemblant. Noter la première position récupérée, les erreurs d'identité, les fausses rentrées et la durée de visibilité partielle. Si aucune scène adaptée n'est disponible, conserver cette validation ouverte. Pas de nouveau seuil sur les tapis. E1v-k reste à confirmer.
- [E20x–z](E20x-z.md) · [rapport](../reports/e20x_local_summary.json). Première rentrée naturelle par le bord d'un repère vestimentaire avec l'autre manche comme leurre. Assemblage causal E20w, 9/17 absences signalées et aucune récupération. Positions fournies, gabarit préfère la cible 6/6 mais la rejette 6/6. [E21a–b](E21a-b.md) · [rapport](../reports/e21a_local_summary.json). Même sans seuil et sur toute la hauteur, seulement 1/6 localisations à 12 px. Le classement des images de présence ne suffit pas à retrouver la position. Aucune adoption par défaut.
- E21c proposé, phase 1. Suspendre les réglages sur bedroom et le tapis. Comparer un modèle qui représente séparément le tissu et ses voisins à un gabarit unique sur d'autres clips annotés, avec même budget de recherche. Évaluer séparément présence, localisation, confusion avec un leurre et coût. Réserver un film de confirmation. E1v-k reste à confirmer.
