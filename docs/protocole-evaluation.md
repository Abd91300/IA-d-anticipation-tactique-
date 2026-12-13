# Protocole d'évaluation — version 0

Statut : proposition du 11 décembre 2026, à valider par l'équipe avant tout entraînement de modèle neuronal. Les valeurs chiffrées sont dans `src/anticipation/config.py` ; toute modification se consigne ici avec sa date et sa raison.

## Question

Un modèle entraîné sur les actions de Bayer Leverkusen prédit-il mieux la prochaine action de Leverkusen qu'un modèle entraîné, à volume égal, sur d'autres équipes ?

## Données

StatsBomb Open Data, 1. Bundesliga 2023/24 : 34 matchs, tous de Leverkusen. Conversion au format SPADL par `socceraction`, chaque équipe attaquant de gauche à droite dans son propre repère.

## Cible

Le couple (type d'action SPADL, zone d'arrivée), la zone étant prise dans une grille 4 × 3. Le type seul n'est pas retenu comme cible principale : passe et conduite de balle représentent 87 % des actions, si bien que le top 3 sur le type atteint déjà 91 % avec de simples fréquences.

L'équipe qui joue l'action cible est supposée connue. Aucune information de l'action cible (instant, position de départ) n'entre dans les variables explicatives.

## Contexte

Les 3 actions précédentes de la même période, toutes équipes confondues, exprimées dans le repère de l'équipe qui joue la cible.

## Découpage

Validation croisée à 5 blocs, découpée par match et jamais par action. L'affectation des matchs aux blocs est tirée une fois avec une graine fixe. Un découpage chronologique a été écarté pour la mesure principale : les derniers matchs de la saison suivent l'acquisition du titre, ce qui risque de changer les compositions (hypothèse à vérifier).

## Comparaison

Trois jeux d'entraînement par bloc :

- `tous` : toutes les actions des matchs d'entraînement ;
- `adversaires` : les actions des adversaires seulement, c'est le contrôle ;
- `leverkusen` : les actions de Leverkusen seulement, c'est le modèle spécialisé.

Les deux derniers sont ramenés au même nombre d'exemples par tirage aléatoire. Le gain de spécialisation est l'écart `leverkusen` − `adversaires` sur les actions de Leverkusen des matchs de test. La contre-épreuve est le même écart sur les actions des adversaires : il doit s'inverser.

## Baselines

Fréquences empiriques, chaîne de Markov d'ordre 1 avec repli lissé, gradient boosting (LightGBM). Un modèle neuronal qui ne bat pas le gradient boosting est rapporté tel quel.

## Métriques

Top 1 et top 3 sur la cible jointe, log-loss, erreur de calibration (ECE) sur la classe la plus probable. À titre de contrôle : top 1 et top 3 sur le type seul, top 1 sur la zone seule.

## Incertitude

3 graines. Les scores sont moyennés sur les graines match par match, puis les 34 matchs sont rééchantillonnés 2 000 fois pour obtenir un intervalle de confiance à 95 %. Les écarts entre deux modèles sont appariés par match.

## Critère de succès

La spécialisation est dite utile si l'intervalle de confiance à 95 % de l'écart `leverkusen` − `adversaires` exclut zéro sur la log-loss et sur le top 3, et si la contre-épreuve va dans le sens opposé.

## Écarts au protocole et limites connues

- Les réglages du gradient boosting ont été fixés après avoir constaté une divergence numérique sur le premier bloc (pas d'apprentissage 0,1 ramené à 0,05, régularisation ajoutée). Trois réglages ont été essayés sur ce bloc ; ce n'est pas une recherche d'hyperparamètres, mais le bloc a été vu.
- Le modèle `adversaires` apprend sur 17 équipes différentes, donc sur un jeu plus hétérogène que `leverkusen`. L'écart mesure « une équipe précise contre un mélange d'équipes du même championnat », pas « Leverkusen contre une autre équipe précise ».
- Les conduites de balle SPADL suivent presque mécaniquement les passes. Une variante sans conduites est à évaluer.
- Une seule équipe : étude de cas, sans portée générale.
- Modèle séquentiel (ajout du 12 décembre 2026) : encodeur Transformer à 2 couches sur les 16 actions précédentes, entraîné de zéro sur chacun des trois jeux, avec arrêt anticipé sur 4 matchs retirés de l'entraînement. Le nombre maximal d'époques a été relevé de 12 à 25 après un essai sur le premier bloc ; ce bloc a donc été vu. Aucune autre recherche d'hyperparamètres.
- Le modèle séquentiel est entraîné de zéro, pas affiné à partir d'un modèle générique : la comparaison « générique, adapté, spécialisé » par affinage reste à faire.
- Contexte spatial 360 (ajout du 13 décembre 2026) : résumé des images figées des actions du contexte, jamais de l'action cible. 77,7 % des actions ont une image ; 3 matchs sur 34 n'en ont aucune. Le résumé (effectifs par zone, pression sur le porteur) a été choisi a priori, sans essai d'autres représentations. Résultats dans `reports/contexte-360.md`.
- Pas encore de corpus générique externe. La mesure d'énergie (CodeCarbon) et le suivi d'expériences restent à brancher.
