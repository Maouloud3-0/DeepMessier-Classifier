# Contexte du projet

## Cadre académique

Le projet répond à la SAÉ 5-01.EMS « Mener une étude statistique dans un domaine
d'application », réalisée pendant la troisième année du BUT Science des Données.

L'objectif pédagogique était de couvrir une chaîne complète : collecte, nettoyage,
modélisation, comparaison critique et restitution. Le sujet applicatif retenu imposait une
reconnaissance supervisée de photographies du catalogue de Messier avec Python et Keras.

## Périmètre effectivement réalisé

La variante destinée aux apprentis demandait cinq objets de Messier et une classe de rejet.
Le dataset local contient :

| Classe | Entraînement | Validation |
| --- | ---: | ---: |
| Autre | 165 | 35 |
| M100 | 164 | 35 |
| M35 | 165 | 35 |
| M43 | 165 | 35 |
| M71 | 165 | 35 |
| M97 | 165 | 35 |
| **Total** | **989** | **210** |

Les images ont été redimensionnées et complétées par des rotations à 90, 180 et 270 degrés.
Des transformations supplémentaires ont été appliquées pendant l'entraînement.

## Résultat historique

L'historique conservé comporte 13 époques. La meilleure accuracy de validation est de
84,29 %, alors que l'accuracy d'entraînement atteint 100 %. Cette différence signale un
surapprentissage et interdit de présenter les 100 % comme une performance de généralisation.

## Modernisation du dépôt

Le prototype original regroupait chemins absolus, construction du modèle, entraînement,
graphiques et prédictions dans les mêmes scripts. La version actuelle apporte :

- une configuration YAML indépendante de l'ordinateur ;
- une bibliothèque `src/deepmessier` séparée des commandes utilisateur ;
- une augmentation d'images intégrée au modèle et active uniquement à l'entraînement ;
- des sorties non interactives adaptées aux serveurs et à l'intégration continue ;
- un checkpoint du meilleur modèle, un early stopping et une réduction du learning rate ;
- une évaluation déterministe sans mélange du jeu de validation ;
- des tests unitaires pour la configuration et la normalisation des images ;
- des contrôles locaux de lint et de compilation, sans permission OAuth `workflow`.

Les documents pédagogiques originaux ne sont pas redistribués dans ce dépôt. Ils restent
archivés dans le dossier de travail local.
