# DeepMessier Classifier

[![Quality checks](https://github.com/Maouloud3-0/DeepMessier-Classifier/actions/workflows/quality.yml/badge.svg)](https://github.com/Maouloud3-0/DeepMessier-Classifier/actions/workflows/quality.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**DeepMessier Classifier** est un projet de vision par ordinateur qui reconnaît cinq objets
du catalogue de Messier dans des photographies astronomiques et distingue les images ne
correspondant à aucun de ces objets.

Le projet a été réalisé en binôme dans le cadre de la SAÉ 5-01.EMS du BUT 3 Science des
Données. Cette version transforme le prototype universitaire en un dépôt portable,
configurable et réutilisable.

![Courbes d'apprentissage du prototype](reports/figures/original-training-curves.png)

## Classes reconnues

| Classe | Type d'objet |
| --- | --- |
| `M35` | Amas ouvert |
| `M43` | Nébuleuse diffuse |
| `M71` | Amas globulaire |
| `M97` | Nébuleuse planétaire |
| `M100` | Galaxie spirale |
| `Autre` | Objet astronomique hors sélection |

## Démarche

1. Collecter des images professionnelles et amateurs avec des cadrages variés.
2. Uniformiser leur format tout en conservant les proportions.
3. Enrichir le jeu d'entraînement par rotations, zooms et retournements aléatoires.
4. Entraîner un réseau neuronal convolutif avec TensorFlow/Keras.
5. Mesurer les performances sur des images tenues à l'écart de l'entraînement.
6. Produire des courbes, une matrice de confusion et des feature maps interprétables.

Le prototype historique contient 989 images d'entraînement et 210 images de validation.
Son historique enregistré atteint un maximum de **84,3 % d'accuracy en validation**. L'écart
avec l'accuracy d'entraînement, qui atteint 100 %, indique un surapprentissage et motive les
choix de régularisation de cette version : augmentation intégrée, dropout, early stopping et
réduction automatique du taux d'apprentissage.

## Architecture du dépôt

```text
DeepMessier-Classifier/
├── configs/                 # Hyperparamètres et chemins portables
├── data/                    # Convention du dataset (images exclues de Git)
├── docs/                    # Contexte et décisions techniques
├── models/                  # Modèles générés localement
├── reports/
│   ├── figures/             # Illustrations du prototype original
│   ├── metrics/             # Historique original reproductible
│   └── generated/           # Rapports produits par les nouveaux scripts
├── scripts/                 # Commandes d'entraînement, évaluation et prédiction
├── src/deepmessier/         # Bibliothèque Python testable et réutilisable
└── tests/                   # Tests unitaires légers
```

## Documentation technique et transparence

- [Rapport complet de modernisation](docs/MODERNIZATION_REPORT.md) : problèmes du prototype,
  solutions retenues, raisons, limites et éléments vérifiés ;
- [Architecture technique](docs/ARCHITECTURE.md) : flux des données et responsabilités ;
- [Contexte du projet](docs/PROJECT_CONTEXT.md) : cadre académique, dataset et résultat
  historique.

Le projet académique original a été réalisé en binôme. La restructuration du dépôt a ensuite
été menée avec une assistance de développement par IA. Les résultats historiques et les
améliorations logicielles sont volontairement distingués : le nouveau pipeline n'a pas encore
fait l'objet d'un réentraînement comparatif complet.

## Installation

Python 3.10 ou 3.11 est recommandé.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
```

## Préparer les données

Le dataset complet n'est pas versionné : il pèse environ 692 Mo et certaines images issues
du Web peuvent être soumises à des droits de réutilisation. Consultez [data/README.md](data/README.md)
pour l'arborescence attendue.

Pour normaliser un nouveau dossier contenant une sous-arborescence par classe :

```powershell
python scripts/prepare_images.py chemin/vers/source data/raw/train --size 224
```

Le jeu historique local peut être utilisé sans copie :

```powershell
python scripts/train.py --data-root "../PDS/Data/Images"
```

L'option `--data-root` reconnaît automatiquement les couples `Train`/`Test` et
`train`/`validation`.

## Entraîner le modèle

Les paramètres sont centralisés dans [configs/default.yaml](configs/default.yaml).

```powershell
python scripts/train.py --config configs/default.yaml
```

La commande enregistre le meilleur modèle, le dernier état, les classes, l'historique CSV et
JSON ainsi que les courbes d'apprentissage.

## Évaluer et prédire

```powershell
python scripts/evaluate.py --validation-dir data/raw/validation
python scripts/predict.py chemin/vers/image.jpg --top-k 3 --feature-maps
```

L'évaluation produit un rapport de classification, une matrice de confusion en CSV et sa
visualisation PNG. La prédiction peut aussi exporter les activations des couches
convolutives.

## Limites et pistes d'amélioration

- vérifier et documenter les licences de chaque image avant toute redistribution ;
- augmenter le nombre d'images originales plutôt que les seules transformations artificielles ;
- comparer le CNN avec un transfert d'apprentissage adapté à l'imagerie astronomique ;
- mesurer la robustesse aux variations de télescope, de zoom, d'orientation et de bruit ;
- ajouter une classe de rejet calibrée au lieu de dépendre uniquement de `Autre`.

## Licence

Le code source est distribué sous licence [MIT](LICENSE). Cette licence ne couvre pas les
images tierces du dataset historique.
