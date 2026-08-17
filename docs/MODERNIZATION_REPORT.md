# Rapport de modernisation

## 1. Objet du rapport

Ce document explique concrètement la transformation du prototype universitaire `PDS` en
un dépôt de portfolio nommé **DeepMessier Classifier**. Il permet de distinguer :

- ce qui existait réellement dans le projet original ;
- les problèmes techniques observés dans les fichiers historiques ;
- les solutions ajoutées dans le nouveau dépôt ;
- la raison de chaque décision ;
- ce qui a été vérifié et ce qui reste à mesurer.

Le but n'est pas de réécrire l'histoire du projet ni d'inventer de meilleures performances.
Le résultat historique reste celui du prototype. La nouvelle architecture est une base plus
propre pour reproduire, tester et prolonger l'expérience.

## 2. Périmètre et provenance

### Travail original

Le projet original a été réalisé en binôme dans le cadre de la SAÉ 5-01.EMS du BUT 3
Science des Données. Le dossier audité contient notamment :

- 989 images d'entraînement et 210 images de validation ;
- les classes `Autre`, `M 100`, `M 35`, `M 97`, `M43` et `M71` ;
- les scripts `Fichier pythonGMK.py`, `Modele00.py`, `traitement images .py` et `untitled1.py` ;
- un fichier de poids HDF5 et un historique d'entraînement JSON ;
- des courbes d'apprentissage, des exemples de batchs et des feature maps ;
- les documents pédagogiques de la SAÉ.

### Modernisation du portfolio

La modernisation a été réalisée avec l'assistance de Codex, sous la direction du propriétaire
du dépôt. Elle concerne l'organisation, la portabilité, la qualité logicielle, la documentation
et la préparation d'un nouveau pipeline. Elle ne constitue pas un nouvel entraînement du
modèle et ne remplace pas le travail académique original.

En entretien, la formulation honnête est donc :

> Le projet de collecte, de préparation des images et de classification a été réalisé en
> binôme pendant ma formation. J'ai ensuite piloté une modernisation assistée du dépôt pour
> rendre le pipeline portable, testable et présentable. Je distingue les résultats historiques
> des améliorations d'architecture qui restent à réentraîner sur le dataset complet.

## 3. Diagnostic synthétique

| Sujet | Situation originale | Risque concret | Solution retenue |
| --- | --- | --- | --- |
| Chemins | Chemins Windows absolus vers un ancien bureau | Le code ne fonctionne que sur une machine | YAML portable et option `--data-root` |
| Organisation | Entraînement, affichage et prédiction dans un même script | Code difficile à tester et à modifier | Bibliothèque `src/deepmessier` et scripts CLI séparés |
| Données | API `ImageDataGenerator` et paramètres répétés | Configurations contradictoires entre essais | `image_dataset_from_directory` et une configuration centrale |
| Labels | Six classes écrites manuellement | Erreurs si un dossier est ajouté ou renommé | Classes inférées et comparées entre train/validation |
| Images | Redimensionnement direct en carré | Déformation possible des objets | Mise à l'échelle avec conservation des proportions et padding |
| Modèle | Plusieurs architectures expérimentales dans les mêmes fichiers | Sorties et pertes parfois incohérentes | Un CNN compact avec sortie égale au nombre réel de classes |
| Entraînement | Deux appels `fit` successifs dans un essai | Résultat difficile à attribuer à une configuration | Une seule boucle d'entraînement par exécution |
| Arrêt | Seuils et callbacks partiellement définis | Surapprentissage et résultats non reproductibles | Early stopping, checkpoint et réduction du learning rate |
| Évaluation | Risque de mélange du générateur de validation | Prédictions et vrais labels peuvent être désalignés | Validation chargée avec `shuffle=False` |
| Affichage | Backend `TkAgg` forcé | Échec sur serveur ou GitHub Actions | Backend non interactif et fichiers PNG |
| Modèles | Fichier `.h5` isolé | Format ancien et architecture pas toujours incluse | Modèles complets `.keras`, exclus de Git |
| Dépendances | Aucune version déclarée | Installation difficile à reproduire | `pyproject.toml` et bornes de versions |
| Qualité | Aucun test automatisé | Régressions silencieuses | Tests, Ruff et compilation exécutables localement |
| Dataset | Environ 692 Mo d'images Web | Dépôt lourd et droits incertains | Données exclues, squelette documenté et chargement externe |
| Résultats | Accuracy train de 100 % mise en avant | Confusion entre mémorisation et généralisation | Pic validation de 84,3 % documenté avec réserve sur l'overfitting |

## 4. Modifications détaillées

### 4.1 Création d'un dépôt séparé

**Avant :** le dossier `PDS` mélangeait données, scripts d'essai, poids, figures et consignes
pédagogiques.

**Après :** `DeepMessier-Classifier` est un dépôt indépendant. Le dossier `PDS` original n'a
pas été déplacé ni modifié.

**Pourquoi :** garder une archive intacte permet de revenir aux preuves du travail original et
évite qu'un nettoyage de portfolio efface des éléments historiques.

### 4.2 Remplacement des chemins absolus

**Avant :** plusieurs scripts utilisaient par exemple un chemin de la forme
`C:/Users/.../PDS/data/Images/Train`.

**Problème :** un clone GitHub ne pouvait pas fonctionner sur un autre ordinateur.

**Après :** [configs/default.yaml](../configs/default.yaml) contient des chemins relatifs. Le
chargeur accepte aussi `--data-root`, qui détecte les couples `Train`/`Test` et
`train`/`validation`.

**Pourquoi :** la configuration peut être changée sans modifier le code source et le dataset
historique reste utilisable localement sans être copié.

### 4.3 Séparation des responsabilités

**Avant :** un même fichier pouvait construire le modèle, lancer l'entraînement, afficher un
batch, prédire une image et produire des feature maps.

**Après :** les responsabilités sont isolées :

- `config.py` : configuration ;
- `data.py` : chargement des images ;
- `preprocessing.py` : préparation hors TensorFlow ;
- `model.py` : architecture du CNN ;
- `training.py` : callbacks et historique ;
- `evaluation.py` : métriques et matrice de confusion ;
- `visualization.py` : prédiction et feature maps ;
- `scripts/*.py` : interfaces en ligne de commande.

**Pourquoi :** une fonction courte et spécialisée est plus simple à relire, tester et réutiliser
qu'un script monolithique exécutant tout dès son import.

### 4.4 Chargement moderne des images

**Avant :** les essais reposaient sur `ImageDataGenerator.flow_from_directory`, parfois avec
plusieurs générateurs redéfinis dans le même fichier.

**Après :** `tf.keras.utils.image_dataset_from_directory` charge les dossiers et retourne un
pipeline `tf.data` préchargé avec `prefetch`.

**Pourquoi :** cette API s'intègre directement au pipeline TensorFlow moderne. Les classes
sont inférées depuis les dossiers, puis leur égalité est vérifiée entre entraînement et
validation.

### 4.5 Prétraitement sans déformation

**Avant :** `img.resize((300, 300))` imposait un carré, même si l'image source ne l'était pas.
Le script utilisait aussi `Image.ANTIALIAS`, retiré des versions récentes de Pillow.

**Après :** `ImageOps.pad` conserve le ratio, ajoute un fond noir si nécessaire et utilise
`Image.Resampling.LANCZOS`.

**Pourquoi :** étirer une galaxie ou une nébuleuse change sa géométrie. Le padding préserve
mieux l'information visuelle et l'API choisie reste compatible avec Pillow moderne.

### 4.6 Augmentation des données

**Avant :** certaines rotations étaient enregistrées sur disque et d'autres transformations
étaient configurées dans `ImageDataGenerator`.

**Après :** les rotations déterministes restent disponibles dans `prepare_images.py`, tandis
que les variations aléatoires sont des couches Keras (`RandomFlip`, `RandomRotation`,
`RandomZoom`) intégrées au modèle.

**Pourquoi :** les couches d'augmentation ne sont actives que pendant l'entraînement et sont
sauvegardées avec le modèle. La validation ne reçoit pas de transformation aléatoire.

### 4.7 Architecture du CNN

**Avant :** plusieurs modèles expérimentaux coexistaient. Dans `Modele00.py`, un essai
enchaînait notamment une couche de six neurones, une couche de cent neurones puis un softmax,
ce qui produisait cent sorties pour seulement six classes. Le type de perte pouvait aussi être
incompatible avec les labels catégoriels du générateur.

**Après :** la sortie du modèle est construite avec exactement `num_classes` neurones. Chaque
bloc utilise `Conv2D`, normalisation de batch, ReLU et max pooling. La tête utilise
`GlobalAveragePooling2D`, une couche dense, du dropout et un softmax.

**Pourquoi :**

- la taille de sortie doit correspondre aux six classes ;
- `categorical_crossentropy` correspond aux labels one-hot chargés ;
- `GlobalAveragePooling2D` utilise beaucoup moins de paramètres qu'un grand `Flatten`, ce qui
  limite le risque de mémorisation sur un petit dataset ;
- le dropout et la normalisation stabilisent et régularisent l'apprentissage.

Ces choix sont raisonnables, mais leur impact réel doit être mesuré par un nouvel
entraînement. Aucune hausse d'accuracy n'est revendiquée à ce stade.

### 4.8 Entraînement et sauvegarde

**Avant :** les nombres d'époques et de batchs étaient écrits dans les scripts. Certains
callbacks étaient déclarés sans être passés à `fit`, et un essai lançait deux entraînements
successifs.

**Après :** une exécution de `train.py` correspond à un entraînement. Les hyperparamètres
proviennent du YAML. Les callbacks enregistrent le meilleur modèle, arrêtent si la validation
stagne, réduisent le learning rate et produisent un journal CSV.

**Pourquoi :** chaque résultat peut être relié à une configuration unique et les calculs
inutiles sont limités lorsque le modèle commence à surapprendre.

### 4.9 Évaluation déterministe

**Avant :** les générateurs pouvaient mélanger les images. Une matrice de confusion calculée
à partir de prédictions et de labels provenant d'ordres différents devient fausse, même si le
modèle est correct.

**Après :** le jeu de validation est chargé avec `shuffle=False`. Le rapport de classification,
la matrice CSV et la figure PNG sont produits à partir du même ordre d'échantillons.

**Pourquoi :** une matrice de confusion exige une correspondance exacte entre chaque image,
son vrai label et sa prédiction.

### 4.10 Graphiques compatibles avec l'automatisation

**Avant :** `TkAgg` était forcé et plusieurs fonctions appelaient `plt.show()`.

**Après :** les figures sont enregistrées avec un backend non interactif.

**Pourquoi :** un serveur, une CI ou un conteneur ne possède pas forcément de fenêtre
graphique. Des fichiers PNG sont aussi plus faciles à archiver dans un rapport.

### 4.11 Données et droits de réutilisation

**Avant :** le dossier complet pesait environ 692 Mo et contenait des images collectées sur
différents sites.

**Après :** les images sont exclues par `.gitignore`. Le dépôt contient seulement la structure
attendue et les statistiques du jeu historique.

**Pourquoi :** Git ne convient pas à un gros corpus d'images, et l'accès public à une image ne
garantit pas le droit de la republier. Une future version partageable devra associer à chaque
image son URL, son auteur et sa licence, ou s'appuyer sur un dataset explicitement libre.

### 4.12 Dépendances, tests et CI

**Avant :** aucun fichier ne permettait de reconstruire l'environnement et aucune vérification
automatique n'était fournie.

**Après :** `pyproject.toml` déclare Python et les bibliothèques. Cinq tests couvrent la
configuration portable, les erreurs de paramètres, la conservation du ratio et la génération
des rotations. Ruff, la compilation et les tests disposent de commandes locales vérifiées.

**Pourquoi :** ces contrôles ne prouvent pas la performance du modèle, mais ils détectent les
erreurs de syntaxe, d'import ou de logique élémentaire avant un commit.

### 4.13 Publication sans permission OAuth `workflow`

**Situation :** un workflow GitHub Actions avait été préparé pour exécuter automatiquement les
contrôles. GitHub exige toutefois que le token de GitHub CLI possède la permission OAuth
supplémentaire `workflow` pour publier ce fichier.

**Décision :** le propriétaire du compte a explicitement refusé d'élargir cette permission. Le
workflow et son badge ont donc été retirés avant le premier push.

**Pourquoi :** le principe du moindre privilège consiste à ne pas donner une permission plus
large lorsqu'elle n'est pas indispensable. La qualité reste vérifiable avec les commandes
locales `pytest`, `ruff` et `compileall`.

**Conséquence :** GitHub n'exécute pas automatiquement les tests lors d'un push. Cela ne doit
pas être présenté comme une CI active en entretien.

## 5. Inventaire des fichiers ajoutés

| Emplacement | Rôle |
| --- | --- |
| `configs/default.yaml` | Paramètres du dataset, du CNN et de l'entraînement |
| `src/deepmessier/config.py` | Lecture et validation de la configuration |
| `src/deepmessier/data.py` | Chargement train/validation |
| `src/deepmessier/preprocessing.py` | Normalisation et rotations |
| `src/deepmessier/model.py` | Construction du CNN |
| `src/deepmessier/training.py` | Callbacks, historique et courbes |
| `src/deepmessier/evaluation.py` | Métriques et matrice de confusion |
| `src/deepmessier/visualization.py` | Top-k et feature maps |
| `scripts/train.py` | Commande d'entraînement |
| `scripts/evaluate.py` | Commande d'évaluation |
| `scripts/predict.py` | Commande de prédiction |
| `scripts/prepare_images.py` | Commande de préparation des images |
| `tests/` | Tests unitaires légers |
| `reports/figures/` | Figures historiques sélectionnées |
| `reports/metrics/original_history.json` | Historique original conservé sans modification |

## 6. Vérifications réellement effectuées

| Vérification | État | Résultat |
| --- | --- | --- |
| Compilation de `src`, `scripts` et `tests` | Effectuée | Réussie |
| Analyse Ruff | Effectuée | Aucun problème |
| Tests unitaires | Effectuée | 5 tests réussis |
| Vérification des règles `.gitignore` | Effectuée | Dataset, modèles et environnement exclus |
| Contrôle de la taille du dépôt | Effectué | Environ 1,8 Mo avant métadonnées Git |
| Nouvel entraînement TensorFlow | Non effectué | TensorFlow et le dataset complet n'ont pas été chargés dans le test léger |
| Comparaison ancien/nouveau modèle | Non effectuée | Aucune amélioration de performance revendiquée |
| Audit juridique image par image | Non effectué | Dataset non publié par précaution |

## 7. Résultats qu'il est légitime d'annoncer

- Le dataset historique comporte 989 images d'entraînement et 210 de validation.
- Le prototype historique a atteint un pic d'accuracy de validation de 84,3 %.
- L'accuracy d'entraînement a atteint 100 %, ce qui indique un risque d'overfitting.
- Le dépôt modernisé compile, passe cinq tests et respecte les règles de lint.
- Le nouveau CNN est une proposition technique prête à être entraînée, pas un modèle dont la
  performance aurait déjà été démontrée.

Il ne faut pas annoncer que la modernisation a amélioré l'accuracy tant qu'une comparaison
contrôlée n'a pas été réalisée avec les mêmes splits et les mêmes métriques.

## 8. Questions probables en entretien

### Pourquoi ne pas publier les images ?

Le corpus est volumineux et provient de plusieurs sources Web. Sans inventaire des licences,
le publier créerait un risque juridique. Le code accepte donc un dataset externe.

### Pourquoi une classe `Autre` ?

Sans classe de rejet, le softmax choisirait toujours l'un des cinq objets de Messier, même pour
une image totalement différente. `Autre` donne au réseau des exemples négatifs, même si une
vraie gestion de l'inconnu demanderait aussi un seuil de confiance calibré.

### Pourquoi `GlobalAveragePooling2D` à la place de `Flatten` ?

Sur un petit dataset, `Flatten` peut produire une couche dense avec énormément de paramètres.
Le global average pooling réduit cette taille et donc le risque de surapprentissage.

### Pourquoi désactiver le mélange pendant l'évaluation ?

Pour conserver le même ordre entre les prédictions et les vrais labels. L'entraînement reste
mélangé ; seule l'évaluation est déterministe.

### Pourquoi ne pas avoir utilisé VGG16 ?

La variante apprenti de la SAÉ ne l'imposait pas. De plus, un transfert depuis ImageNet vers
des images astronomiques doit être évalué : les textures et structures visuelles sont très
différentes. Cela constitue une expérience future, pas une amélioration garantie.

### Que faudrait-il faire ensuite ?

Réentraîner l'ancien et le nouveau pipeline sur un split figé, enregistrer les seeds, comparer
accuracy, macro-F1 et matrices de confusion, puis répéter l'expérience plusieurs fois. Il
faudrait aussi documenter les sources d'images et tester sur un jeu externe jamais utilisé.

## 9. Commandes de reproduction

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
python scripts/train.py --data-root "../PDS/Data/Images"
python scripts/evaluate.py --validation-dir "../PDS/Data/Images/Test"
python scripts/predict.py "chemin/vers/image.jpg" --feature-maps
```

Ces commandes documentent le flux prévu. Le temps d'entraînement dépend du matériel et de la
présence de TensorFlow compatible avec l'environnement local.
