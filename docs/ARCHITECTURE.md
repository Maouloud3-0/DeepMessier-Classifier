# Architecture technique

## Flux principal

```text
Images par classe
      │
      ▼
Chargement TensorFlow ──► augmentation ──► normalisation [0, 1]
                                                │
                                                ▼
                            blocs Conv2D + BatchNorm + ReLU + Pooling
                                                │
                                                ▼
                          GlobalAveragePooling + Dense + Dropout
                                                │
                                                ▼
                                    probabilités des six classes
```

## Responsabilités

- `config.py` : validation et résolution portable des chemins ;
- `data.py` : chargement déterministe des dossiers d'images ;
- `preprocessing.py` : redimensionnement sans déformation et rotations hors TensorFlow ;
- `model.py` : définition et compilation du CNN ;
- `training.py` : callbacks, historique et courbes ;
- `evaluation.py` : rapport de classification et matrice de confusion ;
- `visualization.py` : prédiction top-k et feature maps.

Les scripts ne contiennent que l'interface en ligne de commande. La logique métier reste dans
la bibliothèque afin d'être testable et réutilisable dans un notebook ou une future API.
