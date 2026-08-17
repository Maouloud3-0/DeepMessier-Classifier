# Organisation des données

Les images ne sont pas incluses dans Git en raison de leur volume et des droits de
réutilisation variables des sources Web.

Le chargeur attend un sous-dossier par classe avec la même structure pour l'entraînement et
la validation :

```text
data/raw/
├── train/
│   ├── Autre/
│   ├── M 100/
│   ├── M 35/
│   ├── M 97/
│   ├── M43/
│   └── M71/
└── validation/
    └── mêmes classes/
```

Le projet accepte également l'organisation historique `Train`/`Test` avec l'option
`--data-root` de `scripts/train.py`.

Avant de redistribuer un dataset, conservez pour chaque image son URL d'origine, son auteur,
sa licence et la date de collecte. Une image accessible publiquement n'est pas forcément
libre de droits.
