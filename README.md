# Pipeline reproductible de Vision Artificielle sur données Kaggle

## Contexte industriel
Ce projet vise à développer une chaîne complète et reproductible de classification d’images pour un centre de tri/recyclage, où une caméra capture des objets sur un tapis convoyeur et le système prédit la matière (papier, plastique, métal, verre, carton, trash). L’objectif est de livrer un service industrialisable du dataset brut jusqu’à une API d’inférence, avec traçabilité, reproductibilité et robustesse.

## Objectifs
- Ingestion et versionnage de données (Kaggle)
- Préparation et qualité des données image (prétraitement, augmentation, splits)
- Baseline classique (features HOG + SVM/LogReg)
- Modèle deep learning (CNN, transfer learning)
- Packaging (Docker) et service d’inférence (API REST)
- Traçabilité : métriques, artefacts, reproductibilité, documentation

## Dataset
- **Source Kaggle** : asdasdasasdas/garbage-classification
- **Classes** : cardboard, glass, metal, paper, plastic, trash
- **Taille** : 2467 images (déséquilibré)

## Contraintes
- Variations d’éclairage, rotations, fonds, salissures, occlusions partielles
- Latence CPU raisonnable (déploiement local)
- Reproductibilité : seed, versions, configs, splits figés

## Architecture du projet
```
data/
  raw/           # Données brutes téléchargées
  raw_zips/      # Archives originales (ZIP)
  interim/       # Données intermédiaires (prétraitées)
  processed/     # Données prêtes pour l’entraînement
notebooks/       # EDA, analyses, visualisations
src/
  data/          # Scripts ingestion, manifest, split
  transforms/    # Prétraitements, augmentations
  models/        # Entraînement, évaluation, inférence
  api/           # Service d’inférence (FastAPI)
configs/         # Fichiers YAML/JSON de config
models/          # Checkpoints, exports (.pt/.onnx)
docker/          # Dockerfile, docker-compose
reports/         # Rapport PDF, figures, dataset card
```

## Reproductibilité
- Scripts reproductibles (seed, configs, versioning)
- Fichiers manifest.csv, metadata.parquet, splits.csv
- Rapport de qualité data (doublons, corrompus, déséquilibre)
- Commande unique pour rejouer le pipeline :
  ```bash
  python -m pipeline.run
  # ou
  make all
  ```

## Tâches principales
- T0 : Cadrage, contraintes, KPI
- T1 : Ingestion Kaggle, dataset card, manifest
- T2 : Modèle de données, metadata, splits
- T3 : Qualité & EDA
- T4 : Prétraitement, augmentation
- T5 : Baseline HOG + SVM/LogReg
- T6 : CNN (transfer learning, 2 configs)
- T7 : Évaluation (Accuracy, F1-macro, robustesse)
- T8 : Packaging Docker
- T9 : Déploiement API REST

## Exécution rapide
1. Installer les dépendances :
   ```bash
   pip install -r requirements.txt
   ```
2. Télécharger les données Kaggle (voir T1)
3. Lancer le pipeline :
   ```bash
   python -m pipeline.run
   ```
4. Lancer l’API :
   ```bash
   docker-compose up --build
   # ou
   python -m src.api.main
   ```

## Livrables
- Code structuré + scripts reproductibles
- Dataset card (reports/)
- Data quality report (reports/)
- Rapport technique (reports/)
- Docker image + instructions
- API REST + tests + latence
- Slides de soutenance

## Références
- Szeliski, Computer Vision: Algorithms and Applications
- Shanmugamani, Deep Learning for Computer Vision
- Bradski & Kaehler, Learning OpenCV
- Bishop, Pattern Recognition and Machine Learning
- Hartley & Zisserman, Multiple View Geometry in Computer Vision
- Forsyth & Ponce, Computer Vision: A Modern Approach
