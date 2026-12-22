# Description du dataset — Smart Gym Assistant

## 1. Source

A Multi-View Raw Video Dataset of Seven Fitness Exercises with Good/Bad Form Labels.

Source : https://data.mendeley.com/datasets/kgbb3yn47p/3

DOI : 10.17632/kgbb3yn47p.3

Licence : CC BY 4.0.

## 2. Description

Le dataset contient des vidéos réelles de personnes réalisant différents exercices sportifs dans des conditions d'enregistrement variées. Les données comprennent des exemples de bonne et de mauvaise exécution.

## 3. Classes étudiées

- Squat
- Biceps Curl
- Push-up
- Shoulder Press
- Dumbbell Row
- Side Bend
- Triceps Extension

## 4. Prétraitement

Les métadonnées ont été extraites à partir des vidéos originales. Les noms des exercices et les labels de qualité ont été standardisés et encodés numériquement.

Les doublons, les valeurs manquantes et les chemins des vidéos ont été contrôlés.

## 5. Séparation des données

Une séparation par participant a été appliquée avec une répartition cible de 70 % pour l'entraînement, 15 % pour la validation et 15 % pour le test.

Cette stratégie permet de limiter les risques de fuite de données.

## 6. Utilisation du dataset

Les vidéos serviront à extraire les landmarks corporels avec MediaPipe, à entraîner un modèle de reconnaissance des exercices et à développer un modèle d'évaluation de la qualité des mouvements.

## 7. Limites

Les labels Good/Bad permettent d'évaluer globalement la qualité des mouvements. Ils ne fournissent pas nécessairement le nombre exact de répétitions ou la nature précise de chaque erreur.

Un sous-ensemble de vidéos existantes sera annoté pour évaluer le comptage des répétitions et les règles de feedback.

## 8. Résultats de l'exploration

Les statistiques réelles sont disponibles dans le fichier results/dataset_summary.csv. Les graphiques correspondants sont enregistrés dans le dossier results.