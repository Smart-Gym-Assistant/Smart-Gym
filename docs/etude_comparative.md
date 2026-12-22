# Étude comparative des modèles de Pose Estimation

## 1. Introduction

L'estimation de pose humaine est une technique de Computer Vision permettant de localiser les points caractéristiques du corps humain dans une image ou une vidéo.

Dans le cadre du projet Smart Gym Assistant, ces points permettent d'analyser les mouvements, de calculer les angles articulaires, de reconnaître les exercices et de compter les répétitions.

## 2. Modèles étudiés

Deux solutions sont étudiées :

- MediaPipe Pose Landmarker.
- YOLO Pose.

## 3. Comparaison

| Critère | MediaPipe Pose | YOLO Pose |
|---|---|---|
| Points caractéristiques | 33 | 17 avec les modèles COCO standards |
| Modèles préentraînés | Oui | Oui |
| Analyse vidéo | Oui | Oui |
| Détection de plusieurs personnes | Possible | Possible |
| Exécution sur CPU | Possible | Possible |
| Réentraînement obligatoire | Non | Non |
| Temps de traitement | À mesurer | À mesurer |
| Robustesse | À évaluer | À évaluer |

## 4. Choix du modèle

MediaPipe Pose Landmarker est retenu comme modèle initial, car ses landmarks corporels permettent d'extraire les informations articulaires nécessaires à l'analyse des exercices sportifs.

Le choix sera validé par des expérimentations sur des vidéos réelles afin de mesurer la vitesse de traitement, la stabilité des landmarks et la capacité à reconnaître les mouvements.

## 5. Faisabilité technique

Le projet sera développé localement avec Python, Visual Studio Code et OpenCV. Une webcam et des vidéos enregistrées permettront de réaliser les expérimentations.

L'utilisation d'un modèle préentraîné permet d'éviter une phase d'entraînement initiale coûteuse.

## 6. Sources

- Google MediaPipe : https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker
- Ultralytics YOLO Pose : https://docs.ultralytics.com/tasks/pose