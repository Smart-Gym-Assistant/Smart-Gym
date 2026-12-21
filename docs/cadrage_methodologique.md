# Cadrage méthodologique — Smart Gym Assistant

## 1. Contexte

La Computer Vision permet d'analyser les mouvements humains à partir d'une caméra et d'assister les utilisateurs pendant leurs séances sportives sans nécessiter de capteurs physiques supplémentaires.

## 2. Problématique

Comment concevoir un coach sportif virtuel capable de reconnaître automatiquement plusieurs exercices, de compter leurs répétitions et d'identifier les erreurs d'exécution en temps réel à partir d'un flux webcam ?

## 3. Objectif général

Développer une application intelligente de coaching sportif basée sur le Landmark Tracking, le Machine Learning et l'analyse temporelle des mouvements.

## 4. Objectifs spécifiques

- Détecter et suivre les points caractéristiques du corps humain.
- Reconnaître automatiquement sept exercices sportifs.
- Compter les répétitions et identifier les cycles incomplets.
- Distinguer les mouvements corrects et incorrects.
- Fournir des indications de correction.
- Analyser les exercices en temps réel avec une webcam.
- Générer un bilan de séance.

## 5. Données

Le projet exploite le dataset public « A Multi-View Raw Video Dataset of Seven Fitness Exercises with Good/Bad Form Labels », publié sur Mendeley Data.

Ce corpus contient des vidéos réelles de sept exercices, annotées selon leur qualité d'exécution, avec plusieurs vues et plusieurs participants.

Source : https://data.mendeley.com/datasets/kgbb3yn47p/3

DOI : 10.17632/kgbb3yn47p.3

Licence : CC BY 4.0.

## 6. Méthodologie

1. Télécharger et explorer le dataset.
2. Préparer les annotations et les ensembles d'entraînement, de validation et de test.
3. Extraire les landmarks corporels avec MediaPipe.
4. Calculer les caractéristiques spatiales et temporelles des mouvements.
5. Entraîner un modèle de reconnaissance des exercices.
6. Entraîner un modèle d'évaluation de la qualité.
7. Développer un compteur de répétitions.
8. Développer les règles de feedback.
9. Intégrer le traitement en temps réel.
10. Évaluer les performances et les limites de l'application.

## 7. Technologies

Python 3.13, Visual Studio Code, OpenCV, MediaPipe, Scikit-learn, NumPy, Pandas, Streamlit, Git et GitHub.

## 8. Évaluation

Les performances seront mesurées à l'aide de l'Accuracy, Precision, Recall, F1-score, de la matrice de confusion, de l'erreur absolue moyenne de comptage et du temps de traitement vidéo.

## 9. Limites

Les annotations Good/Bad ne permettent pas à elles seules d'identifier chaque erreur biomécanique. Le système complétera la classification par des règles de mouvement explicites. Le feedback sera une assistance visuelle expérimentale et non une expertise médicale ou un remplacement d'un coach professionnel.