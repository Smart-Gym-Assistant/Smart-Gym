# Cadrage méthodologique — Smart Gym Assistant

**Réalisé par :** Manar Lahouel et Oumayma Bayar

## 1. Contexte

La pratique sportive nécessite une exécution régulière et adaptée des mouvements. Cependant, les utilisateurs ne disposent pas toujours d'un accompagnement permettant de suivre leurs exercices et d'obtenir un retour immédiat sur leur exécution.

Les techniques de Computer Vision et de Landmark Tracking permettent d'exploiter les informations corporelles présentes dans une vidéo afin d'automatiser l'analyse des mouvements.

## 2. Problématique

Comment concevoir un assistant sportif intelligent capable de reconnaître automatiquement plusieurs exercices physiques, de compter les répétitions et de fournir un retour sur les mouvements à partir d'une simple caméra ?

## 3. Objectif général

Développer une application de Computer Vision exploitant le suivi temporel des landmarks corporels pour analyser automatiquement les exercices sportifs.

## 4. Objectifs spécifiques

- Détecter les points caractéristiques du corps humain.
- Suivre les mouvements au cours du temps.
- Calculer les angles articulaires.
- Reconnaître automatiquement les exercices.
- Compter les répétitions.
- Identifier les mouvements incomplets et les écarts par rapport aux règles définies.
- Fournir un feedback visuel.
- Générer des statistiques de séance.
- Évaluer les performances sur des vidéos inédites.

## 5. Périmètre fonctionnel

L'application prend en charge trois exercices :

- Squat.
- Biceps Curl.
- Jumping Jack.

Les entrées seront des vidéos enregistrées ou un flux webcam local.

Les sorties seront le type d'exercice identifié, le nombre de répétitions, les angles articulaires et les indications relatives au mouvement observé.

## 6. Méthodologie retenue

1. Collecte et annotation des vidéos.
2. Utilisation d'un modèle préentraîné de Pose Estimation.
3. Extraction et suivi des landmarks.
4. Calcul des caractéristiques articulaires.
5. Reconnaissance temporelle des exercices.
6. Comptage des répétitions par machines à états.
7. Analyse des mouvements.
8. Intégration dans une application.
9. Évaluation et validation expérimentale.

## 7. Données utilisées

Le corpus sera principalement constitué de vidéos réelles filmées par les membres du binôme avec le consentement des participants.

Un objectif initial de 45 vidéos est fixé, soit 15 vidéos par exercice.

Les vidéos seront annotées manuellement avec le nom de l'exercice, le nombre réel de répétitions et les conditions de réalisation.

Une partie des données sera réservée exclusivement aux tests de généralisation.

## 8. Technologies

- Python.
- OpenCV.
- MediaPipe.
- NumPy.
- Streamlit.
- Scikit-learn.
- Git et GitHub.
- Visual Studio Code.

## 9. Évaluation

Les performances seront évaluées à l'aide des métriques suivantes :

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Matrice de confusion.
- Erreur absolue moyenne du comptage.
- FPS et stabilité du suivi.

## 10. Limites envisagées

Le fonctionnement peut être affecté par les occultations, les variations d'éclairage, la position de la caméra et les mouvements non reconnus.

Les indications produites par l'application correspondent à des règles expérimentales d'analyse vidéo et ne constituent pas une évaluation médicale ou professionnelle des postures.