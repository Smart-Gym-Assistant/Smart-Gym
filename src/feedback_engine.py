
FEEDBACK_MESSAGES = {

    "squat": {
        "good": "Bon squat !",
        "bad": "Verifiez le dos, les genoux et la descente."
    },

    "push_up": {
        "good": "Bonne pompe !",
        "bad": "Verifiez l'alignement du corps et des bras."
    },

    "biceps_curl": {
        "good": "Bon mouvement des biceps !",
        "bad": "Gardez les coudes stables et evitez le balancement."
    },

    "triceps_extension": {
        "good": "Bonne extension des triceps !",
        "bad": "Stabilisez les coudes et controlez les avant-bras."
    },

    "dumbbell_row": {
        "good": "Bon tirage !",
        "bad": "Stabilisez le tronc et controlez le tirage."
    },

    "shoulder_press": {
        "good": "Bon developpe des epaules !",
        "bad": "Controlez la montee et stabilisez le tronc."
    },

    "side_bend": {
        "good": "Bonne inclinaison laterale !",
        "bad": "Controlez l'inclinaison sans rotation du tronc."
    }
}


def get_feedback(exercise, quality, score):

    if exercise not in FEEDBACK_MESSAGES:
        return {
            "status": "unknown",
            "message": "Exercice non reconnu.",
            "color": (0, 255, 255)
        }

    if quality not in ["good", "bad"] or score < 0.65:

        return {
            "status": "uncertain",
            "message": "Analyse du mouvement...",
            "color": (0, 255, 255)
        }

    if quality == "good":

        return {
            "status": "good",
            "message": FEEDBACK_MESSAGES[exercise]["good"],
            "color": (0, 255, 0)
        }

    return {
        "status": "bad",
        "message": FEEDBACK_MESSAGES[exercise]["bad"],
        "color": (0, 0, 255)
    }
