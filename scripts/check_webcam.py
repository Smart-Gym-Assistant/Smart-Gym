import cv2

from config.settings import (
    CAMERA_INDEX,
    FRAME_WIDTH,
    FRAME_HEIGHT
)


def check_webcam():

    camera = cv2.VideoCapture(
        CAMERA_INDEX
    )

    if not camera.isOpened():

        camera.release()

        raise RuntimeError(
            "Impossible d'ouvrir la webcam."
        )

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        FRAME_WIDTH
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        FRAME_HEIGHT
    )

    try:

        while True:

            success, frame = camera.read()

            if not success:
                print("Erreur de lecture caméra.")
                break

            frame = cv2.flip(frame, 1)

            cv2.putText(
                frame,
                "Smart Gym Assistant - Camera Active",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            cv2.imshow(
                "Smart Gym Assistant",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":

    check_webcam()