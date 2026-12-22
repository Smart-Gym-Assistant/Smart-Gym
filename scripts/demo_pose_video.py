import argparse

import cv2
import numpy as np

from src.pose_detector import PoseDetector
from src.pose_visualizer import draw_pose


def run_video(video_path):

    video = cv2.VideoCapture(video_path)

    if not video.isOpened():

        video.release()

        raise ValueError(
            "Impossible d'ouvrir la vidéo."
        )

    fps = video.get(cv2.CAP_PROP_FPS)

    if not np.isfinite(fps) or fps <= 0:

        video.release()

        raise ValueError(
            "FPS de la vidéo invalide."
        )

    frame_index = 0

    try:

        with PoseDetector() as detector:

            while True:

                success, frame = video.read()

                if not success:

                    break

                timestamp_ms = int(

                    frame_index * 1000 / fps
                )

                landmarks, _ = detector.detect(

                    frame,

                    timestamp_ms
                )

                frame = draw_pose(

                    frame,

                    landmarks
                )

                cv2.imshow(

                    "Analyse video - Smart Gym",

                    frame
                )

                frame_index += 1

                if cv2.waitKey(1) & 0xFF == ord("q"):

                    break

    finally:

        video.release()

        cv2.destroyAllWindows()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("video_path")

    args = parser.parse_args()

    run_video(args.video_path)