import cv2
import mediapipe as mp
import numpy as np

class MemeDetector:
    def __init__(self):
        
        self.mp_face_mesh = mp.solutions.face_mesh

        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        
        self.blank_img = cv2.imread("blank.jpg")
        self.mouth_img = cv2.imread("mouth.jpg")

        if self.blank_img is None or self.mouth_img is None:
            print("ERROR: blank.jpg or mouth.jpg not found!")
            exit()

    def calculate_mouth_openness(self, landmarks):
        
        upper_lip = landmarks[13]
        lower_lip = landmarks[14]

        distance = np.linalg.norm(np.array(upper_lip) - np.array(lower_lip))
        return distance

    def detect_mouth_state(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        mouth_is_open = False

        if results.multi_face_landmarks:
            face_landmarks = results.multi_face_landmarks[0]

            h, w, _ = frame.shape
            landmarks = []

            for lm in face_landmarks.landmark:
                x = int(lm.x * w)
                y = int(lm.y * h)
                landmarks.append([x, y])

            mouth_opening = self.calculate_mouth_openness(landmarks)

            
            print("Mouth distance:", int(mouth_opening))

            
            mouth_is_open = mouth_opening > 10    



        return mouth_is_open

    def run(self):
        cap = cv2.VideoCapture(0)

        cv2.namedWindow("Camera Feed", cv2.WINDOW_NORMAL)
        cv2.namedWindow("Meme Display", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Meme Display", 400, 400)

        print("Press Q to quit")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)

            mouth_open = self.detect_mouth_state(frame)

            meme = self.mouth_img if mouth_open else self.blank_img
            meme = cv2.resize(meme, (400, 400))

            status = "OPEN" if mouth_open else "CLOSED"
            color = (0,255,0) if mouth_open else (0,0,255)

            cv2.putText(frame, f"Mouth: {status}", (20,40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

            cv2.imshow("Camera Feed", frame)
            cv2.imshow("Meme Display", meme)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
 
        cap.release()
        cv2.destroyAllWindows()


def main():
    detector = MemeDetector()
    detector.run()


if __name__ == "__main__":
    main()
