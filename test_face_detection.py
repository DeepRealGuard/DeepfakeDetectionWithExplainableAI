
import cv2
from pathlib import Path

BASE_PATH = Path(__file__).resolve().parent

REAL_PATH = BASE_PATH / "face++dataset" / "ffpp_real"
FAKE_PATH = BASE_PATH / "face++dataset" / "ffpp_fake"

# Load Haar Cascade from project folder
cascade_path = (
    BASE_PATH / "cascades" /
    "haarcascade_frontalface_default.xml"
)

face_detector = cv2.CascadeClassifier(str(cascade_path))

if face_detector.empty():
    raise RuntimeError("Could not load Haar Cascade detector")

print("Haar Cascade loaded successfully!\n")


def detect_face(video_path):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        return False, 0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        return False, 0

    # Read middle frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames // 2)

    success, frame = cap.read()
    cap.release()

    if not success:
        return False, 0

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40)
    )

    return len(faces) > 0, len(faces)


# Test 10 real and 10 fake videos
sample_videos = []

sample_videos.extend(
    [(path, "Real") for path in sorted(REAL_PATH.glob("*.mp4"))[:10]]
)

sample_videos.extend(
    [(path, "Fake") for path in sorted(FAKE_PATH.glob("*.mp4"))[:10]]
)

detected = 0
not_detected = 0

print("FACE DETECTION TEST")
print("-------------------")

for video_path, label in sample_videos:

    found, face_count = detect_face(video_path)

    if found:
        detected += 1
        status = "Face detected"
    else:
        not_detected += 1
        status = "No face detected"

    print(
        f"{label} | {video_path.name} | "
        f"{status} | Faces: {face_count}"
    )

print("\nTEST SUMMARY")
print("------------")
print("Total videos:", len(sample_videos))
print("Faces detected:", detected)
print("Faces not detected:", not_detected)

print("\nFACE DETECTION TEST COMPLETED")
