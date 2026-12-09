
import cv2
from pathlib import Path

# Project paths
BASE_PATH = Path(__file__).resolve().parent

REAL_PATH = BASE_PATH / "face++dataset" / "ffpp_real"
FAKE_PATH = BASE_PATH / "face++dataset" / "ffpp_fake"

CASCADE_PATH = BASE_PATH / "cascades" / "haarcascade_frontalface_default.xml"
OUTPUT_PATH = BASE_PATH / "outputs" / "face_crops"

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

# Load Haar Cascade
face_detector = cv2.CascadeClassifier(str(CASCADE_PATH))

if face_detector.empty():
    raise RuntimeError("Could not load Haar Cascade XML file!")

print("Haar Cascade loaded successfully!")


def crop_largest_face(video_path):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        return None, 0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        return None, 0

    # Read the middle frame
    middle_frame = total_frames // 2
    cap.set(cv2.CAP_PROP_POS_FRAMES, middle_frame)

    success, frame = cap.read()
    cap.release()

    if not success:
        return None, 0

    # Convert frame to grayscale for face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40)
    )

    if len(faces) == 0:
        return None, 0

    # Select the largest detected face
    x, y, w, h = max(
        faces,
        key=lambda face: face[2] * face[3]
    )

    # Crop the face from the original color frame
    face_crop = frame[y:y+h, x:x+w]

    # Resize the cropped face
    resized_face = cv2.resize(face_crop, (128, 128))

    return resized_face, len(faces)


# Test 5 real and 5 fake videos
samples = [
    ("Real", REAL_PATH, ["000.mp4", "001.mp4", "002.mp4", "003.mp4", "004.mp4"]),
    ("Fake", FAKE_PATH, ["000_003.mp4", "001_870.mp4", "002_006.mp4",
                         "003_000.mp4", "004_982.mp4"])
]

total_videos = 0
successful_crops = 0
failed_crops = 0

for label, folder, filenames in samples:

    for filename in filenames:

        video_path = folder / filename
        total_videos += 1

        face_image, face_count = crop_largest_face(video_path)

        if face_image is not None:

            output_name = f"{label.lower()}_{Path(filename).stem}.jpg"
            output_file = OUTPUT_PATH / output_name

            cv2.imwrite(str(output_file), face_image)

            successful_crops += 1

            print(
                f"{label} | {filename} | "
                f"Face detected: {face_count} | "
                f"Saved: {output_name}"
            )

        else:
            failed_crops += 1
            print(f"{label} | {filename} | Face not detected")


print("\nFACE CROPPING TEST COMPLETED")
print("----------------------------")
print("Total videos:", total_videos)
print("Successful crops:", successful_crops)
print("Failed crops:", failed_crops)
print("Saved images folder:", OUTPUT_PATH)
