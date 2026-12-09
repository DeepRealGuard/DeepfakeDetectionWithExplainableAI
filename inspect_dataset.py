import cv2
import os
import csv

real_folder = r"D:\DeepRealGuard\face++dataset\ffpp_real"
fake_folder = r"D:\DeepRealGuard\face++dataset\ffpp_fake"

results = []

def inspect_all_videos(folder, label):
    files = sorted(os.listdir(folder))
    total = len(files)

    for index, filename in enumerate(files):
        if not filename.lower().endswith(".mp4"):
            continue

        path = os.path.join(folder, filename)

        cap = cv2.VideoCapture(path)

        if not cap.isOpened():
            results.append([
                filename, label, 0, 0, 0, 0, 0, "Failed"
            ])
            cap.release()
            continue

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        duration = frames / fps if fps > 0 else 0

        results.append([
            filename, label, width, height,
            round(fps, 2), frames,
            round(duration, 2), "Success"
        ])

        cap.release()

        if (index + 1) % 100 == 0:
            print(label, ":", index + 1, "/", total)

inspect_all_videos(real_folder, 0)
inspect_all_videos(fake_folder, 1)

csv_path = r"D:\DeepRealGuard\video_properties.csv"

with open(csv_path, "w", newline="") as file:
    writer = csv.writer(file)

    writer.writerow([
        "filename", "label", "width", "height",
        "fps", "frames", "duration", "status"
    ])

    writer.writerows(results)

success = sum(1 for row in results if row[-1] == "Success")
failed = len(results) - success

print("\nINSPECTION COMPLETED")
print("Total videos:", len(results))
print("Successfully opened:", success)
print("Failed videos:", failed)
print("CSV saved at:", csv_path)