import os

real_folder = r"D:\DeepRealGuard\face++dataset\ffpp_real"
fake_folder = r"D:\DeepRealGuard\face++dataset\ffpp_fake"

real_ids = {
    os.path.splitext(filename)[0]
    for filename in os.listdir(real_folder)
    if filename.lower().endswith(".mp4")
}

fake_files = [
    filename for filename in os.listdir(fake_folder)
    if filename.lower().endswith(".mp4")
]

matched = 0
unmatched = 0

for filename in fake_files:
    video_name = os.path.splitext(filename)[0]
    ids = video_name.split("_")

    if len(ids) == 2 and ids[0] in real_ids and ids[1] in real_ids:
        matched += 1
    else:
        unmatched += 1

print("REAL VIDEO IDs:", len(real_ids))
print("FAKE VIDEOS:", len(fake_files))
print("Both IDs matched:", matched)
print("IDs not matched:", unmatched)