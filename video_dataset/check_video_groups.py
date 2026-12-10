import os
from collections import Counter

real_folder = r"D:\DeepRealGuard\face++dataset\ffpp_real"
fake_folder = r"D:\DeepRealGuard\face++dataset\ffpp_fake"

parent = {}

def find(x):
    if parent[x] != x:
        parent[x] = find(parent[x])
    return parent[x]

def union(a, b):
    root_a = find(a)
    root_b = find(b)

    if root_a != root_b:
        parent[root_b] = root_a

real_ids = [
    os.path.splitext(f)[0]
    for f in os.listdir(real_folder)
    if f.lower().endswith(".mp4")
]

for video_id in real_ids:
    parent[video_id] = video_id

fake_files = [
    f for f in os.listdir(fake_folder)
    if f.lower().endswith(".mp4")
]

for filename in fake_files:
    video_id = os.path.splitext(filename)[0]
    ids = video_id.split("_")

    if len(ids) == 2:
        union(ids[0], ids[1])

groups = Counter(find(video_id) for video_id in real_ids)

print("Total real video IDs:", len(real_ids))
print("Total fake videos:", len(fake_files))
print("Independent groups:", len(groups))
print("Largest group size:", max(groups.values()))
print("Smallest group size:", min(groups.values()))
print("Group size distribution:", Counter(groups.values()))