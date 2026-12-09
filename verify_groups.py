import os
from collections import Counter

fake_folder = r"D:\DeepRealGuard\face++dataset\ffpp_fake"

pair_counts = Counter()

for filename in os.listdir(fake_folder):
    if filename.lower().endswith(".mp4"):
        name = os.path.splitext(filename)[0]
        ids = name.split("_")

        if len(ids) == 2:
            pair = tuple(sorted(ids))
            pair_counts[pair] += 1

print("Unique video pairs:", len(pair_counts))
print("Fake videos:", sum(pair_counts.values()))
print("Pairs with 2 fake videos:",
      sum(1 for count in pair_counts.values() if count == 2))
print("Pairs with 1 fake video:",
      sum(1 for count in pair_counts.values() if count == 1))
print("Other pair counts:",
      Counter(pair_counts.values()))

print("\nFirst 5 pairs:")
for pair, count in list(pair_counts.items())[:5]:
    print(pair, ":", count, "fake videos")