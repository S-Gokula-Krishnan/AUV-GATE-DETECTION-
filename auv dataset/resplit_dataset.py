"""Leak-free re-split of gate_COMBINED-1.

- Every white_balanced_* image is mapped to the GX video it was colour-corrected from
  (via flip-aware near-duplicate matching against GX frames).
- Splits are made by WHOLE VIDEO, so no frame (or its colour/augmented copy) crosses splits.
- val/test keep only one copy per source frame (train keeps Roboflow's 2 augmented copies).
Output: dataset_clean/{train,valid,test}/{images,labels} + data.yaml
"""
import os, re, shutil, collections, json
import numpy as np
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "gate_COMBINED-1")
DST = os.path.join(HERE, "dataset_clean")
VAL_VIDEOS = {"GX010679"}
TEST_VIDEOS = {"GX010683", "GX010670"}
NAMES = ["green gate", "red gate"]
base_re = re.compile(r"^(.*)_png\.rf\.[0-9a-f]+\.jpg$")


def feat(p, flip=False):
    im = Image.open(p).convert("L")
    if flip:
        im = ImageOps.mirror(im)
    a = np.asarray(im.resize((32, 32), Image.BILINEAR), np.float32).ravel()
    a -= a.mean()
    return a / (np.linalg.norm(a) + 1e-6)


items = []  # (split, filename, base)
for s in ("train", "valid", "test"):
    for f in sorted(os.listdir(os.path.join(SRC, s, "images"))):
        items.append((s, f, base_re.match(f).group(1)))

gx = [it for it in items if it[2].startswith("GX")]
wb = [it for it in items if not it[2].startswith("GX")]
print(f"GX images: {len(gx)}, white_balanced images: {len(wb)}")
G = np.stack([feat(os.path.join(SRC, s, "images", f)) for s, f, _ in gx])
gx_video = [b.split("_")[0] for _, _, b in gx]

# map each white_balanced *source frame* to a video (vote across its copies)
votes = collections.defaultdict(collections.Counter)
scores = []
for s, f, b in wb:
    p = os.path.join(SRC, s, "images", f)
    sim = np.maximum(G @ feat(p), G @ feat(p, True))
    i = int(sim.argmax())
    votes[b][gx_video[i]] += float(sim[i])
    scores.append(float(sim[i]))
wb_video = {b: c.most_common(1)[0][0] for b, c in votes.items()}
print(f"white_balanced match corr: median={np.median(scores):.3f}, <0.90: {sum(x < 0.9 for x in scores)}")


def video_of(base):
    return base.split("_")[0] if base.startswith("GX") else wb_video[base]


def split_of(v):
    return "test" if v in TEST_VIDEOS else "valid" if v in VAL_VIDEOS else "train"


if os.path.exists(DST):
    shutil.rmtree(DST)
seen_eval = set()
counts = collections.Counter()
per_video = collections.Counter()
for s, f, b in items:
    v = video_of(b)
    ns = split_of(v)
    if ns != "train":
        if b in seen_eval:  # one copy per source frame in val/test
            continue
        seen_eval.add(b)
    for sub, ext in (("images", ".jpg"), ("labels", ".txt")):
        d = os.path.join(DST, ns, sub)
        os.makedirs(d, exist_ok=True)
        name = os.path.splitext(f)[0] + ext
        shutil.copy2(os.path.join(SRC, s, sub, name), os.path.join(d, name))
    counts[ns] += 1
    per_video[(ns, v)] += 1

with open(os.path.join(DST, "data.yaml"), "w") as fh:
    fh.write(f"path: {DST.replace(os.sep, '/')}\ntrain: train/images\nval: valid/images\ntest: test/images\n"
             f"nc: 2\nnames: {json.dumps(NAMES)}\n")
print("new split sizes:", dict(counts))
for k in sorted(per_video):
    print("  ", k, per_video[k])
