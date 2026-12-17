#!/usr/bin/env python3
"""Copy a scene folder with randomly perturbed camera extrinsics (for testing).

  python perturb_cams.py <scene in> <scene out> --rot-deg 0.5 --trans 0.1 [--seed 0] [--copy-images]

Each camera is rotated about a random axis by an angle drawn from N(0, rot_deg) and its centre is moved by a
random vector with per-axis N(0, trans) (scene units). Intrinsics and images are unchanged. Images are linked
(or copied with --copy-images). The input folder is only read.
"""
import argparse, math, os, random, shutil

def read_cam(path):
    with open(path) as f:
        a = [float(x) for x in f.read().split()]
    t, R = a[0:3], [a[3:6], a[6:9], a[9:12]]
    return t, R, a[12:]

def matmul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]

def rot(axis, ang):
    x, y, z = axis
    c, s, C = math.cos(ang), math.sin(ang), 1 - math.cos(ang)
    return [[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C]]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("dst")
    ap.add_argument("--rot-deg", type=float, default=0.5)
    ap.add_argument("--trans", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--copy-images", action="store_true")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    os.makedirs(a.dst, exist_ok=True)
    for name in sorted(os.listdir(a.src)):
        src = os.path.join(a.src, name)
        dst = os.path.join(a.dst, name)
        if not name.endswith(".cam"):
            if os.path.lexists(dst): os.remove(dst)
            if a.copy_images: shutil.copy2(src, dst)
            else: os.symlink(os.path.abspath(src), dst)
            continue
        t, R, rest = read_cam(src)
        # camera centre C = -R^T t
        C = [-sum(R[k][i] * t[k] for k in range(3)) for i in range(3)]
        ax = [rng.gauss(0, 1) for _ in range(3)]
        n = math.sqrt(sum(v * v for v in ax)); ax = [v / n for v in ax]
        ang = math.radians(rng.gauss(0, a.rot_deg))
        R2 = matmul(R, rot(ax, ang))  # small rotation in world frame
        C2 = [C[i] + rng.gauss(0, a.trans) for i in range(3)]
        t2 = [-sum(R2[i][k] * C2[k] for k in range(3)) for i in range(3)]
        with open(dst, "w") as f:
            f.write(" ".join("%.17g" % v for v in t2 + [x for r in R2 for x in r]) + "\n")
            f.write(" ".join("%.17g" % v for v in rest) + "\n")
        print("%s  rot %.3f deg  move %.4f" % (name, math.degrees(abs(ang)),
              math.sqrt(sum((C2[i] - C[i]) ** 2 for i in range(3)))))

if __name__ == "__main__":
    main()
