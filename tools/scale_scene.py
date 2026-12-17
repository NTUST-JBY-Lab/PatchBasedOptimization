#!/usr/bin/env python3
"""Uniformly scale a scene (mesh + camera extrinsics) about the world origin, for testing scale dependence.

  python scale_scene.py <scale> <out dir> --mesh <in.ply> --scene <scene dir> [--scene <scene dir> ...]

Writes <out dir>/mesh.ply (vertex x,y,z multiplied by <scale>) and, for each --scene, <out dir>/<scene name>/
with every .cam rewritten (X' = s X  =>  t' = s t, R and intrinsics unchanged) and the images linked (--images copy|none
to copy them or leave them out). Inputs are only read. Supports PLY binary_little_endian and ascii with x,y,z as the first
vertex properties.
"""
import argparse, os, shutil, struct

def scale_ply(src, dst, s):
    with open(src, "rb") as f:
        header = b""
        while True:
            line = f.readline()
            header += line
            if line.strip() == b"end_header": break
        body = f.read()
    lines = header.decode("ascii").splitlines()
    fmt = next(l.split()[1] for l in lines if l.startswith("format"))
    nvert, props, in_vertex = 0, [], False
    for l in lines:
        t = l.split()
        if t[:1] == ["element"]:
            in_vertex = t[1] == "vertex"
            if in_vertex: nvert = int(t[2])
        elif t[:1] == ["property"] and in_vertex:
            if t[1] == "list": raise SystemExit("list property in vertex element not supported")
            props.append((t[1], t[2]))
    sizes = {"float": "f", "float32": "f", "double": "d", "float64": "d", "uchar": "B", "uint8": "B", "char": "b",
             "int8": "b", "short": "h", "int16": "h", "ushort": "H", "uint16": "H", "int": "i", "int32": "i",
             "uint": "I", "uint32": "I"}
    names = [p[1] for p in props]
    xyz = [names.index(c) for c in ("x", "y", "z")]
    if fmt == "binary_little_endian":
        st = struct.Struct("<" + "".join(sizes[p[0]] for p in props))
        out = bytearray()
        for i in range(nvert):
            v = list(st.unpack_from(body, i * st.size))
            for k in xyz: v[k] *= s
            out += st.pack(*v)
        out += body[nvert * st.size:]
        with open(dst, "wb") as f: f.write(header + bytes(out))
    elif fmt == "ascii":
        rows = body.decode("ascii").splitlines()
        for i in range(nvert):
            v = rows[i].split()
            for k in xyz: v[k] = repr(float(v[k]) * s)
            rows[i] = " ".join(v)
        with open(dst, "wb") as f: f.write(header + ("\n".join(rows) + "\n").encode("ascii"))
    else:
        raise SystemExit("unsupported PLY format " + fmt)

def scale_scene(src, dst, s, images):
    os.makedirs(dst, exist_ok=True)
    for name in sorted(os.listdir(src)):
        a, b = os.path.join(src, name), os.path.join(dst, name)
        if os.path.lexists(b): os.remove(b)
        if name.endswith(".cam"):
            with open(a) as f: lines = f.read().splitlines()
            v = [float(x) for x in lines[0].split()]
            v[0:3] = [x * s for x in v[0:3]]
            with open(b, "w") as f:
                f.write(" ".join("%.17g" % x for x in v) + "\n" + "\n".join(lines[1:]) + "\n")
        elif images == "copy": shutil.copy2(a, b)
        elif images == "link": os.symlink(os.path.realpath(a), b)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("scale", type=float); ap.add_argument("out")
    ap.add_argument("--mesh", required=True); ap.add_argument("--scene", action="append", default=[])
    ap.add_argument("--images", choices=["link", "copy", "none"], default="link",
                    help="link (symlink, default), copy, or none (cams only; copy the images in yourself)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    scale_ply(a.mesh, os.path.join(a.out, "mesh.ply"), a.scale)
    for sc in a.scene:
        scale_scene(sc, os.path.join(a.out, os.path.basename(os.path.normpath(sc))), a.scale, a.images)
    print("scaled by", a.scale, "->", a.out)
