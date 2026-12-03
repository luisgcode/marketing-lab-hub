import json, struct, io, sys, os
import numpy as np
from PIL import Image, ImageFilter, ImageDraw, ImageFont

OUT = sys.argv[1]
PREV = sys.argv[2]
IN = 0.0254


def font(sz):
    for f in ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"]:
        if os.path.exists(f):
            return ImageFont.truetype(f, sz)
    return ImageFont.load_default()


def png(img):
    b = io.BytesIO()
    img.save(b, "PNG", optimize=True)
    return b.getvalue()


def flame_tex(seed, W=1024, H=320, height=0.62):
    r = np.random.default_rng(seed)
    x = np.linspace(0, 1, W)[None, :]
    y = np.linspace(1, 0, H)[:, None]
    ph = r.uniform(0, 6, 6)
    h = (height + 0.13 * np.sin(x * 29 + ph[0]) + 0.09 * np.sin(x * 61 + ph[1])
         + 0.06 * np.sin(x * 127 + ph[2]) + 0.08 * np.abs(np.sin(x * 8 + ph[3])))
    base = 0.04
    t = np.clip((y - base) / (h - base + 1e-6), 0, 1)
    inten = np.where(y < base, 0.9, (1 - t) ** 1.4)
    inten = inten * (0.82 + 0.18 * np.sin(x * 80 + y * 9 + ph[4]) ** 2)
    inten = np.clip(inten, 0, 1)
    stops = np.array([[0, 0, 0], [110, 12, 0], [215, 60, 0], [255, 140, 15], [255, 205, 90], [255, 240, 200]], float)
    pos = np.linspace(0, 1, len(stops))
    rgb = np.stack([np.interp(inten, pos, stops[:, c]) for c in range(3)], -1)
    a = np.clip(inten * 1.6, 0, 1) * 255
    return Image.fromarray(np.dstack([rgb, a]).astype(np.uint8), "RGBA").filter(ImageFilter.GaussianBlur(2.5))


def label_tex(text, w, h, vertical=False):
    W, H = int(w * 1000), int(h * 1000)
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    f = font(int(H * 0.52))
    col = (20, 20, 22, 255)
    white = (255, 255, 255, 255)
    sz = int(H * 0.52)
    while d.textlength(text, font=f) > W * 0.62 and sz > 10:
        sz -= 2
        f = font(sz)
    tw = d.textlength(text, font=f)
    cy = H // 2
    gap = 18
    d.rounded_rectangle([W / 2 - tw / 2 - gap, cy - H * 0.30, W / 2 + tw / 2 + gap, cy + H * 0.30],
                        radius=int(H * 0.3), fill=(255, 255, 255, 235))
    d.text((W / 2, cy), text, font=f, fill=col, anchor="mm")
    lw = max(3, H // 18)
    for x0, x1 in [(6, W / 2 - tw / 2 - gap - 8), (W / 2 + tw / 2 + gap + 8, W - 6)]:
        d.line([(x0, cy), (x1, cy)], fill=white, width=lw + 4)
        d.line([(x0, cy), (x1, cy)], fill=col, width=lw)
    for x in [4, W - 4]:
        d.line([(x, cy - H * 0.28), (x, cy + H * 0.28)], fill=white, width=lw + 4)
        d.line([(x, cy - H * 0.28), (x, cy + H * 0.28)], fill=col, width=lw)
    if vertical:
        img = img.rotate(90, expand=True)
    return img


MATS = {
    "body": {"pbrMetallicRoughness": {"baseColorFactor": [0.06, 0.06, 0.065, 1], "metallicFactor": 0.2, "roughnessFactor": 0.6}},
    "frame": {"pbrMetallicRoughness": {"baseColorFactor": [0.025, 0.025, 0.028, 1], "metallicFactor": 0.55, "roughnessFactor": 0.32}},
    "trim": {"pbrMetallicRoughness": {"baseColorFactor": [0.6, 0.6, 0.62, 1], "metallicFactor": 1.0, "roughnessFactor": 0.25}},
    "interior": {"pbrMetallicRoughness": {"baseColorFactor": [0.01, 0.01, 0.01, 1], "metallicFactor": 0.0, "roughnessFactor": 0.9}},
    "ember1": {"pbrMetallicRoughness": {"baseColorFactor": [1, 0.45, 0.1, 1], "metallicFactor": 0, "roughnessFactor": 0.2}, "emissiveFactor": [1.0, 0.42, 0.05]},
    "ember2": {"pbrMetallicRoughness": {"baseColorFactor": [1, 0.7, 0.3, 1], "metallicFactor": 0, "roughnessFactor": 0.2}, "emissiveFactor": [1.0, 0.68, 0.25]},
    "ember3": {"pbrMetallicRoughness": {"baseColorFactor": [0.5, 0.12, 0.03, 1], "metallicFactor": 0, "roughnessFactor": 0.3}, "emissiveFactor": [0.55, 0.12, 0.02]},
    "glass": {"pbrMetallicRoughness": {"baseColorFactor": [0.02, 0.02, 0.025, 0.10], "metallicFactor": 0.0, "roughnessFactor": 0.04}, "alphaMode": "BLEND"},
}
FACES = [((1, 0, 0), (0, 0, -1), (0, 1, 0)), ((-1, 0, 0), (0, 0, 1), (0, 1, 0)), ((0, 1, 0), (1, 0, 0), (0, 0, -1)),
         ((0, -1, 0), (1, 0, 0), (0, 0, 1)), ((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (-1, 0, 0), (0, 1, 0))]


def build(width_in, height_in, dims, path, floor=None):
    W, H, D = width_in * IN, height_in * IN, 0.14
    prims = {}

    def P(m):
        return prims.setdefault(m, {"p": [], "n": [], "uv": [], "i": []})

    def quad(m, a, b, c, d, n, uv=((0, 1), (1, 1), (1, 0), (0, 0))):
        q = P(m)
        k = len(q["p"])
        q["p"] += [a, b, c, d]
        q["n"] += [n] * 4
        q["uv"] += list(uv)
        q["i"] += [k, k + 1, k + 2, k, k + 2, k + 3]

    def box(m, x0, x1, y0, y1, z0, z1):
        c = np.array([(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2])
        h = np.array([(x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2])
        for n, u, v in FACES:
            n, u, v = np.array(n), np.array(u), np.array(v)
            cc = c + n * h
            uu = u * h
            vv = v * h
            quad(m, cc - uu - vv, cc + uu - vv, cc + uu + vv, cc - uu + vv, n)

    def tri(m, a, b, c):
        a, b, c = np.array(a), np.array(b), np.array(c)
        n = np.cross(b - a, c - a)
        n = n / (np.linalg.norm(n) + 1e-9)
        q = P(m)
        k = len(q["p"])
        q["p"] += [a, b, c]
        q["n"] += [n] * 3
        q["uv"] += [(0, 0)] * 3
        q["i"] += [k, k + 1, k + 2]

    zf = D / 2
    zb = zf - 0.095
    t = 0.03
    bot = 0.07
    top = H - 0.035
    box("body", -W / 2, W / 2, 0, H, -D / 2, zb)
    box("frame", -W / 2, W / 2, top, H, zb, zf)
    box("frame", -W / 2, W / 2, 0, bot, zb, zf)
    box("frame", -W / 2, -W / 2 + t, bot, top, zb, zf)
    box("frame", W / 2 - t, W / 2, bot, top, zb, zf)
    box("trim", -W / 2, W / 2, 0, 0.006, zf - 0.004, zf + 0.002)
    ox0, ox1 = -W / 2 + t, W / 2 - t
    quad("interior", (ox0, bot, zb + 0.001), (ox1, bot, zb + 0.001), (ox1, top, zb + 0.001), (ox0, top, zb + 0.001), (0, 0, 1))
    fh = (top - bot) * 0.92
    quad("flameA", (ox0, bot, zb + 0.012), (ox1, bot, zb + 0.012), (ox1, bot + fh, zb + 0.012), (ox0, bot + fh, zb + 0.012), (0, 0, 1))
    quad("flameB", (ox0, bot, zb + 0.045), (ox1, bot, zb + 0.045), (ox1, bot + fh * 0.75, zb + 0.045), (ox0, bot + fh * 0.75, zb + 0.045), (0, 0, 1))
    r = np.random.default_rng(11)
    n_cr = int((ox1 - ox0) / 0.012) * 2
    for _ in range(n_cr):
        cx = r.uniform(ox0 + 0.01, ox1 - 0.01)
        cz = r.uniform(zb + 0.03, zf - 0.012)
        s = r.uniform(0.006, 0.013)
        cy = bot + s * 0.6
        m = str(r.choice(["ember1", "ember2", "ember3"], p=[0.45, 0.35, 0.2]))
        j = r.uniform(0.7, 1.3, 5)
        V = [(cx + s * j[0], cy, cz), (cx - s * j[1], cy, cz), (cx, cy + s * 1.1 * j[2], cz), (cx, cy - s * 0.5, cz),
             (cx, cy, cz + s * j[3]), (cx, cy, cz - s * j[4])]
        for a, b, c in [(0, 2, 4), (4, 2, 1), (1, 2, 5), (5, 2, 0), (4, 3, 0), (1, 3, 4), (5, 3, 1), (0, 3, 5)]:
            tri(m, V[a], V[b], V[c])
    quad("glass", (ox0, bot, zf - 0.003), (ox1, bot, zf - 0.003), (ox1, top, zf - 0.003), (ox0, top, zf - 0.003), (0, 0, 1))
    textures = {"flameA": flame_tex(3), "flameB": flame_tex(9, height=0.45)}
    if dims:
        lh = 0.13
        quad("labW", (-W / 2, H + 0.025, zf), (W / 2, H + 0.025, zf), (W / 2, H + 0.025 + lh, zf), (-W / 2, H + 0.025 + lh, zf), (0, 0, 1))
        textures["labW"] = label_tex(f"{width_in} in  ·  {round(width_in * 2.54)} cm", W, lh)
        quad("labH", (W / 2 + 0.025, 0, zf), (W / 2 + 0.025 + lh, 0, zf), (W / 2 + 0.025 + lh, H, zf), (W / 2 + 0.025, H, zf), (0, 0, 1))
        textures["labH"] = label_tex(f"{height_in} in  ·  {round(height_in * 2.54)} cm", H, lh, vertical=True)

    if floor is not None:
        yoff = floor * IN
        for q in prims.values():
            q["p"] = [np.array(v, float) + np.array([0, yoff, 0]) for v in q["p"]]
        # footprint on the floor where the wall meets it
        quad("foot", (-W / 2, 0.002, D / 2), (W / 2, 0.002, D / 2), (W / 2, 0.002, -D / 2), (-W / 2, 0.002, -D / 2), (0, 1, 0))
        MATS["foot"] = {"pbrMetallicRoughness": {"baseColorFactor": [0.08, 0.08, 0.09, 0.35], "metallicFactor": 0, "roughnessFactor": 1}, "alphaMode": "BLEND"}
        if dims and floor > 0:
            lh = 0.13
            x0 = -W / 2 - 0.025 - lh
            quad("labM", (x0, 0.01, zf), (x0 + lh, 0.01, zf), (x0 + lh, yoff, zf), (x0, yoff, zf), (0, 0, 1))
            textures["labM"] = label_tex(f"{floor} in from floor", yoff, lh, vertical=True)

    global LAST
    LAST = (prims, textures, (W, H, D, zf, zb, t, bot, top, ox0, ox1, fh))
    blob = bytearray()
    views, acc = [], []

    def add(b, target=None):
        while len(blob) % 4:
            blob.append(0)
        off = len(blob)
        blob.extend(b)
        v = {"buffer": 0, "byteOffset": off, "byteLength": len(b)}
        if target:
            v["target"] = target
        views.append(v)
        return len(views) - 1

    def accessor(arr, ctype, typ, target):
        a = {"bufferView": add(arr.tobytes(), target), "componentType": ctype, "count": int(arr.shape[0]), "type": typ}
        if typ == "VEC3" and target == 34962:
            a["min"] = arr.min(0).tolist()
            a["max"] = arr.max(0).tolist()
        acc.append(a)
        return len(acc) - 1

    images, texs, materials, primitives = [], [], [], []
    for mname, q in prims.items():
        p = np.array(q["p"], np.float32)
        n = np.array(q["n"], np.float32)
        uv = np.array(q["uv"], np.float32)
        big = len(p) > 65535
        idx = np.array(q["i"], np.uint32 if big else np.uint16)
        attrs = {"POSITION": accessor(p, 5126, "VEC3", 34962), "NORMAL": accessor(n, 5126, "VEC3", 34962)}
        if mname in textures:
            attrs["TEXCOORD_0"] = accessor(uv, 5126, "VEC2", 34962)
        ii = accessor(idx, 5125 if big else 5123, "SCALAR", 34963)
        if mname in textures:
            images.append({"bufferView": add(png(textures[mname])), "mimeType": "image/png"})
            texs.append({"source": len(images) - 1, "sampler": 0})
            ti = len(texs) - 1
            ef = [1, 1, 1] if mname.startswith("flame") else [0.9, 0.9, 0.9]
            mat = {"pbrMetallicRoughness": {"baseColorTexture": {"index": ti}, "metallicFactor": 0, "roughnessFactor": 1},
                   "emissiveTexture": {"index": ti}, "emissiveFactor": ef, "alphaMode": "BLEND",
                   "doubleSided": not mname.startswith("flame")}
        else:
            mat = json.loads(json.dumps(MATS[mname]))
        mat["name"] = mname
        materials.append(mat)
        primitives.append({"attributes": attrs, "indices": ii, "material": len(materials) - 1})
    while len(blob) % 4:
        blob.append(0)
    g = {"asset": {"version": "2.0", "generator": "marketing-lab ar demo v2"}, "scene": 0, "scenes": [{"nodes": [0]}],
         "nodes": [{"mesh": 0, "name": f"Demo wall fireplace {width_in}in"}], "meshes": [{"primitives": primitives}],
         "materials": materials, "accessors": acc, "bufferViews": views, "buffers": [{"byteLength": len(blob)}],
         "textures": texs, "images": images,
         "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]}
    js = json.dumps(g, separators=(",", ":")).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(blob)))
        f.write(struct.pack("<II", len(js), 0x4E4F534A))
        f.write(js)
        f.write(struct.pack("<II", len(blob), 0x004E4942))
        f.write(blob)
    if width_in == 50 and dims:
        textures["labW"].save(os.path.join(PREV, "labW.png"))
    return os.path.getsize(path)


if __name__ == '__main__':
    SIZES = {42: 20, 50: 21, 60: 21, 74: 21, 100: 21}
    for w, h in SIZES.items():
        for dims in (False, True):
            for fl in (None, 0, 12, 24, 36, 48, 60):
                p = os.path.join(OUT, f"fp-{w}{'-dims' if dims else ''}{'' if fl is None else '-h' + str(fl)}.glb")
                build(w, h, dims, p, fl)
    