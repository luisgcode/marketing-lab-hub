"""Build iPhone (Quick Look) USDZ files with the same fireplace geometry and an animated
flame flipbook made of real video frames. Usage: python make_usdz.py <out_dir> <frames_dir>"""
import os, sys, glob, shutil, tempfile
import numpy as np
from pxr import Usd, UsdGeom, UsdShade, Sdf, Gf, Vt, UsdUtils

sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2]]
OUT, FRAMES = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
gen = {"__name__": "gen", "__file__": os.path.join(HERE, "make_v2.py")}
exec(open(os.path.join(HERE, "make_v2.py"), encoding="utf8").read(), gen)
MATS = gen["MATS"]
frames = sorted(glob.glob(os.path.join(FRAMES, "f_*.jpg")))[:1]  # iPhone: one clean real frame (flipbook stacked frames glitch in Quick Look)
N = len(frames)
STEP = 2.4  # timecodes per frame at 24 tc/s -> 10 fps


def mat_for(stage, path, mdef, tex=None, alpha=False, emissive_tex=False, black_diffuse=False):
    m = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/PBR")
    sh.CreateIdAttr("UsdPreviewSurface")
    pbr = (mdef or {}).get("pbrMetallicRoughness", {})
    bc = pbr.get("baseColorFactor", [1, 1, 1, 1])
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(pbr.get("metallicFactor", 0)))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(pbr.get("roughnessFactor", 0.5)))
    if tex:
        st = UsdShade.Shader.Define(stage, path + "/st")
        st.CreateIdAttr("UsdPrimvarReader_float2")
        st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        t = UsdShade.Shader.Define(stage, path + "/tex")
        t.CreateIdAttr("UsdUVTexture")
        t.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("./" + tex))
        t.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
        t.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
        t.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
        rgb = t.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        if black_diffuse:
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0, 0, 0))
        else:
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(rgb)
        if emissive_tex:
            sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(rgb)
        if alpha:
            a = t.CreateOutput("a", Sdf.ValueTypeNames.Float)
            sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(a)
    else:
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*bc[:3]))
        if len(bc) > 3 and bc[3] < 1:
            sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(bc[3]))
        if "emissiveFactor" in (mdef or {}):
            sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*mdef["emissiveFactor"]))
    m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return m


def mesh(stage, path, pts, nrm, uv, idx):
    g = UsdGeom.Mesh.Define(stage, path)
    g.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in pts]))
    g.CreateFaceVertexCountsAttr(Vt.IntArray([3] * (len(idx) // 3)))
    g.CreateFaceVertexIndicesAttr(Vt.IntArray([int(i) for i in idx]))
    g.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, n)) for n in nrm]))
    g.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    g.CreateSubdivisionSchemeAttr("none")
    pv = UsdGeom.PrimvarsAPI(g).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    pv.Set(Vt.Vec2fArray([Gf.Vec2f(float(u), 1.0 - float(v)) for u, v in uv]))
    return g


def build_usdz(width_in, height_in, dims, floor, usdz_path):
    tmpglb = os.path.join(tempfile.gettempdir(), "x.glb")
    gen["build"](width_in, height_in, dims, tmpglb, floor)
    prims, textures, _ = gen["LAST"]
    work = tempfile.mkdtemp()
    usda = os.path.join(work, "model.usda")
    stage = Usd.Stage.CreateNew(usda)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Root")
    stage.SetDefaultPrim(root.GetPrim())
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(N * STEP)
    stage.SetTimeCodesPerSecond(24)
    for name, q in prims.items():
        if name in ("flameA", "flameB"):
            continue
        g = mesh(stage, f"/Root/{name}", q["p"], q["n"], q["uv"], q["i"])
        tex = None
        if name in textures:
            fn = f"{name}.png"
            textures[name].save(os.path.join(work, fn))
            tex = fn
        m = mat_for(stage, f"/Root/Looks/{name}", MATS.get(name), tex=tex, alpha=bool(tex), emissive_tex=bool(tex))
        UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(m)
    # flame flipbook from real video frames, placed where the flame layer was
    fp = np.array(prims["flameA"]["p"], float)
    x0, x1 = fp[:, 0].min(), fp[:, 0].max()
    y0 = fp[:, 1].min()
    h_open = (fp[:, 1].max() - y0)
    z = fp[:, 2].max()
    cx, cy = (x0 + x1) / 2, y0 + h_open / 2
    hw, hh = (x1 - x0) / 2, h_open / 2
    quad_p = [(-hw, -hh, 0), (hw, -hh, 0), (hw, hh, 0), (-hw, hh, 0)]
    quad_n = [(0, 0, 1)] * 4
    quad_uv = [(0, 1), (1, 1), (1, 0), (0, 0)]
    for k, f in enumerate(frames):
        fn = f"flame_{k:02d}.jpg"
        shutil.copy(f, os.path.join(work, fn))
        xf = UsdGeom.Xform.Define(stage, f"/Root/Flame/f{k:02d}")
        xf.AddTranslateOp().Set(Gf.Vec3d(cx, cy, z + 0.0002 * k))
        if N == 1:
            g = mesh(stage, f"/Root/Flame/f{k:02d}/plane", quad_p, quad_n, quad_uv, [0, 1, 2, 0, 2, 3])
            m = mat_for(stage, f"/Root/Looks/flame{k:02d}", {"pbrMetallicRoughness": {"metallicFactor": 0, "roughnessFactor": 1}}, tex=fn, emissive_tex=True, black_diffuse=True)
            UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(m)
            continue
        sc = xf.AddScaleOp()
        on, off = Gf.Vec3f(1, 1, 1), Gf.Vec3f(1e-4, 1e-4, 1e-4)
        t0, t1 = k * STEP, (k + 1) * STEP
        sc.Set(off, 0.0) if k else sc.Set(on, 0.0)
        if k:
            sc.Set(off, t0 - 0.01)
        sc.Set(on, t0)
        sc.Set(on, t1 - 0.01)
        sc.Set(off, t1)
        sc.Set(off, N * STEP) if k < N - 1 else sc.Set(off, N * STEP + 0.01)
        g = mesh(stage, f"/Root/Flame/f{k:02d}/plane", quad_p, quad_n, quad_uv, [0, 1, 2, 0, 2, 3])
        m = mat_for(stage, f"/Root/Looks/flame{k:02d}", {"pbrMetallicRoughness": {"metallicFactor": 0, "roughnessFactor": 1}},
                    tex=fn, emissive_tex=True, black_diffuse=True)
        UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(m)
    stage.GetRootLayer().Save()
    cwd = os.getcwd()
    os.chdir(work)
    try:
        ok = UsdUtils.CreateNewARKitUsdzPackage(Sdf.AssetPath("model.usda"), os.path.abspath(usdz_path) if os.path.isabs(usdz_path) else os.path.join(cwd, usdz_path))
    finally:
        os.chdir(cwd)
    shutil.rmtree(work, ignore_errors=True)
    return ok


SIZES = {42: 20, 50: 21, 60: 21, 74: 21, 100: 21}
count = 0
for w, h in SIZES.items():
    for dims in (False, True):
        for fl in (None, 0, 12, 24, 36, 48, 60):
            name = f"fp-{w}{'-dims' if dims else ''}{'' if fl is None else '-h' + str(fl)}.usdz"
            build_usdz(w, h, dims, fl, os.path.join(OUT, name))
            count += 1
print("usdz files", count)
