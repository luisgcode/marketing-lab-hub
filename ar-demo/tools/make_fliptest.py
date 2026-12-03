"""iPhone Quick Look animation test: three small USDZ files with the real flame frames.
A = flipbook by scale, B = flipbook by visibility, C = control (one frame moving up and down)."""
import os, sys, glob, shutil, tempfile
from pxr import Usd, UsdGeom, UsdShade, Sdf, Gf, Vt, UsdUtils

OUT = sys.argv[1]
FRAMES = sorted(glob.glob(os.path.join(sys.argv[2], "f_*.jpg")))
W, H = 1.20, 0.42
FPS_TC = 24.0
STEP = 4.0  # 24 tc/s / 4 = 6 frames per second, same as the source frames


def stage_new(path, n_steps):
    st = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    root = UsdGeom.Xform.Define(st, "/Root")
    st.SetDefaultPrim(root.GetPrim())
    st.SetStartTimeCode(0)
    st.SetEndTimeCode(n_steps)
    st.SetTimeCodesPerSecond(FPS_TC)
    st.SetFramesPerSecond(FPS_TC)
    # dark frame around the flame so it reads as a fireplace
    fr = UsdGeom.Mesh.Define(st, "/Root/frame")
    m = 0.04
    pts = [(-W/2-m, -m, -0.003), (W/2+m, -m, -0.003), (W/2+m, H+m, -0.003), (-W/2-m, H+m, -0.003)]
    fr.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in pts]))
    fr.CreateFaceVertexCountsAttr([4]); fr.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    fr.CreateSubdivisionSchemeAttr("none")
    mat = UsdShade.Material.Define(st, "/Root/Looks/frame")
    sh = UsdShade.Shader.Define(st, "/Root/Looks/frame/PBR"); sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.03, 0.03, 0.03))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(fr.GetPrim()).Bind(mat)
    return st


def plane(st, path, tex):
    g = UsdGeom.Mesh.Define(st, path)
    pts = [(-W/2, 0, 0), (W/2, 0, 0), (W/2, H, 0), (-W/2, H, 0)]
    g.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in pts]))
    g.CreateFaceVertexCountsAttr([4]); g.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    g.CreateSubdivisionSchemeAttr("none")
    pv = UsdGeom.PrimvarsAPI(g).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    pv.Set(Vt.Vec2fArray([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)]))
    mp = "/Root/Looks/" + os.path.splitext(tex)[0]
    mat = UsdShade.Material.Define(st, mp)
    sh = UsdShade.Shader.Define(st, mp + "/PBR"); sh.CreateIdAttr("UsdPreviewSurface")
    rd = UsdShade.Shader.Define(st, mp + "/st"); rd.CreateIdAttr("UsdPrimvarReader_float2")
    rd.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tx = UsdShade.Shader.Define(st, mp + "/tex"); tx.CreateIdAttr("UsdUVTexture")
    tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("./" + tex))
    tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), "result")
    rgb = tx.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0, 0, 0))
    sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(rgb)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mat)
    return g


def package(work, name):
    cwd = os.getcwd(); os.chdir(work)
    try:
        UsdUtils.CreateNewARKitUsdzPackage(Sdf.AssetPath("model.usda"), os.path.join(OUT, name))
    finally:
        os.chdir(cwd)


def variant(kind, name):
    work = tempfile.mkdtemp()
    frames = FRAMES if kind != "C" else FRAMES[:1]
    n = len(FRAMES)
    st = stage_new(os.path.join(work, "model.usda"), n * STEP)
    for k, f in enumerate(frames):
        tex = f"flame_{k:02d}.jpg"; shutil.copy(f, os.path.join(work, tex))
        xf = UsdGeom.Xform.Define(st, f"/Root/f{k:02d}")
        t0, t1 = k * STEP, (k + 1) * STEP
        if kind == "A":
            sc = xf.AddScaleOp()
            on, off = Gf.Vec3f(1, 1, 1), Gf.Vec3f(0.001, 0.001, 0.001)
            sc.Set(on if k == 0 else off, 0.0)
            if k > 0:
                sc.Set(off, t0 - 0.5)
            sc.Set(on, t0); sc.Set(on, t1 - 0.5); sc.Set(off, t1)
            sc.Set(off, n * STEP)
        elif kind == "B":
            vis = xf.CreateVisibilityAttr()
            vis.Set(UsdGeom.Tokens.inherited if k == 0 else UsdGeom.Tokens.invisible, 0.0)
            vis.Set(UsdGeom.Tokens.inherited, t0); vis.Set(UsdGeom.Tokens.invisible, t1)
        else:
            tr = xf.AddTranslateOp()
            for i in range(0, int(n * STEP) + 1, int(STEP)):
                tr.Set(Gf.Vec3d(0, 0.15 if (i // int(STEP)) % 2 else 0.0, 0), float(i))
        plane(st, f"/Root/f{k:02d}/plane", tex)
    st.GetRootLayer().Save()
    package(work, name)
    shutil.rmtree(work, ignore_errors=True)


for k, nm in [("A", "test-a-scale.usdz"), ("B", "test-b-visibility.usdz"), ("C", "test-c-control.usdz")]:
    variant(k, nm)
print("done", len(FRAMES), "frames")
