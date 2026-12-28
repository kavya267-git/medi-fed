# PyInstaller spec for the MediFed Hospital Agent (one-folder build). Run through build_agent.py.
# Two programs share one folder: "MediFed Hospital Agent.exe" (the window) and medifed-agent.exe (headless).
# Only what a hospital's machine needs is bundled: the agent, ml/ (node client, models, data check, training)
# and the two analytics modules the node uses (DP and explainability). Server, dashboard and database code are
# excluded explicitly.
from pathlib import Path

from PyInstaller.utils.hooks import collect_dynamic_libs, collect_submodules

HERE = Path(SPECPATH)
ROOT = HERE.parent

hidden = (
    collect_submodules("ml")
    + collect_submodules("analytics.privacy")
    + collect_submodules("analytics.explainability")
    + collect_submodules("sklearn.impute")
    + collect_submodules("sklearn.neighbors")
    + ["keyring.backends.Windows", "keyring.backends.fail"]
    # X-ray prediction reads images with Pillow; its format plugins are loaded on demand, so name them.
    + ["PIL.Image", "PIL.PngImagePlugin", "PIL.JpegImagePlugin", "PIL.BmpImagePlugin", "PIL.TiffImagePlugin"]
)
excluded = [
    "app", "backend", "fastapi", "starlette", "uvicorn", "sqlalchemy", "psycopg", "psycopg2", "jwt", "prophet",
    "statsmodels", "cmdstanpy", "matplotlib", "IPython", "jupyter", "pytest", "experiments",
    "analytics.forecasting", "analytics.hotspot", "analytics.geospatial", "analytics.planning",
]

a = Analysis(
    [str(HERE / "run_agent.py")],
    pathex=[str(ROOT), str(HERE)],
    # torchvision loads its compiled operators (_C_stable.pyd, image_stable.pyd) by path with torch.ops.load_library,
    # so PyInstaller does not find them on its own. Without them the X-ray model
    # fails to load ("operator torchvision::nms does not exist"); --help alone does not show it.
    binaries=collect_dynamic_libs("torchvision", search_patterns=["*.dll", "*.pyd"]),
    hiddenimports=hidden,
    excludes=excluded,
    noarchive=False,
)
pyz = PYZ(a.pure)

window = EXE(
    pyz, a.scripts, [], exclude_binaries=True, name="MediFed Hospital Agent", console=False, upx=False,
)
headless = EXE(
    pyz, a.scripts, [], exclude_binaries=True, name="medifed-agent", console=True, upx=False,
)
COLLECT(window, headless, a.binaries, a.datas, name="MediFed-Hospital-Agent", upx=False)
