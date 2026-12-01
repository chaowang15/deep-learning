"""Shared matplotlib style and output paths for the /3d-animation/ figures."""
import json
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "../../assets/3d-animation"))
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "font.sans-serif": ["PingFang SC", "Heiti SC", "Arial Unicode MS", "WenQuanYi Zen Hei",
                        "DejaVu Sans"],
    "axes.unicode_minus": False,
})
C = {"lbs": "#d1495b", "dqs": "#00798c", "ref": "#667085", "gt": "#30638e", "aux": "#edae49"}


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print("wrote", os.path.relpath(path, HERE))


def dump(obj, name):
    path = os.path.join(OUT, name)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
    print("wrote", os.path.relpath(path, HERE))
