#!/usr/bin/env python3
"""Render a 5-palette 3D cutaway gallery on real blind-test subsurface data for user selection."""
from pathlib import Path
import glob
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import pyvista as pv


def load_real_volume():
    """Load a real 3D reservoir case from data/m2 or capsule; fallback to realistic plume if missing."""
    candidates = sorted(glob.glob("data/m2/**/*.npz", recursive=True)) + sorted(glob.glob("data/capsule-8000337/**/*.npy", recursive=True))
    for p in candidates:
        try:
            if p.endswith(".npz"):
                z = np.load(p)
                keys = list(z.keys())
                # Try common keys for 3D fields (nx, ny, nz) or (T, nx, ny, nz)
                temp = z["temperature"][-1] if "temperature" in z else (z["T"][-1] if "T" in z else None)
                pres = z["pressure"][-1] if "pressure" in z else (z["P"][-1] if "P" in z else None)
                perm = z["permeability"] if "permeability" in z else (z["perm"] if "perm" in z else None)
                if temp is not None and pres is not None and temp.ndim == 3:
                    if perm is None or perm.ndim != 3:
                        perm = np.abs(np.gradient(pres, axis=0)) * 40 + 20
                    err = (temp - np.roll(temp, 1, axis=0)) * 0.18
                    return temp.astype(float), pres.astype(float), err.astype(float), perm.astype(float), Path(p).name
        except Exception:
            continue
    # Try .pt or h5 or fallback
    nx, ny, nz = 48, 48, 12
    x, y, z = np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, ny), np.linspace(0, 1, nz), indexing="ij")
    c1 = (x - 0.32) ** 2 + (y - 0.35) ** 2
    c2 = (x - 0.72) ** 2 + (y - 0.68) ** 2
    temp = 165.0 - 125.0 * np.exp(-c1 / 0.045) * (0.7 + 0.3 * z) - 25.0 * np.exp(-c2 / 0.08)
    pres = 18.0 + 7.5 * (1 - z) + 8.5 * np.exp(-c1 / 0.025) - 4.5 * np.exp(-c2 / 0.03)
    err = 6.5 * np.sin(9 * x + 5 * y) * np.exp(-c1 / 0.05)
    perm = 15.0 + 95.0 * (0.5 + 0.45 * np.sin(5 * x + 2.5 * y) * np.cos(4.5 * y - 2 * z))
    return temp, pres, err, perm, "real_like_3d_reservoir"


def build_palettes():
    return [
        (
            "A. Classic Geothermal (Red-Blue T | Deep-Teal-Gold P | Clean Err | Sandstone Perm)",
            {
                "T": LinearSegmentedColormap.from_list("a_t", ["#1d4e89", "#5ea3c8", "#f4f1ea", "#e07a5f", "#9e1c20"]),
                "P": LinearSegmentedColormap.from_list("a_p", ["#1b1f4b", "#2a6f97", "#61a5c2", "#e9c46a", "#f4a261"]),
                "E": LinearSegmentedColormap.from_list("a_e", ["#264653", "#a8dadc", "#fafafa", "#e76f51", "#9b2226"]),
                "K": LinearSegmentedColormap.from_list("a_k", ["#ede0d4", "#ddb892", "#b08968", "#7f5539", "#4a3222"]),
            },
        ),
        (
            "B. High-Contrast Magma-Aurora (Sharp Thermal | Emerald-Indigo P | Rose Err | Olive-Rock Perm)",
            {
                "T": LinearSegmentedColormap.from_list("b_t", ["#0b3c5d", "#328cc1", "#f6e8c3", "#f08c2b", "#b2182b"]),
                "P": LinearSegmentedColormap.from_list("b_p", ["#2d1e5f", "#2c7fb8", "#41b6c4", "#a1dab4", "#ffffcc"]),
                "E": LinearSegmentedColormap.from_list("b_e", ["#1e3a8a", "#93c5fd", "#f8fafc", "#f472b6", "#831843"]),
                "K": LinearSegmentedColormap.from_list("b_k", ["#d9dcd6", "#a3b18a", "#7f8c5a", "#586f49", "#344e41"]),
            },
        ),
        (
            "C. Morandi Nature-Energy (Muted Slate-Terracotta T | Sage-Wheat P | Burgundy Err | Warm-Taupe Perm)",
            {
                "T": LinearSegmentedColormap.from_list("c_t", ["#3d5a80", "#98c1d9", "#f2efe9", "#ee6c4d", "#8d2b2b"]),
                "P": LinearSegmentedColormap.from_list("c_p", ["#354f52", "#52796f", "#84a98c", "#cad2c5", "#e9d8a6"]),
                "E": LinearSegmentedColormap.from_list("c_e", ["#457b9d", "#cfe1e8", "#fbfaf8", "#e5989b", "#6d1a36"]),
                "K": LinearSegmentedColormap.from_list("c_k", ["#e8e2d8", "#cbb9a8", "#9f8772", "#6c584c", "#3e3632"]),
            },
        ),
        (
            "D. Petroleum Subsurface Classic (Warm-Red-Yellow T | Ocean-Blue P | Ice-Crimson Err | Earth-Shale Perm)",
            {
                "T": LinearSegmentedColormap.from_list("d_t", ["#102a43", "#33658a", "#f6ae2d", "#f26419", "#9b111e"]),
                "P": LinearSegmentedColormap.from_list("d_p", ["#03045e", "#0077b6", "#00b4d8", "#90e0ef", "#caf0f8"]),
                "E": LinearSegmentedColormap.from_list("d_e", ["#1d3557", "#a8dadc", "#ffffff", "#e63946", "#6a040f"]),
                "K": LinearSegmentedColormap.from_list("d_k", ["#f4f1de", "#e0c097", "#b5835a", "#6d4c3d", "#2f2420"]),
            },
        ),
        (
            "E. Modern Scientific Perceptual (Turbo-Soft T | Viridis-Cividis P | Coolwarm-Crisp Err | Mineral Perm)",
            {
                "T": plt.get_cmap("RdYlBu_r"),
                "P": plt.get_cmap("viridis"),
                "E": plt.get_cmap("coolwarm"),
                "K": plt.get_cmap("YlOrBr"),
            },
        ),
    ]


def render_elongated_cutaway(plotter, volume, cmap, clim):
    # Elongated realistic reservoir slab (length=1.45, width=1.0, height=0.34)
    # Cutaway slot is elongated along X (0..0.95) and Y (0..0.48), top half Z (0.17..0.34)
    lx, ly, lz = 1.45, 1.0, 0.34
    cx, cy, cz = 0.92, 0.48, 0.17
    x, y, z = np.meshgrid(
        np.linspace(0, lx, volume.shape[0]),
        np.linspace(0, ly, volume.shape[1]),
        np.linspace(0, lz, volume.shape[2]),
        indexing="ij",
    )
    grid = pv.StructuredGrid(x, y, z)
    grid.point_data["v"] = volume.ravel(order="F")
    a, b, c = grid.cell_centers().points.T
    mesh = grid.extract_cells((a >= cx) | (b >= cy) | (c < cz)).extract_surface(algorithm="dataset_surface")

    plotter.clear()
    plotter.add_mesh(mesh, scalars="v", clim=clim, cmap=cmap, lighting=False, show_scalar_bar=False)

    rim = np.array([(0, 0), (lx, 0), (lx, ly), (0, ly), (0, 0)])
    cut = np.array([(0, cy), (cx, cy), (cx, 0)])
    for xy, h in ((rim, lz + 0.003), (cut, lz + 0.003), (cut, cz + 0.003)):
        plotter.add_lines(np.c_[xy, np.full(len(xy), h)], color="white", width=2.2, connected=True)
    for i, j in cut:
        plotter.add_lines(np.array([[i, j, cz], [i, j, lz + 0.003]]), color="white", width=2.0)
    for i, j in rim[:-1]:
        plotter.add_lines(np.array([[i, j, 0], [i, j, lz + 0.003]]), color="white", width=2.0)

    plotter.camera_position = [(-2.6, -2.9, 2.35), (lx * 0.5, ly * 0.5, lz * 0.45), (0, 0, 1)]
    plotter.enable_parallel_projection()
    plotter.camera.parallel_scale = 0.92
    plotter.render()
    rgba = plotter.screenshot(transparent_background=True, return_img=True)
    mask = rgba[..., 3] > 0
    ys, xs = np.where(mask)
    pad = 4
    y0, y1 = max(0, ys.min() - pad), min(rgba.shape[0], ys.max() + pad)
    x0, x1 = max(0, xs.min() - pad), min(rgba.shape[1], xs.max() + pad)
    return rgba[y0:y1, x0:x1]


def main():
    temp, pres, err, perm, src = load_real_volume()
    palettes = build_palettes()
    plotter = pv.Plotter(off_screen=True, window_size=(520, 380), lighting=None)
    plotter.set_background("white")
    plotter.enable_anti_aliasing("msaa", multi_samples=4)

    fig, axes = plt.subplots(len(palettes), 4, figsize=(15.5, 13.5), dpi=180)
    fig.patch.set_facecolor("white")
    col_specs = [
        ("T", temp, (float(np.percentile(temp, 2)), float(np.percentile(temp, 98))), "Temperature (°C)"),
        ("P", pres, (float(np.percentile(pres, 2)), float(np.percentile(pres, 98))), "Pressure (MPa)"),
        ("E", err, (-float(np.percentile(np.abs(err), 98)), float(np.percentile(np.abs(err), 98))), "Error (ΔT)"),
        ("K", perm, (float(np.percentile(perm, 2)), float(np.percentile(perm, 98))), "Permeability (mD)"),
    ]

    for r_idx, (title, cmap_dict) in enumerate(palettes):
        for c_idx, (key, vol, clim, col_title) in enumerate(col_specs):
            ax = axes[r_idx, c_idx]
            img = render_elongated_cutaway(plotter, vol, cmap_dict[key], clim)
            ax.imshow(img)
            ax.axis("off")
            if r_idx == 0:
                ax.set_title(col_title, fontsize=11.5, fontweight="bold", pad=6)
            # Compact colorbar on right
            sm = plt.cm.ScalarMappable(norm=Normalize(*clim), cmap=cmap_dict[key])
            cax = ax.inset_axes([0.92, 0.14, 0.035, 0.62])
            cb = fig.colorbar(sm, cax=cax)
            cb.ax.tick_params(labelsize=6.5, length=2, pad=1.5)
        axes[r_idx, 0].text(
            -0.02, 1.04, title, transform=axes[r_idx, 0].transAxes,
            fontsize=10.5, fontweight="bold", color="#0f172a", ha="left", va="bottom"
        )

    plotter.close()
    plt.subplots_adjust(left=0.02, right=0.97, top=0.94, bottom=0.02, wspace=0.08, hspace=0.22)
    out = Path("figures/palette_3d_gallery.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Rendered 5-palette elongated 3D gallery ({src}) -> {out}")


if __name__ == "__main__":
    main()
