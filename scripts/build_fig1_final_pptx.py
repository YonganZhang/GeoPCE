"""Build 1:1 hybrid-fidelity editable PowerPoint (figures/final/fig1.pptx) from approved figures/final/fig1.png.

Follows content-real-ppt hybrid preservation & ECMA-376 zero-repair standards:
- Preserves matte scientific-illustration artwork assets in figures/final/fig1_assets/ with
  exterior flood-fill soft alpha matting and clean local text erasure.
- Rebuilds ALL text labels (Times New Roman), module container cards, dashed panel borders,
  schematic charts, P&ID vector symbols, and strictly orthogonal (90-degree) connecting arrows
  as native editable PowerPoint shapes.
- Polishes both inter-panel orthogonal routing groups:
  (1) Both ΔP and Temperature from Panel b connect cleanly into Panel c without crossing.
  (2) Multi-Well Rate Control in Panel d feeds all 3 control valves AND loops cleanly back to Panel a.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
FINAL_DIR = ROOT / "figures" / "final"
SOURCE_PNG = FINAL_DIR / "fig1.png"
ASSETS_DIR = FINAL_DIR / "fig1_assets"
DEFAULT_PPTX = FINAL_DIR / "fig1.pptx"

# Palette matched directly to figures/final/fig1.png
PANEL_NAVY = "16324F"
ARROW_NAVY = "0B3052"
TEXT_INK = "101317"

BLUE_INPUT = "D1F0FD"
BLUE_UFNO = "CCEDFD"
BLUE_REFINE = "D8EAF2"
BLUE_WELLBORE = "E8F5FC"
BLUE_PLANT = "C9ECFC"
STROKE_BLUE = "264E70"

GREEN_DARCY = "EAF8E6"
GREEN_CEM = "EAF8E5"
GREEN_NPV = "E3F5C4"
STROKE_GREEN = "365E44"

CREAM_CARD = "FBEDDC"
STROKE_CREAM = "2E2B27"


def px(value: float) -> int:
    return Inches(value / 96.0)


def rgb(hex_color: str) -> RGBColor:
    return RGBColor.from_string(hex_color)


def hex_to_bgr(hex_color: str) -> np.ndarray:
    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)
    return np.array([b, g, r], dtype=np.float32)


def soft_exterior_cutout(
    crop_bgr: np.ndarray,
    bg_hex: str = "FFFFFF",
    tol: float = 24.0,
    feather_px: float = 1.6,
    force_clear_rects: list[tuple[int, int, int, int]] | None = None,
    protect_rects: list[tuple[int, int, int, int]] | None = None,
) -> np.ndarray:
    """Exterior-connected flood-fill soft alpha matting preserving internal highlights."""
    work = crop_bgr.copy()
    h, w = work.shape[:2]
    bg_bgr = hex_to_bgr(bg_hex)

    forced_bg = np.zeros((h, w), dtype=bool)
    if force_clear_rects:
        for rx0, ry0, rx1, ry1 in force_clear_rects:
            cx0, cy0 = max(0, rx0), max(0, ry0)
            cx1, cy1 = min(w, rx1), min(h, ry1)
            forced_bg[cy0:cy1, cx0:cx1] = True
            work[cy0:cy1, cx0:cx1] = bg_bgr.astype(np.uint8)

    diff = np.linalg.norm(work.astype(np.float32) - bg_bgr[None, None, :], axis=2)
    if bg_hex.upper() == "FFFFFF":
        sat = np.max(work, axis=2).astype(np.float32) - np.min(work, axis=2).astype(np.float32)
        is_bg_like = ((np.min(work, axis=2) >= 255 - tol) & (sat <= 18.0)) | forced_bg
    else:
        is_bg_like = (diff <= tol) | forced_bg

    if protect_rects:
        for px0, py0, px1, py1 in protect_rects:
            is_bg_like[max(0, py0):min(h, py1), max(0, px0):min(w, px1)] = False

    labeled, _ = ndimage.label(is_bg_like)
    border_ids = (
        set(np.unique(labeled[0, :]))
        | set(np.unique(labeled[-1, :]))
        | set(np.unique(labeled[:, 0]))
        | set(np.unique(labeled[:, -1]))
    ) - {0}
    ext_bg = np.isin(labeled, list(border_ids)) | forced_bg

    dist = ndimage.distance_transform_edt(~ext_bg)
    alpha = np.clip(dist / max(feather_px, 1e-3), 0.0, 1.0)
    alpha_u8 = (alpha * 255.0).astype(np.uint8)

    rgba = cv2.cvtColor(work, cv2.COLOR_BGR2BGRA)
    rgba[:, :, 3] = alpha_u8
    return rgba


def inpaint_dark_text(
    crop_bgr: np.ndarray,
    local_rects: list[tuple[int, int, int, int]],
    gray_thresh: int = 165,
    dilate_px: int = 2,
) -> np.ndarray:
    """Erase dark text strokes inside specified local rectangles via Telea inpainting."""
    out = crop_bgr.copy()
    gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    mask = np.zeros(gray.shape, dtype=np.uint8)
    for x0, y0, x1, y1 in local_rects:
        sub = gray[y0:y1, x0:x1]
        sub_mask = (sub < gray_thresh).astype(np.uint8) * 255
        mask[y0:y1, x0:x1] = np.maximum(mask[y0:y1, x0:x1], sub_mask)
    if dilate_px > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
        mask = cv2.dilate(mask, kernel, iterations=1)
    if np.any(mask):
        out = cv2.inpaint(out, mask, 4, cv2.INPAINT_TELEA)
    return out


def clear_dark_navy_stubs(crop_bgr: np.ndarray, local_rects: list[tuple[int, int, int, int]], bg_hex: str = "FFFFFF") -> np.ndarray:
    """Replace dark navy arrow pixels in local boundary zones with clean background color."""
    out = crop_bgr.copy()
    bg = hex_to_bgr(bg_hex).astype(np.uint8)
    for x0, y0, x1, y1 in local_rects:
        sub = out[y0:y1, x0:x1]
        # Dark navy pixels: low R (<85), moderate B, low luminance (<130)
        b, g, r = sub[:, :, 0].astype(int), sub[:, :, 1].astype(int), sub[:, :, 2].astype(int)
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        is_navy = (lum < 145) & (r < 110)
        mask = is_navy.astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.dilate(mask, kernel, iterations=1)
        sub[mask > 0] = bg
    return out


def extract_all_assets(img_bgr: np.ndarray, assets_dir: Path) -> dict[str, tuple[Path, tuple[int, int, int, int]]]:
    """Extract all 25 preserved matte illustration assets with 1:1 pixel bboxes."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    registry: dict[str, tuple[Path, tuple[int, int, int, int]]] = {}

    def save_asset(asset_id: str, bbox: tuple[int, int, int, int], rgba: np.ndarray) -> None:
        x0, y0, x1, y1 = bbox
        assert rgba.shape[1] == (x1 - x0) and rgba.shape[0] == (y1 - y0), f"Aspect mismatch on {asset_id}"
        out_path = assets_dir / f"{asset_id}.png"
        cv2.imwrite(str(out_path), rgba)
        registry[asset_id] = (out_path, bbox)

    # R01: Panel a subsurface cutaway (extend rock strata behind right-side property cards so dragging cards shows clean rock!)
    b01 = (41, 92, 469, 366)
    c01 = img_bgr[b01[1]:b01[3], b01[0]:b01[2]].copy()
    # Extend rock strata horizontally from x_global=386..393 across x_global=394..468 for y_global=175..330
    lx_src0, lx_src1 = 385 - b01[0], 393 - b01[0]
    lx_dst0, lx_dst1 = 394 - b01[0], 468 - b01[0]
    for gy in range(176, 331):
        ly = gy - b01[1]
        # Rock right edge tapers below gy=305
        max_gx = 468 if gy <= 305 else int(468 - (gy - 305) * 1.55)
        cur_dst1 = min(lx_dst1, max(lx_dst0, max_gx - b01[0]))
        if cur_dst1 > lx_dst0:
            sample_strip = np.median(c01[ly, lx_src0:lx_src1, :], axis=0).astype(np.uint8)
            c01[ly, lx_dst0:cur_dst1, :] = sample_strip
        if cur_dst1 < c01.shape[1]:
            c01[ly, cur_dst1:, :] = 255
    rgba01 = soft_exterior_cutout(
        c01, "FFFFFF", tol=20.0, feather_px=1.5,
        force_clear_rects=[
            (126 - b01[0], 0, 194 - b01[0], 109 - b01[1]),          # clear raster "wells" (left)
            (338 - b01[0], 0, 404 - b01[0], 109 - b01[1]),          # clear raster "wells" (right)
            (158 - b01[0], 344 - b01[1], 396 - b01[0], b01[3] - b01[1]),  # clear raster "Heterogeneous reservoir"
        ],
        protect_rects=[(60, 45, 360, 225)],  # protect white internal pipe flow arrows & wellheads
    )
    save_asset("R01_subsurface_cutaway", b01, rgba01)

    # R02: Panel b 3D Subsurface & Well Inputs 4 stacked slices
    b02 = (532, 182, 690, 326)
    c02 = img_bgr[b02[1]:b02[3], b02[0]:b02[2]].copy()
    save_asset("R02_input_slices", b02, soft_exterior_cutout(c02, BLUE_INPUT, tol=28.0, feather_px=1.5))

    # R03 & R04: Pressure U-FNO stacked slices (left 4, right 2)
    b03 = (754, 108, 949, 203)
    save_asset("R03_pressure_ufno_left", b03, soft_exterior_cutout(img_bgr[b03[1]:b03[3], b03[0]:b03[2]], BLUE_UFNO, tol=28.0))
    b04 = (983, 108, 1084, 203)
    save_asset("R04_pressure_ufno_right", b04, soft_exterior_cutout(img_bgr[b04[1]:b04[3], b04[0]:b04[2]], BLUE_UFNO, tol=28.0))

    # R05: Pressure Refinement gauge + fine grid icon
    b05 = (1152, 144, 1269, 194)
    c05 = img_bgr[b05[1]:b05[3], b05[0]:b05[2]].copy()
    save_asset(
        "R05_pressure_refinement_icon", b05,
        soft_exterior_cutout(c05, BLUE_REFINE, tol=22.0, feather_px=1.4, protect_rects=[(4, 3, 50, 47)]),
    )

    # R06: ΔP 4 stacked slices (clean off bottom arrow stub)
    b06 = (1324, 92, 1466, 198)
    c06 = clear_dark_navy_stubs(img_bgr[b06[1]:b06[3], b06[0]:b06[2]], [(75, 96, 95, 106)], "FFFFFF")
    save_asset("R06_delta_p_slices", b06, soft_exterior_cutout(c06, "FFFFFF", tol=18.0, feather_px=1.4))

    # R07: Darcy Velocity Field quiver vector interior (placed inside crisp native white bordered frame)
    b07 = (860, 262, 1108, 339)
    c07 = cv2.cvtColor(img_bgr[b07[1]:b07[3], b07[0]:b07[2]].copy(), cv2.COLOR_BGR2BGRA)
    c07[:, :, 3] = 255
    save_asset("R07_darcy_quiver", b07, c07)

    # R08: S_cum 3D translucent cuboid (start at y=258 below raster "cum" subscript)
    b08 = (1124, 258, 1260, 340)
    save_asset("R08_scum_cuboid", b08, soft_exterior_cutout(img_bgr[b08[1]:b08[3], b08[0]:b08[2]], GREEN_DARCY, tol=24.0))

    # R09: Pre-FFT Skip Fourier wave + skip arc icon (placed cleanly inside shifted Pre-FFT card)
    b09_src = (728, 342, 811, 381)
    b09_dst = (728, 333, 811, 372)
    save_asset("R09_pre_fft_icon", b09_dst, soft_exterior_cutout(img_bgr[b09_src[1]:b09_src[3], b09_src[0]:b09_src[2]], CREAM_CARD, tol=24.0))

    # R10 & R11: Temperature U-FNO stacked slices (left 4, right 2)
    b10 = (754, 420, 954, 510)
    save_asset("R10_temp_ufno_left", b10, soft_exterior_cutout(img_bgr[b10[1]:b10[3], b10[0]:b10[2]], BLUE_UFNO, tol=28.0))
    b11 = (990, 420, 1103, 510)
    save_asset("R11_temp_ufno_right", b11, soft_exterior_cutout(img_bgr[b11[1]:b11[3], b11[0]:b11[2]], BLUE_UFNO, tol=28.0))

    # R12: Advective Front Head thermal wave + arrow icon
    b12 = (1158, 455, 1281, 504)
    save_asset("R12_advective_front_icon", b12, soft_exterior_cutout(img_bgr[b12[1]:b12[3], b12[0]:b12[2]], CREAM_CARD, tol=22.0))

    # R13: Temperature 4 stacked slices (clean off bottom two dark navy vertical line stubs)
    b13 = (1328, 394, 1483, 512)
    c13 = clear_dark_navy_stubs(img_bgr[b13[1]:b13[3], b13[0]:b13[2]], [(80, 96, 112, 118)], "FFFFFF")
    save_asset("R13_temperature_slices", b13, soft_exterior_cutout(c13, "FFFFFF", tol=18.0, feather_px=1.4))

    # R14: Panel c Pore Storage porous sandstone cube + inflow/outflow arrows (erase embedded "Pore Storage (V_p)" text!)
    b14 = (45, 703, 273, 825)
    c14 = img_bgr[b14[1]:b14[3], b14[0]:b14[2]].copy()
    c14 = inpaint_dark_text(c14, [(102 - b14[0], 742 - b14[1], 222 - b14[0], 804 - b14[1])], gray_thresh=145, dilate_px=2)
    save_asset("R14_pore_storage_cube", b14, soft_exterior_cutout(c14, "FFFFFF", tol=18.0, feather_px=1.5))

    # R15: Wellbore cutaway interior
    b15 = (297, 693, 393, 833)
    c15 = img_bgr[b15[1]:b15[3], b15[0]:b15[2]].copy()
    save_asset("R15_wellbore_cutaway", b15, soft_exterior_cutout(c15, BLUE_WELLBORE, tol=16.0, feather_px=1.2))

    # R16: Constrained CEM/MPC interlocking gears
    b16 = (619, 803, 692, 850)
    save_asset("R16_cem_gears", b16, soft_exterior_cutout(img_bgr[b16[1]:b16[3], b16[0]:b16[2]], GREEN_CEM, tol=22.0))

    # R17: Agent robot (erase "Agent" text on chest & clean touching arrow tips at ears/right arm)
    b17 = (786, 696, 913, 837)
    c17 = img_bgr[b17[1]:b17[3], b17[0]:b17[2]].copy()
    c17 = inpaint_dark_text(c17, [(813 - b17[0], 791 - b17[1], 883 - b17[0], 824 - b17[1])], gray_thresh=165, dilate_px=2)
    c17 = clear_dark_navy_stubs(
        c17,
        [
            (0, 738 - b17[1], 796 - b17[0], 762 - b17[1]),          # left ear arrow tip
            (895 - b17[0], 738 - b17[1], b17[2] - b17[0], 762 - b17[1]),  # right ear arrow tip
            (903 - b17[0], 778 - b17[1], b17[2] - b17[0], 795 - b17[1]),  # right arm arrow bar
        ],
        "FFFFFF",
    )
    rgba17 = soft_exterior_cutout(
        c17, "FFFFFF", tol=16.0, feather_px=1.4,
        force_clear_rects=[
            (0, 825 - b17[1], 806 - b17[0], b17[3] - b17[1]),                # trim clipped left ground-shadow wing
            (887 - b17[0], 825 - b17[1], b17[2] - b17[0], b17[3] - b17[1]),  # trim clipped right ground-shadow wing
        ],
        protect_rects=[(804 - b17[0], 722 - b17[1], 888 - b17[0], 832 - b17[1])],  # protect white head & chest highlights
    )
    save_asset("R17_agent_robot", b17, rgba17)

    # R18: Surface ORC Plant + cooling towers + pylon (erase "ORC Plant" facade text & exclude CEM box corner + robot base)
    b18 = (640, 832, 1042, 991)
    c18 = img_bgr[b18[1]:b18[3], b18[0]:b18[2]].copy()
    c18 = inpaint_dark_text(c18, [(845 - b18[0], 905 - b18[1], 917 - b18[0], 935 - b18[1])], gray_thresh=165, dilate_px=2)
    rgba18 = soft_exterior_cutout(
        c18, "FFFFFF", tol=13.0, feather_px=1.5,
        force_clear_rects=[
            (0, 0, 716 - b18[0], 862 - b18[1]),                 # clear CEM/MPC rounded corner
            (776 - b18[0], 0, 916 - b18[0], 840 - b18[1]),      # clear Agent robot bottom border overlap
        ],
        protect_rects=[
            (724 - b18[0], 842 - b18[1], 885 - b18[0], 960 - b18[1]),  # protect white building roofs & lower tower steam
        ],
    )
    save_asset("R18_orc_plant", b18, rgba18)

    # R19a, R19b, R19c: 3 Multi-Well Rate Control valves (use clean unclipped valve template at each exact position)
    b19_clean = (1076, 813, 1140, 851)
    c19_clean = clear_dark_navy_stubs(img_bgr[b19_clean[1]:b19_clean[3], b19_clean[0]:b19_clean[2]], [(0, 12, 4, 28)], "FFFFFF")
    rgba19_clean = soft_exterior_cutout(
        c19_clean, "FFFFFF", tol=16.0, feather_px=1.3,
        protect_rects=[(4, 14, 60, 34)],  # protect white metallic pipe highlights
    )
    for vid, vy0 in [("R19a_valve1", 692), ("R19b_valve2", 741), ("R19c_valve3", 813)]:
        save_asset(vid, (1076, vy0, 1140, vy0 + 38), rgba19_clean)

    # R20, R21, R22: Thermal front evolution (4D) 3 cuboids
    for cid, bx0, bx1 in [
        ("R20_thermal_cuboid1", 1143, 1251),
        ("R21_thermal_cuboid2", 1278, 1383),
        ("R22_thermal_cuboid3", 1408, 1514),
    ]:
        bc = (bx0, 844, bx1, 917)
        save_asset(cid, bc, soft_exterior_cutout(img_bgr[bc[1]:bc[3], bc[0]:bc[2]], "FFFFFF", tol=16.0, feather_px=1.3))

    # R23, R24, R25: Lifecycle NPV icons (dollar coin stack, rising revenue bars, power lightning bolt)
    b23 = (1101, 945, 1170, 987)
    c23 = img_bgr[b23[1]:b23[3], b23[0]:b23[2]].copy()
    save_asset("R23_npv_coins", b23, soft_exterior_cutout(c23, GREEN_NPV, tol=16.0, protect_rects=[(18, 5, 62, 38)]))

    b24 = (1212, 944, 1279, 985)
    save_asset("R24_npv_bars", b24, soft_exterior_cutout(img_bgr[b24[1]:b24[3], b24[0]:b24[2]], GREEN_NPV, tol=22.0))

    b25 = (1316, 947, 1352, 987)
    c25 = img_bgr[b25[1]:b25[3], b25[0]:b25[2]].copy()
    # Protect saturated gold lightning bolt interior (R - B > 90) so yellow isn't confused with yellow-green bg
    rgba25 = soft_exterior_cutout(c25, GREEN_NPV, tol=16.0)
    gold_mask = (c25[:, :, 2].astype(int) - c25[:, :, 0].astype(int)) > 85
    dark_edge = np.max(c25, axis=2) < 110
    rgba25[:, :, 3] = np.where(gold_mask | dark_edge, 255, rgba25[:, :, 3])
    save_asset("R25_npv_bolt", b25, rgba25)

    return registry


def strip_default_shadow(shape) -> None:
    """Ensure flat lines, frames, and chart primitives do not inherit theme drop shadow."""
    sp = shape._element
    style = sp.find("{http://schemas.openxmlformats.org/presentationml/2006/main}style")
    if style is not None:
        eff_ref = style.find("{http://schemas.openxmlformats.org/drawingml/2006/main}effectRef")
        if eff_ref is not None:
            eff_ref.set("idx", "0")
    spPr = sp.spPr
    for old in list(spPr):
        if old.tag.rsplit("}", 1)[-1] in ("effectLst", "effectDag"):
            spPr.remove(old)
    spPr.append(OxmlElement("a:effectLst"))


def apply_card_shadow(shape, blur_emu: int = 38100, dist_emu: int = 19050, alpha_pct: int = 16000) -> None:
    """Apply subtle ECMA-376 compliant outer drop shadow at end of <p:spPr>."""
    spPr = shape._element.spPr
    for old in list(spPr):
        if old.tag.rsplit("}", 1)[-1] in ("effectLst", "effectDag"):
            spPr.remove(old)
    effect_lst = OxmlElement("a:effectLst")
    outer = OxmlElement("a:outerShdw")
    for k, v in [
        ("blurRad", str(blur_emu)),
        ("dist", str(dist_emu)),
        ("dir", "5400000"),
        ("algn", "ctr"),
        ("rotWithShape", "0"),
    ]:
        outer.set(k, v)
    clr = OxmlElement("a:srgbClr")
    clr.set("val", "1A2430")
    alp = OxmlElement("a:alpha")
    alp.set("val", str(alpha_pct))
    clr.append(alp)
    outer.append(clr)
    effect_lst.append(outer)
    spPr.append(effect_lst)


def build_pptx(output_pptx: Path = DEFAULT_PPTX, source_png: Path = SOURCE_PNG, assets_dir: Path = ASSETS_DIR) -> None:
    img_bgr = cv2.imread(str(source_png))
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot load source image: {source_png}")
    h_px, w_px = img_bgr.shape[:2]
    assert (w_px, h_px) == (1536, 1024), f"Expected 1536x1024, got {w_px}x{h_px}"

    assets = extract_all_assets(img_bgr, assets_dir)

    deck = Presentation()
    deck.slide_width = px(1536)
    deck.slide_height = px(1024)
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb("FFFFFF")

    def add_asset(asset_id: str, label: str | None = None):
        path, (x0, y0, x1, y1) = assets[asset_id]
        pic = slide.shapes.add_picture(str(path), px(x0), px(y0), px(x1 - x0), px(y1 - y0))
        pic.name = label or asset_id
        return pic

    def add_text(
        label: str,
        x: float,
        y: float,
        w: float,
        h: float,
        size_px: float = 20.0,
        align=PP_ALIGN.CENTER,
        bold: bool = True,
        italic: bool = False,
        color: str = TEXT_INK,
        line_spacing: float = 1.02,
        name: str | None = None,
    ):
        tb = slide.shapes.add_textbox(px(x), px(y), px(w), px(h))
        tb.name = name or f"Text_{label.replace(chr(10), '_')[:32]}"
        tf = tb.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.word_wrap = False
        for idx, line in enumerate(label.split("\n")):
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.alignment = align
            p.space_before = p.space_after = Pt(0)
            p.line_spacing = line_spacing
            r = p.add_run()
            r.text = line
            r.font.name = "Times New Roman"
            r.font.size = Pt(size_px * 0.75)
            r.font.bold = bold
            r.font.italic = italic
            r.font.color.rgb = rgb(color)
        return tb

    def add_runs_box(
        lines_spec: list[list[tuple[str, float, bool, bool, int | None]]],
        x: float,
        y: float,
        w: float,
        h: float,
        align=PP_ALIGN.CENTER,
        name: str = "RichText",
    ):
        """Build multi-run scientific formula/subscript textbox.
        Each run tuple: (text, size_px, bold, italic, baseline_offset_or_None).
        """
        tb = slide.shapes.add_textbox(px(x), px(y), px(w), px(h))
        tb.name = name
        tf = tb.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.word_wrap = False
        for idx, runs in enumerate(lines_spec):
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.alignment = align
            p.space_before = p.space_after = Pt(0)
            p.line_spacing = 1.05
            for txt, sz_px, bld, itl, base in runs:
                r = p.add_run()
                r.text = txt
                r.font.name = "Times New Roman"
                r.font.size = Pt(sz_px * 0.75)
                r.font.bold = bld
                r.font.italic = itl
                r.font.color.rgb = rgb(TEXT_INK)
                if base is not None:
                    r._r.get_or_add_rPr().set("baseline", str(base))
        return tb

    def add_box(
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str | None = CREAM_CARD,
        stroke: str | None = STROKE_CREAM,
        width_pt: float = 1.3,
        kind=MSO_SHAPE.ROUNDED_RECTANGLE,
        dashed: bool = False,
        shadow: bool = True,
        radius_px: float = 11.0,
        name: str = "Card",
    ):
        shp = slide.shapes.add_shape(kind, px(x), px(y), px(w), px(h))
        shp.name = name
        if kind == MSO_SHAPE.ROUNDED_RECTANGLE:
            shp.adjustments[0] = min(0.22, radius_px / max(1.0, min(w, h)))
        if fill:
            shp.fill.solid()
            shp.fill.fore_color.rgb = rgb(fill)
        else:
            shp.fill.background()
        if stroke:
            shp.line.color.rgb = rgb(stroke)
            shp.line.width = Pt(width_pt)
        else:
            shp.line.fill.background()
        if dashed:
            shp.line.dash_style = MSO_LINE_DASH_STYLE.DASH
        if shadow:
            apply_card_shadow(shp)
        else:
            strip_default_shadow(shp)
        return shp

    def add_poly(
        points: list[tuple[float, float]],
        stroke: str | None = ARROW_NAVY,
        width_pt: float = 2.2,
        arrow: bool = False,
        dash: bool = False,
        fill: str | None = None,
        arrow_size: str = "med",
        name: str = "Connector",
    ):
        if len(points) == 2 and fill is None:
            (x1, y1), (x2, y2) = points
            shp = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, px(x1), px(y1), px(x2), px(y2))
        else:
            x0, y0 = points[0]
            fb = slide.shapes.build_freeform(px(x0), px(y0))
            fb.add_line_segments([(px(x), px(y)) for x, y in points[1:]], close=fill is not None)
            shp = fb.convert_to_shape()
            if fill:
                shp.fill.solid()
                shp.fill.fore_color.rgb = rgb(fill)
            else:
                shp.fill.background()
        shp.name = name
        if stroke:
            shp.line.color.rgb = rgb(stroke)
            shp.line.width = Pt(width_pt)
        else:
            shp.line.fill.background()
        if dash:
            shp.line.dash_style = MSO_LINE_DASH_STYLE.DASH
        if arrow and stroke:
            ln = shp._element.spPr.get_or_add_ln()
            tail = OxmlElement("a:tailEnd")
            tail.set("type", "triangle")
            tail.set("w", arrow_size)
            tail.set("len", arrow_size)
            ln.append(tail)
        strip_default_shadow(shp)
        return shp

    def add_dots(cx_start: float, cy: float, vertical: bool = False, spacing: float = 8.5, r_px: float = 4.5, name: str = "Ellipsis"):
        for i in range(3):
            dx = 0.0 if vertical else i * spacing
            dy = i * spacing if vertical else 0.0
            add_box(
                cx_start + dx - r_px / 2,
                cy + dy - r_px / 2,
                r_px,
                r_px,
                fill=TEXT_INK,
                stroke=None,
                kind=MSO_SHAPE.OVAL,
                shadow=False,
                name=f"{name}_{i+1}",
            )

    def add_price_chart(x: float, y: float, w: float, h: float, small: bool = False, prefix: str = "PanelA_Price"):
        series = [
            1, 9, 7, 19, 13, 28, 17, 23, 3, -19, -23, -13, 10, 21,
            13, 23, 8, 29, 36, 7, 4, -2, 8, 16, 12, 24, 21, 13, 23,
            12, 17, 32, 14, 0, 8, -19, -22, -14, 6, 18, 14, 24, 17, 20,
            33, 21, 6, 13, 4,
        ]
        zero = y + h * 0.63
        pts = [(x + i * w / (len(series) - 1), zero - v * h / 72.0) for i, v in enumerate(series)]

        # Positive soft sky-blue area polygons
        for s_idx, e_idx in [(0, 8), (12, 34), (38, 48)]:
            seg = pts[s_idx : e_idx + 1]
            clipped = [(px_i, min(zero, py_i)) for px_i, py_i in seg]
            add_poly([(clipped[0][0], zero), *clipped, (clipped[-1][0], zero)], stroke=None, fill="E6F5FE", name=f"{prefix}_PosFill_{s_idx}")

        # Negative coral-pink area polygons
        for s_idx, e_idx in [(8, 12), (34, 38)]:
            seg = pts[s_idx : e_idx + 1]
            add_poly([(seg[0][0], zero), *seg, (seg[-1][0], zero)], stroke=None, fill="FAD9D0", name=f"{prefix}_NegFill_{s_idx}")

        # Zero dashed line, price polyline, and axes
        add_poly([(x, zero), (x + w, zero)], stroke="395B85", width_pt=0.85, dash=True, name=f"{prefix}_ZeroLine")
        add_poly(pts, stroke="0A52C6", width_pt=1.45 if not small else 1.25, name=f"{prefix}_Curve")
        add_poly([(x, y + h), (x + w + 8, y + h)], stroke="111111", width_pt=1.15, arrow=True, arrow_size="sm", name=f"{prefix}_XAxis")
        add_poly([(x, y + h), (x, y - 4)], stroke="111111", width_pt=1.15, arrow=True, arrow_size="sm", name=f"{prefix}_YAxis")

        add_text("Price", x - (54 if not small else 50), y - 6, 50 if not small else 46, 24, 19 if not small else 18, name=f"{prefix}_LblPrice")
        add_text("0", x - 20, zero - 11, 16, 22, 18.5 if not small else 17.5, name=f"{prefix}_LblZero")
        add_text("Time", x + w - 42, y + h + 2, 52, 22, 18.5 if not small else 17.5, name=f"{prefix}_LblTime")
        if not small:
            add_text("Negative price", x + w * 0.30, y + h * 0.75, 138, 24, 18, name=f"{prefix}_LblNeg")
            add_poly([(x + w * 0.30, y + h * 0.87), (x + w * 0.225, y + h * 0.84)], stroke="111111", width_pt=1.0, arrow=True, arrow_size="sm", name=f"{prefix}_NegArrow")
        else:
            add_text("Negative price", x + w * 0.20, y + h * 0.75, 118, 20, 14.5, name=f"{prefix}_LblNeg")

    # =========================================================================
    # 1. FOUR PANEL DASHED FRAMES & HEADINGS
    # =========================================================================
    def add_panel_frame(letter: str, title: str, x: float, y: float, w: float, h: float, title_px: float):
        add_box(
            x, y, w, h,
            fill=None, stroke=PANEL_NAVY, width_pt=1.75,
            kind=MSO_SHAPE.RECTANGLE, dashed=True, shadow=False,
            name=f"Panel_{letter}_Frame",
        )
        add_text(letter, x + 14, y + 7, 32, 42, 37, align=PP_ALIGN.CENTER, name=f"Panel_{letter}_Letter")
        add_text(title, x + 52, y + 9, w - 64, 40, title_px, align=PP_ALIGN.CENTER, name=f"Panel_{letter}_Title")

    add_panel_frame("a", "Subsurface and Market Inputs", 30, 12, 470, 529, 27.5)
    add_panel_frame("b", "GeoPCE-Net Thermo-Hydraulic Operator", 511, 12, 1016, 529, 30.0)
    add_panel_frame("c", "Mass-Conservation Flow Projection", 30, 586, 544, 412, 27.0)
    add_panel_frame("d", "Constrained Rolling MPC and Surface Plant Operation", 585, 586, 942, 412, 28.0)

    # =========================================================================
    # 2. PANEL A: SUBSURFACE & MARKET INPUTS
    # =========================================================================
    add_asset("R01_subsurface_cutaway", "PanelA_Subsurface_Cutaway")
    add_text("Injection\nwells", 96, 55, 108, 46, 21.5)
    add_text("Production\nwells", 290, 55, 126, 46, 21.5)

    for lbl, cx, cy, cw, ch, fsz in [
        ("Permeability", 394, 177, 98, 33, 16.5),
        ("Porosity", 404, 217, 88, 33, 18.0),
        ("Reservoir", 398, 257, 94, 33, 18.0),
    ]:
        add_box(cx, cy, cw, ch, fill=CREAM_CARD, stroke=STROKE_CREAM, width_pt=1.25, radius_px=8, name=f"Card_{lbl}")
        add_text(lbl, cx, cy, cw, ch, fsz)

    add_box(398, 296, 94, 32, fill=CREAM_CARD, stroke=STROKE_CREAM, width_pt=1.25, radius_px=8, name="Card_MoreProps")
    add_dots(436, 312, vertical=False, spacing=9.5, r_px=5.0, name="PanelA_MoreDots")

    add_text("Heterogeneous reservoir", 118, 341, 275, 28, 21.5)
    add_text("Wholesale electricity price", 95, 376, 360, 30, 23.5)
    add_price_chart(93, 408, 374, 105, small=False, prefix="PanelA_Price")

    # =========================================================================
    # 3. PANEL B: GEOPCE-NET THERMO-HYDRAULIC OPERATOR
    # =========================================================================
    # Input card
    add_box(524, 174, 174, 218, fill=BLUE_INPUT, stroke=STROKE_BLUE, width_pt=1.3, radius_px=13, name="Card_3D_Inputs")
    add_asset("R02_input_slices", "PanelB_Input_Slices")
    add_text("3D Subsurface &\nWell Inputs", 526, 332, 170, 54, 21.0)

    # Pressure U-FNO card
    add_box(730, 76, 372, 136, fill=BLUE_UFNO, stroke=STROKE_BLUE, width_pt=1.3, radius_px=13, name="Card_Pressure_UFNO")
    add_text("Pressure U-FNO", 748, 80, 336, 30, 25.5)
    add_asset("R03_pressure_ufno_left", "PanelB_Pressure_Slices_Left")
    add_dots(958, 157, vertical=False, spacing=8.5, r_px=4.8, name="PanelB_Pressure_Dots")
    add_asset("R04_pressure_ufno_right", "PanelB_Pressure_Slices_Right")

    # Pressure Refinement card
    add_box(1138, 92, 138, 106, fill=BLUE_REFINE, stroke=STROKE_BLUE, width_pt=1.3, radius_px=12, name="Card_Pressure_Refinement")
    add_text("Pressure\nRefinement", 1140, 96, 134, 46, 19.5)
    add_asset("R05_pressure_refinement_icon", "PanelB_Pressure_Refinement_Icon")

    # ΔP output
    add_text("ΔP", 1356, 54, 80, 34, 28.5, italic=True, name="Label_DeltaP")
    add_asset("R06_delta_p_slices", "PanelB_DeltaP_Slices")

    # Darcy Velocity Field & S_cum card
    add_box(839, 214, 427, 144, fill=GREEN_DARCY, stroke=STROKE_GREEN, width_pt=1.3, radius_px=13, name="Card_Darcy_Velocity")
    add_text("Darcy Velocity Field", 854, 220, 258, 30, 22.5)
    add_runs_box(
        [[("S", 25.0, True, True, None), ("cum", 18.0, True, True, -25000)]],
        1145, 219, 95, 31, name="Label_Scum",
    )
    add_box(858, 260, 252, 81, fill="FFFFFF", stroke="263A49", width_pt=1.0, kind=MSO_SHAPE.RECTANGLE, shadow=False, name="Frame_Darcy_Quiver")
    add_asset("R07_darcy_quiver", "PanelB_Darcy_Quiver")
    add_asset("R08_scum_cuboid", "PanelB_Scum_Cuboid")

    # Pre-FFT Skip card
    add_box(715, 291, 108, 83, fill=CREAM_CARD, stroke=STROKE_CREAM, width_pt=1.25, radius_px=11, name="Card_PreFFT_Skip")
    add_text("Pre-FFT\nSkip", 717, 293, 104, 41, 18.5)
    add_asset("R09_pre_fft_icon", "PanelB_PreFFT_Icon")

    # Temperature U-FNO card
    add_box(728, 392, 397, 129, fill=BLUE_UFNO, stroke=STROKE_BLUE, width_pt=1.3, radius_px=13, name="Card_Temp_UFNO")
    add_text("Temperature U-FNO", 748, 395, 356, 30, 25.5)
    add_asset("R10_temp_ufno_left", "PanelB_Temp_Slices_Left")
    add_dots(964, 467, vertical=False, spacing=8.5, r_px=4.8, name="PanelB_Temp_Dots")
    add_asset("R11_temp_ufno_right", "PanelB_Temp_Slices_Right")

    # Advective Front Head card
    add_box(1152, 405, 135, 104, fill=CREAM_CARD, stroke=STROKE_CREAM, width_pt=1.25, radius_px=12, name="Card_Advective_Front")
    add_text("Advective\nFront Head", 1154, 409, 131, 46, 19.5)
    add_asset("R12_advective_front_icon", "PanelB_Advective_Front_Icon")

    # Temperature output
    add_text("Temperature", 1318, 353, 174, 34, 25.5, name="Label_Temperature")
    add_asset("R13_temperature_slices", "PanelB_Temperature_Slices")

    # =========================================================================
    # 4. PANEL C: MASS-CONSERVATION FLOW PROJECTION
    # =========================================================================
    add_text("Inflow", 68, 658, 92, 28, 21.5)
    add_text("Outflow", 188, 658, 100, 28, 21.5)
    add_asset("R14_pore_storage_cube", "PanelC_Pore_Storage_Cube")
    add_runs_box(
        [
            [("Pore Storage", 20.5, True, False, None)],
            [("(", 20.5, True, False, None), ("V", 20.5, True, True, None), ("p", 15.5, True, True, -25000), (")", 20.5, True, False, None)],
        ],
        102, 742, 122, 58, name="Label_Pore_Storage_Vp",
    )

    add_text("Wellbore\nmodule", 282, 637, 126, 46, 21.0)
    add_box(292, 687, 106, 151, fill=BLUE_WELLBORE, stroke=STROKE_BLUE, width_pt=1.3, radius_px=12, name="Card_Wellbore_Module")
    add_asset("R15_wellbore_cutaway", "PanelC_Wellbore_Cutaway")

    for lbl, cy in [("Thermal power", 698), ("Wellhead temp.", 747), ("Injection BHP", 796)]:
        add_box(414, cy, 127, 37, fill=CREAM_CARD, stroke=STROKE_CREAM, width_pt=1.25, radius_px=9, name=f"Card_{lbl}")
        add_text(lbl, 414, cy, 127, 37, 17.0)
        add_poly([(398, cy + 18.5), (414, cy + 18.5)], width_pt=1.9, arrow=True, arrow_size="sm", name=f"Arrow_Wellbore_to_{lbl}")

    # Bottom row of Panel c: Mini price chart + ORC bypass + Pumping OPEX
    add_price_chart(85, 882, 184, 87, small=True, prefix="PanelC_Price")

    # ORC bypass card + crisp native P&ID turbine/valve schematic
    add_box(296, 872, 110, 113, fill=BLUE_PLANT, stroke=STROKE_BLUE, width_pt=1.3, radius_px=12, name="Card_ORC_Bypass")
    add_text("ORC\nbypass", 298, 876, 106, 45, 19.5)
    add_poly([(310, 935), (392, 935)], stroke=TEXT_INK, width_pt=1.35, name="ORC_MainLine")
    add_poly([(322, 935), (322, 968), (376, 968), (376, 935)], stroke=TEXT_INK, width_pt=1.35, name="ORC_BypassLoop")
    add_poly([(357, 930), (384, 920), (384, 950), (357, 940)], stroke=TEXT_INK, width_pt=1.2, fill="F5F7F8", name="ORC_Turbine")
    add_poly([(349, 968), (337, 959), (337, 977)], stroke=TEXT_INK, width_pt=1.15, fill="FFFFFF", name="ORC_ValveLeft")
    add_poly([(349, 968), (361, 959), (361, 977)], stroke=TEXT_INK, width_pt=1.15, fill="FFFFFF", name="ORC_ValveRight")

    # Pumping OPEX card + crisp native centrifugal pump schematic
    add_box(420, 872, 121, 113, fill=BLUE_PLANT, stroke=STROKE_BLUE, width_pt=1.3, radius_px=12, name="Card_Pumping_OPEX")
    add_text("Pumping\nOPEX", 422, 876, 117, 45, 19.5)
    add_box(451, 966, 58, 9, fill="EDF2F6", stroke=TEXT_INK, width_pt=1.15, kind=MSO_SHAPE.RECTANGLE, shadow=False, name="Pump_Base")
    add_box(478, 928, 30, 11, fill="EDF2F6", stroke=TEXT_INK, width_pt=1.15, kind=MSO_SHAPE.RECTANGLE, shadow=False, name="Pump_Nozzle")
    add_box(456, 924, 42, 42, fill="F7FAFC", stroke=TEXT_INK, width_pt=1.2, kind=MSO_SHAPE.OVAL, shadow=False, name="Pump_Casing")
    add_box(464, 932, 26, 26, fill="D6E4EE", stroke=TEXT_INK, width_pt=1.1, kind=MSO_SHAPE.OVAL, shadow=False, name="Pump_Impeller")

    # =========================================================================
    # 5. PANEL D: CONSTRAINED ROLLING MPC & SURFACE PLANT OPERATION
    # =========================================================================
    # Surface ORC Plant first (back z-layer), then Agent robot on top
    add_asset("R18_orc_plant", "PanelD_ORC_Plant")
    orc_lbl = add_text("ORC Plant", 844, 908, 76, 28, 15.0, name="Label_ORC_Plant")
    orc_lbl.rotation = 6

    add_asset("R17_agent_robot", "PanelD_Agent_Robot")
    add_text("Agent", 808, 790, 84, 34, 23.0, name="Label_Agent")

    # Constrained CEM/MPC card
    add_box(597, 728, 116, 130, fill=GREEN_CEM, stroke=STROKE_GREEN, width_pt=1.3, radius_px=12, name="Card_Constrained_CEM_MPC")
    add_text("Constrained\nCEM/MPC", 599, 738, 112, 50, 18.5)
    add_asset("R16_cem_gears", "PanelD_CEM_Gears")

    # Thermal/Pressure State card
    add_box(637, 642, 203, 59, fill=CREAM_CARD, stroke=STROKE_CREAM, width_pt=1.25, radius_px=11, name="Card_Thermal_Pressure_State")
    add_runs_box(
        [
            [("Thermal/Pressure State", 17.5, True, False, None)],
            [
                ("(", 17.5, True, False, None),
                ("ΔP", 17.5, True, True, None),
                (", ", 17.5, True, False, None),
                ("T", 17.5, True, True, None),
                (", ", 17.5, True, False, None),
                ("S", 17.5, True, True, None),
                ("cum", 13.0, True, True, -25000),
                (")", 17.5, True, False, None),
            ],
        ],
        639, 644, 199, 55, name="Text_Thermal_Pressure_State",
    )

    # Safety Limits card
    add_box(860, 642, 230, 59, fill=CREAM_CARD, stroke=STROKE_CREAM, width_pt=1.25, radius_px=11, name="Card_Safety_Limits")
    add_runs_box(
        [
            [("Safety Limits", 18.0, True, False, None)],
            [
                ("BHP ≤ 35 MPa | ", 17.0, True, False, None),
                ("ΔT", 17.0, True, True, None),
                (" ≤ 10 °C", 17.0, True, False, None),
            ],
        ],
        862, 644, 226, 55, name="Text_Safety_Limits",
    )

    # Multi-Well Rate Control card + 3 control valves
    add_box(931, 758, 107, 64, fill=CREAM_CARD, stroke=STROKE_CREAM, width_pt=1.25, radius_px=10, name="Card_MultiWell_Rate_Control")
    add_text("Multi-Well\nRate Control", 932, 760, 105, 60, 17.5)

    add_asset("R19a_valve1", "PanelD_Control_Valve_1")
    add_asset("R19b_valve2", "PanelD_Control_Valve_2")
    add_dots(1108, 787, vertical=True, spacing=8.5, r_px=4.8, name="PanelD_Valve_Dots")
    add_asset("R19c_valve3", "PanelD_Control_Valve_3")

    # Top-right 20-year Multi-Well Rate Control step chart
    add_text("Multi-Well Rate Control", 1185, 642, 320, 30, 22.5)
    x0, y0, step = 1192.0, 763.0, 15.6
    values = [
        1.00, 1.15, 1.27, 1.18, 0.92, 0.73, 1.01, 1.13, 1.15, 1.14,
        0.92, 0.84, 0.91, 1.17, 1.29, 1.13, 0.98, 0.98, 1.00, 0.98,
    ]
    # Map 0.7 -> y=753, 1.0 -> y=718.5, 1.3 -> y=684 (115 px per 1.0 unit)
    def val_to_y(v: float) -> float:
        return 753.0 - (v - 0.70) * 115.0

    chart_pts = [(x0, 753.0)]
    for i, val in enumerate(values):
        yv = val_to_y(val)
        chart_pts.extend([(x0 + i * step, yv), (x0 + (i + 1) * step, yv)])
    add_poly([*chart_pts, (x0 + len(values) * step, 753.0)], stroke=None, fill="E6F6E2", name="PanelD_StepChart_Fill")

    for lvl, lbl in [(0.7, "0.7×"), (1.0, "1.0×"), (1.3, "1.3×")]:
        ylv = val_to_y(lvl)
        add_poly([(x0, ylv), (x0 + len(values) * step + 4, ylv)], stroke="5A7694", width_pt=0.75, dash=True, name=f"StepChart_Grid_{lbl}")
        add_text(lbl, x0 - 44, ylv - 11, 40, 22, 17.5, align=PP_ALIGN.RIGHT)

    add_poly(chart_pts[1:], stroke="0B7D24", width_pt=1.6, name="PanelD_StepChart_Line")
    add_poly([(x0, y0), (x0 + len(values) * step + 10, y0)], stroke="111111", width_pt=1.15, arrow=True, arrow_size="sm", name="StepChart_XAxis")
    add_poly([(x0, y0), (x0, 672)], stroke="111111", width_pt=1.15, arrow=True, arrow_size="sm", name="StepChart_YAxis")

    for i, val in enumerate(values):
        yv = val_to_y(val)
        add_box(
            x0 + (i + 0.5) * step - 2.6, yv - 2.6, 5.2, 5.2,
            fill="FFFFFF", stroke="0B7D24", width_pt=1.0,
            kind=MSO_SHAPE.OVAL, shadow=False, name=f"StepChart_Marker_{i+1}",
        )
        if (i + 1) % 2 == 0:
            add_text(str(i + 1), x0 + (i + 0.5) * step - 12, y0 + 2, 24, 19, 15.5)
    add_text("Year", x0 + 115, y0 + 20, 80, 22, 18.5)

    # Middle-right Thermal front evolution (4D)
    add_text("Thermal front evolution (4D)", 1142, 810, 372, 28, 21.5)
    add_asset("R20_thermal_cuboid1", "PanelD_Thermal_Cuboid_1")
    add_poly([(1253, 880), (1276, 880)], width_pt=2.0, arrow=True, arrow_size="sm", name="Arrow_Cuboid_1_2")
    add_asset("R21_thermal_cuboid2", "PanelD_Thermal_Cuboid_2")
    add_poly([(1385, 880), (1406, 880)], width_pt=2.0, arrow=True, arrow_size="sm", name="Arrow_Cuboid_2_3")
    add_asset("R22_thermal_cuboid3", "PanelD_Thermal_Cuboid_3")

    # Bottom-right Lifecycle NPV bar & icons
    add_text("Lifecycle NPV", 1074, 912, 180, 28, 21.5, align=PP_ALIGN.LEFT)
    add_box(1098, 943, 403, 45, fill=GREEN_NPV, stroke=STROKE_GREEN, width_pt=1.3, radius_px=10, name="Card_Lifecycle_NPV")
    add_asset("R23_npv_coins", "PanelD_NPV_Coins")
    add_poly([(1192, 952), (1192, 980)], stroke="2F4858", width_pt=1.3, name="NPV_Divider_1")
    add_asset("R24_npv_bars", "PanelD_NPV_Bars")
    add_poly([(1297, 952), (1297, 980)], stroke="2F4858", width_pt=1.3, name="NPV_Divider_2")
    add_asset("R25_npv_bolt", "PanelD_NPV_Bolt")
    add_text("NPV", 1375, 945, 98, 41, 27.0, italic=True, name="Label_NPV_Value")

    # =========================================================================
    # 6. ALL STRICTLY ORTHOGONAL (90-DEGREE) CONNECTING ARROWS
    # =========================================================================
    # Panel a -> Panel b
    add_poly([(500, 283), (524, 283)], width_pt=2.6, arrow=True, name="Arrow_PanelA_to_PanelB")

    # Inside Panel b: Input T-split -> Pressure U-FNO & Temperature U-FNO
    add_poly([(698, 272), (708, 272), (708, 144), (730, 144)], width_pt=2.4, arrow=True, name="Arrow_Inputs_to_PressureUFNO")
    add_poly([(708, 272), (708, 456), (728, 456)], width_pt=2.4, arrow=True, name="Arrow_Inputs_to_TempUFNO")

    # Pressure branch forward
    add_poly([(1102, 145), (1138, 145)], width_pt=2.4, arrow=True, name="Arrow_PressureUFNO_to_Refinement")
    add_poly([(1276, 145), (1320, 145)], width_pt=2.4, arrow=True, name="Arrow_Refinement_to_DeltaP")

    # ΔP -> Darcy Velocity Field / S_cum
    add_poly([(1409, 198), (1409, 288), (1266, 288)], width_pt=2.4, arrow=True, name="Arrow_DeltaP_to_Darcy")

    # Darcy Velocity Field -> Pre-FFT Skip & Temperature U-FNO
    add_poly([(839, 272), (769, 272), (769, 291)], width_pt=2.3, arrow=True, arrow_size="sm", name="Arrow_Darcy_to_PreFFTSkip")
    add_poly([(769, 374), (769, 392)], width_pt=2.2, arrow=True, arrow_size="sm", name="Arrow_PreFFTSkip_to_TempUFNO")
    add_poly([(984, 358), (984, 392)], width_pt=2.4, arrow=True, name="Arrow_Darcy_to_TempUFNO")

    # Temperature branch forward
    add_poly([(1125, 456), (1152, 456)], width_pt=2.4, arrow=True, name="Arrow_TempUFNO_to_AdvectiveFront")
    add_poly([(1287, 456), (1324, 456)], width_pt=2.4, arrow=True, name="Arrow_AdvectiveFront_to_Temp")

    # POLISHED INTER-PANEL ORTHOGONAL ARROWS: BOTH ΔP and Temperature -> Panel c (planar, zero crossing!)
    # Track 1 (upper inter-row track y=554): Temperature -> Panel c (x=120)
    add_poly(
        [(1415, 510), (1415, 554), (120, 554), (120, 586)],
        width_pt=2.4, arrow=True, name="Arrow_Temperature_to_PanelC",
    )
    # Track 2 (right corridor x=1504 -> lower inter-row track y=569): ΔP -> Panel c (x=172)
    add_poly(
        [(1466, 145), (1504, 145), (1504, 569), (172, 569), (172, 586)],
        width_pt=2.4, arrow=True, name="Arrow_DeltaP_to_PanelC",
    )

    # Inside Panel c & Panel c -> Panel d
    add_poly([(273, 928), (296, 928)], width_pt=2.1, arrow=True, arrow_size="sm", name="Arrow_Price_to_ORCBypass")
    add_poly([(406, 928), (420, 928)], width_pt=2.1, arrow=True, arrow_size="sm", name="Arrow_ORCBypass_to_PumpingOPEX")
    add_poly([(541, 928), (655, 928), (655, 858)], width_pt=2.4, arrow=True, name="Arrow_PumpingOPEX_to_CEM")
    add_poly([(574, 783), (597, 783)], width_pt=2.5, arrow=True, name="Arrow_PanelC_to_CEM")

    # Inside Panel d: CEM & State & Safety -> Agent -> Multi-Well Rate Control -> 3 Valves
    add_poly([(713, 786), (788, 786)], width_pt=2.4, arrow=True, name="Arrow_CEM_to_Agent")
    add_poly([(738, 701), (738, 750), (793, 750)], width_pt=2.4, arrow=True, name="Arrow_State_to_Agent")
    add_poly([(945, 701), (945, 750), (896, 750)], width_pt=2.4, arrow=True, name="Arrow_Safety_to_Agent")
    add_poly([(903, 786), (931, 786)], width_pt=2.4, arrow=True, name="Arrow_Agent_to_MultiWellControl")

    # 3-Valve Manifold (x=1063, feeding all 3 valves at y=711, 760, 832 cleanly)
    add_poly([(1038, 776), (1063, 776), (1063, 711), (1076, 711)], width_pt=2.1, arrow=True, arrow_size="sm", name="Arrow_Control_to_Valve1")
    add_poly([(1063, 760), (1076, 760)], width_pt=2.1, arrow=True, arrow_size="sm", name="Arrow_Control_to_Valve2")
    add_poly([(1063, 776), (1063, 832), (1076, 832)], width_pt=2.1, arrow=True, arrow_size="sm", name="Arrow_Control_to_Valve3")

    # POLISHED CLOSED-LOOP FEEDBACK ARROW: Multi-Well Rate Control -> Panel a (zero crossing with valve manifold!)
    add_poly(
        [(1038, 804), (1050, 804), (1050, 1012), (12, 1012), (12, 278), (30, 278)],
        width_pt=2.5, arrow=True, name="Arrow_MultiWellControl_Feedback_to_PanelA",
    )

    output_pptx.parent.mkdir(parents=True, exist_ok=True)
    deck.save(str(output_pptx))
    print(f"Saved editable PPTX: {output_pptx} ({len(slide.shapes)} native/hybrid shapes)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_PPTX)
    parser.add_argument("--source", type=Path, default=SOURCE_PNG)
    parser.add_argument("--assets-dir", type=Path, default=ASSETS_DIR)
    args = parser.parse_args()
    build_pptx(args.output, args.source, args.assets_dir)


if __name__ == "__main__":
    main()
