
# Export Figure Materials for SVI-derived Resistance Indicators

# Purpose:
# This script generates publication-ready visual materials for
# explaining how SVI-derived resistance indicators are derived
# from real Street View Images.
#
# It reads usable SVI image records, applies semantic segmentation,
# and exports:
#   1. Original image
#   2. Colored segmentation map
#   3. Original + segmentation overlay
#   4. Full/lower image region visualization
#   5. Binary masks for each resistance indicator
#
# Recommended use:
# Use the exported images in PowerPoint / Illustrator / Inkscape
# to create the final SCI-style methodological figure.


import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

import torch
import torch.nn.functional as F
from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation


# 1. Path settings
CSV_PATH = r"D:\JIA\Freshman\fsl-选题\2604-SpatialJustice\Data_0417\Data Seoul\SVI_seoul\svi_download_log_usable.csv"

OUT_DIR = r"D:\JIA\Freshman\fsl-选题\2604-SpatialJustice\Data_0417\Data Seoul\SVI_seoul\figure_materials"

os.makedirs(OUT_DIR, exist_ok=True)


# 2. Select one point for figure generation
# Option A:
# Set TARGET_POINT_ID to a real point_id if you already know
# which point you want to visualize.
#
# Option B:
# Set TARGET_POINT_ID = None, then the script will automatically
# use the first point with available images.

TARGET_POINT_ID = "P_1689"

# If True, export all available views of the selected point.
# Usually this gives front/back/left/right images.
EXPORT_ALL_VIEWS_OF_POINT = True

# If False, only export the first image record.
EXPORT_ALL_VIEWS_OF_POINT = True


# 3. Model settings

MODEL_NAME = "nvidia/segformer-b0-finetuned-cityscapes-1024-1024"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

processor = SegformerImageProcessor.from_pretrained(MODEL_NAME)
model = SegformerForSemanticSegmentation.from_pretrained(MODEL_NAME)

model.to(device)
model.eval()

id2label = model.config.id2label


# 4. Cityscapes class grouping
# The model predicts detailed urban scene classes.
# We group them into categories needed for the resistance framework.

CATEGORY_RULES = {
    "road": {
        "include": ["road"],
        "exclude": []
    },
    "sidewalk": {
        "include": ["sidewalk"],
        "exclude": []
    },
    "building": {
        "include": ["building"],
        "exclude": []
    },
    "wall": {
        "include": ["wall"],
        "exclude": []
    },
    "fence": {
        "include": ["fence"],
        "exclude": []
    },
    "sky": {
        "include": ["sky"],
        "exclude": []
    },
    "vegetation": {
        "include": ["vegetation"],
        "exclude": []
    },
    "terrain": {
        "include": ["terrain"],
        "exclude": []
    },
    "person": {
        "include": ["person", "rider"],
        "exclude": []
    },
    "vehicle": {
        "include": ["car", "truck", "bus", "train", "motorcycle", "bicycle"],
        "exclude": []
    },
    "traffic_object": {
        "include": ["pole", "traffic light", "traffic sign"],
        "exclude": []
    },
}


# Colors for grouped categories.
# These colors are only for visualization.
CATEGORY_COLORS = {
    "road": (126, 61, 181),             # purple
    "sidewalk": (255, 120, 180),        # pink
    "building": (150, 150, 150),        # gray
    "wall": (130, 100, 80),             # brown
    "fence": (180, 140, 220),           # light purple
    "sky": (100, 170, 230),             # blue
    "vegetation": (90, 160, 80),        # green
    "terrain": (190, 180, 110),         # khaki
    "person": (220, 50, 50),            # red
    "vehicle": (30, 50, 150),           # dark blue
    "traffic_object": (230, 140, 40),   # orange
}


def get_ids_by_rules(rule):
    """
    Find model class IDs that match include / exclude rules.
    """
    matched_ids = []
    include_words = rule["include"]
    exclude_words = rule["exclude"]

    for class_id, label in id2label.items():
        name = label.lower()

        include_match = any(
            kw == name or kw in name
            for kw in include_words
        )

        exclude_match = any(
            ex in name
            for ex in exclude_words
        )

        if include_match and not exclude_match:
            matched_ids.append(class_id)

    return matched_ids


CATEGORY_IDS = {
    cat: get_ids_by_rules(rule)
    for cat, rule in CATEGORY_RULES.items()
}

print("\nMatched Cityscapes classes:")
for cat, ids in CATEGORY_IDS.items():
    print(cat, ":", [id2label[i] for i in ids])


# 5. Helper functions

def safe_filename(text):
    """
    Convert text into a safe filename.
    """
    return str(text).replace("/", "_").replace("\\", "_").replace(" ", "_")


def run_segmentation(image):
    """
    Apply semantic segmentation to one PIL image.
    """
    width, height = image.size

    inputs = processor(images=image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits

    upsampled_logits = F.interpolate(
        logits,
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    )

    seg_map = upsampled_logits.argmax(dim=1)[0].cpu().numpy()

    return seg_map


def make_colored_segmentation(seg_map, category_ids, category_colors):
    """
    Convert segmentation class IDs into grouped category colors.
    """
    h, w = seg_map.shape
    color_img = np.zeros((h, w, 3), dtype=np.uint8)

    for cat, ids in category_ids.items():
        color = category_colors.get(cat, (0, 0, 0))
        mask = np.isin(seg_map, ids)
        color_img[mask] = color

    return color_img


def make_overlay(original_image, colored_seg, alpha=0.45):
    """
    Overlay colored segmentation on the original image.
    """
    original_arr = np.array(original_image).astype(np.float32)
    seg_arr = colored_seg.astype(np.float32)

    overlay = (1 - alpha) * original_arr + alpha * seg_arr
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    return overlay


def make_lower_region_mask(seg_map, y_start_ratio=0.45):
    """
    Create a Boolean mask for the lower part of the image.

    y_start_ratio = 0.45 means:
    upper 45% is excluded, lower 55% is used.
    """
    h, w = seg_map.shape
    lower_mask = np.zeros((h, w), dtype=bool)

    y0 = int(h * y_start_ratio)
    lower_mask[y0:, :] = True

    return lower_mask


def make_category_binary_mask(seg_map, selected_categories, category_ids, region_mask=None):
    """
    Create a binary mask for selected grouped categories.
    """
    mask = np.zeros(seg_map.shape, dtype=bool)

    for cat in selected_categories:
        ids = category_ids.get(cat, [])
        if len(ids) > 0:
            mask |= np.isin(seg_map, ids)

    if region_mask is not None:
        mask &= region_mask

    return mask


def save_binary_mask(mask, out_path):
    """
    Save a binary mask as black-white PNG.
    White = selected pixels.
    Black = other pixels.
    """
    mask_img = (mask.astype(np.uint8) * 255)
    Image.fromarray(mask_img).save(out_path)


def save_highlight_mask(original_image, mask, out_path, color=(255, 255, 255), alpha=0.65):
    """
    Save a visualization where selected pixels are highlighted
    on a darkened original image.
    """
    original_arr = np.array(original_image).astype(np.float32)

    dark = original_arr * 0.25
    highlight = original_arr.copy()

    color_arr = np.array(color, dtype=np.float32)

    highlight[mask] = (
        (1 - alpha) * original_arr[mask]
        + alpha * color_arr
    )

    result = dark
    result[mask] = highlight[mask]

    result = np.clip(result, 0, 255).astype(np.uint8)
    Image.fromarray(result).save(out_path)


def save_lower_region_visual(original_image, out_path, y_start_ratio=0.45):
    """
    Save an image with a dashed horizontal line showing the split
    between upper and lower image regions.
    """
    img = original_image.copy()
    draw = ImageDraw.Draw(img)

    w, h = img.size
    y0 = int(h * y_start_ratio)

    # Draw a dashed line
    dash_length = 20
    gap_length = 12

    x = 0
    while x < w:
        draw.line(
            [(x, y0), (min(x + dash_length, w), y0)],
            fill=(255, 255, 255),
            width=4
        )
        x += dash_length + gap_length

    # Add a thin dark shadow line to make the white dashed line visible
    x = 0
    while x < w:
        draw.line(
            [(x, y0 + 3), (min(x + dash_length, w), y0 + 3)],
            fill=(0, 0, 0),
            width=1
        )
        x += dash_length + gap_length

    img.save(out_path)


def compute_ratios(seg_map, category_ids, region_mask=None):
    """
    Compute pixel ratios for grouped categories.

    If region_mask is provided, ratios are computed only within that region.
    """
    if region_mask is not None:
        valid_pixels = region_mask
    else:
        valid_pixels = np.ones(seg_map.shape, dtype=bool)

    total_pixels = valid_pixels.sum()

    ratios = {}

    if total_pixels == 0:
        for cat in category_ids.keys():
            ratios[cat] = 0.0
        return ratios

    for cat, ids in category_ids.items():
        if len(ids) == 0:
            ratios[cat] = 0.0
        else:
            cat_mask = np.isin(seg_map, ids) & valid_pixels
            ratios[cat] = float(cat_mask.sum() / total_pixels)

    return ratios


def make_legend_image(category_colors, out_path, box_size=32, row_height=44):
    """
    Create a simple legend image for segmentation categories.
    """
    categories = list(category_colors.keys())

    width = 360
    height = row_height * len(categories) + 20

    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)

    x0 = 20
    y = 10

    for cat in categories:
        color = category_colors[cat]

        draw.rectangle(
            [x0, y, x0 + box_size, y + box_size],
            fill=color,
            outline=(0, 0, 0)
        )

        draw.text(
            (x0 + box_size + 15, y + 5),
            cat,
            fill=(0, 0, 0)
        )

        y += row_height

    img.save(out_path)


# ============================================================
# 6. Read usable image list
# ============================================================

df = pd.read_csv(CSV_PATH)

print("\nInput rows:", len(df))
print("Columns:")
print(df.columns.tolist())

if "point_id" not in df.columns:
    if "pointid" in df.columns:
        df["point_id"] = df["pointid"]
    else:
        raise ValueError("CSV must contain point_id or pointid.")

required_cols = ["point_id", "image_path"]

for col in required_cols:
    if col not in df.columns:
        raise ValueError(f"CSV is missing required column: {col}")

df = df[df["image_path"].notna()].copy()

df["image_exists"] = df["image_path"].apply(
    lambda p: Path(str(p)).exists()
)

df = df[df["image_exists"] == True].copy()

if len(df) == 0:
    raise ValueError("No existing images found. Please check image_path in the CSV.")

print("\nExisting image records:", len(df))


# ============================================================
# 7. Select image records
# ============================================================

if TARGET_POINT_ID is None:
    TARGET_POINT_ID = df["point_id"].iloc[0]

print("\nSelected point_id:", TARGET_POINT_ID)

if EXPORT_ALL_VIEWS_OF_POINT:
    selected_df = df[df["point_id"] == TARGET_POINT_ID].copy()
else:
    selected_df = df[df["point_id"] == TARGET_POINT_ID].head(1).copy()

if len(selected_df) == 0:
    raise ValueError(f"No images found for point_id: {TARGET_POINT_ID}")

print("Images selected:", len(selected_df))

if "view" in selected_df.columns:
    print("\nSelected views:")
    print(selected_df["view"].value_counts(dropna=False))



# 8. Export figure materials

summary_records = []

for i, row in selected_df.iterrows():

    img_path = row["image_path"]

    point_id = row["point_id"]
    view = row["view"] if "view" in row.index and pd.notna(row["view"]) else f"view_{i}"
    heading = row["heading"] if "heading" in row.index and pd.notna(row["heading"]) else "unknown"

    base_name = f"{safe_filename(point_id)}_{safe_filename(view)}_h{safe_filename(heading)}"

    print("\nProcessing:", base_name)
    print("Image path:", img_path)

    image = Image.open(img_path).convert("RGB")

    # --------------------------------------------------------
    # 8.1 Run semantic segmentation
    # --------------------------------------------------------

    seg_map = run_segmentation(image)

    # --------------------------------------------------------
    # 8.2 Generate core visual outputs
    # --------------------------------------------------------

    colored_seg = make_colored_segmentation(
        seg_map,
        CATEGORY_IDS,
        CATEGORY_COLORS
    )

    overlay = make_overlay(
        image,
        colored_seg,
        alpha=0.45
    )

    lower_region = make_lower_region_mask(
        seg_map,
        y_start_ratio=0.45
    )

    # --------------------------------------------------------
    # 8.3 Save original, segmentation, overlay, region split
    # --------------------------------------------------------

    original_out = os.path.join(OUT_DIR, f"original_{base_name}.png")
    seg_out = os.path.join(OUT_DIR, f"segmentation_{base_name}.png")
    overlay_out = os.path.join(OUT_DIR, f"overlay_{base_name}.png")
    region_out = os.path.join(OUT_DIR, f"region_split_{base_name}.png")

    image.save(original_out)
    Image.fromarray(colored_seg).save(seg_out)
    Image.fromarray(overlay).save(overlay_out)
    save_lower_region_visual(image, region_out, y_start_ratio=0.45)

    # --------------------------------------------------------
    # 8.4 Generate indicator-specific masks
    # --------------------------------------------------------

    # Street narrowness:
    # road + sidewalk in the lower image
    mask_road_sidewalk = make_category_binary_mask(
        seg_map,
        ["road", "sidewalk"],
        CATEGORY_IDS,
        region_mask=lower_region
    )

    # Visual enclosure:
    # building + wall + fence in the full image
    mask_vertical_surface = make_category_binary_mask(
        seg_map,
        ["building", "wall", "fence"],
        CATEGORY_IDS,
        region_mask=None
    )

    # Sky mask:
    # used together with vertical surfaces for visual enclosure
    mask_sky = make_category_binary_mask(
        seg_map,
        ["sky"],
        CATEGORY_IDS,
        region_mask=None
    )

    # Pedestrian-space related mask:
    # sidewalk + terrain + road without vehicle, in the lower image
    mask_sidewalk = make_category_binary_mask(
        seg_map,
        ["sidewalk"],
        CATEGORY_IDS,
        region_mask=lower_region
    )

    mask_terrain = make_category_binary_mask(
        seg_map,
        ["terrain"],
        CATEGORY_IDS,
        region_mask=lower_region
    )

    mask_road = make_category_binary_mask(
        seg_map,
        ["road"],
        CATEGORY_IDS,
        region_mask=lower_region
    )

    mask_vehicle = make_category_binary_mask(
        seg_map,
        ["vehicle"],
        CATEGORY_IDS,
        region_mask=lower_region
    )

    mask_available_road = mask_road & (~mask_vehicle)

    mask_effective_pedestrian_space = (
        mask_sidewalk | mask_terrain | mask_available_road
    )

    # Obstacle ratio:
    # person + fence + traffic object in the lower image
    mask_obstacle = make_category_binary_mask(
        seg_map,
        ["person", "fence", "traffic_object"],
        CATEGORY_IDS,
        region_mask=lower_region
    )

    # Vehicle occupation:
    # vehicle in the lower image
    mask_vehicle_lower = mask_vehicle

    # --------------------------------------------------------
    # 8.5 Save binary masks
    # --------------------------------------------------------

    save_binary_mask(
        mask_road_sidewalk,
        os.path.join(OUT_DIR, f"mask_road_sidewalk_{base_name}.png")
    )

    save_binary_mask(
        mask_vertical_surface,
        os.path.join(OUT_DIR, f"mask_vertical_surface_{base_name}.png")
    )

    save_binary_mask(
        mask_sky,
        os.path.join(OUT_DIR, f"mask_sky_{base_name}.png")
    )

    save_binary_mask(
        mask_effective_pedestrian_space,
        os.path.join(OUT_DIR, f"mask_effective_pedestrian_space_{base_name}.png")
    )

    save_binary_mask(
        mask_obstacle,
        os.path.join(OUT_DIR, f"mask_obstacle_{base_name}.png")
    )

    save_binary_mask(
        mask_vehicle_lower,
        os.path.join(OUT_DIR, f"mask_vehicle_{base_name}.png")
    )

    # --------------------------------------------------------
    # 8.6 Save highlighted masks
    # --------------------------------------------------------
    #
    # These are easier to use in a paper figure than pure
    # black-white masks.

    save_highlight_mask(
        image,
        mask_road_sidewalk,
        os.path.join(OUT_DIR, f"highlight_road_sidewalk_{base_name}.png"),
        color=(255, 255, 255),
        alpha=0.75
    )

    save_highlight_mask(
        image,
        mask_vertical_surface,
        os.path.join(OUT_DIR, f"highlight_vertical_surface_{base_name}.png"),
        color=(255, 255, 255),
        alpha=0.75
    )

    save_highlight_mask(
        image,
        mask_sky,
        os.path.join(OUT_DIR, f"highlight_sky_{base_name}.png"),
        color=(255, 255, 255),
        alpha=0.75
    )

    save_highlight_mask(
        image,
        mask_effective_pedestrian_space,
        os.path.join(OUT_DIR, f"highlight_effective_pedestrian_space_{base_name}.png"),
        color=(255, 255, 255),
        alpha=0.75
    )

    save_highlight_mask(
        image,
        mask_obstacle,
        os.path.join(OUT_DIR, f"highlight_obstacle_{base_name}.png"),
        color=(255, 255, 255),
        alpha=0.75
    )

    save_highlight_mask(
        image,
        mask_vehicle_lower,
        os.path.join(OUT_DIR, f"highlight_vehicle_{base_name}.png"),
        color=(255, 255, 255),
        alpha=0.75
    )

    # --------------------------------------------------------
    # 8.7 Compute simple ratios for checking
    # --------------------------------------------------------

    ratios_full = compute_ratios(
        seg_map,
        CATEGORY_IDS,
        region_mask=None
    )

    ratios_lower = compute_ratios(
        seg_map,
        CATEGORY_IDS,
        region_mask=lower_region
    )

    road_sidewalk_ratio_lower = (
        ratios_lower["road"]
        + ratios_lower["sidewalk"]
    )

    street_narrowness = 1 - road_sidewalk_ratio_lower

    vertical_surface_ratio = (
        ratios_full["building"]
        + ratios_full["wall"]
        + ratios_full["fence"]
    )

    visual_enclosure = vertical_surface_ratio / (
        vertical_surface_ratio + ratios_full["sky"] + 1e-6
    )

    effective_pedestrian_space = (
        ratios_lower["sidewalk"]
        + 0.7 * ratios_lower["terrain"]
        + 0.5 * ratios_lower["road"] * (1 - ratios_lower["vehicle"])
    )

    effective_pedestrian_space = max(
        0.0,
        min(1.0, effective_pedestrian_space)
    )

    pedestrian_space_constraint = 1 - effective_pedestrian_space

    obstacle_ratio = (
        ratios_lower["person"]
        + ratios_lower["fence"]
        + ratios_lower["traffic_object"]
    )

    vehicle_occupation = ratios_lower["vehicle"]

    pedestrian_vehicle_conflict_exposure = (
        vehicle_occupation * pedestrian_space_constraint
    )

    summary_records.append({
        "point_id": point_id,
        "view": view,
        "heading": heading,
        "image_path": img_path,

        "road_ratio_lower": ratios_lower["road"],
        "sidewalk_ratio_lower": ratios_lower["sidewalk"],
        "sky_ratio_full": ratios_full["sky"],
        "building_ratio_full": ratios_full["building"],
        "wall_ratio_full": ratios_full["wall"],
        "fence_ratio_full": ratios_full["fence"],
        "vehicle_ratio_lower": ratios_lower["vehicle"],
        "person_ratio_lower": ratios_lower["person"],
        "traffic_object_ratio_lower": ratios_lower["traffic_object"],

        "street_narrowness": street_narrowness,
        "visual_enclosure": visual_enclosure,
        "pedestrian_space_constraint": pedestrian_space_constraint,
        "obstacle_ratio": obstacle_ratio,
        "vehicle_occupation": vehicle_occupation,
        "pedestrian_vehicle_conflict_exposure": pedestrian_vehicle_conflict_exposure,

        "original_out": original_out,
        "segmentation_out": seg_out,
        "overlay_out": overlay_out,
        "region_split_out": region_out,
    })


# ============================================================
# 9. Save legend and summary table
# ============================================================

legend_out = os.path.join(OUT_DIR, "segmentation_legend.png")
make_legend_image(CATEGORY_COLORS, legend_out)

summary_df = pd.DataFrame(summary_records)

summary_csv = os.path.join(OUT_DIR, "figure_materials_summary.csv")
summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")

print("\nDone!")
print("Figure materials saved to:")
print(OUT_DIR)
print("\nSummary CSV:")
print(summary_csv)
print("\nLegend image:")
print(legend_out)