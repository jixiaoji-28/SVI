
# SVI Semantic Segmentation for MDRI Resistance Indicators
# 1. Read the usable Street View image list:
#    svi_download_log_usable.csv
#
# 2. Apply semantic segmentation to each image using a SegFormer
#    model fine-tuned on the Cityscapes dataset.
#
# 3. Calculate pixel ratios for key urban scene categories:
#    road, sidewalk, building, wall, fence, sky, vegetation,
#    terrain, person, vehicle, and traffic objects.
#
# 4. Convert the pixel ratios into SVI-derived walking resistance
#    indicators:
#
#    Morphological resistance:
#      - street_narrowness
#      - visual_enclosure
#      - pedestrian_space_constraint
#
#    Obstruction-related resistance:
#      - obstacle_ratio
#      - vehicle_occupation
#      - pedestrian_vehicle_conflict_exposure
#
# 5. Save results at two spatial levels:
#    - image-level: one row per image
#    - microseg-level: one row per micro-segment, averaged across views
#
# Note:
# This script does not calculate topographic resistance.
# Slope, elevation change, and stair exposure should be calculated
# separately in GIS and joined later.
# ============================================================



import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn.functional as F
from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation


CSV_PATH = r"D:\JIA\Freshman\fsl-选题\2604-SpatialJustice\Data_0417\Data Seoul\SVI_seoul\svi_download_log_usable.csv"

# segmentation result
OUT_DIR = r"D:\JIA\Freshman\fsl-选题\2604-SpatialJustice\Data_0417\Data Seoul\SVI_seoul\segmentation_resistance"

os.makedirs(OUT_DIR, exist_ok=True)

# results csv
OUT_IMAGE_ALL = os.path.join(OUT_DIR, "segmentation_image_level_all.csv")
OUT_IMAGE_FILTERED = os.path.join(OUT_DIR, "segmentation_image_level_filtered.csv")

OUT_MICROSEG_ALL = os.path.join(OUT_DIR, "segmentation_microseg_level_all.csv")
OUT_MICROSEG_FILTERED = os.path.join(OUT_DIR, "segmentation_microseg_level_filtered.csv")



# Test mode
# If TEST_MODE is True, the script only processes a small number
TEST_MODE = False
TEST_N = 25


# use ADE20K- cityscapes model 

MODEL_NAME = "nvidia/segformer-b0-finetuned-cityscapes-1024-1024"

# Use GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Load image processor and segmentation model
processor = SegformerImageProcessor.from_pretrained(MODEL_NAME)
model = SegformerForSemanticSegmentation.from_pretrained(MODEL_NAME)

model.to(device)
model.eval()

# Mapping between class IDs and class names
id2label = model.config.id2label


# Cityscapes class grouping
# The Cityscapes model predicts multiple urban scene classes.
# Here, we group these classes into categories needed for the
# walking resistance framework.
# Examples:
# car / truck / bus / train / motorcycle / bicycle -> vehicle
# person / rider -> person
# pole / traffic light / traffic sign -> traffic_object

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

def get_ids_by_rules(rule):
    """
    Find model class IDs that match the given include / exclude rules.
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

print("\nMatched ADE20K classes:")
for cat, ids in CATEGORY_IDS.items():
    print(cat, ":", [id2label[i] for i in ids])


# Read usable image list

df = pd.read_csv(CSV_PATH)

print("\nOriginal rows:", len(df))
print("Columns:")
print(df.columns.tolist())

# Standardize point ID field name
if "point_id" not in df.columns:
    if "pointid" in df.columns:
        df["point_id"] = df["pointid"]
    else:
        raise ValueError("CSV 中缺少 point_id 或 pointid 字段。")

# Required fields for segmentation and aggregation
required_cols = ["point_id", "microseg_id", "image_path"]

for col in required_cols:
    if col not in df.columns:
        raise ValueError(f"CSV 缺少必要字段：{col}")

# Keep records with non-empty image paths
df = df[df["image_path"].notna()].copy()

# check whether image files actually exist
df["image_exists"] = df["image_path"].apply(
    lambda p: Path(str(p)).exists()
)

print("\nImage exists summary:")
print(df["image_exists"].value_counts())

df = df[df["image_exists"] == True].copy()

# Test mode
if TEST_MODE:
    test_point_ids = (
        df["point_id"]
        .drop_duplicates()
        .sample(n=min(TEST_N, df["point_id"].nunique()), random_state=42)
    )

    df = df[df["point_id"].isin(test_point_ids)].reset_index(drop=True)

print("\nImages to process:", len(df))

if "view" in df.columns:
    print("\nView distribution:")
    print(df["view"].value_counts(dropna=False))


# 6


def compute_ratios(seg_map, category_ids):
    """
    Calculate pixel ratios for each grouped category.

    Parameters
    ----------
    seg_map : numpy.ndarray
        A 2D segmentation map where each pixel value represents
        a predicted class ID.

    category_ids : dict
        A dictionary mapping grouped category names to lists of
        model class IDs.

    Returns
    -------
    ratios : dict
        Pixel ratio of each grouped category in the image.
        
    """
    total_pixels = seg_map.size
    ratios = {}

    for cat, ids in category_ids.items():
        if len(ids) == 0:
            ratios[cat] = 0.0
        else:
            ratios[cat] = float(np.isin(seg_map, ids).sum() / total_pixels)

    return ratios


def compute_ratios_lower_part(seg_map, category_ids, y_start_ratio=0.45):
    """
    Calculate category pixel ratios using only the lower part
    of the image.

    This is useful because roads, sidewalks, vehicles, pedestrians,
    and obstacles usually appear in the lower visual field.

    Parameters
    ----------
    y_start_ratio : float
        The vertical starting position. For example, 0.45 means that
        the lower 55% of the image is used.

    """
    h, w = seg_map.shape

    y0 = int(h * y_start_ratio)

    lower_seg_map = seg_map[y0:, :]

    return compute_ratios(lower_seg_map, category_ids)


def safe_get(row, col):
    """
    Safely get a column value from a row.

    If the column does not exist, return None. This prevents errors
    when optional fields are missing from the input CSV.
    """
    return row[col] if col in row.index else None


def minmax_normalize(series):
    """
    Apply min-max normalization to a pandas Series.
    If all values are the same, return zeros to avoid division by zero.
    """
    min_val = series.min()
    max_val = series.max()

    if pd.isna(min_val) or pd.isna(max_val):
        return series

    if max_val - min_val == 0:
        return series * 0

    return (series - min_val) / (max_val - min_val)



# segmentation
records = []

for _, row in tqdm(df.iterrows(), total=len(df)):

    img_path = row["image_path"]

    try:
        # 读取图片
        image = Image.open(img_path).convert("RGB")
        width, height = image.size

        # 送入模型前的预处理
        inputs = processor(images=image, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # 模型预测
        with torch.no_grad():
            outputs = model(**inputs)

        logits = outputs.logits

        # 把模型输出 resize 回原图大小
        upsampled_logits = F.interpolate(
            logits,
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )

        # 每个像素取概率最大的类别
        seg_map = upsampled_logits.argmax(dim=1)[0].cpu().numpy()

    
# Full-image ratios and lower-image ratios

# Full-image ratios are mainly used for visual enclosure,
# because enclosure depends on buildings, walls, fences, and sky.
        ratios_full = compute_ratios(seg_map, CATEGORY_IDS)

# Lower-image ratios are mainly used for pedestrian space,
# vehicle occupation, and obstacle-related indicators.
# Roads, sidewalks, vehicles, and obstacles usually appear in
# the lower part of the image.下
        ratios_lower = compute_ratios_lower_part(
        seg_map,
        CATEGORY_IDS,
        y_start_ratio=0.45
        )

# Full-image ratios
# for visual enclosure

        building_ratio = ratios_full["building"]
        wall_ratio = ratios_full["wall"]
        fence_ratio = ratios_full["fence"]
        sky_ratio = ratios_full["sky"]
        vegetation_ratio = ratios_full["vegetation"]
        terrain_ratio = ratios_full["terrain"]

# Lower-image ratios
# for street narrowness / sidewalk / vehicle / obstacle

        road_ratio = ratios_lower["road"]
        sidewalk_ratio = ratios_lower["sidewalk"]
        terrain_ratio_lower = ratios_lower["terrain"]

        road_sidewalk_ratio = road_ratio + sidewalk_ratio

        person_ratio = ratios_lower["person"]
        vehicle_ratio = ratios_lower["vehicle"]
        traffic_object_ratio = ratios_lower["traffic_object"]
        fence_lower_ratio = ratios_lower["fence"]


# Framework-aligned SVI resistance indicators

# ---------- A. Morphological resistance ----------

# 1) Street narrowness
# A lower proportion of visible road and sidewalk space indicates a narrower or more constrained street environment.
        street_narrowness = 1 - road_sidewalk_ratio
        street_narrowness = max(0.0, min(1.0, street_narrowness))

# 2) Visual enclosure
# A higher proportion of vertical surfaces and a lower proportion of sky indicate stronger visual enclosure.
        vertical_surface_ratio = building_ratio + wall_ratio + fence_ratio

        visual_enclosure = vertical_surface_ratio / (
            vertical_surface_ratio + sky_ratio + 1e-6
        )

# 3) Visible pedestrian-space constraint
# In some Korean urban contexts, pedestrian space may not appear
# as a clearly separated sidewalk. Therefore, effective pedestrian
# space is estimated using sidewalk, terrain, and part of shared road
# space without vehicle occupation.

        effective_pedestrian_space = (
            sidewalk_ratio
            + 0.7 * terrain_ratio_lower
            + 0.5 * road_ratio * (1 - vehicle_ratio)
        )

        effective_pedestrian_space = max(0.0, min(1.0, effective_pedestrian_space))

        pedestrian_space_constraint = 1 - effective_pedestrian_space
        pedestrian_space_constraint = max(0.0, min(1.0, pedestrian_space_constraint))


# ---------- B. Obstruction-related resistance ----------

# 4) Obstacle ratio
# This captures visible non-vehicle obstructions in the lower field of view, including pedestrians, fences, and traffic objects.
        obstacle_ratio = person_ratio + fence_lower_ratio + traffic_object_ratio
        obstacle_ratio = max(0.0, min(1.0, obstacle_ratio))

# 5) Vehicle occupation
# This captures the proportion of vehicle pixels in the lower field of view.
        vehicle_occupation = vehicle_ratio
        vehicle_occupation = max(0.0, min(1.0, vehicle_occupation))

# 6) Pedestrian-vehicle conflict exposure
# This indicator becomes high when vehicle occupation is high and pedestrian space is strongly constrained.
        pedestrian_vehicle_conflict_exposure = (
         vehicle_occupation * pedestrian_space_constraint
        )

        records.append({

    
    # ID  information for joining back to arcGIS

    
            "point_id": safe_get(row, "point_id"),
            "microseg_id": safe_get(row, "microseg_id"),
            "segment_id": safe_get(row, "segment_id"),
            "ORIG_FID": safe_get(row, "ORIG_FID"),


            "view": safe_get(row, "view"),
            "heading": safe_get(row, "heading"),

            "lat": safe_get(row, "lat"),
            "lon": safe_get(row, "lon"),

            "fclass": safe_get(row, "fclass"),
            "slope": safe_get(row, "slope"),

            "image_path": img_path,

    # Full-image ratios MAINLY for visual enclosure

            "building_ratio": building_ratio,
            "wall_ratio": wall_ratio,
            "fence_ratio": fence_ratio,
            "sky_ratio": sky_ratio,
            "vegetation_ratio": vegetation_ratio,
            "terrain_ratio": terrain_ratio,


    # Lower-image ratios mainly for pedestrian space / obstruction
            "road_ratio_lower": road_ratio,
            "sidewalk_ratio_lower": sidewalk_ratio,
            "road_sidewalk_ratio_lower": road_sidewalk_ratio,
            "person_ratio_lower": person_ratio,
            "vehicle_ratio_lower": vehicle_ratio,
            "traffic_object_ratio_lower": traffic_object_ratio,
            "fence_ratio_lower": fence_lower_ratio,

    # Morphological resistance indicators
            "street_narrowness": street_narrowness,
            "visual_enclosure": visual_enclosure,
            "pedestrian_space_constraint": pedestrian_space_constraint,

    # Obstruction-related resistance indicators

            "obstacle_ratio": obstacle_ratio,
            "vehicle_occupation": vehicle_occupation,
            "pedestrian_vehicle_conflict_exposure": pedestrian_vehicle_conflict_exposure,
        })
        
    except Exception as e:
        print("ERROR:", img_path, e)


# save image-level results
res_img = pd.DataFrame(records)

res_img.to_csv(OUT_IMAGE_ALL, index=False, encoding="utf-8-sig")

print("\nImage-level all results saved:")
print(OUT_IMAGE_ALL)
print("Image-level rows:", len(res_img))


#  Image Content Quality Filtering , but marking them with flags.  
#  
# low_info_flag = True indicates that this image may have low information content:  
# - High proportion of sky  
# - High proportion of road  
# - Few buildings, greenery, vehicles, or pedestrians  


res_img["low_info_flag"] = (
    # too much sky, indicating that it might not be an effective street view
    (res_img["sky_ratio"] > 0.70) |

    # The lower half of the image is almost entirely road, indicating that the image information might be too monotonous
    (res_img["road_ratio_lower"] > 0.85) |

    # Few buildings, greenery, vehicles, or pedestrians, indicating low information content
    (
        (res_img["building_ratio"] < 0.05) &
        (res_img["vegetation_ratio"] < 0.05) &
        (res_img["vehicle_ratio_lower"] < 0.01) &
        (res_img["person_ratio_lower"] < 0.005)
    )
)

res_img["usable_content"] = ~res_img["low_info_flag"]

res_img_filtered = res_img[res_img["usable_content"] == True].copy()

res_img.to_csv(OUT_IMAGE_ALL, index=False, encoding="utf-8-sig")
res_img_filtered.to_csv(OUT_IMAGE_FILTERED, index=False, encoding="utf-8-sig")

print("\nContent filtering:")
print("Before filtering:", len(res_img))
print("After filtering:", len(res_img_filtered))
print("Filtered out:", len(res_img) - len(res_img_filtered))



# Microseg-level aggregation
# Each point or micro-segment may have up to four directional images:
# front, back, left, and right.
# This function aggregates image-level indicators to the microseg level
# by averaging all available directional views.
# The output contains one row per point_id and microseg_id.
# It can later be joined back to the road network in GIS.

agg_cols = [
    # Full-image ratios
    "building_ratio",
    "wall_ratio",
    "fence_ratio",
    "sky_ratio",
    "vegetation_ratio",
    "terrain_ratio",

    # Lower-image ratios
    "road_ratio_lower",
    "sidewalk_ratio_lower",
    "road_sidewalk_ratio_lower",
    "person_ratio_lower",
    "vehicle_ratio_lower",
    "traffic_object_ratio_lower",
    "fence_ratio_lower",

    # Morphological resistance indicators
    "street_narrowness",
    "visual_enclosure",
    "pedestrian_space_constraint",

    # Obstruction-related resistance indicators
    "obstacle_ratio",
    "vehicle_occupation",
    "pedestrian_vehicle_conflict_exposure",
]


def make_microseg_level(image_df):
    """
    Aggregate image-level results to the microseg-level.
    """

    microseg_df = (
        image_df
        .groupby(["point_id", "microseg_id"], as_index=False)[agg_cols]
        .mean()
    )

    # Count how many valid images each microseg has
    n_img = (
        image_df
        .groupby(["point_id", "microseg_id"], as_index=False)["image_path"]
        .count()
        .rename(columns={"image_path": "n_images"})
    )

    microseg_df = microseg_df.merge(
        n_img,
        on=["point_id", "microseg_id"],
        how="left"
    )

    return microseg_df


res_microseg_all = make_microseg_level(res_img)
res_microseg_filtered = make_microseg_level(res_img_filtered)


#  Normalize microseg-level resistance indicators
# Only SVI-derived indicators are normalized here.
# Topographic resistance, such as slope and elevation change, should be added later.


resistance_cols = [
    "street_narrowness",
    "visual_enclosure",
    "pedestrian_space_constraint",
    "obstacle_ratio",
    "vehicle_occupation",
    "pedestrian_vehicle_conflict_exposure",
]


def add_normalized_scores(microseg_df):
    """
    Normalize resistance indicators using min-max normalization,
    and calculate two SVI-derived dimension scores.
    """

    out = microseg_df.copy()

    for col in resistance_cols:
        out[col + "_n"] = minmax_normalize(out[col])

    # Morphological resistance score
    # street narrowness
    # visual enclosure
    # pedestrian space constraint
    out["R_morph_svi"] = (
        out["street_narrowness_n"] +
        out["visual_enclosure_n"] +
        out["pedestrian_space_constraint_n"]
    ) / 3

    # Obstruction-related resistance score

    # obstacle ratio
    # vehicle occupation
    # pedestrian-vehicle conflict exposure
    out["R_obstruction_svi"] = (
        out["obstacle_ratio_n"] +
        out["vehicle_occupation_n"] +
        out["pedestrian_vehicle_conflict_exposure_n"]
    ) / 3

    return out


res_microseg_all = add_normalized_scores(res_microseg_all)
res_microseg_filtered = add_normalized_scores(res_microseg_filtered)


# save microseg-level results

res_microseg_all.to_csv(OUT_MICROSEG_ALL, index=False, encoding="utf-8-sig")
res_microseg_filtered.to_csv(OUT_MICROSEG_FILTERED, index=False, encoding="utf-8-sig")

print("\nMicroseg-level all results saved:")
print(OUT_MICROSEG_ALL)
print("Microseg-level all rows:", len(res_microseg_all))

print("\nMicroseg-level filtered results saved:")
print(OUT_MICROSEG_FILTERED)
print("Microseg-level filtered rows:", len(res_microseg_filtered))




# output statistical summaries

print("\nImage-level lower-view ratio summary:")
print(
    res_img[
        [
            "road_ratio_lower",
            "sidewalk_ratio_lower",
            "vehicle_ratio_lower",
            "person_ratio_lower",
            "traffic_object_ratio_lower",
        ]
    ].describe()
)

print("\nImage-level resistance indicator summary:")
print(
    res_img[
        [
            "street_narrowness",
            "visual_enclosure",
            "pedestrian_space_constraint",
            "obstacle_ratio",
            "vehicle_occupation",
            "pedestrian_vehicle_conflict_exposure",
        ]
    ].describe()
)

print("\nMicroseg-level SVI resistance score summary:")
print(
    res_microseg_all[
        [
            "R_morph_svi",
            "R_obstruction_svi",
            "n_images",
        ]
    ].describe()
)


print("\nDone.")