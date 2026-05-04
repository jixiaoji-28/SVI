import os
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn.functional as F
from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation


# 1. 路径设置

CSV_PATH = r"D:\JIA\Freshman\fsl-选题\2604-Spatial Justice\Data_0417\Data Singapore\SVI_Geylang\svi_usable_images.csv"

OUT_DIR = r"D:\JIA\Freshman\fsl-选题\2604-Spatial Justice\Data_0417\Data Singapore\SVI_Geylang\segmentation_scientific_final"
os.makedirs(OUT_DIR, exist_ok=True)

OUT_IMAGE_ALL = os.path.join(OUT_DIR, "segmentation_image_level_all.csv")
OUT_IMAGE_FILTERED = os.path.join(OUT_DIR, "segmentation_image_level_filtered.csv")
OUT_POINT_ALL = os.path.join(OUT_DIR, "segmentation_point_level_all.csv")
OUT_POINT_FILTERED = os.path.join(OUT_DIR, "segmentation_point_level_filtered.csv")


# 2. 测试模式

TEST_MODE = False
TEST_N = 100

# 确认 100 张没问题后，改成：
# TEST_MODE = False

# 3. 模型设置
MODEL_NAME = "nvidia/segformer-b0-finetuned-ade-512-512"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

processor = SegformerImageProcessor.from_pretrained(MODEL_NAME)
model = SegformerForSemanticSegmentation.from_pretrained(MODEL_NAME)
model.to(device)
model.eval()

id2label = model.config.id2label


# 4. ADE20K 类别重分类=

CATEGORY_RULES = {
    "road": {
        "include": ["road"],
        "exclude": ["streetlight"]
    },
    "sidewalk": {
        "include": ["sidewalk", "path"],
        "exclude": []
    },
    "building": {
        "include": ["building", "house", "skyscraper"],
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
        "exclude": ["skyscraper"]
    },
    "vegetation": {
        "include": ["tree", "grass", "plant", "field", "flower"],
        "exclude": ["streetlight"]
    },
    "terrain": {
        "include": ["earth", "ground", "land"],
        "exclude": ["island"]
    },
    "person": {
        "include": ["person"],
        "exclude": []
    },
    "vehicle": {
        "include": ["car", "bus", "truck", "van", "minibike", "bicycle"],
        "exclude": []
    },
    "traffic_object": {
        "include": ["signboard", "streetlight", "pole", "traffic light"],
        "exclude": []
    },
}


def get_ids_by_rules(rule):
    matched_ids = []
    include_words = rule["include"]
    exclude_words = rule["exclude"]

    for class_id, label in id2label.items():
        name = label.lower()

        include_match = any(kw == name or kw in name for kw in include_words)
        exclude_match = any(ex in name for ex in exclude_words)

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


# 5. 读取图片清单
df = pd.read_csv(CSV_PATH)

if TEST_MODE:
    df = df.sample(n=min(TEST_N, len(df)), random_state=42).reset_index(drop=True)

print("\nImages to process:", len(df))


# =========================================================
# 6. 工具函数
# =========================================================

def compute_ratios(seg_map, category_ids):
    total_pixels = seg_map.size
    ratios = {}

    for cat, ids in category_ids.items():
        if len(ids) == 0:
            ratios[cat] = 0.0
        else:
            ratios[cat] = float(np.isin(seg_map, ids).sum() / total_pixels)

    return ratios


def safe_get(row, col):
    return row[col] if col in row.index else None


# 7. 主循环：image-level segmentation
records = []

for _, row in tqdm(df.iterrows(), total=len(df)):
    img_path = row["image_path"]

    try:
        image = Image.open(img_path).convert("RGB")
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

        ratios = compute_ratios(seg_map, CATEGORY_IDS)

        road_ratio = ratios["road"]
        sidewalk_ratio = ratios["sidewalk"]
        building_ratio = ratios["building"]
        sky_ratio = ratios["sky"]
        vegetation_ratio = ratios["vegetation"]
        vehicle_ratio = ratios["vehicle"]
        person_ratio = ratios["person"]
        fence_ratio = ratios["fence"]
        traffic_object_ratio = ratios["traffic_object"]

        road_sidewalk_ratio = road_ratio + sidewalk_ratio

    
        # 8. 指标定义

        enclosure = building_ratio / (building_ratio + sky_ratio + 1e-6)

        narrowness = 1 - road_sidewalk_ratio

        obstruction = (
            vehicle_ratio
            + person_ratio
            + fence_ratio
            + traffic_object_ratio
        )

        openness = sky_ratio

        green_exposure = vegetation_ratio

        visual_complexity = (
            building_ratio
            + vegetation_ratio
            + vehicle_ratio
            + person_ratio
            + fence_ratio
            + traffic_object_ratio
        )

        records.append({
            "point_id": safe_get(row, "point_id"),
            "heading": safe_get(row, "heading"),
            "lat": safe_get(row, "lat"),
            "lon": safe_get(row, "lon"),
            "image_path": img_path,

            "road_ratio": road_ratio,
            "sidewalk_ratio": sidewalk_ratio,
            "road_sidewalk_ratio": road_sidewalk_ratio,
            "building_ratio": building_ratio,
            "sky_ratio": sky_ratio,
            "vegetation_ratio": vegetation_ratio,
            "vehicle_ratio": vehicle_ratio,
            "person_ratio": person_ratio,
            "fence_ratio": fence_ratio,
            "traffic_object_ratio": traffic_object_ratio,

            "enclosure": enclosure,
            "narrowness": narrowness,
            "obstruction": obstruction,
            "openness": openness,
            "green_exposure": green_exposure,
            "visual_complexity": visual_complexity,
        })

    except Exception as e:
        print("ERROR:", img_path, e)



# 9. 保存 image-level 全样本结果

res_img = pd.DataFrame(records)

res_img.to_csv(OUT_IMAGE_ALL, index=False, encoding="utf-8-sig")

print("\nImage-level all results saved:")
print(OUT_IMAGE_ALL)


# 10. 内容质量筛选：不删除，只打 flag
res_img["low_info_flag"] = (
    (res_img["sky_ratio"] > 0.65) |
    (res_img["road_ratio"] > 0.70) |
    (
        (res_img["building_ratio"] < 0.05) &
        (res_img["vegetation_ratio"] < 0.05) &
        (res_img["vehicle_ratio"] < 0.01) &
        (res_img["person_ratio"] < 0.005)
    )
)

res_img["usable_content"] = ~res_img["low_info_flag"]

res_img_filtered = res_img[res_img["usable_content"]].copy()

res_img.to_csv(OUT_IMAGE_ALL, index=False, encoding="utf-8-sig")
res_img_filtered.to_csv(OUT_IMAGE_FILTERED, index=False, encoding="utf-8-sig")

print("\nContent filtering:")
print("Before filtering:", len(res_img))
print("After filtering:", len(res_img_filtered))
print("Filtered out:", len(res_img) - len(res_img_filtered))



# 11. point-level 聚合函数

agg_cols = [
    "road_ratio",
    "sidewalk_ratio",
    "road_sidewalk_ratio",
    "building_ratio",
    "sky_ratio",
    "vegetation_ratio",
    "vehicle_ratio",
    "person_ratio",
    "fence_ratio",
    "traffic_object_ratio",
    "enclosure",
    "narrowness",
    "obstruction",
    "openness",
    "green_exposure",
    "visual_complexity",
]


def make_point_level(image_df):
    point_df = (
        image_df
        .groupby("point_id", as_index=False)[agg_cols]
        .mean()
    )

    point_df["MDRI_pilot"] = (
        0.35 * point_df["narrowness"]
        + 0.30 * point_df["enclosure"]
        + 0.20 * point_df["obstruction"]
        + 0.15 * point_df["visual_complexity"]
        - 0.10 * point_df["green_exposure"]
    )

    return point_df


# 12. 输出 point-level 全样本与筛选样本
res_point_all = make_point_level(res_img)
res_point_filtered = make_point_level(res_img_filtered)

res_point_all.to_csv(OUT_POINT_ALL, index=False, encoding="utf-8-sig")
res_point_filtered.to_csv(OUT_POINT_FILTERED, index=False, encoding="utf-8-sig")

print("\nPoint-level all results saved:")
print(OUT_POINT_ALL)

print("\nPoint-level filtered results saved:")
print(OUT_POINT_FILTERED)


# 13. 输出统计摘要

print("\nImage-level summary:")
print(res_img[
    [
        "road_ratio",
        "sidewalk_ratio",
        "building_ratio",
        "sky_ratio",
        "vegetation_ratio",
        "vehicle_ratio",
        "person_ratio",
        "enclosure",
        "narrowness",
        "obstruction",
        "visual_complexity",
    ]
].describe())

print("\nPoint-level filtered MDRI summary:")
print(res_point_filtered[
    [
        "enclosure",
        "narrowness",
        "obstruction",
        "green_exposure",
        "visual_complexity",
        "MDRI_pilot",
    ]
].describe())

print("\nDone.")