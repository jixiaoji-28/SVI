import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation


# =========================
# 1. 路径设置
# =========================

CSV_PATH = r"D:\JIA\Freshman\fsl-选题\2604-Spatial Justice\Data_0417\Data Singapore\SVI_Geylang\svi_usable_images.csv"

OUT_DIR = r"D:\JIA\Freshman\fsl-选题\2604-Spatial Justice\Data_0417\Data Singapore\SVI_Geylang\segformer_results"
os.makedirs(OUT_DIR, exist_ok=True)

OUT_CSV_IMAGE = os.path.join(OUT_DIR, "segmentation_image_level.csv")
OUT_CSV_POINT = os.path.join(OUT_DIR, "segmentation_point_level.csv")


# =========================
# 2. 模型设置
# =========================

MODEL_NAME = "nvidia/segformer-b2-finetuned-ade-512-512"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
model = AutoModelForSemanticSegmentation.from_pretrained(MODEL_NAME)
model.to(device)
model.eval()

id2label = model.config.id2label
label2id = {v.lower(): k for k, v in id2label.items()}


# =========================
# 3. ADE20K 类别合并
# =========================
# ADE20K 的类别名称可能略有差异，所以这里用关键词匹配。
# 这一步比手写 Cityscapes 类别安全得多。

CATEGORY_KEYWORDS = {
    "road": ["road", "street"],
    "sidewalk": ["sidewalk", "path"],
    "building": ["building", "house", "skyscraper"],
    "wall": ["wall"],
    "fence": ["fence"],
    "sky": ["sky"],
    "vegetation": ["tree", "grass", "plant", "field", "flower"],
    "terrain": ["earth", "ground", "land", "mountain", "hill"],
    "water": ["water", "river", "sea"],
    "person": ["person", "people"],
    "vehicle": ["car", "bus", "truck", "van", "minibike", "bicycle", "boat"],
    "traffic_object": ["signboard", "traffic light", "streetlight", "pole"],
}

def get_ids_by_keywords(keywords):
    matched_ids = []
    for class_id, label in id2label.items():
        name = label.lower()
        for kw in keywords:
            if kw in name:
                matched_ids.append(class_id)
                break
    return matched_ids

CATEGORY_IDS = {
    cat: get_ids_by_keywords(keywords)
    for cat, keywords in CATEGORY_KEYWORDS.items()
}

print("\nMatched ADE20K category ids:")
for cat, ids in CATEGORY_IDS.items():
    labels = [id2label[i] for i in ids]
    print(f"{cat}: {labels}")


# =========================
# 4. 读取图片清单
# =========================

df = pd.read_csv(CSV_PATH)

# 先测试 100 张；确认没问题后改成 False
TEST_MODE = True
TEST_N = 100

if TEST_MODE:
    df = df.sample(n=min(TEST_N, len(df)), random_state=42).reset_index(drop=True)

print("\nImages to process:", len(df))


# =========================
# 5. 分割与比例计算
# =========================

def compute_ratios(seg_map, category_ids):
    total_pixels = seg_map.size
    ratios = {}

    for cat, ids in category_ids.items():
        if len(ids) == 0:
            ratios[cat] = 0.0
        else:
            mask = np.isin(seg_map, ids)
            ratios[cat] = float(mask.sum() / total_pixels)

    return ratios


records = []

for _, row in tqdm(df.iterrows(), total=len(df)):
    img_path = row["image_path"]

    try:
        image = Image.open(img_path).convert("RGB")
        original_size = image.size  # width, height

        inputs = processor(images=image, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        logits = outputs.logits

        # resize 回原图尺寸，避免比例偏差
        upsampled_logits = torch.nn.functional.interpolate(
            logits,
            size=(original_size[1], original_size[0]),
            mode="bilinear",
            align_corners=False,
        )

        seg_map = upsampled_logits.argmax(dim=1)[0].cpu().numpy()

        ratios = compute_ratios(seg_map, CATEGORY_IDS)

        # =========================
        # 6. 指标定义
        # =========================
        road_sidewalk = ratios["road"] + ratios["sidewalk"]

        enclosure = ratios["building"] / (
            ratios["building"] + ratios["sky"] + 1e-6
        )

        narrowness = 1 - road_sidewalk

        obstruction = (
            ratios["vehicle"]
            + ratios["person"]
            + ratios["fence"]
            + ratios["traffic_object"]
        )

        openness = ratios["sky"]

        green_exposure = ratios["vegetation"]

        records.append({
            "point_id": row.get("point_id", None),
            "heading": row.get("heading", None),
            "image_path": img_path,

            "road_ratio": ratios["road"],
            "sidewalk_ratio": ratios["sidewalk"],
            "building_ratio": ratios["building"],
            "sky_ratio": ratios["sky"],
            "vegetation_ratio": ratios["vegetation"],
            "vehicle_ratio": ratios["vehicle"],
            "person_ratio": ratios["person"],
            "fence_ratio": ratios["fence"],
            "traffic_object_ratio": ratios["traffic_object"],

            "enclosure": enclosure,
            "narrowness": narrowness,
            "obstruction": obstruction,
            "openness": openness,
            "green_exposure": green_exposure,
        })

    except Exception as e:
        print("ERROR:", img_path, e)


# =========================
# 7. 保存 image-level 结果
# =========================

res_img = pd.DataFrame(records)
res_img.to_csv(OUT_CSV_IMAGE, index=False, encoding="utf-8-sig")

print("\nImage-level result saved:")
print(OUT_CSV_IMAGE)

print("\nImage-level indicator summary:")
print(res_img[[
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
    "green_exposure",
]].describe())


# =========================
# 8. 聚合到 point-level
# =========================

point_cols = [
    "road_ratio",
    "sidewalk_ratio",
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
]

res_point = (
    res_img
    .groupby("point_id", as_index=False)[point_cols]
    .mean()
)

# 一个简单的 MDRI pilot 版
# 注意：这是 pilot，不是最终定稿指标。
res_point["MDRI_pilot"] = (
    0.35 * res_point["narrowness"]
    + 0.30 * res_point["enclosure"]
    + 0.25 * res_point["obstruction"]
    - 0.10 * res_point["green_exposure"]
)

res_point.to_csv(OUT_CSV_POINT, index=False, encoding="utf-8-sig")

print("\nPoint-level result saved:")
print(OUT_CSV_POINT)

print("\nPoint-level MDRI summary:")
print(res_point[[
    "enclosure",
    "narrowness",
    "obstruction",
    "green_exposure",
    "MDRI_pilot",
]].describe())