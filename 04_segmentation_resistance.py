# ============================================================
# SVI Semantic Segmentation for MDRI Resistance Indicators
# ============================================================
# 这个代码的作用：
#
# 1. 读取已经下载成功的 SVI 图片清单：
#    svi_download_log_usable.csv
#
# 2. 对每张街景图做 semantic segmentation
#    使用 SegFormer ADE20K 预训练模型
#
# 3. 从 segmentation mask 中计算像素比例：
#    road, sidewalk, building, wall, sky, vehicle, person, fence 等
#
# 4. 转换成你论文框架中的 SVI-derived resistance indicators：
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
# 5. 输出两个层级的 CSV：
#    - image-level: 每张图片一行
#    - microseg-level: 每个道路小段一行，四个方向平均
#
# 注意：
# 这份代码不计算 topographic resistance。
# slope / elevation change / stair exposure 后面在 ArcGIS 里 join 后再计算。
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


# ============================================================
# 1. 路径设置
# ============================================================

# 这里填你刚刚生成的可用图片清单
# 注意：这是 usable log，不是原始 download log
CSV_PATH = r"D:\JIA\Freshman\fsl-选题\2604-SpatialJustice\Data_0417\Data Seoul\SVI_seoul\svi_download_log_usable.csv"

# segmentation 结果输出文件夹
OUT_DIR = r"D:\JIA\Freshman\fsl-选题\2604-SpatialJustice\Data_0417\Data Seoul\SVI_seoul\segmentation_resistance"

os.makedirs(OUT_DIR, exist_ok=True)

# 输出文件路径
OUT_IMAGE_ALL = os.path.join(OUT_DIR, "segmentation_image_level_all.csv")
OUT_IMAGE_FILTERED = os.path.join(OUT_DIR, "segmentation_image_level_filtered.csv")

OUT_MICROSEG_ALL = os.path.join(OUT_DIR, "segmentation_microseg_level_all.csv")
OUT_MICROSEG_FILTERED = os.path.join(OUT_DIR, "segmentation_microseg_level_filtered.csv")


# ============================================================
# 2. 测试模式
# ============================================================

# 第一次运行建议用 True，只跑 100 张，确认没有报错
# 没问题后再改成 False，跑全部 11304 张
TEST_MODE = False
TEST_N = 25

# 确认 100 张没问题后，改成：
# TEST_MODE = False


# ============================================================
# 3. 模型设置
# ============================================================

# 使用 ADE20K 预训练的 SegFormer 模型
# 第一次运行会自动下载模型，需要联网
MODEL_NAME = "nvidia/segformer-b0-finetuned-cityscapes-1024-1024"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

processor = SegformerImageProcessor.from_pretrained(MODEL_NAME)
model = SegformerForSemanticSegmentation.from_pretrained(MODEL_NAME)

model.to(device)
model.eval()

# 模型类别编号到类别名的映射
id2label = model.config.id2label


# ============================================================
# 4. ADE20K 类别重新归并
# ============================================================
# ADE20K 有很多类别。
# 我们不直接使用所有类别，而是把它们合并成论文需要的城市街景类别。
#
# 例如：
# building / house / skyscraper → building
# car / bus / truck / bicycle → vehicle
# streetlight / pole / traffic light / signboard → traffic_object
# ============================================================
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
    根据 include / exclude 规则，从 ADE20K 的类别中找到对应类别 ID。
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


# ============================================================
# 5. 读取图片清单
# ============================================================

df = pd.read_csv(CSV_PATH)

print("\nOriginal rows:", len(df))
print("Columns:")
print(df.columns.tolist())

# 如果字段叫 pointid，就统一改成 point_id
if "point_id" not in df.columns:
    if "pointid" in df.columns:
        df["point_id"] = df["pointid"]
    else:
        raise ValueError("CSV 中缺少 point_id 或 pointid 字段。")

# 检查必要字段
required_cols = ["point_id", "microseg_id", "image_path"]

for col in required_cols:
    if col not in df.columns:
        raise ValueError(f"CSV 缺少必要字段：{col}")

# 只保留图片路径非空的记录
df = df[df["image_path"].notna()].copy()

# 检查图片是否真实存在
df["image_exists"] = df["image_path"].apply(
    lambda p: Path(str(p)).exists()
)

print("\nImage exists summary:")
print(df["image_exists"].value_counts())

df = df[df["image_exists"] == True].copy()

# 测试模式：先随机抽取 TEST_N 张图片
if TEST_MODE:
    # 不随机抽 image，而是随机抽 point_id
    # 这样每个点会保留 front/back/left/right 四个方向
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


# ============================================================
# 6. 工具函数
# ============================================================

def compute_ratios(seg_map, category_ids):
    """
    根据 segmentation map 计算每一类的像素比例。

    seg_map 是一个二维数组，每个像素值是模型预测的类别 ID。
    这个函数会计算整张图中每个类别的像素比例。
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
    只计算图像下半部分的像素比例。

    为什么要这样做？
    - sidewalk、人行空间、车辆、障碍物主要出现在图像下半部分；
    - 如果用整张图，天空和建筑会把 sidewalk 比例稀释掉；
    - 所以 pedestrian-space 相关指标更适合用 lower field of view。

    参数：
    y_start_ratio = 0.45
    表示从图像高度 45% 的位置开始，只使用下面 55% 的区域。
    """
    h, w = seg_map.shape

    # 从图像高度 45% 的位置开始截取
    y0 = int(h * y_start_ratio)

    # 只保留下半部分
    lower_seg_map = seg_map[y0:, :]

    # 对下半部分重新计算类别比例
    return compute_ratios(lower_seg_map, category_ids)


def safe_get(row, col):
    """
    如果 row 里有某个字段，就返回该字段；
    如果没有，就返回 None。
    这样可以避免有些 CSV 缺少某些字段时报错。
    """
    return row[col] if col in row.index else None


def minmax_normalize(series):
    """
    Min-max normalization.
    如果最大值和最小值一样，返回 0。
    """
    min_val = series.min()
    max_val = series.max()

    if pd.isna(min_val) or pd.isna(max_val):
        return series

    if max_val - min_val == 0:
        return series * 0

    return (series - min_val) / (max_val - min_val)


# ============================================================
# 7. 主循环：逐张图片做 segmentation
# ============================================================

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

        # =====================================================
# Full-image ratios and lower-image ratios
# =====================================================

# 整张图比例：主要用于 visual enclosure
# 因为 visual enclosure 需要看建筑、墙、围栏、天空
        ratios_full = compute_ratios(seg_map, CATEGORY_IDS)

# 下半图比例：主要用于 pedestrian space / vehicle / obstacle
# 因为 sidewalk、车辆、障碍物主要出现在图像下半部分
        ratios_lower = compute_ratios_lower_part(
        seg_map,
        CATEGORY_IDS,
        y_start_ratio=0.45
        )

# -----------------------------
# Full-image ratios
# 用于 visual enclosure
# -----------------------------
        building_ratio = ratios_full["building"]
        wall_ratio = ratios_full["wall"]
        fence_ratio = ratios_full["fence"]
        sky_ratio = ratios_full["sky"]
        vegetation_ratio = ratios_full["vegetation"]
        terrain_ratio = ratios_full["terrain"]

# -----------------------------
# Lower-image ratios
# 用于 street narrowness / sidewalk / vehicle / obstacle
# -----------------------------
        road_ratio = ratios_lower["road"]
        sidewalk_ratio = ratios_lower["sidewalk"]
        terrain_ratio_lower = ratios_lower["terrain"]

        road_sidewalk_ratio = road_ratio + sidewalk_ratio

        person_ratio = ratios_lower["person"]
        vehicle_ratio = ratios_lower["vehicle"]
        traffic_object_ratio = ratios_lower["traffic_object"]
        fence_lower_ratio = ratios_lower["fence"]


# =====================================================
# Framework-aligned SVI resistance indicators
# =====================================================

# ---------- A. Morphological resistance ----------

# 1) Street narrowness
# 下半图像中 road + sidewalk 越少，说明可见通行空间越少
        street_narrowness = 1 - road_sidewalk_ratio
        street_narrowness = max(0.0, min(1.0, street_narrowness))

# 2) Visual enclosure
# 整张图中 building / wall / fence 越多，sky 越少，围合越强
        vertical_surface_ratio = building_ratio + wall_ratio + fence_ratio

        visual_enclosure = vertical_surface_ratio / (
            vertical_surface_ratio + sky_ratio + 1e-6
        )

# 3) Sidewalk spatial constraint
# 下半图像中 sidewalk 越少，说明可见行人空间越受限
        # 3) Visible pedestrian-space constraint
# 在韩国旧街区，行人空间不一定表现为清晰 sidewalk。
# 因此这里用 sidewalk + terrain + partial shared road 来表示可见有效行人空间。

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
# 下半图像中 person / fence / traffic object 等可见占用
# 注意：vehicle 不放在这里，因为 vehicle occupation 是单独指标
        obstacle_ratio = person_ratio + fence_lower_ratio + traffic_object_ratio
        obstacle_ratio = max(0.0, min(1.0, obstacle_ratio))

# 5) Vehicle occupation
# 下半图像中车辆占用比例
        vehicle_occupation = vehicle_ratio
        vehicle_occupation = max(0.0, min(1.0, vehicle_occupation))

# 6) Pedestrian-vehicle conflict exposure
# 车辆占用高 + 人行空间受限高 → 行人-车辆冲突暴露更高
        pedestrian_vehicle_conflict_exposure = (
         vehicle_occupation * pedestrian_space_constraint
        )

        # ----------------------------------------------------
        # 7.3 保存 image-level 结果
        # ----------------------------------------------------

        records.append({
    # =====================================================
    # ID 信息：后面 join 回 ArcGIS 要用
    # =====================================================
            "point_id": safe_get(row, "point_id"),
            "microseg_id": safe_get(row, "microseg_id"),
            "segment_id": safe_get(row, "segment_id"),
            "ORIG_FID": safe_get(row, "ORIG_FID"),

    # =====================================================
    # 四方向信息
    # =====================================================
            "view": safe_get(row, "view"),
            "heading": safe_get(row, "heading"),

    # =====================================================
    # 空间坐标
    # =====================================================
            "lat": safe_get(row, "lat"),
            "lon": safe_get(row, "lon"),

    # =====================================================
    # 原始道路属性，保留方便检查
    # =====================================================
            "fclass": safe_get(row, "fclass"),
            "slope": safe_get(row, "slope"),

    # =====================================================
    # 图片路径
    # =====================================================
            "image_path": img_path,

    # =====================================================
    # Full-image ratios
    # 这些主要用于 visual enclosure
    # =====================================================
            "building_ratio": building_ratio,
            "wall_ratio": wall_ratio,
            "fence_ratio": fence_ratio,
            "sky_ratio": sky_ratio,
            "vegetation_ratio": vegetation_ratio,
            "terrain_ratio": terrain_ratio,

    # =====================================================
    # Lower-image ratios
    # 这些主要用于 pedestrian space / obstruction
    # =====================================================
            "road_ratio_lower": road_ratio,
            "sidewalk_ratio_lower": sidewalk_ratio,
            "road_sidewalk_ratio_lower": road_sidewalk_ratio,
            "person_ratio_lower": person_ratio,
            "vehicle_ratio_lower": vehicle_ratio,
            "traffic_object_ratio_lower": traffic_object_ratio,
            "fence_ratio_lower": fence_lower_ratio,

    # =====================================================
    # Morphological resistance indicators
    # 对应你的论文框架
    # =====================================================
            "street_narrowness": street_narrowness,
            "visual_enclosure": visual_enclosure,
            "pedestrian_space_constraint": pedestrian_space_constraint,

    # =====================================================
    # Obstruction-related resistance indicators
    # 对应你的论文框架
    # =====================================================
            "obstacle_ratio": obstacle_ratio,
            "vehicle_occupation": vehicle_occupation,
            "pedestrian_vehicle_conflict_exposure": pedestrian_vehicle_conflict_exposure,
        })
        
    except Exception as e:
        print("ERROR:", img_path, e)


# ============================================================
# 8. 保存 image-level 全部结果
# ============================================================

res_img = pd.DataFrame(records)

res_img.to_csv(OUT_IMAGE_ALL, index=False, encoding="utf-8-sig")

print("\nImage-level all results saved:")
print(OUT_IMAGE_ALL)
print("Image-level rows:", len(res_img))


# ============================================================
# 9. 图片内容质量筛选
# ============================================================
# 这里不是删除原始结果，而是打 flag。
#
# low_info_flag = True 表示这张图可能信息量较低：
# - 天空比例过高
# - 道路比例过高
# - 建筑、绿化、车辆、行人都很少
#
# 注意：
# 这只是技术筛选，不是论文最终结论。
# 你可以先用 all 版本，后面再决定是否用 filtered。
# ============================================================

res_img["low_info_flag"] = (
    # 天空太多，说明可能不是有效街道视角
    (res_img["sky_ratio"] > 0.70) |

    # 下半图几乎全是 road，说明图像信息可能过于单一
    (res_img["road_ratio_lower"] > 0.85) |

    # 建筑、绿化、车辆、行人都很少，说明信息量较低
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


# ============================================================
# 10. microseg-level 聚合
# ============================================================
# 因为你每个 microseg_id 有四张图：
# front / back / left / right
#
# 这里把四张图平均成一条 micro-segment 的 SVI 指标。
#
# 输出结果是一行一个 microseg_id。
# 之后可以在 ArcGIS 里用 microseg_id join 回道路小段。
# ============================================================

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
    把 image-level 的四方向图片结果聚合到 microseg-level。
    """

    microseg_df = (
        image_df
        .groupby(["point_id", "microseg_id"], as_index=False)[agg_cols]
        .mean()
    )

    # 统计每个 microseg 有几张有效图片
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


# ============================================================
# 11. 给 microseg-level 指标做 normalization
# ============================================================
# 这里只对 SVI-derived indicators 做 0-1 normalization。
#
# 注意：
# 这是为了后面可以构建 R_morph_svi 和 R_obstruction_svi。
# 最终 MDRI 还要等 topographic resistance 加入以后再计算。
# ============================================================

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
    对 resistance indicators 做 min-max normalization，
    并计算两个 SVI-derived dimension scores。
    """

    out = microseg_df.copy()

    for col in resistance_cols:
        out[col + "_n"] = minmax_normalize(out[col])

    # Morphological resistance score
    # 对应框架：
    # street narrowness
    # visual enclosure
    # pedestrian space constraint
    out["R_morph_svi"] = (
        out["street_narrowness_n"] +
        out["visual_enclosure_n"] +
        out["pedestrian_space_constraint_n"]
    ) / 3

    # Obstruction-related resistance score
    # 对应框架：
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


# ============================================================
# 12. 保存 microseg-level 结果
# ============================================================

res_microseg_all.to_csv(OUT_MICROSEG_ALL, index=False, encoding="utf-8-sig")
res_microseg_filtered.to_csv(OUT_MICROSEG_FILTERED, index=False, encoding="utf-8-sig")

print("\nMicroseg-level all results saved:")
print(OUT_MICROSEG_ALL)
print("Microseg-level all rows:", len(res_microseg_all))

print("\nMicroseg-level filtered results saved:")
print(OUT_MICROSEG_FILTERED)
print("Microseg-level filtered rows:", len(res_microseg_filtered))


# ============================================================
# 13. 输出统计摘要
# ============================================================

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