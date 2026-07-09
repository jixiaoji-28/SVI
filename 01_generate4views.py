import pandas as pd

# 1. Path settings
INPUT_CSV = r"D:\JIA\Freshman\fsl-选题\2604-SpatialJustice\Data_0417\Data Seoul\current_points_with_views.csv"

OUT_CSV = r"D:\JIA\Freshman\fsl-选题\2604-SpatialJustice\Data_0417\Data Seoul\current_points_with_4views.csv"

# 2. Read the original point data
df = pd.read_csv(INPUT_CSV)

required_cols = ["pointid", "microseg_id", "lon", "lat", "base_bearing"]

for col in required_cols:
    if col not in df.columns:
        raise ValueError(f"缺少必要列：{col}")

# Create a unified point_id field for later scripts
df["point_id"] = df["pointid"]

print("原始点位数：", len(df))
print("独立 point_id 数：", df["point_id"].nunique())
print("独立 microseg_id 数：", df["microseg_id"].nunique())

# Check whether point_id is duplicated
duplicated_points = df["point_id"].duplicated().sum()

if duplicated_points > 0:
    print("\n警告：point_id 存在重复：", duplicated_points)
    print("如果每个 microseg midpoint 只有一行，这里一般不应该重复。")
else:
    print("\npoint_id 检查通过。")

# 3. 展Expand each point into four directional view
rows = []

for _, row in df.iterrows():
    base = float(row["base_bearing"])

    view_headings = {
        "front": base % 360,
        "back": (base + 180) % 360,
        "left": (base + 270) % 360,
        "right": (base + 90) % 360,
    }

    for view_name, heading in view_headings.items():
        new_row = row.to_dict()
        new_row["view"] = view_name
        new_row["heading"] = int(round(float(heading))) % 360

        # Create a unique image_id to avoid overwriting images from the same point
        new_row["image_id"] = f"{row['point_id']}_{view_name}"

        rows.append(new_row)

df_views = pd.DataFrame(rows)

print("\n展开后 view 行数：", len(df_views))
print("独立 point_id 数：", df_views["point_id"].nunique())
print("每个点平均 view 数：", len(df_views) / df_views["point_id"].nunique())

print("\nview 分布：")
print(df_views["view"].value_counts())

print("\nfclass 分布：")
if "fclass" in df_views.columns:
    print(df_views["fclass"].value_counts(dropna=False))

print("\n输出字段：")
print(df_views.columns.tolist())

# 4. save
df_views.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

print("\n保存完成：")
print(OUT_CSV)