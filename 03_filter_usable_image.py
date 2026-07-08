import pandas as pd
from pathlib import Path

LOG_CSV = r"D:\JIA\Freshman\fsl-选题\2604-SpatialJustice\Data_0417\Data Seoul\SVI_seoul\svi_download_log.csv"

OUT_CSV = r"D:\JIA\Freshman\fsl-选题\2604-SpatialJustice\Data_0417\Data Seoul\SVI_seoul\svi_download_log_usable.csv"

df = pd.read_csv(LOG_CSV)

print("全部记录数：", len(df))
print("\n下载状态：")
print(df["download_status"].value_counts(dropna=False))

usable = df[df["download_status"].isin(["downloaded", "already_exists"])].copy()

# 检查图片路径是否存在
usable["image_exists"] = usable["image_path"].apply(
    lambda p: Path(str(p)).exists() if pd.notna(p) else False
)

print("\n可用记录数：", len(usable))
print("实际存在图片数：", usable["image_exists"].sum())

usable = usable[usable["image_exists"] == True].copy()

usable.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

print("\n保存完成：")
print(OUT_CSV)

print("\n前几行：")
print(usable[["point_id", "microseg_id", "view", "heading", "image_path", "metadata_status", "download_status"]].head())

point_count = usable.groupby("point_id")["image_path"].count().reset_index()
point_count.columns = ["point_id", "n_images"]

print("\n每个点可用图片数量分布：")
print(point_count["n_images"].value_counts().sort_index())

point_count.to_csv(
    r"D:\JIA\Freshman\fsl-选题\2604-SpatialJustice\Data_0417\Data Seoul\SVI_seoul\usable_images_per_point.csv",
    index=False,
    encoding="utf-8-sig"
)