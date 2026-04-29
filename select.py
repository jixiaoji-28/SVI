import pandas as pd

log_path = r"D:\JIA\Freshman\fsl-选题\2604-Spatial Justice\Data_0417\Data Singapore\SVI_Geylang\svi_download_log_with_distance.csv"
out_path = r"D:\JIA\Freshman\fsl-选题\2604-Spatial Justice\Data_0417\Data Singapore\SVI_Geylang\svi_usable_images.csv"

df = pd.read_csv(log_path)

usable = df[
    (df["metadata_status"] == "OK") &
    (df["download_status"].isin(["downloaded", "already_exists"])) &
    (df["point_to_pano_m"] <= 10)   # 你这批可以用更严格：<=10m
].copy()

print("可用图片数：", len(usable))
print("可用 point_id：", usable["point_id"].nunique())

usable.to_csv(out_path, index=False, encoding="utf-8-sig")