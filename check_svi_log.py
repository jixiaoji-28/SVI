import pandas as pd
import math

log_path = r"D:\JIA\Freshman\fsl-选题\2604-Spatial Justice\Data_0417\Data Singapore\SVI_Geylang\svi_download_log.csv"

df = pd.read_csv(log_path)

print("总记录数：", len(df))

print("\nmetadata 状态：")
print(df["metadata_status"].value_counts(dropna=False))

print("\ndownload 状态：")
print(df["download_status"].value_counts(dropna=False))

print("\n独立 point_id 数量：")
print(df["point_id"].nunique())

print("\nheading 数量：")
print(df["heading"].describe())

def haversine(lat1, lon1, lat2, lon2):
    R = 6371000
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))

mask = df["pano_lat"].notna() & df["pano_lng"].notna()

df["point_to_pano_m"] = None

df.loc[mask, "point_to_pano_m"] = df.loc[mask].apply(
    lambda row: haversine(row["lat"], row["lon"], row["pano_lat"], row["pano_lng"]),
    axis=1
)

df["point_to_pano_m"] = pd.to_numeric(df["point_to_pano_m"], errors="coerce")
print(df["point_to_pano_m"].describe())

print("\npoint_to_pano_m 距离统计：")
print(df["point_to_pano_m"].describe())

print("\n超过 10m 的比例：")
print((df["point_to_pano_m"] > 10).mean())

print("\n超过 15m 的比例：")
print((df["point_to_pano_m"] > 15).mean())

print("\n超过 20m 的比例：")
print((df["point_to_pano_m"] > 20).mean())

out_path = log_path.replace(".csv", "_with_distance.csv")
df.to_csv(out_path, index=False, encoding="utf-8-sig")

print("\n保存完成：", out_path)