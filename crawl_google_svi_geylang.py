import os
import time
from pathlib import Path
import pandas as pd
import requests
from tqdm import tqdm
from dotenv import load_dotenv

MAX_RETRIES = 5
RETRY_SLEEP = 5

# 找到当前 py 文件所在的文件夹
BASE_DIR = Path(__file__).resolve().parent
env_path = BASE_DIR / ".env"

print("当前 py 文件夹：", BASE_DIR)
print("正在读取 env 文件：", env_path)
print("env 文件是否存在：", env_path.exists())

load_dotenv(env_path)

API_KEY = os.getenv("GOOGLE_MAPS_API_KEY")

print("API_KEY 是否读取到：", API_KEY is not None)

if API_KEY is None:
    raise ValueError("没有找到 GOOGLE_MAPS_API_KEY。请检查你的 .env 文件。")

# CSV 路径
INPUT_CSV = r"D:\JIA\Freshman\fsl-选题\2604-Spatial Justice\Data_0417\Data Singapore\geylang_points_with_views.csv"

# 输出图片文件夹
OUTPUT_DIR = r"D:\JIA\Freshman\fsl-选题\2604-Spatial Justice\Data_0417\Data Singapore\SVI_Geylang"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# 图片参数
SIZE = "640x640"
FOV = 90
PITCH = 0
RADIUS = 10

# 每次请求之间停一下，别太猛
SLEEP_SECONDS = 0.05

# 2. 工具函数

def safe_filename(text):
    """防止文件名里出现奇怪字符"""
    return str(text).replace("/", "_").replace("\\", "_").replace(" ", "_")


def get_headings(base_bearing):
    """
    根据道路 bearing 生成四个方向。
    例如 base=35，则输出 35, 125, 215, 305
    """
    return [
        base_bearing % 360,
        (base_bearing + 90) % 360,
        (base_bearing + 180) % 360,
        (base_bearing + 270) % 360,
    ]


def check_metadata(lat, lon):
    metadata_url = "https://maps.googleapis.com/maps/api/streetview/metadata"

    params = {
        "location": f"{lat},{lon}",
        "radius": RADIUS,
        "key": API_KEY,
    }

    for attempt in range(MAX_RETRIES):
        try:
            response = requests.get(metadata_url, params=params, timeout=30)
            return response.json()

        except requests.exceptions.RequestException as e:
            print(f"[metadata retry {attempt+1}/{MAX_RETRIES}] lat={lat}, lon={lon}, error={e}")
            time.sleep(RETRY_SLEEP)

    return {
        "status": "REQUEST_FAILED",
        "error": "metadata_timeout_or_network_error"
    }

def download_image(lat, lon, heading, out_path):
    image_url = "https://maps.googleapis.com/maps/api/streetview"

    params = {
        "size": SIZE,
        "location": f"{lat},{lon}",
        "heading": heading,
        "fov": FOV,
        "pitch": PITCH,
        "radius": RADIUS,
        "return_error_code": "true",
        "source": "outdoor",
        "key": API_KEY,
    }

    for attempt in range(MAX_RETRIES):
        try:
            response = requests.get(image_url, params=params, timeout=40)

            if response.status_code == 200:
                with open(out_path, "wb") as f:
                    f.write(response.content)
                return "downloaded"
            else:
                return f"failed_http_{response.status_code}"

        except requests.exceptions.RequestException as e:
            print(f"[image retry {attempt+1}/{MAX_RETRIES}] heading={heading}, error={e}")
            time.sleep(RETRY_SLEEP)

    return "failed_request_timeout_or_network_error"


# 3. 主程序

df = pd.read_csv(INPUT_CSV)


# 先测试 500 个独立点位
test_point_ids = df["point_id"].drop_duplicates().head(500)
df = df[df["point_id"].isin(test_point_ids)].reset_index(drop=True)

print("测试点位数量：", df["point_id"].nunique())
print("测试图片数量：", len(df))

# 自动检查列名
required_cols = ["lon", "lat", "heading"]
for col in required_cols:
    if col not in df.columns:
        raise ValueError(f"你的 CSV 缺少这一列：{col}")

# 如果没有 point_id，就用行号
if "point_id" not in df.columns:
    df["point_id"] = df.index.astype(str)

log_path = os.path.join(OUTPUT_DIR, "svi_download_log.csv")
records = []

for idx, row in tqdm(df.iterrows(), total=len(df)):
    point_id = row["point_id"]
    lon = row["lon"]
    lat = row["lat"]
    heading_int = int(round(float(row["heading"])))

    # 为了避免 point_id 重复导致图片被覆盖，文件名里加 idx
    unique_id = f"{idx}_{safe_filename(point_id)}"

    # 先检查 metadata
    meta = check_metadata(lat, lon)
    meta_status = meta.get("status", "UNKNOWN")

    if meta_status != "OK":
        records.append({
            "idx": idx,
            "point_id": point_id,
            "lat": lat,
            "lon": lon,
            "heading": heading_int,
            "image_path": None,
            "metadata_status": meta_status,
            "download_status": "skipped_no_streetview",
            "pano_id": None,
            "pano_lat": None,
            "pano_lng": None,
            "date": None,
        })
        continue

    pano_id = meta.get("pano_id")
    pano_lat = meta.get("location", {}).get("lat")
    pano_lng = meta.get("location", {}).get("lng")
    pano_date = meta.get("date")

    img_name = f"{unique_id}_h{heading_int}.jpg"
    img_path = os.path.join(OUTPUT_DIR, img_name)

    # 如果已经下载过，就跳过
    if os.path.exists(img_path):
        download_status = "already_exists"
    else:
        download_status = download_image(lat, lon, heading_int, img_path)
        time.sleep(SLEEP_SECONDS)

    records.append({
        "idx": idx,
        "point_id": point_id,
        "lat": lat,
        "lon": lon,
        "heading": heading_int,
        "image_path": img_path,
        "metadata_status": meta_status,
        "download_status": download_status,
        "pano_id": pano_id,
        "pano_lat": pano_lat,
        "pano_lng": pano_lng,
        "date": pano_date,
    })

# 保存下载记录
log_df = pd.DataFrame(records)
log_df.to_csv(log_path, index=False, encoding="utf-8-sig")

print("完成！")
print(f"图片保存在：{OUTPUT_DIR}")
print(f"下载记录保存在：{log_path}")