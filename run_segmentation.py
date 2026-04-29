import torch
import torchvision.transforms as T
from PIL import Image
import pandas as pd
from tqdm import tqdm
import os

# ====== 路径 ======
CSV_PATH = r"D:\JIA\Freshman\fsl-选题\2604-Spatial Justice\Data_0417\Data Singapore\SVI_Geylang\svi_usable_images.csv"
OUT_CSV = r"D:\JIA\Freshman\fsl-选题\2604-Spatial Justice\Data_0417\Data Singapore\SVI_Geylang\segmentation_results.csv"

# ====== 设备 ======
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ====== 模型 ======
model = torch.hub.load('pytorch/vision:v0.10.0', 'deeplabv3_resnet101', pretrained=True)
model.to(device)
model.eval()

# ====== transform ======
transform = T.Compose([
    T.Resize(520),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]),
])

# ====== Cityscapes 类别 ======
CLASSES = {
    0: "road", 1: "sidewalk", 2: "building", 3: "wall", 4: "fence",
    5: "pole", 6: "traffic_light", 7: "traffic_sign",
    8: "vegetation", 9: "terrain", 10: "sky",
    11: "person", 12: "rider", 13: "car", 14: "truck",
    15: "bus", 16: "train", 17: "motorcycle", 18: "bicycle"
}

# ====== 读数据 ======
df = pd.read_csv(CSV_PATH)

# 👉 先测试 100 张（非常重要）
df = df.sample(n=100, random_state=42).reset_index(drop=True)

results = []

# ====== 主循环 ======
for _, row in tqdm(df.iterrows(), total=len(df)):
    img_path = row["image_path"]

    try:
        img = Image.open(img_path).convert("RGB")
        inp = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            out = model(inp)["out"][0]
            pred = out.argmax(0).cpu().numpy()

        total = pred.size

        ratios = {}
        for k, name in CLASSES.items():
            ratios[name] = (pred == k).sum() / total

        results.append({
            "image_path": img_path,
            "point_id": row["point_id"],
            "heading": row["heading"],
            **ratios
        })

    except Exception as e:
        print("ERROR:", img_path, e)

# ====== 保存 ======
res_df = pd.DataFrame(results)
res_df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

print("完成！结果保存到：", OUT_CSV)