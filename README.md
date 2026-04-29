Project: Micro-scale Spatial Resistance via SVI

（基于街景图像的微观空间阻力分析）

📌 1. Project Overview 项目概述

EN
This project aims to collect Street View Imagery (SVI) from urban road networks and analyze micro-scale spatial conditions such as enclosure, narrowness, and obstacles. The data will be used to construct a Micro-Delivery Resistance Index (MDRI).

中
本项目通过采集街道网络上的街景图像（SVI），分析微观空间特征（如空间封闭性、道路狭窄程度、障碍物等），用于构建微观配送阻力指数（MDRI）。

📂 2. Data 数据说明
Input 输入数据
Road network (道路网络)
Sample points generated every 20m
Attributes:
lon, lat
base_bearing
Processed 数据
points_with_views.csv
每个点被展开为 4 个视角：
front
back
left
right
字段：
point_id
lon
lat
view
heading
⚙️ 3. Workflow 工作流程
Step 1: Sampling
Generate points along road network (20m interval)
Step 2: Direction Calculation
Calculate road bearing
Assign bearing to each point (Spatial Join)
Step 3: View Expansion
Each point expanded into 4 views:
front = bearing
back = bearing + 180
left = bearing - 90
right = bearing + 90
Step 4: SVI Collection
Use Google Street View Static API
Parameters:
location = lat, lon
heading
pitch = 0
fov = 90
🖼️ 4. Output 输出结果
Street View images (.jpg)
Naming format:
p{point_id}_{view}_h{heading}.jpg

Example:

p0_front_h257.jpg
🔧 5. Requirements 环境
Python 3.x
pandas
requests
ArcGIS Pro
🚀 6. How to Run 使用方法
Prepare CSV (points_with_views.csv)
Add your Google API key
Run the Python script to download images
