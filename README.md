# Seoul Street View Image Download and SVI-Derived Resistance Indicator Extraction

## 1. Project Overview

This project builds a workflow for collecting Google Street View Images (SVI) in Seoul and extracting SVI-derived environmental resistance indicators for micro-scale walking environment analysis.

The workflow includes four main stages:

1. Generate four directional views for each street sampling point.
2. Download Google Street View Images using latitude, longitude, and heading.
3. Filter successfully downloaded and physically existing images.
4. Apply semantic segmentation to extract visual environmental indicators and aggregate them to the micro-segment level.

The final outputs can be joined back to road micro-segments in GIS software using `microseg_id`.

---

## 2. Workflow Summary

```text
current_points_with_views.csv
        ↓
Generate four directional views
        ↓
current_points_with_4views.csv
        ↓
Download Google Street View Images
        ↓
svi_download_log.csv
        ↓
Filter usable images
        ↓
svi_download_log_usable.csv
        ↓
Semantic segmentation and indicator calculation
        ↓
segmentation_image_level_all.csv
segmentation_image_level_filtered.csv
segmentation_microseg_level_all.csv
segmentation_microseg_level_filtered.csv
```

---

## 3. Input Data

### 3.1 Original Point File

Input file:

```text
current_points_with_views.csv
```

This file should contain one row for each street sampling point or micro-segment midpoint.

Required columns:

| Column         | Description                   |
| -------------- | ----------------------------- |
| `pointid`      | Original point ID             |
| `microseg_id`  | Road micro-segment ID         |
| `lon`          | Longitude                     |
| `lat`          | Latitude                      |
| `base_bearing` | Road direction / base bearing |

Optional but useful columns:

| Column       | Description                    |
| ------------ | ------------------------------ |
| `fclass`     | Road class                     |
| `segment_id` | Original segment ID            |
| `ORIG_FID`   | Original GIS feature ID        |
| `slope`      | Slope value, if already joined |

---

## 4. Script 1: Generate Four Directional Views

### Purpose

This script expands each original point into four directional street-view records:

* `front`
* `back`
* `left`
* `right`

Each direction receives a corresponding `heading` value.

### Input

```text
current_points_with_views.csv
```

### Output

```text
current_points_with_4views.csv
```

### Logic

For each point, the script uses `base_bearing` to generate four headings:

```python
front = base_bearing
back = base_bearing + 180
left = base_bearing + 270
right = base_bearing + 90
```

All heading values are normalized to the range 0–359 degrees.

### Example

If the original road bearing is:

```text
base_bearing = 35
```

The generated headings are:

| View  | Heading |
| ----- | ------- |
| front | 35      |
| back  | 215     |
| left  | 305     |
| right | 125     |

Each original point becomes four rows.

---

## 5. Script 2: Download Google Street View Images

### Purpose

This script reads `current_points_with_4views.csv` and downloads Google Street View Images for each point-view combination.

Each row in the CSV corresponds to one image.

### Input

```text
current_points_with_4views.csv
```

### Output

```text
SVI_seoul/*.jpg
SVI_seoul/svi_download_log.csv
```

### Required Environment Variable

The script requires a Google Maps API key stored in a `.env` file.

Example `.env` file:

```text
GOOGLE_MAPS_API_KEY=your_google_maps_api_key_here
```

The `.env` file should be placed in the same folder as the Python script.

### Main Parameters

| Parameter       |     Value | Description                         |
| --------------- | --------: | ----------------------------------- |
| `SIZE`          | `640x640` | Image size                          |
| `FOV`           |      `90` | Field of view                       |
| `PITCH`         |       `0` | Camera pitch                        |
| `RADIUS`        |      `10` | Search radius for panorama metadata |
| `SLEEP_SECONDS` |    `0.05` | Delay between requests              |
| `MAX_RETRIES`   |       `5` | Maximum retry count                 |
| `RETRY_SLEEP`   |       `5` | Waiting time between retries        |

### Download Logic

For each row:

1. Read `lat`, `lon`, and `heading`.
2. Check Google Street View metadata.
3. If metadata status is `OK`, download the image.
4. Save the image as `.jpg`.
5. Record download information in `svi_download_log.csv`.

### Important Output Fields

| Column            | Description                    |
| ----------------- | ------------------------------ |
| `point_id`        | Sampling point ID              |
| `microseg_id`     | Road micro-segment ID          |
| `view`            | Directional view name          |
| `heading`         | Camera heading                 |
| `image_path`      | Local path of downloaded image |
| `metadata_status` | Metadata API status            |
| `download_status` | Image download status          |
| `pano_id`         | Google panorama ID             |
| `pano_lat`        | Panorama latitude              |
| `pano_lng`        | Panorama longitude             |
| `date`            | Street View image date         |

### Important Note

The download log should preserve the original fields from `current_points_with_4views.csv`, especially:

```text
point_id
microseg_id
view
heading
image_id
```

These fields are needed in later steps for filtering, segmentation, and GIS joining.

A safer way to save each download record is:

```python
record = row.to_dict()

record.update({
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

records.append(record)
```

This prevents important columns such as `microseg_id` and `view` from being lost.

---

## 6. Script 3: Filter Usable Images

### Purpose

This script filters the original download log and keeps only images that are actually usable for semantic segmentation.

A usable image must satisfy two conditions:

1. `download_status` is either `downloaded` or `already_exists`.
2. The image file path actually exists on the local computer.

### Input

```text
SVI_seoul/svi_download_log.csv
```

### Output

```text
SVI_seoul/svi_download_log_usable.csv
SVI_seoul/usable_images_per_point.csv
```

### Filtering Logic

The script first checks the download status:

```python
usable = df[df["download_status"].isin(["downloaded", "already_exists"])]
```

Then it checks whether the image file really exists:

```python
usable["image_exists"] = usable["image_path"].apply(
    lambda p: Path(str(p)).exists() if pd.notna(p) else False
)
```

Only records with `image_exists == True` are saved.

### Output 1: `svi_download_log_usable.csv`

This file contains only valid image records.

It is the direct input for the semantic segmentation script.

### Output 2: `usable_images_per_point.csv`

This file summarizes how many usable images each point has.

Example:

| point_id | n_images |
| -------- | -------: |
| A001     |        4 |
| A002     |        3 |
| A003     |        2 |

Ideally, each point should have 4 usable images.

If a point has fewer than 4 images, it means that one or more directional views were unavailable, failed to download, or the local file no longer exists.

---

## 7. Script 4: Semantic Segmentation and SVI-Derived Indicator Extraction

### Purpose

This script applies semantic segmentation to the downloaded street-view images and calculates visual environmental indicators related to walking resistance.

It produces both image-level and microseg-level outputs.

### Input

```text
SVI_seoul/svi_download_log_usable.csv
```

### Output Folder

```text
SVI_seoul/segmentation_resistance/
```

### Output Files

```text
segmentation_image_level_all.csv
segmentation_image_level_filtered.csv
segmentation_microseg_level_all.csv
segmentation_microseg_level_filtered.csv
```

---

## 8. Semantic Segmentation Model

The script uses a SegFormer semantic segmentation model:

```python
MODEL_NAME = "nvidia/segformer-b0-finetuned-cityscapes-1024-1024"
```

The model predicts urban scene classes such as:

* road
* sidewalk
* building
* wall
* fence
* sky
* vegetation
* terrain
* person
* vehicle
* traffic object

The predicted segmentation map is then used to calculate pixel ratios.

---

## 9. Pixel Ratio Calculation

Two types of pixel ratios are calculated:

### 9.1 Full-Image Ratios

Full-image ratios are calculated using the entire image.

They are mainly used for visual enclosure indicators.

Examples:

| Ratio              | Description                     |
| ------------------ | ------------------------------- |
| `building_ratio`   | Proportion of building pixels   |
| `wall_ratio`       | Proportion of wall pixels       |
| `fence_ratio`      | Proportion of fence pixels      |
| `sky_ratio`        | Proportion of sky pixels        |
| `vegetation_ratio` | Proportion of vegetation pixels |
| `terrain_ratio`    | Proportion of terrain pixels    |

### 9.2 Lower-Image Ratios

Lower-image ratios are calculated only from the lower part of the image.

The script uses the lower 55% of the image:

```python
y_start_ratio = 0.45
```

This is because sidewalks, roads, vehicles, pedestrians, and obstacles are usually located in the lower visual field.

Examples:

| Ratio                        | Description                                   |
| ---------------------------- | --------------------------------------------- |
| `road_ratio_lower`           | Road pixel ratio in the lower image           |
| `sidewalk_ratio_lower`       | Sidewalk pixel ratio in the lower image       |
| `vehicle_ratio_lower`        | Vehicle pixel ratio in the lower image        |
| `person_ratio_lower`         | Person pixel ratio in the lower image         |
| `traffic_object_ratio_lower` | Traffic object pixel ratio in the lower image |
| `fence_ratio_lower`          | Fence pixel ratio in the lower image          |

---

## 10. SVI-Derived Resistance Indicators

The script calculates six SVI-derived resistance indicators.

### 10.1 Morphological Resistance Indicators

#### 1. Street Narrowness

Street narrowness is defined as the lack of visible road and sidewalk space in the lower image.

```text
street_narrowness = 1 - (road_ratio_lower + sidewalk_ratio_lower)
```

Higher values indicate less visible passage space.

#### 2. Visual Enclosure

Visual enclosure is calculated using vertical surfaces and sky ratio.

```text
vertical_surface_ratio = building_ratio + wall_ratio + fence_ratio

visual_enclosure =
vertical_surface_ratio / (vertical_surface_ratio + sky_ratio + 1e-6)
```

Higher values indicate a stronger sense of enclosure.

#### 3. Pedestrian Space Constraint

This indicator estimates how constrained the visible pedestrian space is.

Because sidewalks are not always clearly separated in some Korean urban contexts, the script uses sidewalk, terrain, and part of shared road space:

```text
effective_pedestrian_space =
sidewalk_ratio_lower
+ 0.7 × terrain_ratio_lower
+ 0.5 × road_ratio_lower × (1 - vehicle_ratio_lower)

pedestrian_space_constraint =
1 - effective_pedestrian_space
```

Higher values indicate more constrained pedestrian space.

---

### 10.2 Obstruction-Related Resistance Indicators

#### 4. Obstacle Ratio

Obstacle ratio includes pedestrians, fences, and traffic objects in the lower image.

```text
obstacle_ratio =
person_ratio_lower
+ fence_ratio_lower
+ traffic_object_ratio_lower
```

Vehicles are excluded here because they are measured separately.

#### 5. Vehicle Occupation

Vehicle occupation is the lower-image vehicle pixel ratio.

```text
vehicle_occupation = vehicle_ratio_lower
```

Higher values indicate more visible vehicle occupation.

#### 6. Pedestrian-Vehicle Conflict Exposure

This indicator combines vehicle occupation and pedestrian space constraint.

```text
pedestrian_vehicle_conflict_exposure =
vehicle_occupation × pedestrian_space_constraint
```

Higher values indicate stronger potential pedestrian-vehicle conflict exposure.

---

## 11. Image-Level Outputs

The image-level outputs contain one row per image.

### Output Files

```text
segmentation_image_level_all.csv
segmentation_image_level_filtered.csv
```

### Main Columns

| Column                                 | Description                                      |
| -------------------------------------- | ------------------------------------------------ |
| `point_id`                             | Sampling point ID                                |
| `microseg_id`                          | Road micro-segment ID                            |
| `view`                                 | Directional view                                 |
| `heading`                              | Camera heading                                   |
| `lat`                                  | Latitude                                         |
| `lon`                                  | Longitude                                        |
| `image_path`                           | Image file path                                  |
| `building_ratio`                       | Full-image building ratio                        |
| `sky_ratio`                            | Full-image sky ratio                             |
| `road_ratio_lower`                     | Lower-image road ratio                           |
| `sidewalk_ratio_lower`                 | Lower-image sidewalk ratio                       |
| `vehicle_ratio_lower`                  | Lower-image vehicle ratio                        |
| `street_narrowness`                    | SVI-derived narrowness indicator                 |
| `visual_enclosure`                     | SVI-derived enclosure indicator                  |
| `pedestrian_space_constraint`          | SVI-derived pedestrian-space constraint          |
| `obstacle_ratio`                       | SVI-derived obstacle indicator                   |
| `vehicle_occupation`                   | SVI-derived vehicle occupation                   |
| `pedestrian_vehicle_conflict_exposure` | SVI-derived pedestrian-vehicle conflict exposure |

---

## 12. Low-Information Image Filtering

The segmentation script does not delete low-information images directly. Instead, it creates a flag:

```text
low_info_flag
```

An image is marked as low-information if it satisfies one of the following conditions:

1. Sky ratio is too high.
2. Lower-image road ratio is too high.
3. Building, vegetation, vehicle, and person ratios are all very low.

The filtered image-level result is saved as:

```text
segmentation_image_level_filtered.csv
```

The original full result is still saved as:

```text
segmentation_image_level_all.csv
```

---

## 13. Microseg-Level Aggregation

Because each point or micro-segment may have up to four directional images, the script aggregates image-level indicators to the micro-segment level.

The aggregation is based on the mean value of available directional images.

Grouping fields:

```text
point_id
microseg_id
```

For each micro-segment, the script also records:

```text
n_images
```

This indicates how many usable images were used for the aggregation.

### Output Files

```text
segmentation_microseg_level_all.csv
segmentation_microseg_level_filtered.csv
```

These files can be joined back to road micro-segments in GIS using `microseg_id`.

---

## 14. Normalized SVI Resistance Scores

The script applies min-max normalization to the six resistance indicators:

```text
street_narrowness
visual_enclosure
pedestrian_space_constraint
obstacle_ratio
vehicle_occupation
pedestrian_vehicle_conflict_exposure
```

Then it calculates two composite SVI-derived scores.

### 14.1 Morphological Resistance Score

```text
R_morph_svi =
mean(
    street_narrowness_n,
    visual_enclosure_n,
    pedestrian_space_constraint_n
)
```

### 14.2 Obstruction-Related Resistance Score

```text
R_obstruction_svi =
mean(
    obstacle_ratio_n,
    vehicle_occupation_n,
    pedestrian_vehicle_conflict_exposure_n
)
```

These two scores represent the SVI-derived components of micro-scale walking resistance.

---

## 15. Topographic Resistance

This workflow does not calculate topographic resistance.

Topographic indicators such as:

* slope
* elevation change
* stair exposure

should be calculated separately in GIS and joined to the microseg-level output later.

The final walking resistance index can be calculated after combining:

```text
SVI-derived morphological resistance
SVI-derived obstruction-related resistance
Topographic resistance
```

---

## 16. Recommended Running Order

Run the scripts in the following order:

### Step 1: Generate four directional views

```bash
python 01_generate_4views.py
```

Output:

```text
current_points_with_4views.csv
```

### Step 2: Download Google Street View Images

```bash
python 02_download_svi.py
```

Output:

```text
SVI_seoul/svi_download_log.csv
SVI_seoul/*.jpg
```

### Step 3: Filter usable images

```bash
python 03_filter_usable_images.py
```

Output:

```text
SVI_seoul/svi_download_log_usable.csv
SVI_seoul/usable_images_per_point.csv
```

### Step 4: Run semantic segmentation

```bash
python 04_segmentation_resistance.py
```

Output:

```text
SVI_seoul/segmentation_resistance/segmentation_image_level_all.csv
SVI_seoul/segmentation_resistance/segmentation_image_level_filtered.csv
SVI_seoul/segmentation_resistance/segmentation_microseg_level_all.csv
SVI_seoul/segmentation_resistance/segmentation_microseg_level_filtered.csv
```

---

## 17. Python Requirements

The scripts use the following Python packages:

```text
pandas
numpy
requests
tqdm
python-dotenv
Pillow
torch
transformers
pathlib
```

Install the main packages using:

```bash
pip install pandas numpy requests tqdm python-dotenv pillow torch transformers
```

If using GPU acceleration, install the correct PyTorch version for your CUDA environment.

---

## 18. Notes and Potential Issues

### 18.1 Google API Key

Make sure the `.env` file exists and contains:

```text
GOOGLE_MAPS_API_KEY=your_google_maps_api_key_here
```

If the API key is not correctly loaded, the download script will stop.

### 18.2 Google Street View Availability

Some points may not have available Street View imagery.

These records may appear as:

```text
skipped_no_streetview
ZERO_RESULTS
```

They will be excluded from the usable image list.

### 18.3 Missing Images

Even if an image was previously downloaded, the file may have been moved or deleted.

The usable image filtering script checks whether each image path actually exists.

### 18.4 Missing `microseg_id` or `view`

The segmentation script requires `microseg_id`.

The download log should preserve the fields from the four-view CSV.

If `svi_download_log.csv` does not contain `microseg_id` or `view`, update the download script so that it saves the original row information using:

```python
record = row.to_dict()
```

before appending metadata and download status.

### 18.5 Fewer Than Four Images Per Point

Some points may have fewer than four usable images.

Check:

```text
usable_images_per_point.csv
```

A point with fewer than four images can still be used, but its microseg-level score will be based on fewer directional views.

### 18.6 Low-Information Images

The filtered segmentation outputs remove images with limited useful visual information.

However, both all-image and filtered-image outputs are saved.

Recommended practice:

* Use `segmentation_microseg_level_all.csv` for sensitivity checking.
* Use `segmentation_microseg_level_filtered.csv` if low-information images strongly affect results.

---

## 19. Final Outputs for GIS Analysis

The most important output files are:

```text
segmentation_microseg_level_all.csv
segmentation_microseg_level_filtered.csv
```

These files contain one row per `microseg_id` and can be joined back to the road network in ArcGIS or QGIS.

Recommended join key:

```text
microseg_id
```

Key output indicators:

```text
R_morph_svi
R_obstruction_svi
n_images
```

These can be combined with topographic indicators to construct the final micro-scale walking resistance index.
