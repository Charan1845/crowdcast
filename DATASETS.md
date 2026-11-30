# Datasets

Research notes on the datasets Crowdcast plans to use: where to get them, what's inside, how they're labeled, and what we're allowed to do with them.

> Checked on 2026-10-05. Anything marked **(to verify)** could not be confirmed from an official source yet. Check it before relying on it.

**Important:** Datasets are never committed to this repo (they're large and have their own licenses). They go in a local `data/` folder, which is git-ignored.

---

## Summary

| Dataset | Used for | Size | Labels | License / terms |
|---|---|---|---|---|
| ShanghaiTech Part A/B | Counting (main benchmark) | 1,198 images | Head points (`.mat`) | BSD-2-Clause (repo license) |
| JHU-Crowd++ | Counting (dense, varied conditions) | 4,372 images, ~2.9 GB | Head points, approx. boxes, blur, occlusion | CC BY 4.0, academic / non-commercial, cite paper |
| UCF-QNRF | Counting (very dense) | 1,535 images, ~4.3 GB | Head points | **(to verify)**, research use, cite paper |
| Mall | Counting on video frames | 2,000 frames, 640×480 | Head points | Research only, non-commercial, cite paper |
| Melbourne Pedestrian Counting System | Forecasting (researched, not used) | Hourly counts, May 2009–Oct 2022 + Nov 2024–present (gap between) | Count per sensor per hour | CC BY 4.0 (verified 2026-11-07) |

---

## Counting datasets

### ShanghaiTech (Part A and Part B)
- **What:** The standard crowd-counting benchmark, from the CVPR 2016 MCNN paper (Zhang et al.).
- **Part A:** 482 images collected from the internet, **dense** crowds. 300 train / 182 test.
- **Part B:** 716 photos of busy Shanghai streets, **sparse** crowds. 400 train / 316 test.
- **Labels:** A `.mat` file per image (e.g. `GT_IMG_1.mat`) holding the (x, y) position of each person's head.
- **Get it:** Official repo [desenzhou/ShanghaiTechDataset](https://github.com/desenzhou/ShanghaiTechDataset) (Dropbox / Baidu links), or a [Kaggle mirror](https://www.kaggle.com/datasets/tthien/shanghaitech).
- **License:** The official repo carries a BSD-2-Clause license.
- **Known issue:** Users have reported some [ground-truth inconsistencies in Part B](https://github.com/desenzhou/ShanghaiTechDataset/issues/2). We also found, while batch-processing Part A in an earlier version of the pipeline, that 24/482 images (~5%) have 1-2 annotated head points landing just outside the image's pixel bounds — those points are dropped from the density map, so `stated_count` is used as the training label rather than the density map's own sum wherever the two differ.
- **Plan:** Our **first dataset**. It's small and well documented, and almost every paper reports results on it, so our MAE is directly comparable.

### JHU-Crowd++
- **What:** A large dataset with varied scenes, weather (rain, fog, snow) and lighting.
- **Size:** 4,372 images, ~1.51 million head annotations; download `jhu_crowd_v2.0.zip` is ~2.87 GB.
- **Labels:** Head points, plus approximate bounding boxes, blur level and occlusion type.
- **Get it:** [crowd-counting.com](http://www.crowd-counting.com) · paper: [arXiv 2004.03597](https://arxiv.org/abs/2004.03597)
- **License:** CC BY 4.0 for academic, non-commercial use; cite the JHU-Crowd++ papers.
- **Plan:** Optional, for testing robustness in harder conditions, after ShanghaiTech works.

### UCF-QNRF
- **What:** Very dense, high-resolution crowd images (from web search, Flickr and Hajj footage).
- **Size:** 1,535 images (1,201 train / 334 test), ~1.25 million annotations, ~4.33 GB, average ~2013×2902 px.
- **Labels:** Head points.
- **Get it:** [UCF CRCV page](https://www.crcv.ucf.edu/data/ucf-qnrf/) · paper: [arXiv 1808.01050](https://arxiv.org/pdf/1808.01050)
- **License:** **(to verify)** The official page couldn't be loaded during research. Treat it as research-only and cite the paper.
- **Plan:** Optional stretch goal. The images are very large and need more GPU memory.

### Mall
- **What:** 2,000 frames from a fixed public webcam in a shopping mall. It's the closest thing to real video in our list.
- **Size:** 2,000 frames, 640×480, over 60,000 labeled pedestrians. Commonly split as 800 train / 1,200 test.
- **Labels:** Head positions in every frame, plus a perspective map (how much people shrink with distance).
- **Get it:** [Official page](https://personal.ie.cuhk.edu.hk/~ccloy/downloads_mall_dataset.html) (Chen Change Loy, CUHK).
- **License:** Research purposes only, no commercial use; cite the relevant papers.
- **Plan:** Use it to test how the counting model behaves on consecutive video frames.

---

## Small-group test set

### COCO val2017 (subset)
- **What:** Everyday photos with every person outlined, from the [COCO](https://cocodataset.org) 2017 validation set. Used only to **test** counting on small groups, never to train CSRNet. The EfficientDet detector was pretrained on COCO's *train* set, which doesn't overlap with val.
- **Larger groups:** see the Open Images section below, since COCO has no photo with more than 13 labelled people.
- **Subset used** (`data/coco/small_groups.csv`, not committed): 225 photos, 75 each with 1–5, 6–10 and 11–13 (the bin is labelled "11-20", but no photo passing the filters has more than 13) people. Kept only photos where no region is marked "crowd" and **every** person is at least 3% of the photo's height, so the true count is unambiguous. COCO has almost no fully labelled photos with 21+ people. Each group is split 25 validation (for tuning) and 50 test (final check only).
- **Get it:** `annotations_trainval2017.zip` (253 MB, only `instances_val2017.json` used) plus the 225 images from `images.cocodataset.org/val2017/`.
- **License:** annotations CC BY 4.0. Images are from Flickr under their own licenses, so they're used locally for evaluation and not redistributed.

## Forecasting dataset (planned earlier, not used)

### Melbourne Pedestrian Counting System
- **What:** Automated sensors across Melbourne's CBD counting people walking past, every hour.
- **Comes in two parts, with a gap** (checked 2026-11-07):
  - **Historical archive:** a zip attached to the dataset page (`Pedestrian_Counting_System_Monthly_counts_per_hour_may_2009_to_14_dec_2022.csv`). 4,562,230 rows, 82 sensors. Despite the filename, the data actually ends **2022-10-31**. Columns: `Date_Time, Year, Month, Mdate, Day, Time, Sensor_ID, Sensor_Name, Hourly_Counts`.
  - **Live dataset (API/CSV export):** a **rolling 2-year window only** (2024-11-07 to 2026-11-06 when downloaded), 1,629,587 rows, 102 sensors. Columns: `location_id, sensing_date, hourday, direction_1, direction_2, pedestriancount, sensor_name, location`.
  - **Gap:** Nov 2022 – Nov 2024 is no longer downloadable from either source. Older live data rolls off as new data comes in, so re-downloading later shifts the window.
- **Schemas differ:** column names differ between the two parts, and whether `Sensor_ID` (archive) and `location_id` (live) refer to the same physical sensors still needs checking before joining them.
- **Sensor locations:** separate dataset, `pedestrian-counting-system-sensor-locations`.
- **Get it:** [City of Melbourne Open Data Portal](https://data.melbourne.vic.gov.au/explore/dataset/pedestrian-counting-system-monthly-counts-per-hour/information/) (archive is under the dataset's attachments) · sensor locations: [map](https://data.melbourne.vic.gov.au/explore/dataset/pedestrian-counting-system-sensor-locations/map/)
- **License:** CC BY 4.0 (verified via the portal API, 2026-11-07). Attribute the City of Melbourne.
- **Why it fits:** 13+ years of real hourly data show daily, weekly and yearly patterns, plus holidays and events. Any holiday or event claims will be made only if the data supports them.
- **Notes:** Some sensors were removed or moved over the years, so we'll need to pick sensors with long, continuous history. Melbourne had extended COVID lockdowns in 2020–2021, which will show up as a major disruption in the archive. Train/test splits need to account for that rather than ignore it.

---

## Order of use

1. **ShanghaiTech:** learn the data format, density maps and the first counting model
2. **Melbourne:** researched for forecasting, not used (see DECISIONS #8 and #9)
3. **Mall:** test counting on video frames
4. **JHU-Crowd++ / UCF-QNRF:** optional, if time allows

## Open Images (validation set, larger-group subset)

- **Used for:** tuning and testing counts of 14–38 people ([notebook 07](notebooks/07_large_groups.ipynb)).
- **Source:** [Open Images](https://storage.googleapis.com/openimages/web/download_v7.html) validation boxes (Person, Man, Woman, Boy, Girl).
- **Subset used** (`data/openimages/large_groups.csv`, not committed): 52 photos with 14–38 people, 26 tuning and 26 test. Photos with a "group of people" box or a depiction of a person are excluded, and overlapping boxes for the same person are merged.
- **License:** annotations CC BY 4.0. Images are listed as CC BY 2.0, so they're used locally for evaluation and not redistributed.

## Fresh split: router training and a locked test (2026-11-30)

- **Why:** the earlier test photos were looked at several times while fixing the app, so they can't fairly prove new improvements.
- **What** (`data/fresh/fresh_split.csv`, not committed; built by [notebook 10](notebooks/10_fresh_test_set.ipynb)):
  - **COCO 2017 validation**, photos not used before, same rules as the earlier subset: 103 locked test (50 with 1–5 people, 50 with 6–10, 3 with 11) and 282 for router training.
  - **Open Images test split**, same rules as the earlier larger-group subset: 98 locked test and 97 for router training, 14–88 people.
- **Locked:** the locked test photos are not looked at until the final check. Fingerprint of the list (SHA-256): `a019b7f3470f540c60dfc2f8cdb77f0638816a635cf7415a6d9b001f7673db3e`.
- **ShanghaiTech** has no unused photos, so its test scores are reported separately and marked as reused.
- **License:** same as the sources above (annotations CC BY 4.0; images used locally, not redistributed).
