# Data

Datasets are downloaded locally and are not part of this repository (`data/` is git-ignored).

| Dataset | Used by | Get it | Layout expected by JADE |
|:--|:--|:--|:--|
| **KITTI 2D object detection** (Ultralytics YOLO-format export, 390 MB) | measurement campaigns (`jade bench`, `jade quantize`) | `curl -L -o data/kitti.zip https://github.com/ultralytics/assets/releases/download/v0.0.0/kitti.zip && unzip -q data/kitti.zip -d data/kitti` | `data/kitti/images/{train,val}/*.png`, `data/kitti/labels/{train,val}/*.txt` |
| **JAAD annotations** (300 MB) | application layer (`jade replay`) | `git clone --depth 1 https://github.com/ykotseruba/JAAD.git data/JAAD && jade prepare-jaad` | `data/JAAD/annotations/*.xml` → `data/jaad_tracks/` |

Locations can be changed with the environment variables `JADE_DATA`, `JADE_KITTI`, `JADE_JAAD`, `JADE_TRACKS` and `JADE_MODELS`, or with the corresponding command-line options.

**Terms.** KITTI is published by its authors under CC BY-NC-SA 3.0; the JAAD annotations are released by their authors under the MIT license. The JAAD video clips are not needed.
