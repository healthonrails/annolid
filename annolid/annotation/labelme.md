# Annotate Images and Videos

> **Updated Annolid Guide:** Annolid now includes a built-in LabelMe-compatible GUI with direct video labeling, AI-Polygons, keypoints, zones, and built-in COCO/YOLO export—you do **not** need to install standalone `labelme`. See the full [Annolid Labeling Guide](../../docs/labeling_guide.md) for current workflows, shape choices, worked examples, and pre-export checklists. This file is kept as a quick reference for LabelMe JSON conventions and legacy standalone `labelme` usage.

## Introduction
There are many free and open source image and video annotation tools that can be used with Annolid.  Here we describe one recommended Python tool, [labelme](https://github.com/wkentaro/labelme), by Kentaro Wada.

The overall workflow is to first take a video file and extract a number of frames from it as JPEG files, using [Annolid's extraction tool](https://github.com/healthonrails/annolid) or another tool or service.  Once you have a directory (folder) full of JPEGs, follow the instructions on this page to (1) label each frame using Labelme, producing a .json metadata file for each frame, and (2) convert a set of these labels into COCO format for use in training the Annolid network.

## Installation
The first option is from the pre-build binaries [release section](https://github.com/wkentaro/labelme/releases).

Or if you want to develop and modify the source code, please
navigate to your projects directory, or wherever you intend to install labelme.

```bash
git clone https://github.com/wkentaro/labelme.git
cd labelme
pip install -e .
```
For more information, please consult the installation instructions in the [Labelme Github repo](https://github.com/wkentaro/labelme).

## Labels File

Create a **labels.txt** file that contains all the annotation labels that you intend to use on a given set of video files.  This file can live wherever is most convenient for you; one good choice is in the directory that contains all of the (similar) videos that you intend to label, all of which presumably will be labeled with the same set of labels.   An example of such a file is:

```
__ignore__
_background_
mouse
body
body_centroid
left_ear
right_ear
nose
head
hand
arm
wall
corner
base_of_tail
grooming
rearing
object_investigation
```

## *Optional*:  Extract video frames for labeling

Using the [Annolid frame extraction tool](https://github.com/healthonrails/annolid), or another selective frame extraction tool, is recommended.  But, if you prefer, you also can extract *all* of the frames from a video *my_video.mp4* as JPEG files using a labelme tool.

```
cd labelme`
python video_to_images my_video.mp4
```

Whatever technique you use, you should end up with a directory containing all extracted frames as JPEGs.  Generally this directory should bear the same name as the video file from which the frames were extracted (here:  *my_video*)

## Use *labelme* to label video frames

For a folder named *my_video*, full of JPEGs, and a labels file named *labels.txt*:

```
cd labelme
labelme my_video --labels labels.txt
```
This will start up the labelme GUI, enabling you to go through each JPEG frame in turn and label the relevant features within each frame according to your goals.  You will see the list of labels from labels.txt in the labelme GUI, along with the first frame in the directory.

For information on just how to use labelme to label frames, please consult the instructions and tutorials on the [Labelme Github page](https://github.com/wkentaro/labelme), and the provided [video annotation examples]( https://github.com/wkentaro/labelme/tree/master/examples/video_annotation).

Saving the annotations made on each frame will produce a corresponding .json metadata file -- one for each JPEG -- in the same directory as the JPEGs themselves.

## *Optional*:  visualize and check the labeled frames

This labelme tool can be used to quickly check the labeling of single .json files.

```bash
cd labelme
labelme_json_to_dataset xxxxxxxxx.json

```
![Figure 1. A labeled frame](../../docs/imgs/annotation_vis.png)



## Convert the labeled frames into COCO format

After labeling is complete, this tool will take all of the JPEG frames, .json metadata, and label.txt information in a designated directory (here: *input_dir*) and convert these data into COCO format in a different directory (*output_dir*).  (The COCO-formatted data in *output_dir* then will be used by Annolid for training instance segmentation models).

```bash
cd labelme
python examples/instance_segmentation/labelme2coco.py --labels labels.txt input_dir output_dir
```
where input_dir might be *my_video* and output_dir might be *my_video_coco*.

NOTE:  If you encounter problems running `labelme2coco.py` on Windows or installing its dependencies, see Appendix 1 below for a solution.

:warning: **Labelme's labelme2coco.py script fails silently if the --labels file does not exist** as discussed in the [issue #4](https://github.com/healthonrails/annolid/issues/4).

## Appendices

#### 1. Special issues installing labelme on Windows

When using Anaconda under Windows, running `labelme2coco.py` for the first time will request that the  `pycocotools` dependency be installed.  As of this writing, there is no conda package for `pycocotools`, so PIP must be used:

```
pip install pycocotools
```

The package and several dependencies should download fine; however, installation will fail if there is no C++ compiler available.  Specifically, the installer will request Microsoft Visual C++ 14.0.  To acquire and install this, first [download VisualStudio](https://visualstudio.microsoft.com/downloads/).  The free community version is fine (as of this writing, Visual Studio 2019 is current, and works fine for present purposes).  Once the installer is running, select "Desktop development with C++" as shown below for installation.  Nothing else is necessary (though even this will take up about 2 GB of drive space).  Once this is installed, and the computer rebooted, you should be able to install `pycocotools` and then run `labelme2coco.py`.

![visualstudioinstaller1](../../docs/imgs/visualstudioinstaller1.png)



If you have more complicated problems installing `pycocotools` under Windows, see [this discussion](https://github.com/cocodataset/cocoapi/issues/169).



#### 2. How to preserve annotations from the previous frame in labelme

Click **Edit** -> **Keep Previous Annotation**

![Keep previous annotation](../../docs/imgs/Annotation_keep_previous.png)



#### 3. Useful labelme keyboard shortcuts

`D` : Next Image
`A` : Prev Image


#### 4. Worked Examples of What & How to Label

It is easy to be unsure which shape type to pick for a behavioral assay. Here are common Annolid patterns:

- **Mouse interacting with an object**:
  - Use a **Polygon** (`Ctrl+N`) or **AI-Polygon** to outline the mouse (`mouse`).
  - Use a second **Polygon** to outline the object (`object` or `novel_object`).
  - Use a **Rectangle** (`Ctrl+R`) enclosing the mouse + object contact area to label the interaction (`interaction` or `object_investigation`) on frames where the interaction happens.
- **Multi-animal social tracking (e.g., resident–intruder)**:
  - Use a **Polygon** with a unique identity per individual (`resident`, `intruder` or `mouse_1`, `mouse_2`) when tracking individuals, or a shared class name (`mouse`) when training a general class detector.
  - Use **Point** (`Ctrl+I`) for anatomical landmarks (`nose`, `left_ear`, `right_ear`, `tail_base`) and link each animal's body polygon and keypoints with the same `group_id`.
- **Arena zones / place preference**:
  - Use **Polygon**, **Rectangle**, or **Circle** inside **Video Tools → Zones** so zones are tagged with `semantic_type=zone` and kept out of COCO/YOLO instance training datasets.

#### 5. Common Pitfalls to Avoid When Labeling

- **Triple-clicking in Polygon mode thinking it makes a point (2-point polygons)**:
  - Rapidly clicking in **Polygon** mode can look like a point, but in legacy LabelMe it creates an invalid **1- or 2-point polygon** that causes errors when exporting to COCO-compatible labels (COCO polygons require **at least 3 distinct vertices** and non-zero area).
  - Always switch to **Point** mode (`Ctrl+I`) for single-point landmarks/keypoints. Annolid's canvas prevents closing polygons with fewer than 3 distinct vertices (`Backspace`/`Delete` undoes the last vertex; `Esc` cancels an open shape), and Annolid's built-in `labelme2coco` converter logs a warning and skips legacy `< 3`-vertex polygons instead of crashing.
- **Clicking and dragging to draw a Rectangle**:
  - In Annolid and LabelMe, **Rectangle** (`Ctrl+R`) is created with **two separate clicks** (click corner 1, move the cursor, click the opposite corner)—not click-and-drag. Clicking twice on the same pixel creates a zero-area box.
- **Using too few or too many polygon vertices**:
  - Fewer than 3 vertices is invalid; using excessively dense vertices (100+ points) makes editing harder and bloats JSON files. Aim for roughly 8–25 vertices (or use **AI-Polygon**).
- **Inconsistent label names across frames**:
  - Typos or mixed capitalization (`mouse_1` vs. `Mouse_1` vs. `mouse 1`) split one label into multiple classes in COCO/YOLO/CSV exports. Define labels once in `project.annolid.json` or `labels.txt` and keep `__ignore__` and `_background_` intact when using a legacy `labels.txt`.
- **Missing `group_id` on multi-animal keypoints**:
  - Ungrouped `point` shapes without a `group_id` (or `<instance>:` prefix) are grouped into one default instance per frame during COCO keypoints export.

See [docs/labeling_guide.md](../../docs/labeling_guide.md) for the complete guide.
