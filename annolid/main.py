import argparse
import os
from pathlib import Path


def _str2bool(value):
    if isinstance(value, bool):
        return value
    lowered = str(value).strip().lower()
    if lowered in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if lowered in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean value, got {value!r}.")


def parse_args(argv=None):
    arg_builder = argparse.ArgumentParser(description="Multiple Animal Tracking")
    arg_builder.add_argument(
        "-v", "--video", type=str, default=None, help="path to a input video file"
    )
    arg_builder.add_argument(
        "--extract_frames",
        type=int,
        default=0,
        help="Number of frames to be extracted. \
                                 if -1 then save all the frames",
    )

    arg_builder.add_argument(
        "--to",
        type=str,
        default=None,
        help="destination directory for saving \
                                  extracted frames ",
    )
    arg_builder.add_argument(
        "--track",
        type=str,
        default=None,
        help="Track objects in the video \
                                 (YOLO tracking has been removed)",
    )
    arg_builder.add_argument(
        "--weights",
        type=str,
        default=None,
        help="path to the trained  weights  \
                                 (no longer used)",
    )
    arg_builder.add_argument(
        "--show_flow",
        type=_str2bool,
        nargs="?",
        const=True,
        default=False,
        help="Display optical flow while extracting",
    )
    arg_builder.add_argument(
        "--algo",
        type=str,
        default="flow",
        help="Select 100 frame uniformly or by flow \
                                 options:flow|random",
    )
    arg_builder.add_argument(
        "--segmentation",
        type=str,
        default=None,
        help="Segmentation based on support methods \
                                 options: threshold",
    )

    arg_builder.add_argument(
        "--min_area",
        type=int,
        default=50,
        help="min area of the object \
                                 default is 50 pixels",
    )

    arg_builder.add_argument(
        "--max_area",
        type=int,
        default=150,
        help="max area of the object default is 150 pixels",
    )

    arg_builder.add_argument(
        "--coco2yolo",
        type=str,
        default=None,
        help="coco annotation file path e.g. ./annotations.json",
    )

    arg_builder.add_argument(
        "--dataset_type",
        type=str,
        default="train",
        help="create a train or val dataset",
    )

    arg_builder.add_argument(
        "--labelme2coco",
        type=str,
        default=None,
        help="input dir for labelme annotation e.g. ./extract_frames",
    )

    arg_builder.add_argument(
        "--labelme2yolo",
        type=str,
        default=None,
        help="input dir for labelme json files e.g. ./video_frames",
    )
    arg_builder.add_argument(
        "--val_size",
        type=float,
        nargs="?",
        default=None,
        help="The validation dataset size, e.g. 0.1",
    )
    arg_builder.add_argument(
        "--test_size",
        type=float,
        nargs="?",
        default=None,
        help="The test dataset size, e.g. 0.1",
    )
    arg_builder.add_argument(
        "--keypoints2labelme",
        type=str,
        default=None,
        help="input dir for keypoints image dir e.g. ./mouse_m8s4",
    )
    arg_builder.add_argument(
        "--keypoints",
        type=str,
        default=None,
        help="keypoints annotation file e.g. ./CollectedData_xxx.h5  ",
    )
    arg_builder.add_argument(
        "--multiple_animals",
        type=_str2bool,
        nargs="?",
        const=True,
        default=True,
        help="dataset contains labeled multiple animals",
    )

    arg_builder.add_argument(
        "--labels",
        type=str,
        default=None,
        help="optional text file with all the class names ",
    )
    arg_builder.add_argument(
        "--vis",
        type=_str2bool,
        nargs="?",
        const=True,
        default=False,
        help="Visualize the labeled images",
    )
    arg_builder.add_argument(
        "--tracks2glitter", type=str, default=None, help="tracking results csv file."
    )
    arg_builder.add_argument(
        "--seg_or_detect",
        type=str,
        default="seg",
        help="create segmentation dataset or detection dataset",
    )

    args = vars(arg_builder.parse_args(argv))
    return args


def main():
    args = parse_args()

    if args["extract_frames"] != 0:
        from annolid.data.videos import extract_frames

        print("Start extracting video frames...")
        extract_frames(
            args["video"],
            args["extract_frames"],
            show_flow=args["show_flow"],
            algo=args["algo"],
            out_dir=args["to"],
        )
    if args["segmentation"] == "threshold":
        from annolid.segmentation.threshold import InRange

        ir = InRange()
        ir.run(args["video"], args["min_area"], args["max_area"])

    if args["track"] is not None:
        from annolid.data.videos import track

        track(args["video"], args["track"], args["weights"])
    if args["coco2yolo"] is not None:
        from annolid.annotation import coco2yolo

        coco_json_path = Path(args["coco2yolo"]).expanduser().resolve()
        results_dir = args["to"] or str(coco_json_path.parent / "yolo_dataset")
        names = coco2yolo.create_dataset(
            str(coco_json_path),
            results_dir=results_dir,
            dataset_type=args["dataset_type"],
            is_segmentation=args["seg_or_detect"],
        )
        print(names)
        print("Done.")

    if args["labelme2yolo"] is not None:
        from annolid.annotation import labelme2yolo

        seg_mode_tok = str(args["seg_or_detect"] or "seg").strip().lower()
        to_seg = seg_mode_tok not in {"detect", "detection", "bbox", "box"}
        converter = labelme2yolo.Labelme2YOLO(
            args["labelme2yolo"],
            to_seg=to_seg,
            output_dir=args["to"],
        )
        val_sz = 0.2 if args["val_size"] is None else float(args["val_size"])
        test_sz = 0.0 if args["test_size"] is None else float(args["test_size"])
        converter.convert(val_size=val_sz, test_size=test_sz)
        print("Done")

    if args["labelme2coco"] is not None:
        from annolid.annotation import labelme2coco

        coco_out_dir = args["to"] or os.path.join(args["labelme2coco"], "coco_dataset")
        labels_file = args["labels"] or None
        label_gen = labelme2coco.convert(
            args["labelme2coco"],
            output_annotated_dir=coco_out_dir,
            labels_file=labels_file,
            vis=args["vis"],
        )
        for progress_pct, content in label_gen:
            pct_val = max(0.0, min(100.0, float(progress_pct)))
            print(f"Converting {content} as {pct_val:.2f} % of the labeled images.")

    if args["tracks2glitter"] is not None:
        from annolid.services.export import (
            default_glitter2_nix_csv_path,
            export_glitter2_nix,
        )

        if not args["video"]:
            raise ValueError("--tracks2glitter requires --video <path/to/video>.")

        video_path = Path(args["video"])
        if not video_path.is_file():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        tracks_csv = Path(args["tracks2glitter"])
        if not tracks_csv.is_file():
            raise FileNotFoundError(
                f"Tracking results CSV file not found: {tracks_csv}"
            )

        dest_file = default_glitter2_nix_csv_path(
            tracks_csv,
            output_dir=args["to"],
        )
        export_glitter2_nix(
            video_file=video_path,
            tracking_results=tracks_csv,
            out_nix_csv_file=dest_file,
            show_window=bool(args["vis"]),
        )

    if args["keypoints2labelme"] is not None:
        if args["keypoints"] is None:
            raise ValueError(
                "--keypoints2labelme requires --keypoints <path/to/annotations.h5>."
            )
        from annolid.annotation import keypoints

        keypoints.to_labelme(
            args["keypoints2labelme"], args["keypoints"], args["multiple_animals"]
        )


if __name__ == "__main__":
    main()
