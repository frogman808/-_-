import os
import glob
import json
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


SUBGOAL_NAMES = [
    "move_to_source_object",
    "pick_source_object",
    "move_source_to_target",
    "pour_source_into_target",
    "move_source_back",
    "release_source_object",
    "move_to_tool_object",
    "pick_tool_object",
    "move_tool_to_target",
    "stir_target",
    "move_tool_back",
    "release_tool_object",
]

NUM_SUBGOALS = 12

ARUCO_ID_TO_OBJECT = {
    1: "beaker_A",
    2: "beaker_B",
    3: "stick",
}

OBJECT_ORDER = ["beaker_A", "beaker_B", "stick"]


def find_column(columns, candidates):
    for c in candidates:
        if c in columns:
            return c
    return None


def to_array(x):
    if isinstance(x, np.ndarray):
        return x.astype(np.float32)

    if isinstance(x, list):
        return np.asarray(x, dtype=np.float32)

    if isinstance(x, tuple):
        return np.asarray(x, dtype=np.float32)

    return np.asarray(x, dtype=np.float32)


def stack_vector_column(series):
    values = []
    for x in series:
        values.append(to_array(x))
    return np.stack(values, axis=0).astype(np.float32)


def get_episode_id(df, path, file_idx):
    if "episode_index" in df.columns:
        return str(int(df["episode_index"].iloc[0]))

    name = Path(path).stem
    nums = "".join([ch if ch.isdigit() else " " for ch in name]).split()
    if len(nums) > 0:
        return str(int(nums[-1]))

    return str(file_idx)


def get_frame_indices(df):
    if "frame_index" in df.columns:
        return np.asarray(df["frame_index"], dtype=np.int64)

    return np.arange(len(df), dtype=np.int64)


def build_subgoals_for_episode(episode_id, frame_indices, segments):
    subgoals = np.zeros((len(frame_indices), NUM_SUBGOALS), dtype=np.float32)
    subgoal_ids = np.full((len(frame_indices),), -1, dtype=np.int64)

    if episode_id not in segments:
        return subgoals, subgoal_ids

    for seg in segments[episode_id]:
        start = int(seg["start"])
        end = int(seg["end"])
        label = int(seg["label"])

        if label < 0 or label >= NUM_SUBGOALS:
            continue

        mask = (frame_indices >= start) & (frame_indices < end)
        subgoals[mask, label] = 1.0
        subgoal_ids[mask] = label

    return subgoals, subgoal_ids


def build_subgoals_from_column(series):
    subgoal_ids = np.asarray(series, dtype=np.int64).reshape(-1)
    subgoals = np.zeros((len(subgoal_ids), NUM_SUBGOALS), dtype=np.float32)

    valid_mask = (subgoal_ids >= 0) & (subgoal_ids < NUM_SUBGOALS)
    valid_indices = np.where(valid_mask)[0]
    subgoals[valid_indices, subgoal_ids[valid_indices]] = 1.0
    subgoal_ids[~valid_mask] = -1

    return subgoals, subgoal_ids



def init_aruco_detector():
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, params)
    return detector


_CAP_CACHE = {
    "path": None,
    "cap": None,
    "pos": -1
}


def get_frame_from_video(video_path, frame_idx):
    global _CAP_CACHE
    path_str = str(video_path)
    if _CAP_CACHE["path"] != path_str:
        if _CAP_CACHE["cap"] is not None:
            _CAP_CACHE["cap"].release()
        cap = cv2.VideoCapture(path_str)
        _CAP_CACHE["path"] = path_str
        _CAP_CACHE["cap"] = cap
        _CAP_CACHE["pos"] = -1
    else:
        cap = _CAP_CACHE["cap"]

    if cap is None or not cap.isOpened():
        return None

    current_pos = _CAP_CACHE["pos"]
    if frame_idx != current_pos + 1:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)

    ok, frame = cap.read()
    if ok:
        _CAP_CACHE["pos"] = frame_idx
        return frame
    else:
        _CAP_CACHE["pos"] = -1
        return None


def image_from_cell(cell, data_root, frame_idx=None):
    if isinstance(cell, np.ndarray):
        img = cell
        if img.ndim == 3:
            return img
        return None

    path = None
    if isinstance(cell, str):
        path = Path(cell)
    elif isinstance(cell, dict):
        for key in ["path", "image_path", "file", "filename"]:
            if key in cell:
                path = Path(cell[key])
                break

    if path is not None:
        if not path.is_absolute():
            path = Path(data_root) / path
        if path.exists():
            suffix = path.suffix.lower()
            if suffix in [".mp4", ".mkv", ".avi", ".mov"]:
                return get_frame_from_video(path, frame_idx if frame_idx is not None else 0)
            else:
                img = cv2.imread(str(path))
                return img

    return None


def extract_aruco_visual_state(frame, detector):
    visual_state = {
        name: [-1.0, -1.0, 0.0]
        for name in OBJECT_ORDER
    }

    if frame is None:
        out = []
        for name in OBJECT_ORDER:
            out.extend(visual_state[name])
        return np.asarray(out, dtype=np.float32)

    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    corners, ids, _ = detector.detectMarkers(gray)

    if ids is not None:
        ids = ids.flatten()

        for corner, marker_id in zip(corners, ids):
            marker_id = int(marker_id)

            if marker_id not in ARUCO_ID_TO_OBJECT:
                continue

            name = ARUCO_ID_TO_OBJECT[marker_id]

            pts = corner.reshape(4, 2)
            cx, cy = pts.mean(axis=0)

            x_norm = float(cx / w)
            y_norm = float(cy / h)

            visual_state[name] = [x_norm, y_norm, 1.0]

    out = []
    for name in OBJECT_ORDER:
        out.extend(visual_state[name])

    return np.asarray(out, dtype=np.float32)


def interpolate_missing_aruco_features(features):
    """
    Fill only the x/y coordinates of missing ArUco detections by linear interpolation.

    Feature layout per object is [x_norm, y_norm, detected].
    - detected stays 1.0 only for frames where the marker was actually detected.
    - detected stays 0.0 for interpolated frames, because the marker was not actually detected there.
    - leading/trailing missing ranges are not extrapolated and remain [-1, -1, 0].
    """
    features = np.asarray(features, dtype=np.float32).copy()

    if features.ndim != 2 or features.shape[1] != len(OBJECT_ORDER) * 3:
        raise ValueError(
            f"vision feature shape mismatch: got {features.shape}, "
            f"expected (N, {len(OBJECT_ORDER) * 3})"
        )

    num_frames = features.shape[0]
    if num_frames == 0:
        return features

    frame_ids = np.arange(num_frames, dtype=np.float32)

    for obj_idx, obj_name in enumerate(OBJECT_ORDER):
        base = obj_idx * 3
        x_col = base
        y_col = base + 1
        detected_col = base + 2

        detected = features[:, detected_col] > 0.5
        finite_xy = np.isfinite(features[:, x_col]) & np.isfinite(features[:, y_col])
        valid_xy = (
            (features[:, x_col] >= 0.0) & (features[:, x_col] <= 1.0) &
            (features[:, y_col] >= 0.0) & (features[:, y_col] <= 1.0)
        )
        valid = detected & finite_xy & valid_xy

        valid_indices = np.where(valid)[0]
        if len(valid_indices) < 2:
            continue

        first_valid = valid_indices[0]
        last_valid = valid_indices[-1]

        fill_mask = (~valid) & (frame_ids >= first_valid) & (frame_ids <= last_valid)
        if not np.any(fill_mask):
            continue

        features[fill_mask, x_col] = np.interp(
            frame_ids[fill_mask],
            frame_ids[valid],
            features[valid, x_col],
        ).astype(np.float32)
        features[fill_mask, y_col] = np.interp(
            frame_ids[fill_mask],
            frame_ids[valid],
            features[valid, y_col],
        ).astype(np.float32)

        # Keep detected=0 for interpolated frames. This flag means actual detection,
        # not coordinate availability.
        features[fill_mask, detected_col] = 0.0
        features[valid, detected_col] = 1.0

    return features.astype(np.float32)


def extract_vision_features(df, image_col, data_root, use_aruco):
    if not use_aruco or image_col is None:
        return np.zeros((len(df), len(OBJECT_ORDER) * 3), dtype=np.float32)

    detector = init_aruco_detector()
    frame_indices = get_frame_indices(df)

    features = []
    for i in range(len(df)):
        frame_idx = frame_indices[i]
        frame = image_from_cell(df[image_col].iloc[i], data_root, frame_idx)
        visual = extract_aruco_visual_state(frame, detector)
        features.append(visual)

        if (i + 1) % 500 == 0:
            print(f"  vision processed: {i+1}/{len(df)}")

    global _CAP_CACHE
    if _CAP_CACHE["cap"] is not None:
        _CAP_CACHE["cap"].release()
        _CAP_CACHE["path"] = None
        _CAP_CACHE["cap"] = None
        _CAP_CACHE["pos"] = -1

    features = np.stack(features, axis=0).astype(np.float32)
    features = interpolate_missing_aruco_features(features)

    return features.astype(np.float32)


def inspect_dataset(data_root):
    parquet_files = sorted(glob.glob(os.path.join(data_root, "**", "*.parquet"), recursive=True))
    print("num parquet files:", len(parquet_files))

    if len(parquet_files) == 0:
        return

    p = parquet_files[0]
    df = pd.read_parquet(p)

    print("sample file:", p)
    print("shape:", df.shape)
    print("columns:")
    for c in df.columns:
        print(" -", c)

    for key in ["observation.state", "action", "episode_index", "frame_index", "timestamp"]:
        if key in df.columns:
            print(f"\n[{key}] example:")
            print(df[key].iloc[0])


def process_dataset(data_root, output_dir, segment_path=None, use_aruco=True):
    data_root = str(data_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    segments = {}
    if segment_path is not None and os.path.exists(segment_path):
        with open(segment_path, "r", encoding="utf-8") as f:
            segments = json.load(f)

    # Search in data/ subdirectory first to avoid parsing metadata parquets under meta/
    parquet_files = sorted(glob.glob(os.path.join(data_root, "data", "**", "*.parquet"), recursive=True))
    if len(parquet_files) == 0:
        parquet_files = sorted(glob.glob(os.path.join(data_root, "**", "*.parquet"), recursive=True))

    if len(parquet_files) == 0:
        raise FileNotFoundError(f"No parquet files found in {data_root}")

    print("num parquet files:", len(parquet_files))

    for file_idx, path in enumerate(parquet_files):
        print("\nprocessing:", path)

        df = pd.read_parquet(path)

        state_col = find_column(
            df.columns,
            [
                "observation.state",
                "observation_state",
                "state",
                "observation.joint_positions",
                "joint_positions",
            ],
        )

        action_col = find_column(
            df.columns,
            [
                "action",
                "actions",
            ],
        )

        subgoal_col = find_column(
            df.columns,
            [
                "observation.subgoal",
                "observation_subgoal",
                "subgoal",
            ],
        )

        image_col = find_column(
            df.columns,
            [
                "observation.images.cam_top",
                "observation.images.top",
                "observation.images.camera_top",
                "observation.images.cam_follower",
                "observation.image",
                "image",
            ],
        )

        if state_col is None:
            print("skip: state column not found")
            print(df.columns)
            continue

        if action_col is None:
            print("skip: action column not found")
            print(df.columns)
            continue

        # Group by episode_index if available in dataset
        if "episode_index" in df.columns:
            episodes = list(df.groupby("episode_index"))
        else:
            episodes = [(get_episode_id(df, path, file_idx), df)]

        for ep_id, ep_df in episodes:
            ep_id_str = str(int(ep_id))
            print(f"  processing episode {ep_id_str}...")

            frame_indices = get_frame_indices(ep_df)

            states_raw = stack_vector_column(ep_df[state_col])
            actions_raw = stack_vector_column(ep_df[action_col])

            # Slice raw states to keep only the first 6 dimensions (robot joints)
            # This aligns with the inference layout [joints (6D) + vision_features (9D)] = 15D
            joint_states = states_raw[:, :6].astype(np.float32)
            actions = actions_raw.astype(np.float32)

            vision_features = extract_vision_features(
                df=ep_df,
                image_col=image_col,
                data_root=data_root,
                use_aruco=use_aruco,
            )

            if subgoal_col is not None:
                subgoals, subgoal_ids = build_subgoals_from_column(ep_df[subgoal_col])
            else:
                subgoals, subgoal_ids = build_subgoals_for_episode(
                    episode_id=ep_id_str,
                    frame_indices=frame_indices,
                    segments=segments,
                )

            n = min(len(joint_states), len(actions), len(vision_features), len(subgoals))

            joint_states = joint_states[:n]
            actions = actions[:n]
            vision_features = vision_features[:n]
            subgoals = subgoals[:n]
            subgoal_ids = subgoal_ids[:n]
            frame_indices = frame_indices[:n]

            states = np.concatenate([joint_states, vision_features], axis=1).astype(np.float32)

            valid_mask = subgoal_ids >= 0

            states = states[valid_mask]
            joint_states = joint_states[valid_mask]
            vision_features = vision_features[valid_mask]
            subgoals = subgoals[valid_mask]
            subgoal_ids = subgoal_ids[valid_mask]
            actions = actions[valid_mask]
            frame_indices = frame_indices[valid_mask]

            if len(states) == 0:
                print(f"    episode {ep_id_str}: no valid frames after subgoal filtering. skip saving.")
                continue

            out_path = output_dir / f"episode_{int(ep_id_str):06d}_processed.npz"

            np.savez_compressed(
                out_path,
                states=states.astype(np.float32),
                joint_states=joint_states.astype(np.float32),
                vision_features=vision_features.astype(np.float32),
                subgoals=subgoals.astype(np.float32),
                subgoal_ids=subgoal_ids.astype(np.int64),
                actions=actions.astype(np.float32),
                frame_indices=frame_indices.astype(np.int64),
                subgoal_names=np.asarray(SUBGOAL_NAMES),
                object_order=np.asarray(OBJECT_ORDER),
                source_parquet=str(path),
            )

            print("    saved:", out_path)
            print("      states:", states.shape)
            print("      joint_states:", joint_states.shape)
            print("      vision_features:", vision_features.shape)
            print("      subgoals:", subgoals.shape)
            print("      actions:", actions.shape)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="data_unified")
    parser.add_argument("--output-dir", type=str, default="data_processed")
    parser.add_argument("--segments", type=str, default="data_unified/subgoal_segments.json")
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--no-aruco", action="store_true")

    args = parser.parse_args()

    if args.inspect:
        inspect_dataset(args.data_root)
        return

    process_dataset(
        data_root=args.data_root,
        output_dir=args.output_dir,
        segment_path=args.segments,
        use_aruco=not args.no_aruco,
    )


if __name__ == "__main__":
    main()