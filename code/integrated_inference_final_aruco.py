import os
import sys
import re
import time
import numpy as np

try:
    import cv2
    CV2_AVAILABLE = True
except Exception:
    cv2 = None
    CV2_AVAILABLE = False

import torch
import torch.nn as nn

from huggingface_hub import InferenceClient

try:
    from lerobot.robots import make_robot_from_config
    from lerobot.robots.so_follower.config_so_follower import SO100FollowerConfig
    from lerobot.utils.robot_utils import precise_sleep
    LEROBOT_AVAILABLE = True
except Exception:
    LEROBOT_AVAILABLE = False


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


# HF_TOKEN = "PUT_YOUR_HUGGINGFACE_TOKEN_HERE"
HF_TOKEN = os.getenv("HF_TOKEN") ## Hugging Face Token 넣으시면 됩니다.
MODEL_ID = "Qwen/Qwen3-8B"

client = InferenceClient(api_key=HF_TOKEN) if HF_TOKEN else None


SUBGOAL_SCHEMA = [
    "MOVE_TO_SOURCE_OBJECT",
    "PICK_SOURCE_OBJECT",
    "MOVE_SOURCE_TO_TARGET",
    "POUR_SOURCE_INTO_TARGET",
    "MOVE_SOURCE_BACK",
    "RELEASE_SOURCE_OBJECT",
    "MOVE_TO_TOOL_OBJECT",
    "PICK_TOOL_OBJECT",
    "MOVE_TOOL_TO_TARGET",
    "STIR_TARGET",
    "MOVE_TOOL_BACK",
    "RELEASE_TOOL_OBJECT",
]

SUBGOAL_TO_INDEX = {name: i for i, name in enumerate(SUBGOAL_SCHEMA)}

SUBGOAL_DISPLAY = {
    "MOVE_TO_SOURCE_OBJECT": "Move to source object",
    "PICK_SOURCE_OBJECT": "Pick source object",
    "MOVE_SOURCE_TO_TARGET": "Move source to target",
    "POUR_SOURCE_INTO_TARGET": "Pour source into target",
    "MOVE_SOURCE_BACK": "Move source back",
    "RELEASE_SOURCE_OBJECT": "Release source object",
    "MOVE_TO_TOOL_OBJECT": "Move to tool object",
    "PICK_TOOL_OBJECT": "Pick tool object",
    "MOVE_TOOL_TO_TARGET": "Move tool to target",
    "STIR_TARGET": "Stir target",
    "MOVE_TOOL_BACK": "Move tool back",
    "RELEASE_TOOL_OBJECT": "Release tool object",
}

DEFAULT_SUBGOAL_STEPS = {
    0: 180,
    1: 250,
    2: 350,
    3: 250,
    4: 180,
    5: 200,
    6: 200,
    7: 250,
    8: 250,
    9: 250,
    10: 180,
    11: 180,
}

ACTION_NAMES = [
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
]

ARUCO_ID_TO_OBJECT = {
    1: "beaker_A",
    2: "beaker_B",
    3: "stick",
}

OBJECT_ORDER = ["beaker_A", "beaker_B", "stick"]
VISION_FEATURE_DIM = len(OBJECT_ORDER) * 3
DEFAULT_VISION_CAMERA_INDEX = int(os.getenv("VISION_CAMERA_INDEX", "1"))

SYSTEM_INSTRUCTION = """You are an expert robot manipulation planner for a 6-DoF SO-101 robot arm.

Your task is to convert a user's natural-language laboratory manipulation command into the fixed Reference Subgoal Schema below.

You must output exactly the following 12 subgoals in order, using the exact uppercase labels.

[Reference Subgoal Schema]
0. MOVE_TO_SOURCE_OBJECT
1. PICK_SOURCE_OBJECT
2. MOVE_SOURCE_TO_TARGET
3. POUR_SOURCE_INTO_TARGET
4. MOVE_SOURCE_BACK
5. RELEASE_SOURCE_OBJECT
6. MOVE_TO_TOOL_OBJECT
7. PICK_TOOL_OBJECT
8. MOVE_TOOL_TO_TARGET
9. STIR_TARGET
10. MOVE_TOOL_BACK
11. RELEASE_TOOL_OBJECT

[Physical Constraints]
1. The robot can hold only one object at a time.
2. Before picking any object, the robot must first move to that object.
3. The source object must be picked before moving or pouring.
4. After pouring, the source object must be moved back and released before picking the tool.
5. Before stirring, the robot must move to the tool object, pick it, and move it to the target.
6. After stirring, the tool must be moved back and released.
7. Do not invent new subgoal labels.
8. Do not omit any required subgoal.
9. Always include [Subgoals] and then output only a numbered list.

[Output Format]
[Subgoals]
1. MOVE_TO_SOURCE_OBJECT(source=..., target=...)
2. PICK_SOURCE_OBJECT(source=..., target=...)
3. MOVE_SOURCE_TO_TARGET(source=..., target=...)
4. POUR_SOURCE_INTO_TARGET(source=..., target=..., amount=...)
5. MOVE_SOURCE_BACK(source=...)
6. RELEASE_SOURCE_OBJECT(source=...)
7. MOVE_TO_TOOL_OBJECT(tool=...)
8. PICK_TOOL_OBJECT(tool=...)
9. MOVE_TOOL_TO_TARGET(tool=..., target=...)
10. STIR_TARGET(target=..., seconds=...)
11. MOVE_TOOL_BACK(tool=...)
12. RELEASE_TOOL_OBJECT(tool=...)
"""

FEW_SHOT = """### [Few-shot Example]
User: "비커 A 안에 있는 시약을 비커 B에 붓고, 유리 막대로 5초 동안 섞어줘."
Assistant:
[Subgoals]
1. MOVE_TO_SOURCE_OBJECT(source=beaker_A, target=beaker_B)
2. PICK_SOURCE_OBJECT(source=beaker_A, target=beaker_B)
3. MOVE_SOURCE_TO_TARGET(source=beaker_A, target=beaker_B)
4. POUR_SOURCE_INTO_TARGET(source=beaker_A, target=beaker_B, amount=all)
5. MOVE_SOURCE_BACK(source=beaker_A)
6. RELEASE_SOURCE_OBJECT(source=beaker_A)
7. MOVE_TO_TOOL_OBJECT(tool=stick)
8. PICK_TOOL_OBJECT(tool=stick)
9. MOVE_TOOL_TO_TARGET(tool=stick, target=beaker_B)
10. STIR_TARGET(target=beaker_B, seconds=5)
11. MOVE_TOOL_BACK(tool=stick)
12. RELEASE_TOOL_OBJECT(tool=stick)
"""

SUBGOAL_LINE_PATTERN = re.compile(
    r"^\s*\d+\.\s*([A-Z_]+)(?:\((.*?)\))?\s*$",
    re.MULTILINE,
)


class MLPLowLevelPolicy(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=256, dropout=0.05):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.net(x)


def parse_subgoal_arguments(arg_str):
    args = {}
    if not arg_str:
        return args

    parts = [p.strip() for p in arg_str.split(",") if p.strip()]
    for part in parts:
        if "=" in part:
            k, v = part.split("=", 1)
            args[k.strip()] = v.strip()

    return args


def parse_subgoals(llm_output):
    section = llm_output.split("[Subgoals]")[-1] if "[Subgoals]" in llm_output else llm_output
    matches = SUBGOAL_LINE_PATTERN.findall(section)

    parsed = []
    for label, arg_str in matches:
        label = label.strip()

        if label not in SUBGOAL_TO_INDEX:
            continue

        parsed.append(
            {
                "label": label,
                "index": SUBGOAL_TO_INDEX[label],
                "arguments": parse_subgoal_arguments(arg_str),
            }
        )

    return parsed


def generate_robot_plan(user_command):
    if client is None:
        print("[ERROR] HF_TOKEN이 설정되어 있지 않습니다.")
        print("Windows: set HF_TOKEN=your_token") ## 자신의 hugging face token 넣기
        print("Mac/Linux: export HF_TOKEN=your_token")
        return []

    messages = [
        {"role": "system", "content": SYSTEM_INSTRUCTION},
        {
            "role": "user",
            "content": (
                f"{FEW_SHOT}\n\n"
                f"### [Current Task]\n"
                f'User: "{user_command}"\n'
                f"Assistant:"
            ),
        },
    ]

    try:
        completion = client.chat.completions.create(
            model=MODEL_ID,
            messages=messages,
            temperature=0.01,
            max_tokens=2048,
        )

        if not completion.choices:
            print("[WARN] LLM response choices 없음")
            return []

        reasoning = getattr(completion.choices[0].message, "reasoning", None) or ""
        content = completion.choices[0].message.content or ""

        print("\n--- [DEBUG] reasoning ---")
        print(reasoning)
        print("\n--- [DEBUG] content ---")
        print(content)
        print("--- [DEBUG] end ---\n")

        if "[Subgoals]" in content:
            llm_output = content
        elif "[Subgoals]" in reasoning:
            llm_output = reasoning
        else:
            llm_output = content or reasoning

        parsed = parse_subgoals(llm_output)

        if len(parsed) != 12:
            print(f"[WARN] Parsed subgoal length = {len(parsed)}, expected 12")
            return parsed

        expected = list(range(12))
        got = [p["index"] for p in parsed]

        if got != expected:
            print(f"[WARN] Subgoal order mismatch: {got}")
            parsed = sorted(parsed, key=lambda x: x["index"])

        return parsed

    except Exception as e:
        print(f"[ERROR] API 오류: {e}")
        return []


def extract_stir_seconds(parsed_actions, default_seconds=5):
    for act in parsed_actions:
        if act["label"] == "STIR_TARGET":
            args = act.get("arguments", {})
            if "seconds" in args:
                match = re.search(r"\d+", args["seconds"])
                if match:
                    return int(match.group(0))
    return default_seconds


def load_policy(model_path, device):
    ckpt = torch.load(model_path, map_location=device)

    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise ValueError("checkpoint must contain model_state_dict and normalization statistics")

    model = MLPLowLevelPolicy(
        input_dim=int(ckpt["input_dim"]),
        output_dim=int(ckpt["output_dim"]),
        hidden_dim=int(ckpt.get("hidden_dim", 256)),
        dropout=float(ckpt.get("dropout", 0.05)),
    ).to(device)

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    norm_stats = {
        "input_dim": int(ckpt["input_dim"]),
        "state_dim": int(ckpt["state_dim"]),
        "subgoal_dim": int(ckpt["subgoal_dim"]),
        "output_dim": int(ckpt["output_dim"]),
        "input_mean": np.asarray(ckpt["input_mean"], dtype=np.float32).reshape(-1),
        "input_std": np.asarray(ckpt["input_std"], dtype=np.float32).reshape(-1),
        "action_mean": np.asarray(ckpt["action_mean"], dtype=np.float32).reshape(-1),
        "action_std": np.asarray(ckpt["action_std"], dtype=np.float32).reshape(-1),
    }

    if norm_stats["subgoal_dim"] != 12:
        print(f"[WARN] checkpoint subgoal_dim={norm_stats['subgoal_dim']}, expected 12")

    return model, norm_stats


def make_subgoal_onehot(subgoal_idx, subgoal_dim):
    onehot = np.zeros(subgoal_dim, dtype=np.float32)
    if 0 <= subgoal_idx < subgoal_dim:
        onehot[subgoal_idx] = 1.0
    return onehot


def predict_action(model, norm_stats, state_vec, subgoal_idx, device):
    state_vec = np.asarray(state_vec, dtype=np.float32).reshape(-1)

    expected_state_dim = norm_stats["state_dim"]
    if state_vec.shape[0] < expected_state_dim:
        pad = np.zeros(expected_state_dim - state_vec.shape[0], dtype=np.float32)
        state_vec = np.concatenate([state_vec, pad], axis=0)
    elif state_vec.shape[0] > expected_state_dim:
        state_vec = state_vec[:expected_state_dim]

    subgoal_onehot = make_subgoal_onehot(subgoal_idx, norm_stats["subgoal_dim"])

    input_vec = np.concatenate([state_vec, subgoal_onehot], axis=0).astype(np.float32)

    if input_vec.shape[0] != norm_stats["input_dim"]:
        raise ValueError(
            f"Input dimension mismatch: got {input_vec.shape[0]}, expected {norm_stats['input_dim']}"
        )

    input_norm = (input_vec - norm_stats["input_mean"]) / norm_stats["input_std"]

    x = torch.tensor(input_norm, dtype=torch.float32).unsqueeze(0).to(device)

    with torch.no_grad():
        pred_norm = model(x).cpu().numpy()[0]

    pred_action = pred_norm * norm_stats["action_std"] + norm_stats["action_mean"]

    return pred_action.astype(np.float32)


def get_joint_state_from_obs(obs):
    return np.array(
        [
            float(obs["shoulder_pan.pos"]),
            float(obs["shoulder_lift.pos"]),
            float(obs["elbow_flex.pos"]),
            float(obs["wrist_flex.pos"]),
            float(obs["wrist_roll.pos"]),
            float(obs["gripper.pos"]),
        ],
        dtype=np.float32,
    )


def make_missing_vision_state(vision_dim):
    if vision_dim <= 0:
        return np.zeros((0,), dtype=np.float32)

    if vision_dim == VISION_FEATURE_DIM:
        out = []
        for _ in OBJECT_ORDER:
            out.extend([-1.0, -1.0, 0.0])
        return np.asarray(out, dtype=np.float32)

    return np.zeros((vision_dim,), dtype=np.float32)


def init_aruco_detector():
    if not CV2_AVAILABLE:
        print("[WARN] OpenCV(cv2) import 실패. 실시간 ArUco vision은 비활성화됩니다.")
        return None

    if not hasattr(cv2, "aruco"):
        print("[WARN] cv2.aruco 모듈을 찾을 수 없습니다. opencv-contrib-python 설치가 필요합니다.")
        return None

    try:
        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        params = cv2.aruco.DetectorParameters()
        detector = cv2.aruco.ArucoDetector(aruco_dict, params)
        return detector
    except Exception as e:
        print(f"[WARN] ArUco detector 초기화 실패: {e}")
        return None


def normalize_frame_array(frame):
    if frame is None:
        return None

    if hasattr(frame, "detach"):
        frame = frame.detach().cpu().numpy()

    frame = np.asarray(frame)

    if frame.ndim == 4:
        frame = frame[0]

    if frame.ndim == 3 and frame.shape[0] in (1, 3, 4) and frame.shape[-1] not in (1, 3, 4):
        frame = np.transpose(frame, (1, 2, 0))

    if frame.ndim == 2:
        return frame

    if frame.ndim == 3:
        if frame.dtype != np.uint8:
            if frame.max(initial=0) <= 1.0:
                frame = np.clip(frame * 255.0, 0, 255)
            else:
                frame = np.clip(frame, 0, 255)
            frame = frame.astype(np.uint8)
        return frame

    return None


def get_frame_from_obs(obs):
    image_keys = [
        "observation.images.cam_top",
        "observation.images.top",
        "observation.images.camera_top",
        "observation.images.cam_follower",
        "observation.image",
        "image",
        "cam_top",
        "cam_follower",
    ]

    for key in image_keys:
        if key in obs:
            frame = normalize_frame_array(obs[key])
            if frame is not None:
                return frame

    return None


def extract_aruco_visual_state(frame, detector):
    visual_state = {
        name: [-1.0, -1.0, 0.0]
        for name in OBJECT_ORDER
    }

    if frame is None or detector is None:
        out = []
        for name in OBJECT_ORDER:
            out.extend(visual_state[name])
        return np.asarray(out, dtype=np.float32)

    frame = normalize_frame_array(frame)
    if frame is None:
        out = []
        for name in OBJECT_ORDER:
            out.extend(visual_state[name])
        return np.asarray(out, dtype=np.float32)

    h, w = frame.shape[:2]
    if h <= 0 or w <= 0:
        out = []
        for name in OBJECT_ORDER:
            out.extend(visual_state[name])
        return np.asarray(out, dtype=np.float32)

    if frame.ndim == 2:
        gray = frame
    else:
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

            x_norm = float(np.clip(cx / w, 0.0, 1.0))
            y_norm = float(np.clip(cy / h, 0.0, 1.0))

            visual_state[name] = [x_norm, y_norm, 1.0]

    out = []
    for name in OBJECT_ORDER:
        out.extend(visual_state[name])

    return np.asarray(out, dtype=np.float32)


class OpenCVCameraReader:
    def __init__(self, camera_index):
        self.camera_index = camera_index
        self.cap = None

        if CV2_AVAILABLE:
            try:
                self.cap = cv2.VideoCapture(camera_index)
                if not self.cap.isOpened():
                    self.cap.release()
                    self.cap = None
                    print(f"[WARN] OpenCV camera index {camera_index} 열기 실패")
                else:
                    print(f"[INFO] OpenCV camera index {camera_index} 사용")
            except Exception as e:
                self.cap = None
                print(f"[WARN] OpenCV camera 초기화 실패: {e}")

    def read(self):
        if self.cap is None:
            return None

        ok, frame = self.cap.read()
        if not ok:
            return None
        return frame

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class ArucoVisionTracker:
    def __init__(self, vision_dim):
        self.vision_dim = int(vision_dim)
        self.detector = init_aruco_detector() if self.vision_dim > 0 else None
        self.history = {name: [] for name in OBJECT_ORDER}
        self.missing_counts = {name: 0 for name in OBJECT_ORDER}

    def _is_valid_xy(self, x, y):
        return np.isfinite(x) and np.isfinite(y) and 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0

    def _predict_from_history(self, name):
        hist = self.history[name]
        missing_count = max(int(self.missing_counts[name]), 1)

        # Decay velocity or cap extrapolation count to avoid runaway predictions
        if missing_count > 5:
            if len(hist) > 0:
                last = hist[-1]
                return float(last[0]), float(last[1])
            return -1.0, -1.0

        if len(hist) >= 2:
            prev = hist[-2]
            last = hist[-1]
            velocity = last - prev
            pred = last + velocity * missing_count
            pred = np.clip(pred, 0.0, 1.0)
            return float(pred[0]), float(pred[1])

        if len(hist) == 1:
            last = hist[-1]
            return float(last[0]), float(last[1])

        return -1.0, -1.0


    def update(self, raw_visual_state):
        if self.vision_dim <= 0:
            return np.zeros((0,), dtype=np.float32)

        if raw_visual_state is None:
            raw_visual_state = make_missing_vision_state(VISION_FEATURE_DIM)

        raw_visual_state = np.asarray(raw_visual_state, dtype=np.float32).reshape(-1)
        if raw_visual_state.shape[0] < VISION_FEATURE_DIM:
            pad = make_missing_vision_state(VISION_FEATURE_DIM - raw_visual_state.shape[0])
            raw_visual_state = np.concatenate([raw_visual_state, pad], axis=0)

        out = []

        for obj_idx, name in enumerate(OBJECT_ORDER):
            base = obj_idx * 3
            x = float(raw_visual_state[base])
            y = float(raw_visual_state[base + 1])
            detected = float(raw_visual_state[base + 2])

            if detected >= 0.5 and self._is_valid_xy(x, y):
                xy = np.asarray([x, y], dtype=np.float32)
                self.history[name].append(xy)
                self.history[name] = self.history[name][-2:]
                self.missing_counts[name] = 0
                out.extend([x, y, 1.0])
            else:
                self.missing_counts[name] += 1
                pred_x, pred_y = self._predict_from_history(name)
                if self._is_valid_xy(pred_x, pred_y):
                    out.extend([pred_x, pred_y, 0.0])
                else:
                    out.extend([-1.0, -1.0, 0.0])

        out = np.asarray(out, dtype=np.float32)

        if self.vision_dim < out.shape[0]:
            return out[:self.vision_dim]

        if self.vision_dim > out.shape[0]:
            pad = np.zeros(self.vision_dim - out.shape[0], dtype=np.float32)
            return np.concatenate([out, pad], axis=0)

        return out

    def update_from_frame(self, frame):
        raw_visual_state = extract_aruco_visual_state(frame, self.detector)
        return self.update(raw_visual_state)


def get_realtime_vision_state(obs, vision_tracker, camera_reader=None):
    if vision_tracker is None or vision_tracker.vision_dim <= 0:
        return np.zeros((0,), dtype=np.float32)

    frame = get_frame_from_obs(obs)

    if frame is None and camera_reader is not None:
        frame = camera_reader.read()

    return vision_tracker.update_from_frame(frame)


def build_state_for_inference(joint_state, norm_stats, vision_state=None):
    joint_state = np.asarray(joint_state, dtype=np.float32).reshape(-1)

    state_dim = norm_stats["state_dim"]

    if joint_state.shape[0] >= state_dim:
        return joint_state[:state_dim]

    vision_dim = state_dim - joint_state.shape[0]

    if vision_state is None:
        vision_state = make_missing_vision_state(vision_dim)
    else:
        vision_state = np.asarray(vision_state, dtype=np.float32).reshape(-1)
        if vision_state.shape[0] < vision_dim:
            pad = make_missing_vision_state(vision_dim - vision_state.shape[0])
            vision_state = np.concatenate([vision_state, pad], axis=0)
        elif vision_state.shape[0] > vision_dim:
            vision_state = vision_state[:vision_dim]

    return np.concatenate([joint_state, vision_state], axis=0).astype(np.float32)


def clip_action(pred_action):
    pred_action = np.asarray(pred_action, dtype=np.float32).copy()

    if pred_action.shape[0] >= 6:
        pred_action[0] = np.clip(pred_action[0], -180.0, 180.0)
        pred_action[1] = np.clip(pred_action[1], -180.0, 180.0)
        pred_action[2] = np.clip(pred_action[2], -180.0, 180.0)
        pred_action[3] = np.clip(pred_action[3], -180.0, 180.0)
        pred_action[4] = np.clip(pred_action[4], -180.0, 180.0)
        pred_action[5] = np.clip(pred_action[5], 0.0, 100.0)

    return pred_action


def run_dry(parsed_actions, model, norm_stats, device, stir_seconds):
    print("\n[DRY-RUN] 가상 제어 루프 시작")

    fps = 30
    current_virtual_joints = np.zeros(6, dtype=np.float32)

    for act in parsed_actions:
        subgoal_idx = act["index"]
        steps_to_run = stir_seconds * fps if subgoal_idx == 9 else DEFAULT_SUBGOAL_STEPS[subgoal_idx]

        print(f"\n▶️ [DRY-RUN Subgoal {subgoal_idx}] {SUBGOAL_DISPLAY[act['label']]}")
        print(f"   args: {act['arguments']}")

        for step in [0, 1, steps_to_run - 1]:
            if step >= steps_to_run:
                continue

            state_vec = build_state_for_inference(current_virtual_joints, norm_stats)

            pred_action = predict_action(
                model=model,
                norm_stats=norm_stats,
                state_vec=state_vec,
                subgoal_idx=subgoal_idx,
                device=device,
            )

            pred_action = clip_action(pred_action)
            current_virtual_joints = pred_action[:6].astype(np.float32)

            print(f"   step {step+1:4d}/{steps_to_run:4d} | action={pred_action.round(3)}")

    print("\n[DRY-RUN SUCCESS] 완료")


def run_robot(parsed_actions, model, norm_stats, device, stir_seconds, port="COM4", vision_camera_index=DEFAULT_VISION_CAMERA_INDEX):
    if not LEROBOT_AVAILABLE:
        print("[ERROR] LeRobot import 실패. --dry-run 모드로 먼저 확인하세요.")
        return

    robot_cfg = SO100FollowerConfig(port=port)
    robot_cfg.cameras = {}
    robot = make_robot_from_config(robot_cfg)

    print("\n--------------------------------------------------")
    print("[SAFETY] 로봇 시작 전 초기 위치와 주변 장애물을 확인하세요.")
    print("[SAFETY] 중단하려면 Ctrl + C를 누르세요.")
    print("--------------------------------------------------")

    for c in range(5, 0, -1):
        print(f"로봇 작동 {c}초 전...")
        time.sleep(1.0)

    robot.connect()

    try:
        fps = 30
        init_obs = robot.get_observation()
        current_virtual_joints = get_joint_state_from_obs(init_obs)

        vision_dim = max(norm_stats["state_dim"] - current_virtual_joints.shape[0], 0)
        vision_tracker = ArucoVisionTracker(vision_dim)
        camera_reader = OpenCVCameraReader(vision_camera_index) if vision_dim > 0 else None
        if vision_dim > 0:
            print(f"[INFO] Real-time ArUco vision enabled: vision_dim={vision_dim}")

        for act in parsed_actions:
            subgoal_idx = act["index"]
            steps_to_run = stir_seconds * fps if subgoal_idx == 9 else DEFAULT_SUBGOAL_STEPS[subgoal_idx]

            print("\n==================================================")
            print(f"▶️ [Subgoal {subgoal_idx}] {SUBGOAL_DISPLAY[act['label']]}")
            print(f"args: {act['arguments']}")
            print("==================================================")

            for step in range(steps_to_run):
                start_time = time.perf_counter()

                obs = robot.get_observation()
                joint_state = get_joint_state_from_obs(obs)
                vision_state = get_realtime_vision_state(obs, vision_tracker, camera_reader)
                state_vec = build_state_for_inference(joint_state, norm_stats, vision_state=vision_state)

                pred_action = predict_action(
                    model=model,
                    norm_stats=norm_stats,
                    state_vec=state_vec,
                    subgoal_idx=subgoal_idx,
                    device=device,
                )

                pred_action = clip_action(pred_action)

                action_dict = {

                    name: float(val)
                    for name, val in zip(ACTION_NAMES, pred_action[:6])
                }

                robot.send_action(action_dict)

                if (step + 1) % 50 == 0 or step == steps_to_run - 1:
                    print(
                        f"   progress: {step+1:4d}/{steps_to_run:4d} "
                        f"({(step+1)/steps_to_run*100:5.1f}%)"
                    )

                dt_s = time.perf_counter() - start_time
                precise_sleep(max(1.0 / fps - dt_s, 0.0))

        print("\n🎉 모든 subgoal sequence 완료")

    except KeyboardInterrupt:
        print("\n[STOP] 사용자 중단")
    finally:
        if "camera_reader" in locals() and camera_reader is not None:
            camera_reader.release()
        robot.disconnect()
        print("로봇 연결 해제 완료")


def main():
    print("==================================================")
    print("HSG-BC Integrated Inference System")
    print("==================================================")

    dry_run = "--dry-run" in sys.argv
    if dry_run:
        sys.argv.remove("--dry-run")
        print("[DRY-RUN] 하드웨어 미연결 테스트 모드")

    port = "COM4"
    if "--port" in sys.argv:
        idx = sys.argv.index("--port")
        if idx + 1 < len(sys.argv):
            port = sys.argv[idx + 1]
            del sys.argv[idx:idx + 2]

    vision_camera_index = DEFAULT_VISION_CAMERA_INDEX
    if "--vision-camera-index" in sys.argv:
        idx = sys.argv.index("--vision-camera-index")
        if idx + 1 < len(sys.argv):
            vision_camera_index = int(sys.argv[idx + 1])
            del sys.argv[idx:idx + 2]

    if len(sys.argv) > 1:
        user_command = " ".join(sys.argv[1:])
    else:
        user_command = input("자연어 명령 입력: ").strip()
        if not user_command:
            user_command = "비커 A에 있는 시약을 비커 B에 붓고, 유리 막대로 5초 동안 섞어줘"

    parsed_actions = generate_robot_plan(user_command)

    if not parsed_actions:
        print("[ERROR] LLM plan 생성 실패")
        return

    if len(parsed_actions) != 12:
        print(f"[ERROR] subgoal 개수 오류: {len(parsed_actions)}개 생성됨. 12개 필요.")
        for i, act in enumerate(parsed_actions, 1):
            print(f"{i}. {act['label']} {act['arguments']}")
        return

    print("\n[Final Subgoal Plan]")
    for i, act in enumerate(parsed_actions, 1):
        print(f"{i:02d}. {SUBGOAL_DISPLAY[act['label']]} | {act['arguments']}")

    stir_seconds = extract_stir_seconds(parsed_actions, default_seconds=5)
    print(f"\n[INFO] Stir duration: {stir_seconds} sec")

    model_path = "mlp_low_level_policy_final.pth"
    if not os.path.exists(model_path):
        model_path = "mlp_low_level_policy.pth"
    if not os.path.exists(model_path):
        model_path = "mlp_policy.pth"

    if not os.path.exists(model_path):
        print(f"[ERROR] 모델 가중치 파일 없음: {model_path}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")
    print(f"[INFO] Loading model: {model_path}")

    model, norm_stats = load_policy(model_path, device)

    print("[SUCCESS] Model loaded")
    print(f"[INFO] input_dim={norm_stats['input_dim']}")
    print(f"[INFO] state_dim={norm_stats['state_dim']}")
    print(f"[INFO] subgoal_dim={norm_stats['subgoal_dim']}")
    print(f"[INFO] output_dim={norm_stats['output_dim']}")

    if dry_run:
        run_dry(parsed_actions, model, norm_stats, device, stir_seconds)
    else:
        run_robot(parsed_actions, model, norm_stats, device, stir_seconds, port=port, vision_camera_index=vision_camera_index)


if __name__ == "__main__":
    main()