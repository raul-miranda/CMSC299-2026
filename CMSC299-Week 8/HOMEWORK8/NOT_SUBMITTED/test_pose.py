import os
import mediapipe as mp

print("Step 1: MediaPipe imported", flush=True)
print("Version:", mp.__version__, flush=True)

model_path = "pose_landmarker_lite.task"

print("Step 2: Model exists:",
      os.path.isfile(model_path), flush=True)

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions

print("Step 3: Creating options", flush=True)

options = PoseLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=model_path
    ),
    running_mode=mp.tasks.vision.RunningMode.IMAGE,
    num_poses=1
)

print("Step 4: Initializing Pose Landmarker", flush=True)

with PoseLandmarker.create_from_options(options) as landmarker:
    print("SUCCESS: Pose Landmarker initialized!", flush=True)

print("Step 5: Finished normally", flush=True)