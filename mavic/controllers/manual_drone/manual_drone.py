
import os
import json
import time

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F

from controller import Robot


# ---------------- CONFIGURATION ----------------

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

MODEL_PATH = os.path.join(BASE_DIR, "models", "best_val.pt")
CONFIG_PATH = os.path.join(BASE_DIR, "models", "deploy.json")

# ---------------- CNN ARCHITECTURE ----------------

class CoarseDepthNet(nn.Module):

    def __init__(self, p_drop=0.5, out_hw=(55, 74), in_hw=(228, 304)):
        super().__init__()

        self.out_hw = out_hw

        def blk(i, o, k, st=1, pad=0, pool=False):
            layers = [
                nn.Conv2d(i, o, k, st, pad),
                nn.BatchNorm2d(o),
                nn.ReLU(True)
            ]

            if pool:
                layers.append(nn.MaxPool2d(2))

            return layers

        self.features = nn.Sequential(
            *blk(3, 96, 11, 4, 0, True),
            *blk(96, 256, 5, 1, 2, True),
            *blk(256, 384, 3, 1, 1),
            *blk(384, 384, 3, 1, 1),
            *blk(384, 256, 3, 1, 1, True)
        )

        with torch.no_grad():
            flat = self.features(
                torch.zeros(1, 3, *in_hw)
            ).numel()

        self.fc1 = nn.Linear(flat, 4096)
        self.drop = nn.Dropout(p_drop)
        self.fc2 = nn.Linear(4096, out_hw[0] * out_hw[1])

    def forward(self, x):
        x = self.features(x).flatten(1)
        x = self.fc2(self.drop(F.relu(self.fc1(x))))
        return x.view(-1, *self.out_hw)


# ---------------- LOAD MODEL ----------------

print("\n========== CNN DRONE CONTROLLER ==========")

with open(CONFIG_PATH, "r") as f:
    config = json.load(f)

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print("Using device:", device)

model = CoarseDepthNet(
    p_drop=0.5,
    out_hw=(config["out_h"], config["out_w"]),
    in_hw=(config["in_h"], config["in_w"])
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(checkpoint, strict=True)
model.to(device)
model.eval()

print("CNN weights loaded successfully!")


# ---------------- WEBOTS CAMERA ----------------

robot = Robot()
timestep = int(robot.getBasicTimeStep())

camera = robot.getDevice("camera")
camera.enable(timestep)

camera_width = camera.getWidth()
camera_height = camera.getHeight()

print("Camera initialized:", camera_width, "x", camera_height)
print("Drone movement disabled for perception testing.")


# ---------------- IMAGE PREPROCESSING ----------------

mean = np.array(config["mean"], dtype=np.float32).reshape(1, 1, 3)
std = np.array(config["std"], dtype=np.float32).reshape(1, 1, 3)

input_width = config["in_w"]
input_height = config["in_h"]


def preprocess_image(image):

    # Webots camera image is BGRA
    image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)

    image = cv2.resize(
        image,
        (input_width, input_height),
        interpolation=cv2.INTER_LINEAR
    )

    image = image.astype(np.float32) / 255.0

    image = (image - mean) / std

    image = np.transpose(image, (2, 0, 1))

    tensor = torch.from_numpy(
        np.ascontiguousarray(image)
    ).unsqueeze(0)

    return tensor.to(device)


# ---------------- DEPTH PREDICTION ----------------

frame_count = 0
last_inference_time = 0

while robot.step(timestep) != -1:

    raw_image = camera.getImage()

    if raw_image is None:
        continue

    frame_count += 1

    # Run CNN every 3 simulation frames
    if frame_count % 3 != 0:
        continue

    image = np.frombuffer(
        raw_image,
        dtype=np.uint8
    ).reshape((camera_height, camera_width, 4))

    input_tensor = preprocess_image(image)

    start_time = time.time()

    with torch.no_grad():

        log_depth = model(input_tensor)

        # Model predicts log-depth
        predicted_depth = torch.exp(log_depth)

    depth = predicted_depth.squeeze().cpu().numpy()

    inference_time = time.time() - start_time

    # Normalize only for visualization
    depth_display = cv2.normalize(
        depth,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)

    depth_colormap = cv2.applyColorMap(
        depth_display,
        cv2.COLORMAP_MAGMA
    )

    cv2.imshow("CNN Predicted Depth", depth_colormap)

    cv2.imshow(
        "Webots Drone Camera",
        cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    )

    print(
        f"Frame: {frame_count} | "
        f"Inference: {inference_time:.3f}s | "
        f"Depth output: {depth.shape}"
    )

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

cv2.destroyAllWindows()

