import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import shutil


MODEL_DIR = Path(
    "/opt/ros/humble/share/turtlebot3_gazebo/models"
)

DEFAULT_MAP_DIR = Path(
    "/opt/ros/humble/share/turtlebot3_navigation2/map"
)

MAP_DIR = (
    Path(__file__).resolve().parents[1]
    / "config"
    / "maps"
)

RESOLUTION = 0.05

FREE = 254
OCCUPIED = 0
UNKNOWN = 205


def read_pose(element):
    return [
        float(value)
        for value in element.findtext(
            "pose", "0 0 0 0 0 0"
        ).split()
    ]


def compose_pose(parent, child):
    px, py, pyaw = parent
    cx, cy, cyaw = child

    x = px + math.cos(pyaw) * cx - math.sin(pyaw) * cy
    y = py + math.sin(pyaw) * cx + math.cos(pyaw) * cy

    return x, y, pyaw + cyaw


def planar_pose(element):
    pose = read_pose(element)
    return pose[0], pose[1], pose[5]


def load_boxes(model_path):
    root = ET.parse(model_path).getroot()
    boxes = []

    for model in root.findall("model"):
        model_pose = planar_pose(model)

        for link in model.findall("link"):
            link_pose = compose_pose(
                model_pose,
                planar_pose(link),
            )

            for collision in link.findall("collision"):
                size = collision.findtext(
                    "geometry/box/size"
                )

                if size is None:
                    raise ValueError(
                        f"Unsupported collision: "
                        f"{collision.get('name')}"
                    )

                pose = compose_pose(
                    link_pose,
                    planar_pose(collision),
                )

                sx, sy, sz = map(float, size.split())

                boxes.append({
                    "x": pose[0],
                    "y": pose[1],
                    "yaw": pose[2],
                    "size_x": sx,
                    "size_y": sy,
                })

    return boxes


def create_grid(bounds):
    xmin, xmax, ymin, ymax = bounds

    width = round((xmax - xmin) / RESOLUTION)
    height = round((ymax - ymin) / RESOLUTION)

    grid = np.full(
        (height, width),
        FREE,
        dtype=np.uint8,
    )

    xs = xmin + (
        np.arange(width) + 0.5
    ) * RESOLUTION

    ys = ymax - (
        np.arange(height) + 0.5
    ) * RESOLUTION

    X, Y = np.meshgrid(xs, ys)

    return grid, X, Y


def draw_box(grid, X, Y, box):
    dx = X - box["x"]
    dy = Y - box["y"]

    yaw = box["yaw"]

    local_x = (
        math.cos(yaw) * dx
        + math.sin(yaw) * dy
    )

    local_y = (
        -math.sin(yaw) * dx
        + math.cos(yaw) * dy
    )

    mask = (
        (np.abs(local_x) <= box["size_x"] / 2)
        & (np.abs(local_y) <= box["size_y"] / 2)
    )

    grid[mask] = OCCUPIED


def save_map(name, grid, bounds):
    MAP_DIR.mkdir(parents=True, exist_ok=True)

    pgm_path = MAP_DIR / f"{name}.pgm"
    yaml_path = MAP_DIR / f"{name}.yaml"

    height, width = grid.shape
    xmin, _, ymin, _ = bounds

    with pgm_path.open("wb") as f:
        f.write(
            f"P5\n{width} {height}\n255\n".encode()
        )
        f.write(grid.tobytes())

    yaml_content = (
        f"image: {name}.pgm\n"
        f"resolution: {RESOLUTION}\n"
        f"origin: [{xmin}, {ymin}, 0.0]\n"
        "negate: 0\n"
        "occupied_thresh: 0.65\n"
        "free_thresh: 0.196\n"
    )

    yaml_path.write_text(yaml_content)

    print(f"Map saved: {pgm_path}")
    print(f"Config saved: {yaml_path}")
    print(f"Map size: {width} x {height}")


def generate_dqn_stage4():
    bounds = (-3.0, 3.0, -3.0, 3.0)

    model_paths = [
        MODEL_DIR
        / "turtlebot3_dqn_world/model.sdf",

        MODEL_DIR
        / "turtlebot3_dqn_world/inner_walls/model.sdf",
    ]

    grid, X, Y = create_grid(bounds)

    # Mark the area outside the enclosing walls as unknown.
    outside = (
        (np.abs(X) > 2.5)
        | (np.abs(Y) > 2.5)
    )

    grid[outside] = UNKNOWN

    boxes = []

    for path in model_paths:
        boxes.extend(load_boxes(path))

    for box in boxes:
        draw_box(grid, X, Y, box)

    print(f"Static obstacles: {len(boxes)}")

    save_map("dqn_stage4", grid, bounds)

def generate_empty():
    bounds = (-5.0, 5.0, -5.0, 5.0)

    grid, _, _ = create_grid(bounds)

    save_map("empty", grid, bounds)

def generate_turtlebot3_world():
    MAP_DIR.mkdir(parents=True, exist_ok=True)

    shutil.copyfile(
        DEFAULT_MAP_DIR / "map.pgm",
        MAP_DIR / "turtlebot3_world.pgm",
    )

    yaml_content = (
        DEFAULT_MAP_DIR / "map.yaml"
    ).read_text()

    yaml_content = yaml_content.replace(
        "image: map.pgm",
        "image: turtlebot3_world.pgm",
    )

    yaml_path = MAP_DIR / "turtlebot3_world.yaml"
    yaml_path.write_text(yaml_content)

    print("Map saved:", MAP_DIR / "turtlebot3_world.pgm")
    print("Config saved:", yaml_path)

if __name__ == "__main__":
    generate_dqn_stage4()
    generate_empty()
    generate_turtlebot3_world()