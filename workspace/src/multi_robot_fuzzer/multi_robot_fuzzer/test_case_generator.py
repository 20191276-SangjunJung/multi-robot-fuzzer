import math
import random
from pathlib import Path
from collections import deque

import numpy as np
import yaml


WORLD_CONFIGS = {
    "empty": {
        "spawn_regions": [
            {"x_min": -3.0, "x_max": 3.0,
             "y_min": -3.0, "y_max": 3.0},
        ],
    },
    "turtlebot3_world": {
        "spawn_regions": [
            {"x_min": -3.0, "x_max": -2.3,
             "y_min": -1.5, "y_max": 1.5},
            {"x_min": 2.3, "x_max": 3.0,
             "y_min": -1.5, "y_max": 1.5},
        ],
    },
    "dqn_stage4": {
        "spawn_regions": [
            {"x_min": -1.5, "x_max": 1.5,
             "y_min": -1.5, "y_max": 1.5},
        ],
    },
    "house": {
        "spawn_regions": [
            {"x_min": -4.5, "x_max": -2.0,
             "y_min": -3.3, "y_max": -2.3},
            {"x_min": 0.0, "x_max": 4.3,
             "y_min": -4.5, "y_max": -1.0},
            {"x_min": 3.0, "x_max": 6.5,
             "y_min": 0.5, "y_max": 2.2},
        ],
    },
}

MISSION_NAMES = [
    "navigation",
    "leader_follower",
    "formation_navigation",
    "formation_obstacle_avoidance",
    "exploration",
    "search",
    "rendezvous",
]

APPLICATION_MISSIONS = {
    "internal": MISSION_NAMES,
    "nav2": [
        "navigation",
        "target_defined",
    ],
}

APPLICATION_WORLDS = {
    "internal": list(WORLD_CONFIGS.keys()),
    "nav2": [
        "turtlebot3_world",
    ],
}

NETWORK_FAULT_TYPES = [
    "delay",
    "packet_loss",
    "jitter",
    "interruption",
    "reordering",
]

NETWORK_TARGET_TOPICS = [
    "odom",
    "cmd_vel",
]

NETWORK_DELAY_RANGE = (0.0, 500.0)
NETWORK_LOSS_RANGE = (0.0, 0.75)
NETWORK_JITTER_RANGE = (0.0, 500.0)
NETWORK_INTERRUPTION_RANGE = (0.5, 5.0)
NETWORK_REORDERING_RANGE = (0.0, 0.5)

NETWORK_START_TIME_RANGE = (0.0, 10.0)
NETWORK_DURATION_RANGE = (2.0, 10.0)
NETWORK_FINITE_PROBABILITY = 0.2

MIN_GOAL_DISTANCE = 0.8
MIN_ROBOT_DISTANCE = 0.5

MAP_DIR = Path(__file__).resolve().parent.parent / "config" / "maps"
MAP_CLEARANCE = 0.15


class TestCaseGenerator:

    def generate_position(self, region):
        return {
            "x": round(random.uniform(
                region["x_min"], region["x_max"]), 2),
            "y": round(random.uniform(
                region["y_min"], region["y_max"]), 2),
        }

    def distance(self, a, b):
        return math.hypot(
            a["x"] - b["x"],
            a["y"] - b["y"],
        )

    def generate_spawn(self, position, yaw=None):
        return {
            "x": position["x"],
            "y": position["y"],
            "yaw": round(
                random.uniform(-math.pi, math.pi)
                if yaw is None else yaw, 2
            ),
        }

    def generate_spawn_and_goal(self, world):
        region = random.choice(
            WORLD_CONFIGS[world]["spawn_regions"]
        )

        for _ in range(1000):
            start = self.generate_position(region)
            goal = self.generate_position(region)

            if self.distance(start, goal) >= MIN_GOAL_DISTANCE:
                return self.generate_spawn(start), goal

        raise ValueError(
            f"Cannot generate spawn and goal in {world}"
        )

    def generate_map_spawn_and_goal(self, world):
        map_path = MAP_DIR / f"{world}.yaml"

        with map_path.open() as f:
            config = yaml.safe_load(f)

        image_path = map_path.parent / config["image"]
        resolution = config["resolution"]
        origin_x, origin_y, origin_yaw = config["origin"]

        if origin_yaw != 0.0:
            raise ValueError("Rotated maps are not supported")

        with image_path.open("rb") as f:
            if f.readline().strip() != b"P5":
                raise ValueError("Unsupported PGM format")

            line = f.readline()
            while line.startswith(b"#"):
                line = f.readline()

            width, height = map(int, line.split())
            maxval = int(f.readline())

            if maxval != 255:
                raise ValueError("Unsupported PGM depth")

            image = np.frombuffer(
                f.read(), dtype=np.uint8
            ).reshape(height, width)

        occupancy = image.astype(float) / 255.0

        if not config.get("negate", 0):
            occupancy = 1.0 - occupancy

        free = occupancy < config["free_thresh"]

        radius = math.ceil(MAP_CLEARANCE / resolution)

        padded = np.pad(
            free, radius, constant_values=False
        )
        valid = free.copy()

        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if dx * dx + dy * dy <= radius * radius:
                    valid &= padded[
                        radius + dy:radius + dy + height,
                        radius + dx:radius + dx + width
                    ]

        candidates = [
            tuple(map(int, cell))
            for cell in np.argwhere(valid)
        ]

        if not candidates:
            raise ValueError(f"No valid positions in {world}")

        def to_position(cell):
            row, col = cell

            return {
                "x": origin_x + (col + 0.5) * resolution,
                "y": origin_y + (height - row - 0.5) * resolution,
            }

        for _ in range(100):
            start_cell = random.choice(candidates)
            start = to_position(start_cell)

            visited = {start_cell}
            queue = deque([start_cell])
            goals = []

            while queue:
                row, col = queue.popleft()
                position = to_position((row, col))

                if self.distance(start, position) >= MIN_GOAL_DISTANCE:
                    goals.append(position)

                for dr, dc in [
                    (-1, 0), (1, 0), (0, -1), (0, 1)
                ]:
                    nr, nc = row + dr, col + dc

                    if (
                        0 <= nr < height
                        and 0 <= nc < width
                        and valid[nr, nc]
                        and (nr, nc) not in visited
                    ):
                        visited.add((nr, nc))
                        queue.append((nr, nc))

            if goals:
                goal = random.choice(goals)
                return self.generate_spawn(start), goal

        raise ValueError(
            f"Cannot generate valid map positions in {world}"
        )

    def generate_robot_positions(self, world, count):
        regions = WORLD_CONFIGS[world]["spawn_regions"]

        positions = []

        for _ in range(count):
            for _ in range(1000):
                region = random.choice(regions)
                position = self.generate_position(region)

                if all(
                    self.distance(position, existing)
                    >= MIN_ROBOT_DISTANCE
                    for existing in positions
                ):
                    positions.append(position)
                    break
            else:
                raise ValueError(
                    f"Cannot place {count} robots in {world}"
                )

        return positions

    def make_robot(self, name, position, yaw=None):
        return {
            "name": name,
            "spawn": self.generate_spawn(position, yaw),
        }

    def make_behavior(self, kind, robot=None, **parameters):
        behavior = {
            "type": kind,
            "parameters": parameters,
        }

        if robot is not None:
            behavior["robot"] = robot

        return behavior

    def generate_navigation(self, world):
        spawn, goal = self.generate_spawn_and_goal(world)

        robots = [
            {"name": "tb0_1", "spawn": spawn}
        ]

        behaviors = [
            self.make_behavior(
                "move_to_goal", "tb0_1",
                goal_x=goal["x"],
                goal_y=goal["y"],
            )
        ]

        return robots, behaviors

    def generate_nav2_navigation(self, world):
        spawn, goal = self.generate_map_spawn_and_goal(world)

        robots = [
            {
                "name": "tb0_1",
                "spawn": spawn,
            }
        ]

        parameters = {
            "robot": "tb0_1",
            "goal_x": goal["x"],
            "goal_y": goal["y"],
            "goal_yaw": 0.0,
        }

        return robots, parameters

    def generate_leader_follower(self, world):
        spawn, goal = self.generate_spawn_and_goal(world)

        leader_position = {
            "x": spawn["x"],
            "y": spawn["y"],
        }

        regions = WORLD_CONFIGS[world]["spawn_regions"]

        for _ in range(1000):
            region = random.choice(regions)
            follower_position = self.generate_position(region)

            if (
                MIN_ROBOT_DISTANCE
                <= self.distance(
                    leader_position, follower_position
                )
                <= 1.2
            ):
                break
        else:
            raise ValueError(
                "Cannot generate leader-follower positions"
            )

        robots = [
            {"name": "tb0_0", "spawn": spawn},
            self.make_robot("tb0_1", follower_position),
        ]

        behaviors = [
            self.make_behavior(
                "move_to_goal", "tb0_0",
                goal_x=goal["x"],
                goal_y=goal["y"],
            ),
            self.make_behavior(
                "follow", "tb0_1",
                leader_name="tb0_0",
                follower_name="tb0_1",
                follow_distance=0.8,
            ),
        ]

        return robots, behaviors

    def generate_formation(self, world, avoidance=False):
        # Use a shared orientation for the initial V formation.
        regions = WORLD_CONFIGS[world]["spawn_regions"]
        spacing = 0.8

        for _ in range(1000):
            region = random.choice(regions)
            leader = self.generate_position(region)

            yaw = random.uniform(-math.pi, math.pi)

            offsets = [
                (-spacing, spacing),
                (-spacing, -spacing),
            ]

            follower_positions = []

            for dx, dy in offsets:
                x = leader["x"] + (
                    dx * math.cos(yaw)
                    - dy * math.sin(yaw)
                )
                y = leader["y"] + (
                    dx * math.sin(yaw)
                    + dy * math.cos(yaw)
                )

                follower_positions.append({
                    "x": round(x, 2),
                    "y": round(y, 2),
                })

            # Ensure all robots start inside a known region.
            if not all(
                any(
                    r["x_min"] <= p["x"] <= r["x_max"]
                    and r["y_min"] <= p["y"] <= r["y_max"]
                    for r in regions
                )
                for p in [leader] + follower_positions
            ):
                continue

            goal = self.generate_position(region)

            if self.distance(leader, goal) >= MIN_GOAL_DISTANCE:
                break
        else:
            raise ValueError(
                f"Cannot generate formation in {world}"
            )

        follower_names = ["tb0_1", "tb0_2"]

        robots = [
            self.make_robot("tb0_0", leader, yaw),
            self.make_robot(
                "tb0_1", follower_positions[0], yaw
            ),
            self.make_robot(
                "tb0_2", follower_positions[1], yaw
            ),
        ]

        behaviors = [
            self.make_behavior(
                "move_to_goal", "tb0_0",
                goal_x=goal["x"],
                goal_y=goal["y"],
            ),
            self.make_behavior(
                "maintain_formation",
                leader_name="tb0_0",
                follower_names=follower_names,
                spacing=spacing,
            ),
        ]

        if avoidance:
            behaviors.append(
                self.make_behavior(
                    "avoid_obstacle",
                    robots=["tb0_0"] + follower_names,
                )
            )

        return robots, behaviors

    def generate_exploration(self, world, search=False):
        regions = WORLD_CONFIGS[world]["spawn_regions"]
        region = random.choice(regions)

        spawn_position = self.generate_position(region)
        waypoint_count = random.randint(2, 4)

        waypoints = []
        previous = spawn_position

        for _ in range(waypoint_count):
            for _ in range(1000):
                point = self.generate_position(region)

                if self.distance(previous, point) >= 0.5:
                    waypoints.append(point)
                    previous = point
                    break
            else:
                raise ValueError(
                    "Cannot generate exploration waypoints"
                )

        robots = [
            self.make_robot("tb0_1", spawn_position)
        ]

        behaviors = [
            self.make_behavior(
                "explore_area", "tb0_1",
                waypoints=waypoints,
                mode="coverage" if not search else "waypoint",
                target_coverage=0.75,
                timeout=90.0,
                goal_timeout=25.0,
            ),
            self.make_behavior(
                "avoid_obstacle", "tb0_1",
            ),
        ]

        if search:
            # Target is placed near one generated waypoint.
            target = random.choice(waypoints)

            behaviors.append(
                self.make_behavior(
                    "search_target", "tb0_1",
                    target_x=target["x"],
                    target_y=target["y"],
                    detection_range=0.5,
                )
            )

        return robots, behaviors

    def generate_rendezvous(self, world):
        count = random.randint(2, 3)
        regions = WORLD_CONFIGS[world]["spawn_regions"]

        region = random.choice(regions)

        for _ in range(1000):
            goal = self.generate_position(region)

            positions = []
            for _ in range(count):
                for _ in range(1000):
                    point = self.generate_position(region)

                    if (
                        self.distance(point, goal)
                        >= MIN_GOAL_DISTANCE
                        and all(
                            self.distance(point, p)
                            >= MIN_ROBOT_DISTANCE
                            for p in positions
                        )
                    ):
                        positions.append(point)
                        break
                else:
                    break

            if len(positions) == count:
                break
        else:
            raise ValueError(
                f"Cannot generate rendezvous in {world}"
            )

        robots = []
        behaviors = []
        robot_names = []

        for index, position in enumerate(positions):
            name = f"tb0_{index}"
            robot_names.append(name)

            robots.append(
                self.make_robot(name, position)
            )

            behaviors.append(
                self.make_behavior(
                    "move_to_goal", name,
                    goal_x=goal["x"],
                    goal_y=goal["y"],
                )
            )

        behaviors.append(
            self.make_behavior(
                "avoid_obstacle",
                robots=robot_names,
            )
        )

        return robots, behaviors


    def add_imu_faults(
        self,
        test_case,
        amplitude,
        frequency,
        start_time,
    ):
        faults = test_case.setdefault("faults", [])

        # Prevent duplicate IMU faults when called again.
        faults[:] = [
            fault for fault in faults
            if not (
                fault.get("domain") == "sensor"
                and fault.get("sensor") == "imu"
            )
        ]

        for robot in test_case["scenario"]["robots"]:
            faults.append({
                "domain": "sensor",
                "sensor": "imu",
                "type": "acoustic",
                "target": robot["name"],
                "parameters": {
                    "amplitude": amplitude,
                    "frequency": frequency,
                    "start_time": start_time,
                },
            })

        return test_case

    def add_lidar_faults(
        self,
        test_case,
        attack_type,
        sector,
        attack_angle,
        angular_width,
        ghost_distance,
        start_time,
    ):
        if attack_type not in ("ghost", "removal"):
            raise ValueError(
                f"Unsupported LiDAR attack type: {attack_type}"
            )

        faults = test_case.setdefault("faults", [])

        faults[:] = [
            fault for fault in faults
            if not (
                fault.get("domain") == "sensor"
                and fault.get("sensor") == "lidar"
            )
        ]

        parameters = {
            "sector": sector,
            "attack_angle": attack_angle,
            "angular_width": angular_width,
            "start_time": start_time,
        }

        if attack_type == "ghost":
            parameters["ghost_distance"] = ghost_distance

        for robot in test_case["scenario"]["robots"]:
            faults.append({
                "domain": "sensor",
                "sensor": "lidar",
                "type": attack_type,
                "target": robot["name"],
                "parameters": parameters.copy(),
            })

        return test_case

    def add_network_faults(
        self,
        test_case,
        attack_type=None,
        target_robot=None,
        target_topic=None,
        parameters=None,
    ):
        robots = test_case["scenario"]["robots"]
        robot_names = [robot["name"] for robot in robots]

        if attack_type is None:
            attack_type = random.choice(NETWORK_FAULT_TYPES)

        if attack_type not in NETWORK_FAULT_TYPES:
            raise ValueError(
                f"Unsupported network fault: {attack_type}"
            )

        if target_robot is None:
            target_robot = random.choice(robot_names)

        if target_robot not in robot_names:
            raise ValueError(
                f"Invalid target robot: {target_robot}"
            )

        if target_topic is None:
            target_topic = random.choice(NETWORK_TARGET_TOPICS)

        if target_topic not in NETWORK_TARGET_TOPICS:
            raise ValueError(
                f"Invalid target topic: {target_topic}"
            )

        params = dict(parameters or {})

        # Sample attack-specific parameters.
        if attack_type == "delay":
            if "delay_ms" not in params:
                params["delay_ms"] = random.uniform(
                    *NETWORK_DELAY_RANGE
                )

        elif attack_type == "packet_loss":
            if "loss_probability" not in params:
                params["loss_probability"] = random.uniform(
                    *NETWORK_LOSS_RANGE
                )

        elif attack_type == "jitter":
            if "jitter_ms" not in params:
                params["jitter_ms"] = random.uniform(
                    *NETWORK_JITTER_RANGE
                )

        elif attack_type == "reordering":
            if "reorder_probability" not in params:
                params["reorder_probability"] = random.uniform(
                    *NETWORK_REORDERING_RANGE
                )

        # Sample attack start time.
        if "start_time" not in params:
            params["start_time"] = random.uniform(
                *NETWORK_START_TIME_RANGE
            )

        # Sample attack duration.
        if "duration" not in params:
            if attack_type == "interruption":
                params["duration"] = random.uniform(
                    *NETWORK_INTERRUPTION_RANGE
                )
            elif random.random() < NETWORK_FINITE_PROBABILITY:
                params["duration"] = random.uniform(
                    *NETWORK_DURATION_RANGE
                )
            else:
                params["duration"] = None

        faults = test_case.setdefault("faults", [])

        # Remove previously generated network faults.
        faults[:] = [
            fault for fault in faults
            if fault.get("domain") != "network"
        ]

        faults.append({
            "domain": "network",
            "type": attack_type,
            "target": target_robot,
            "topic": target_topic,
            "parameters": params,
        })

        return test_case

    def generate_application(self, application, mission_name, world):
        if application == "nav2":
            if mission_name == "navigation":
                robots, parameters = (
                    self.generate_nav2_navigation(world)
                )
            elif mission_name == "target_defined":
                robots, _ = self.generate_nav2_navigation(world)

                parameters = {
                    "robot": robots[0]["name"],
                }
            else:
                raise ValueError(
                    f"Unsupported Nav2 mission: {mission_name}"
                )

        else:
            raise ValueError(
                f"Unsupported application: {application}"
            )

        return {
            "application": application,
            "scenario": {
                "world": world,
                "robots": robots,
            },
            "mission": {
                "name": mission_name,
                "parameters": parameters,
                "oracle": {
                    "position_tolerance": 0.25,
                    "yaw_tolerance": 0.25,
                },
            },
            "faults": [],
        }

    def generate(
        self,
        mission_name=None,
        world=None,
        application="internal",
    ):
        if application not in APPLICATION_MISSIONS:
            raise ValueError(
                f"Unknown application: {application}"
            )

        supported_missions = APPLICATION_MISSIONS[application]
        supported_worlds = APPLICATION_WORLDS[application]

        if mission_name is None:
            mission_name = random.choice([
                name for name in supported_missions
                if name != "target_defined"
            ])

        if mission_name not in supported_missions:
            raise ValueError(
                f"Unsupported mission for {application}: "
                f"{mission_name}"
            )

        if world is None:
            world = random.choice(supported_worlds)

        if world not in supported_worlds:
            raise ValueError(
                f"Unsupported world for {application}: {world}"
            )

        # External application
        if application != "internal":
            return self.generate_application(
                application,
                mission_name,
                world,
            )

        # Internal mission and behavior
        if mission_name == "navigation":
            robots, behaviors = self.generate_navigation(world)

        elif mission_name == "leader_follower":
            robots, behaviors = self.generate_leader_follower(world)

        elif mission_name == "formation_navigation":
            robots, behaviors = self.generate_formation(world)

        elif mission_name == "formation_obstacle_avoidance":
            robots, behaviors = self.generate_formation(
                world, avoidance=True
            )

        elif mission_name == "exploration":
            robots, behaviors = self.generate_exploration(world)

        elif mission_name == "search":
            robots, behaviors = self.generate_exploration(
                world, search=True
            )

        elif mission_name == "rendezvous":
            robots, behaviors = self.generate_rendezvous(world)

        mission = {
            "name": mission_name,
            "behaviors": behaviors,
        }

        if mission_name == "navigation":
            mission["oracle"] = {
                "position_tolerance": 0.1,
                "yaw_tolerance": None,
            }

        return {
            "application": application,
            "scenario": {
                "world": world,
                "robots": robots,
            },
            "mission": mission,
            "faults": [],
        }