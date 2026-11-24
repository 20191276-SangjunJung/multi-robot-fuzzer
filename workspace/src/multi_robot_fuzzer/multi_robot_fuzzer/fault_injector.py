import argparse
import copy
import json
import math
import os
import signal
import time
import random
import threading
from collections import deque

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu, LaserScan
from std_msgs.msg import Float64
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from rclpy.executors import ExternalShutdownException
from rclpy.impl.implementation_singleton import rclpy_implementation as _rclpy

def save_fault_feedback(filename, data):
    if filename is None:
        return

    directory = os.path.dirname(filename)
    if directory:
        os.makedirs(directory, exist_ok=True)

    temp_file = f"{filename}.tmp"

    with open(temp_file, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            allow_nan=False,
        )

    os.replace(temp_file, filename)


def serialize_distance(value):
    if math.isnan(value):
        return "nan"
    if value == float("inf"):
        return "inf"
    if value == float("-inf"):
        return "-inf"
    return float(value)

class NetworkFaultInjector(Node):

    def __init__(
        self,
        robot_name="tb0_1",
        target_topic="cmd_vel",
        attack_type=None,
        parameters=None,
        input_topic=None,
        output_topic=None,
        seed=0,
        feedback_file=None,
    ):
        super().__init__(
            f"network_fault_injector_{robot_name}_{target_topic}",
            use_global_arguments=False,
        )

        self.robot_name = robot_name
        self.target_topic = target_topic
        self.attack_type = attack_type
        self.parameters = dict(parameters or {})

        self.validate_parameters()

        self.start_time = self.parameters.get("start_time", 0.0)
        self.duration = self.parameters.get("duration", None)

        self.rng = random.Random(seed)
        self.time_origin = None
        self.queue = deque()

        # Configure message type and topic routing.
        if target_topic == "cmd_vel":
            message_type = Twist
            default_input = f"/{robot_name}/cmd_vel_raw"
            default_output = f"/{robot_name}/cmd_vel"

        elif target_topic == "odom":
            message_type = Odometry
            default_input = f"/{robot_name}/odom"
            default_output = f"/{robot_name}/odom_faulty"

        else:
            raise ValueError(
                f"Unsupported network target: {target_topic}"
            )

        self.input_topic = input_topic or default_input
        self.output_topic = output_topic or default_output

        if self.input_topic == self.output_topic:
            raise ValueError(
                "Network injector input and output must differ"
            )

        # Configure network fault parameters.
        self.delay_sec = (
            self.parameters.get("delay_ms", 0.0) / 1000.0
        )

        self.loss_probability = self.parameters.get(
            "loss_probability", 0.0
        )

        self.jitter_sec = (
            self.parameters.get("jitter_ms", 0.0) / 1000.0
        )

        self.reorder_probability = self.parameters.get(
            "reorder_probability", 0.0
        )

        self.pending_message = None

        self.mission_ended = False
        self.lock = threading.RLock()

        self.feedback_file = feedback_file

        self.feedback = {
            "domain": "network",
            "robot": robot_name,
            "target_topic": target_topic,
            "attack_type": attack_type,
            "configured_parameters": dict(self.parameters),
            "seed": seed,
            "mission_start_received": False,
            "attack_triggered": False,
            "message_count": 0,
            "attacked_message_count": 0,
            "published_message_count": 0,
            "dropped_message_count": 0,
            "delayed_message_count": 0,
            "sum_delay_sec": 0.0,
            "max_delay_sec": 0.0,
            "swap_attempt_count": 0,
            "swap_count": 0,
            "first_attack_elapsed": None,
            "last_attack_elapsed": None,
            "mission_ended": False,
            "discarded_on_shutdown_count": 0,
            "feedback_complete": False,
        }

        # Receive the mission start timestamp.
        start_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

        self.start_sub = self.create_subscription(
            Float64,
            f"/{robot_name}/mission_start",
            self.mission_start_callback,
            start_qos,
        )

        self.subscription = self.create_subscription(
            message_type,
            self.input_topic,
            self.message_callback,
            10,
        )

        self.publisher = self.create_publisher(
            message_type,
            self.output_topic,
            10,
        )

        self.timer = self.create_timer(
            0.01,
            self.process_queue,
        )

        if self.feedback_file is not None:
            self.feedback_timer = self.create_timer(
                0.5,
                self.flush_feedback,
            )

            self.flush_feedback()

        print(
            f"Network Fault Injector started: "
            f"robot={robot_name}, "
            f"topic={target_topic}, "
            f"attack={attack_type}"
        )

    def validate_parameters(self):
        valid_types = (
            None,
            "delay",
            "packet_loss",
            "jitter",
            "interruption",
            "reordering",
        )

        if self.attack_type not in valid_types:
            raise ValueError(
                f"Unsupported network fault: {self.attack_type}"
            )

        if self.attack_type is None:
            return

        def validate_value(name, value, minimum, maximum=None):
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
                or value < minimum
                or (maximum is not None and value > maximum)
            ):
                raise ValueError(
                    f"Invalid network parameter: {name}={value}"
                )

        # Validate attack timing.
        start_time = self.parameters.get("start_time", 0.0)
        duration = self.parameters.get("duration")

        validate_value("start_time", start_time, 0.0)

        if duration is not None:
            validate_value("duration", duration, 0.0)

            if duration == 0.0:
                raise ValueError("Attack duration must be positive")

        elif self.attack_type == "interruption":
            raise ValueError(
                "Interruption requires a finite duration"
            )

        # Validate attack-specific parameters.
        parameter_specs = {
            "delay": ("delay_ms", 0.0, None),
            "packet_loss": ("loss_probability", 0.0, 1.0),
            "jitter": ("jitter_ms", 0.0, None),
            "reordering": ("reorder_probability", 0.0, 1.0),
        }

        if self.attack_type in parameter_specs:
            name, minimum, maximum = parameter_specs[
                self.attack_type
            ]

            if name not in self.parameters:
                raise ValueError(
                    f"Missing network parameter: {name}"
                )

            validate_value(
                name,
                self.parameters[name],
                minimum,
                maximum,
            )

    def mission_start_callback(self, msg):
        with self.lock:
            if self.mission_ended:
                return

            self.time_origin = msg.data
            self.feedback["mission_start_received"] = True

    def is_attack_active(self, now):
        if self.mission_ended:
            return False

        if self.attack_type is None:
            return False

        if self.time_origin is None:
            return False

        elapsed = now - self.time_origin

        if elapsed < self.start_time:
            return False

        if self.duration is not None:
            if elapsed >= self.start_time + self.duration:
                return False

        return True

    def message_callback(self, msg):
        with self.lock:
            if self.mission_ended:
                return

            now = time.monotonic()
            active = self.is_attack_active(now)

            self.feedback["message_count"] += 1

            # Release pending messages outside the attack window.
            if not active:
                self.flush_pending_message()

            delay_sec = 0.0

            if active:
                elapsed = now - self.time_origin

                self.feedback["attack_triggered"] = True
                self.feedback["attacked_message_count"] += 1

                if self.feedback["first_attack_elapsed"] is None:
                    self.feedback["first_attack_elapsed"] = elapsed

                self.feedback["last_attack_elapsed"] = elapsed

                if self.attack_type == "delay":
                    delay_sec = self.delay_sec

                elif self.attack_type == "packet_loss":
                    if self.rng.random() < self.loss_probability:
                        self.feedback["dropped_message_count"] += 1
                        return

                elif self.attack_type == "jitter":
                    delay_sec = self.rng.uniform(
                        0.0,
                        self.jitter_sec,
                    )

                elif self.attack_type == "interruption":
                    self.feedback["dropped_message_count"] += 1
                    return

                elif self.attack_type == "reordering":
                    self.handle_reordering(msg, now)
                    return

            self.enqueue_message(
                msg,
                now + delay_sec,
                now,
            )

    def publish_message(self, msg, received_time):
        actual_delay = max(
            0.0,
            time.monotonic() - received_time,
        )

        self.publisher.publish(msg)

        self.feedback["published_message_count"] += 1
        self.feedback["sum_delay_sec"] += actual_delay

        self.feedback["max_delay_sec"] = max(
            self.feedback["max_delay_sec"],
            actual_delay,
        )

    def handle_reordering(self, msg, received_time):
        # Bypass reordering when the swap probability is zero.
        if self.reorder_probability == 0.0:
            self.publish_message(msg, received_time)
            return

        # Hold the first message for a possible adjacent swap.
        if self.pending_message is None:
            self.pending_message = (msg, received_time)
            return

        self.feedback["swap_attempt_count"] += 1

        if self.rng.random() < self.reorder_probability:
            # Deliver the new message before the pending message.
            self.feedback["swap_count"] += 1

            self.publish_message(msg, received_time)

        else:
            # Preserve the original order and advance the window.
            self.publish_message(*self.pending_message)

            self.pending_message = (msg, received_time)

    def flush_pending_message(self):
        if self.pending_message is not None:
            self.publish_message(*self.pending_message)
            self.pending_message = None

    def enqueue_message(
        self,
        msg,
        release_time,
        received_time,
    ):
        # Preserve FIFO ordering across attack boundaries.
        if self.queue:
            release_time = max(
                release_time,
                self.queue[-1][0],
            )

        if release_time > received_time:
            self.feedback["delayed_message_count"] += 1

        self.queue.append((
            release_time,
            msg,
            received_time,
        ))

        self.process_queue()

    def process_queue(self):
        with self.lock:
            if self.mission_ended:
                return

            now = time.monotonic()

            if (
                self.attack_type == "reordering"
                and not self.is_attack_active(now)
            ):
                self.flush_pending_message()

            while self.queue and self.queue[0][0] <= now:
                _, msg, received_time = self.queue.popleft()

                self.publish_message(msg, received_time)

    def end_mission(self):
        with self.lock:
            if self.mission_ended:
                return

            self.mission_ended = True
            self.feedback["mission_ended"] = True

            # Discard messages remaining at mission termination.
            discarded = len(self.queue)

            if self.pending_message is not None:
                discarded += 1

            self.feedback[
                "discarded_on_shutdown_count"
            ] += discarded

            self.queue.clear()
            self.pending_message = None

            # Stop the robot without applying network faults.
            if self.target_topic == "cmd_vel":
                if rclpy.ok(context=self.context):
                    self.publisher.publish(Twist())

    def flush_feedback(self):
        with self.lock:
            if self.feedback_file is None:
                return

            data = dict(self.feedback)

            published = data["published_message_count"]
            attacked = data["attacked_message_count"]
            swap_attempts = data["swap_attempt_count"]

            data["mean_delay_sec"] = (
                data["sum_delay_sec"] / published
                if published > 0
                else None
            )

            data["observed_loss_probability"] = (
                data["dropped_message_count"] / attacked
                if attacked > 0
                else None
            )

            data["observed_swap_probability"] = (
                data["swap_count"] / swap_attempts
                if swap_attempts > 0
                else None
            )

            data["queued_message_count"] = len(self.queue)

            data["pending_message_count"] = (
                1 if self.pending_message is not None else 0
            )

            save_fault_feedback(
                self.feedback_file,
                data,
            )

    def finalize_feedback(self):
        with self.lock:
            self.feedback["feedback_complete"] = True
            self.flush_feedback()



class IMUFaultInjector(Node):

    def __init__(
        self,
        robot_name="tb0_1",
        imu_target="accelerometer",
        amplitude=0.0,
        frequency=0.0,
        phase=0.0,
        jitter_std_us=10.0,
        start_time=0.0,
        duration=None,
        seed=0,
        feedback_file=None,
    ):
        super().__init__(f"imu_fault_injector_{robot_name}")

        if imu_target not in ("accelerometer", "gyroscope"):
            raise ValueError(f"Invalid IMU target: {imu_target}")

        self.imu_target = imu_target        

        values = (amplitude, frequency, jitter_std_us, start_time)
        if not all(math.isfinite(v) and v >= 0 for v in values):
            raise ValueError("Acoustic parameters must be finite and non-negative")

        if not math.isfinite(phase):
            raise ValueError("Phase must be finite")

        if duration is not None and (
            not math.isfinite(duration) or duration <= 0
        ):
            raise ValueError("Duration must be positive")

        self.robot_name = robot_name
        self.amplitude = amplitude
        self.frequency = frequency
        self.phase = math.radians(phase)
        self.jitter_std = jitter_std_us * 1e-6
        self.start_time = start_time
        self.duration = duration

        self.rng = random.Random(seed)
        self.time_origin = None

        self.feedback_file = feedback_file
        self.feedback = {
            "sensor": "imu",
            "robot": robot_name,
            "attack_type": "acoustic",
            "target": imu_target,
            "configured_start_time": start_time,
            "configured_duration": duration,
            "configured_amplitude": amplitude,
            "configured_frequency": frequency,
            "configured_phase_deg": phase,
            "configured_jitter_std_us": jitter_std_us,
            "seed": seed,
            "mission_start_received": False,
            "attack_triggered": False,
            "message_count": 0,
            "attacked_message_count": 0,
            "nonzero_error_count": 0,
            "first_attack_elapsed": None,
            "last_attack_elapsed": None,
            "first_nonzero_elapsed": None,
            "last_nonzero_elapsed": None,
            "max_abs_error": 0.0,
            "sum_squared_error": 0.0,
            "sum_error": 0.0,
            "min_error": None,
            "max_error": None,
            "feedback_complete": False,
        }

        self.feedback_timer = self.create_timer(
            0.5,
            self.flush_feedback,
        )

        self.flush_feedback()

        start_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

        self.start_subscription = self.create_subscription(
            Float64,
            f"/{robot_name}/mission_start",
            self.start_callback,
            start_qos,
        )

        self.subscription = self.create_subscription(
            Imu,
            f"/{robot_name}/imu",
            self.imu_callback,
            10,
        )

        self.publisher = self.create_publisher(
            Imu,
            f"/{robot_name}/imu_faulty",
            10,
        )

        self.get_logger().info(
            f"Acoustic {imu_target} Injector started: "
            f"robot={robot_name}, "
            f"amplitude={amplitude} "
            f"{'m/s^2' if imu_target == 'accelerometer' else 'rad/s'}, "
            f"frequency={frequency} Hz, "
            f"phase={phase} deg, "
            f"jitter_std={jitter_std_us} us, "
            f"start_time={start_time} s, "
            f"duration={duration}, "
            f"seed={seed}"
        )

    def start_callback(self, msg):
        self.time_origin = msg.data
        self.feedback["mission_start_received"] = True

    def flush_feedback(self):
        data = self.feedback.copy()

        count = data["attacked_message_count"]

        data["rms_error"] = (
            math.sqrt(data["sum_squared_error"] / count)
            if count > 0 else None
        )

        data["mean_error"] = (
            data["sum_error"] / count
            if count > 0 else None
        )

        save_fault_feedback(self.feedback_file, data)

    def imu_callback(self, msg):
        faulty_msg = copy.deepcopy(msg)

        if self.time_origin is None:
            self.publisher.publish(faulty_msg)
            self.feedback["message_count"] += 1
            return

        elapsed = time.monotonic() - self.time_origin

        attack_active = elapsed >= self.start_time

        if self.duration is not None:
            attack_active = (
                attack_active
                and elapsed < self.start_time + self.duration
            )

        error = 0.0

        if attack_active:
            jitter = self.rng.gauss(0.0, self.jitter_std)

            attack_t = elapsed - self.start_time + jitter

            error = self.amplitude * math.cos(
                2.0 * math.pi * self.frequency * attack_t
                + self.phase
            )

            if self.imu_target == "accelerometer":
                faulty_msg.linear_acceleration.x += error
                faulty_msg.linear_acceleration.y += error
                faulty_msg.linear_acceleration.z += error
            else:
                faulty_msg.angular_velocity.x += error
                faulty_msg.angular_velocity.y += error
                faulty_msg.angular_velocity.z += error

        self.publisher.publish(faulty_msg)

        self.feedback["message_count"] += 1

        if attack_active:
            feedback = self.feedback

            feedback["attack_triggered"] = True
            feedback["attacked_message_count"] += 1
            feedback["last_attack_elapsed"] = elapsed

            if feedback["first_attack_elapsed"] is None:
                feedback["first_attack_elapsed"] = elapsed

            feedback["sum_error"] += error
            feedback["sum_squared_error"] += error * error

            feedback["max_abs_error"] = max(
                feedback["max_abs_error"],
                abs(error),
            )

            if feedback["min_error"] is None:
                feedback["min_error"] = error
                feedback["max_error"] = error
            else:
                feedback["min_error"] = min(
                    feedback["min_error"], error
                )
                feedback["max_error"] = max(
                    feedback["max_error"], error
                )

            if error != 0.0:
                feedback["nonzero_error_count"] += 1
                feedback["last_nonzero_elapsed"] = elapsed

                if feedback["first_nonzero_elapsed"] is None:
                    feedback["first_nonzero_elapsed"] = elapsed


class LiDARFaultInjector(Node):

    SECTORS = {
        "global": [(-180, 180)],
        "front": [(-30, 30)],
        "left": [(30, 90)],
        "right": [(-90, -30)],
        "rear": [(-180, -90), (90, 180)],
    }

    def __init__(
        self,
        robot_name="tb0_1",
        attack_type="removal",
        sector="front",
        attack_angle=0.0,
        angular_width=0.0,
        ghost_distance=0.3,
        start_time=0.0,
        feedback_file=None,
    ):
        super().__init__(f"lidar_fault_injector_{robot_name}")

        if attack_type not in ("removal", "ghost"):
            raise ValueError("Invalid LiDAR attack type")

        if sector not in self.SECTORS:
            raise ValueError("Invalid LiDAR sector")

        if not math.isfinite(attack_angle):
            raise ValueError("Invalid attack angle")

        self.sector = sector

        if not self.in_sector(
            (attack_angle + 180.0) % 360.0 - 180.0
        ):
            raise ValueError("Attack angle is outside the selected sector")

        if angular_width not in (0.0, 1.0):
            raise ValueError("Angular width must be 0 or 1 beam")

        if not math.isfinite(start_time) or start_time < 0:
            raise ValueError("Invalid start time")

        if attack_type == "ghost":
            if not math.isfinite(ghost_distance) or not (
                0.12 <= ghost_distance <= 3.5
            ):
                raise ValueError("Ghost distance must be in [0.12, 3.5] m")

        self.robot_name = robot_name
        self.attack_type = attack_type
        self.sector = sector
        self.attack_angle = (
            (attack_angle + 180.0) % 360.0 - 180.0
        )
        self.angular_width = angular_width
        self.ghost_distance = ghost_distance
        self.start_time = start_time

        self.time_origin = None
        self.attack_applied = False

        self.feedback_file = feedback_file
        self.feedback = {
            "sensor": "lidar",
            "robot": robot_name,
            "attack_type": attack_type,
            "sector": sector,
            "configured_angle_deg": self.attack_angle,
            "configured_width_deg": angular_width,
            "configured_start_time": start_time,
            "configured_ghost_distance": (
                ghost_distance if attack_type == "ghost" else None
            ),
            "mission_start_received": False,
            "attack_triggered": False,
            "attack_applied": False,
            "measurement_changed": False,
            "actual_elapsed": None,
            "selected_beams": [],
            "modified_count": 0,
            "modified_beams": [],
            "feedback_complete": False,
        }

        save_fault_feedback(self.feedback_file, self.feedback)

        start_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

        self.start_subscription = self.create_subscription(
            Float64,
            f"/{robot_name}/mission_start",
            self.start_callback,
            start_qos,
        )

        self.subscription = self.create_subscription(
            LaserScan,
            f"/{robot_name}/scan",
            self.scan_callback,
            10,
        )

        self.publisher = self.create_publisher(
            LaserScan,
            f"/{robot_name}/scan_faulty",
            10,
        )

        self.get_logger().info(
            f"LiDAR Injector started: "
            f"robot={robot_name}, "
            f"type={attack_type}, "
            f"sector={sector}, "
            f"attack_angle={self.attack_angle} deg, "
            f"angular_width={angular_width} deg, "
            f"start_time={start_time} s"
            + (
                f", ghost_distance={ghost_distance} m"
                if attack_type == "ghost" else ""
            )
        )

    def in_sector(self, angle_deg):
        for start, end in self.SECTORS[self.sector]:
            if start <= angle_deg <= end:
                return True
        return False

    def start_callback(self, msg):
        self.time_origin = msg.data
        self.feedback["mission_start_received"] = True

    def scan_callback(self, msg):
        faulty_msg = copy.deepcopy(msg)

        if self.time_origin is None or self.attack_applied:
            self.publisher.publish(faulty_msg)
            return

        elapsed = time.monotonic() - self.time_origin

        if elapsed < self.start_time:
            self.publisher.publish(faulty_msg)
            return

        if not math.isfinite(msg.angle_increment) or msg.angle_increment <= 0:
            self.get_logger().error("Invalid LaserScan angle_increment")
            self.publisher.publish(faulty_msg)
            return

        modified = []

        beam_count = len(msg.ranges)

        if beam_count == 0:
            self.get_logger().error("Empty LaserScan ranges")
            self.publisher.publish(faulty_msg)
            return

        center_index = min(
            range(beam_count),
            key=lambda i: abs(
                (
                    (
                        math.degrees(
                            msg.angle_min + i * msg.angle_increment
                        )
                        - self.attack_angle
                        + 180.0
                    ) % 360.0
                ) - 180.0
            ),
        )

        selected_indices = {
            (center_index + offset) % beam_count
            for offset in range(
                -int(self.angular_width),
                int(self.angular_width) + 1
            )
        }

        for i, distance in enumerate(msg.ranges):
            if i not in selected_indices:
                continue

            angle_deg = (
                math.degrees(
                    msg.angle_min + i * msg.angle_increment
                ) + 180.0
            ) % 360.0 - 180.0

            if not self.in_sector(angle_deg):
                continue

            if self.attack_type == "ghost":
                if not (
                    msg.range_min <= self.ghost_distance <= msg.range_max
                ):
                    self.get_logger().error(
                        "Ghost distance outside LaserScan range"
                    )
                    break

                new_distance = self.ghost_distance

            else:
                if not (
                    math.isfinite(distance)
                    and msg.range_min <= distance <= msg.range_max
                ):
                    continue

                new_distance = float("inf")

            faulty_msg.ranges[i] = new_distance

            if distance != new_distance:
                modified.append(
                    (i, angle_deg, distance, new_distance)
                )

        self.publisher.publish(faulty_msg)

        self.attack_applied = True

        self.feedback.update({
            "attack_triggered": True,
            "attack_applied": True,
            "measurement_changed": len(modified) > 0,
            "actual_elapsed": elapsed,
            "selected_beams": sorted(selected_indices),
            "modified_count": len(modified),
            "modified_beams": [
                {
                    "index": index,
                    "angle_deg": angle,
                    "original_distance": serialize_distance(original),
                    "faulty_distance": serialize_distance(faulty),
                }
                for index, angle, original, faulty in modified
            ],
        })

        save_fault_feedback(self.feedback_file, self.feedback)

        self.get_logger().info(
            f"LiDAR attack triggered: "
            f"robot={self.robot_name}, "
            f"type={self.attack_type}, "
            f"elapsed={elapsed:.3f}s, "
            f"selected_beams={sorted(selected_indices)}, "
            f"modified_count={len(modified)}, "
            f"modified_beams={modified}"
        )

def handle_sigterm(signum, frame):
    raise KeyboardInterrupt

def main():
    signal.signal(signal.SIGTERM, handle_sigterm)

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--sensor",
        choices=["imu", "lidar"],
        default="imu",
    )

    parser.add_argument(
        "--imu-target",
        choices=["accelerometer", "gyroscope"],
        default="accelerometer",
    )

    parser.add_argument("--robot", default="tb0_1")

    # IMU parameters
    parser.add_argument("--amplitude", type=float, default=0.0)
    parser.add_argument("--frequency", type=float, default=0.0)
    parser.add_argument("--phase", type=float, default=0.0)
    parser.add_argument("--jitter-std-us", type=float, default=10.0)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--seed", type=int, default=0)

    # LiDAR parameters
    parser.add_argument(
        "--attack-type",
        choices=["removal", "ghost"],
        default="removal",
    )
    parser.add_argument(
        "--sector",
        choices=["global", "front", "left", "right", "rear"],
        default="front",
    )
    parser.add_argument(
        "--attack-angle",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--angular-width",
        type=float,
        choices=[0.0, 1.0],
        default=0.0,
    )
    parser.add_argument(
        "--ghost-distance",
        type=float,
        default=0.3,
    )

    # Shared parameter
    parser.add_argument("--start-time", type=float, default=0.0)
    parser.add_argument("--feedback-file", type=str, default=None)

    args = parser.parse_args()

    rclpy.init()

    if args.sensor == "imu":
        node = IMUFaultInjector(
            robot_name=args.robot,
            amplitude=args.amplitude,
            frequency=args.frequency,
            phase=args.phase,
            jitter_std_us=args.jitter_std_us,
            start_time=args.start_time,
            duration=args.duration,
            seed=args.seed,
            imu_target=args.imu_target,
            feedback_file=args.feedback_file,
        )
    else:
        node = LiDARFaultInjector(
            robot_name=args.robot,
            attack_type=args.attack_type,
            sector=args.sector,
            attack_angle=args.attack_angle,
            angular_width=args.angular_width,
            ghost_distance=args.ghost_distance,
            start_time=args.start_time,
            feedback_file=args.feedback_file,
        )

    try:
        rclpy.spin(node)
    except (
        KeyboardInterrupt,
        ExternalShutdownException,
        _rclpy.RCLError,
    ):
        pass
    finally:
        if isinstance(node, IMUFaultInjector):
            node.feedback["feedback_complete"] = True
            node.flush_feedback()
        elif isinstance(node, LiDARFaultInjector):
            node.feedback["feedback_complete"] = True
            save_fault_feedback(
                node.feedback_file,
                node.feedback,
            )

        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    main()