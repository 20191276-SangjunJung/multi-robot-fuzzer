import os
import re
import subprocess
import threading
import math


class ExecutionMonitor:
    """Collect runtime observations for bug detection."""

    def __init__(self, robot_names):
        self.robot_names = set(robot_names)
        self.contacts = set()

        self.process = None
        self.thread = None
        self.active = False
        self.status = "not_started"

        self.lock = threading.Lock()
        self.ready = threading.Event()

        self.application_process = None
        self.application_log = None
        self.application_log_offset = None
        self.pose_process = None
        self.pose_thread = None
        self.pose_status = "not_started"

        self.previous_poses = {}

        self.robot_states = {
            name: {
                "samples": 0,
                "velocity_samples": 0,
                "max_linear_speed": 0.0,
                "max_angular_speed": 0.0,
                "max_tilt": 0.0,
                "min_x": None,
                "max_x": None,
                "min_y": None,
                "max_y": None,
            }
            for name in self.robot_names
        }

    def start(self):
        self.process = subprocess.Popen(
            [
                "stdbuf", "-oL",
                "gz", "topic", "-e",
                "/gazebo/default/physics/contacts",
            ],
            stdout=subprocess.PIPE,
            text=True,
        )

        self.thread = threading.Thread(
            target=self._read_contacts,
            daemon=True,
        )

        self.thread.start()

        self.pose_process = subprocess.Popen(
            [
                "stdbuf", "-oL",
                "gz", "topic", "-e",
                "/gazebo/default/pose/info",
            ],
            stdout=subprocess.PIPE,
            text=True,
        )

        self.pose_thread = threading.Thread(
            target=self._read_poses,
            daemon=True,
        )

        self.pose_thread.start()

    def _read_contacts(self):
        collision1 = None

        for line in self.process.stdout:
            line = line.strip()

            if line.startswith("collision1:"):
                collision1 = (
                    line.split(":", 1)[1].strip().strip('"')
                )

            elif line.startswith("collision2:") and collision1:
                collision2 = (
                    line.split(":", 1)[1].strip().strip('"')
                )

                model1 = collision1.split("::")[0]
                model2 = collision2.split("::")[0]

                if (
                    model1 in self.robot_names
                    or model2 in self.robot_names
                ):
                    self.ready.set()

                    with self.lock:
                        if self.active:
                            self.contacts.add(
                                tuple(sorted(
                                    (collision1, collision2)
                                ))
                            )

                collision1 = None

    def begin_mission(self):
        if not self.ready.wait(timeout=5.0):
            self.status = "unavailable"
            raise RuntimeError("Collision monitor not ready")

        if self.application_log is not None:
            self.application_log_offset = os.path.getsize(
                self.application_log
            )

        with self.lock:
            self.contacts.clear()
            self.active = True
            self.status = "monitoring"

    def end_mission(self):
        with self.lock:
            if not self.active:
                return

            self.active = False

            if (
                self.process.poll() is None
                and self.thread.is_alive()
                and self.contacts
            ):
                self.status = "complete"
            else:
                self.status = "unavailable"
            if (
                self.pose_process is not None
                and self.pose_process.poll() is None
                and self.pose_thread is not None
                and self.pose_thread.is_alive()
                and all(
                    state["velocity_samples"] > 0
                    for state in self.robot_states.values()
                )
            ):
                self.pose_status = "complete"
            else:
                self.pose_status = "unavailable"

    def stop(self):
        self.end_mission()

        for process, thread in (
            (self.process, self.thread),
            (self.pose_process, self.pose_thread),
        ):
            if process is not None:
                if process.poll() is None:
                    process.terminate()

                    try:
                        process.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()

            if thread is not None:
                thread.join(timeout=3.0)

        with self.lock:
            return {
                "status": self.status,
                "contacts": [
                    list(pair)
                    for pair in sorted(self.contacts)
                ],
            }

    def watch_application(self, process, log_file):
        self.application_process = process
        self.application_log = log_file

    def collect_application_status(self):
        if self.application_process is None:
            return {"status": "not_applicable"}

        if self.application_log_offset is None:
            return {"status": "not_started"}

        observation = {
            "status": "complete",
            "returncode": self.application_process.poll(),
            "process_exits": [],
        }

        try:
            with open(self.application_log, "rb") as log:
                log.seek(self.application_log_offset)

                for line in log:
                    message = line.decode(errors="replace")

                    match = re.search(
                        r"\[([^\]]+)\]: process has died "
                        r"\[pid (\d+), exit code (-?\d+)",
                        message,
                    )

                    if match:
                        observation["process_exits"].append({
                            "process": match.group(1),
                            "pid": int(match.group(2)),
                            "exit_code": int(match.group(3)),
                        })

        except OSError as exc:
            observation["status"] = "unavailable"
            observation["error"] = repr(exc)

        return observation

    def _read_poses(self):
        block_type = None
        lines = []
        timestamp = None

        for raw in self.pose_process.stdout:

            if raw.startswith("time {"):
                block_type = "time"
                lines = []

            elif raw.startswith("pose {"):
                block_type = "pose"
                lines = []

            elif raw.startswith("}"):

                content = "".join(lines)

                if block_type == "time":
                    sec = re.search(r"\bsec:\s*(\d+)", content)
                    nsec = re.search(r"\bnsec:\s*(\d+)", content)

                    timestamp = None

                    if sec and nsec:
                        timestamp = (
                            int(sec.group(1))
                            + int(nsec.group(1)) / 1e9
                        )

                elif block_type == "pose" and timestamp is not None:

                    name = re.search(r'name:\s*"([^"]+)"', content)

                    if name and name.group(1) in self.robot_names:
                        position = re.search(
                            r"position\s*\{([^}]+)\}",
                            content,
                        )
                        orientation = re.search(
                            r"orientation\s*\{([^}]+)\}",
                            content,
                        )

                        if position and orientation:
                            p = dict(re.findall(
                                r"([xyz]):\s*([^\s}]+)",
                                position.group(1),
                            ))

                            q = dict(re.findall(
                                r"([xyzw]):\s*([^\s}]+)",
                                orientation.group(1),
                            ))

                            try:
                                self._record_pose(
                                    name.group(1),
                                    timestamp,
                                    float(p["x"]),
                                    float(p["y"]),
                                    float(q["x"]),
                                    float(q["y"]),
                                    float(q["z"]),
                                    float(q["w"]),
                                )
                            except (KeyError, ValueError):
                                pass

                block_type = None
                lines = []

            elif block_type is not None:
                lines.append(raw)

    def _record_pose(self, name, timestamp, x, y, qx, qy, qz, qw):
        if not all(math.isfinite(v) for v in (
            timestamp, x, y, qx, qy, qz, qw
        )):
            return

        yaw = math.atan2(
            2.0 * (qw * qz + qx * qy),
            1.0 - 2.0 * (qy * qy + qz * qz),
        )

        tilt = math.degrees(
            math.acos(
                max(-1.0, min(
                    1.0,
                    1.0 - 2.0 * (qx * qx + qy * qy),
                ))
            )
        )

        with self.lock:
            if not self.active:
                return

            state = self.robot_states[name]

            state["samples"] += 1
            state["max_tilt"] = max(
                state["max_tilt"], tilt
            )

            for axis, value in (("x", x), ("y", y)):
                lower = f"min_{axis}"
                upper = f"max_{axis}"

                if state[lower] is None:
                    state[lower] = value
                    state[upper] = value
                else:
                    state[lower] = min(state[lower], value)
                    state[upper] = max(state[upper], value)

            previous = self.previous_poses.get(name)

            if previous is not None:
                old_time, old_x, old_y, old_yaw = previous
                dt = timestamp - old_time

                if 0.0 <= dt < 0.1:
                    return

                if dt >= 0.1:
                    linear_speed = math.hypot(
                        x - old_x,
                        y - old_y,
                    ) / dt

                    yaw_diff = yaw - old_yaw

                    angular_speed = abs(
                        math.atan2(
                            math.sin(yaw_diff),
                            math.cos(yaw_diff),
                        )
                    ) / dt

                    state["velocity_samples"] += 1

                    state["max_linear_speed"] = max(
                        state["max_linear_speed"],
                        linear_speed,
                    )

                    state["max_angular_speed"] = max(
                        state["max_angular_speed"],
                        angular_speed,
                    )

            self.previous_poses[name] = (
                timestamp, x, y, yaw
            )

    def collect_robot_states(self):
        with self.lock:
            return {
                "status": self.pose_status,
                "robots": self.robot_states,
            }