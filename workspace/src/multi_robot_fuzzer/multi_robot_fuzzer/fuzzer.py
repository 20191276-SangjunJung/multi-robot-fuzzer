import argparse
import csv
import json
import math
import os
import random
import re
import signal
import subprocess
import threading
import time
import uuid
from pathlib import Path
import shlex

import rclpy
from rclpy.executors import MultiThreadedExecutor
from std_msgs.msg import Float64
from sensor_msgs.msg import LaserScan
from rclpy.qos import qos_profile_sensor_data
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy

from multi_robot_fuzzer.scenario_manager import ScenarioManager
from multi_robot_fuzzer.mission_executor import MissionExecutor
from multi_robot_fuzzer.fault_injector import NetworkFaultInjector
from multi_robot_fuzzer.bug_oracle import BugOracle
from multi_robot_fuzzer.execution_monitor import ExecutionMonitor
from multi_robot_fuzzer.test_case_generator import (
    TestCaseGenerator,
    NETWORK_FAULT_TYPES,
    NETWORK_TARGET_TOPICS,
)
from multi_robot_fuzzer.application_executor import ApplicationExecutor
from multi_robot_fuzzer.applications.nav2 import (
    Nav2Interface,
    get_robot_state_publisher_command,
    get_nav2_command,
)


TEST_COUNT = 3

RESULT_FILE = "/workspace/fuzzing_results_v3.csv"
EKF_CONFIG = "/workspace/src/multi_robot_fuzzer/config/ekf.yaml"
INJECTOR_SCRIPT = (
    "/workspace/src/multi_robot_fuzzer/"
    "multi_robot_fuzzer/fault_injector.py"
)


def start_process(command, log_file=None):
    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        with log_path.open("a") as log:
            proc = subprocess.Popen(
                command,
                start_new_session=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
    else:
        proc = subprocess.Popen(
            command,
            start_new_session=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    time.sleep(0.4)

    if proc.poll() is not None:
        error = (
            proc.stderr.read().decode(errors="replace")
            if proc.stderr is not None
            else f"exit code={proc.returncode}, log={log_file}"
        )

        raise RuntimeError(
            f"Process failed: {command} ({error})"
        )

    return proc

def stop_process(proc):
    pgid = proc.pid

    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        proc.wait()
        return

    deadline = time.monotonic() + 5.0

    while time.monotonic() < deadline:
        proc.poll()

        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            proc.wait()
            return

        time.sleep(0.1)

    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass

    proc.wait()


def get_ground_truth_pose(robot_name):
    result = subprocess.run(
        ["gz", "model", "-m", robot_name, "-p"],
        capture_output=True,
        text=True,
        check=True,
        timeout=5.0,
    )

    x, y, z, roll, pitch, yaw = map(
        float, result.stdout.strip().split()
    )

    if not all(
        math.isfinite(v)
        for v in (x, y, z, roll, pitch, yaw)
    ):
        raise ValueError("Invalid ground truth pose")

    return {
        "x": x,
        "y": y,
        "yaw": yaw,
    }


CSV_FIELDS = [
    "test_number",
    "world",
    "mission",
    "robot_count",
    "robot_names",
    "scenario_json",
    "mission_json",
    "faults_json",
    "fault_feedback_json",
    "execution_status",
    "execution_reason",
    "behavior_results_json",
    "result",
    "reason",
    "execution_time",
]


def save_result(
    filename,
    test_number,
    test_case,
    oracle_result,
    execution_result,
    fault_feedback,
):
    file_exists = os.path.exists(filename)

    scenario = test_case["scenario"]
    mission = test_case["mission"]
    robots = scenario["robots"]

    row = {
        "test_number": test_number,
        "world": scenario["world"],
        "mission": mission["name"],
        "robot_count": len(robots),
        "robot_names": ",".join(
            robot["name"] for robot in robots
        ),
        "scenario_json": json.dumps(
            scenario, ensure_ascii=False
        ),
        "mission_json": json.dumps(
            mission, ensure_ascii=False
        ),
        "faults_json": json.dumps(
            test_case.get("faults", []),
            ensure_ascii=False,
        ),
        "fault_feedback_json": json.dumps(
            fault_feedback,
            ensure_ascii=False,
            allow_nan=False,
        ),
        "execution_status": execution_result.get(
            "status", "ERROR"
        ),
        "execution_reason": execution_result.get(
            "reason", ""
        ),
        "behavior_results_json": json.dumps(
            execution_result.get("behavior_results", {}),
            ensure_ascii=False,
        ),
        "result": oracle_result["result"],
        "reason": oracle_result["reason"],
        "execution_time": execution_result.get(
            "execution_time", 0.0
        ),
    }

    with open(
        filename,
        "a",
        newline="",
        encoding="utf-8",
    ) as csvfile:
        writer = csv.DictWriter(
            csvfile,
            fieldnames=CSV_FIELDS,
        )

        if (
            not file_exists
            or os.path.getsize(filename) == 0
        ):
            writer.writeheader()

        writer.writerow(row)


def run_test(test_number, test_case, result_file, seed=42):
    scenario_spec = test_case["scenario"]
    mission_spec = test_case["mission"]
    robots = scenario_spec["robots"]
    faults = test_case.get("faults", [])

    network_seed = seed + test_number - 1

    print(
        f"\nTest Case #{test_number}: "
        f"{mission_spec['name']} "
        f"world={scenario_spec['world']} "
        f"robots={len(robots)}"
    )

    scenario = ScenarioManager()

    execution_monitor = ExecutionMonitor(
        [robot["name"] for robot in robots],
        record_trajectory=(
            mission_spec["name"] in ("exploration", "search")
        ),
        record_scans=(
            mission_spec["name"] == "exploration"
        ),
    )

    feedback_dir = Path(
        "/workspace/logs/fault_feedback"
    ) / f"test_{test_number}_{uuid.uuid4().hex}"

    feedback_dir.mkdir(parents=True, exist_ok=True)

    feedback_files = {}

    injectors = []
    sensor_processes = []
    application_processes = []
    start_nodes = []

    ros_executor = None
    ros_thread = None

    execution_result = {
        "status": "ERROR",
        "reason": "not_started",
        "behavior_results": {},
        "execution_time": 0.0,
    }

    start_time = time.monotonic()

    try:
        # Start Gazebo world.
        scenario.start_world(scenario_spec["world"])

        # Spawn robots.
        for robot in robots:
            spawn = robot["spawn"]

            scenario.spawn_robot(
                robot_name=robot["name"],
                x=spawn["x"],
                y=spawn["y"],
                yaw=spawn["yaw"],
                publish_odom_tf=not (
                    test_case.get("application", "internal") == "nav2"
                    and any(
                        fault.get("domain") == "sensor"
                        and fault.get("sensor") == "imu"
                        and fault["target"] == robot["name"]
                        for fault in faults
                    )
                ),
            )

        # Collect LiDAR faults.
        lidar_faults = [
            fault
            for fault in faults
            if (
                fault.get("domain") == "sensor"
                and fault.get("sensor") == "lidar"
            )
        ]

        for fault in lidar_faults:
            name = fault["target"]
            params = fault["parameters"]
            attack_type = fault["type"]

            if attack_type not in ("ghost", "removal"):
                raise ValueError(
                    f"Unsupported LiDAR fault: {attack_type}"
                )

            log_message = (
                f"[LiDAR Attack] robot={name}, "
                f"type={attack_type}, "
                f"sector={params['sector']}, "
                f"angle={params['attack_angle']} deg, "
                f"width={params['angular_width']} deg, "
                f"start={params['start_time']} s"
            )

            command = [
                "python3",
                INJECTOR_SCRIPT,
                "--sensor", "lidar",
                "--robot", name,
                "--attack-type", attack_type,
                "--sector", params["sector"],
                "--attack-angle",
                str(params["attack_angle"]),
                "--angular-width",
                str(params["angular_width"]),
                "--start-time",
                str(params["start_time"]),
            ]

            if attack_type == "ghost":
                ghost_distance = params["ghost_distance"]

                log_message += (
                    f", distance={ghost_distance} m"
                )

                command.extend([
                    "--ghost-distance",
                    str(ghost_distance),
                ])

            feedback_file = (
                feedback_dir / f"lidar_{name}.json"
            )

            feedback_files[f"lidar:{name}"] = feedback_file

            command.extend([
                "--feedback-file",
                str(feedback_file),
            ])

            print(log_message)

            sensor_processes.append(
                start_process(command)
            )

        if lidar_faults:
            time.sleep(2.0)

        # Collect IMU faults.
        imu_faults = [
            fault
            for fault in faults
            if (
                fault.get("domain") == "sensor"
                and fault.get("sensor") == "imu"
            )
        ]

        if imu_faults:
            # Static transform for IMU frame.
            sensor_processes.append(
                start_process([
                    "ros2",
                    "run",
                    "tf2_ros",
                    "static_transform_publisher",
                    "--x", "-0.032",
                    "--y", "0",
                    "--z", "0.078",
                    "--roll", "0",
                    "--pitch", "0",
                    "--yaw", "0",
                    "--frame-id", "base_footprint",
                    "--child-frame-id", "imu_link",
                ])
            )

            # Start IMU injectors and EKF nodes.
            for fault in imu_faults:
                name = fault["target"]
                params = fault["parameters"]

                if fault["type"] != "acoustic":
                    raise ValueError(
                        f"Unsupported IMU fault: "
                        f"{fault['type']}"
                    )

                amplitude = params["amplitude"]
                frequency = params["frequency"]
                attack_start = params["start_time"]
                phase = params.get("phase", 0.0)
                duration = params.get("duration")
                imu_target = params.get("imu_target", "accelerometer")

                print(
                    f"[IMU Attack] "
                    f"robot={name}, "
                    f"target={imu_target}, "
                    f"A={amplitude} "
                    f"{'m/s^2' if imu_target == 'accelerometer' else 'rad/s'}, "
                    f"f={frequency} Hz, "
                    f"phase={phase} deg, "
                    f"start={attack_start} s, "
                    f"duration={duration}"
                )

                # Acoustic IMU fault injector.
                command = [
                    "python3",
                    INJECTOR_SCRIPT,
                    "--sensor", "imu",
                    "--imu-target", imu_target,
                    "--robot", name,
                    "--amplitude", str(amplitude),
                    "--frequency", str(frequency),
                    "--phase", str(phase),
                    "--start-time", str(attack_start),
                    "--seed", str(test_number),
                ]

                if duration is not None:
                    command.extend([
                        "--duration", str(duration),
                    ])

                feedback_file = (
                    feedback_dir / f"imu_{name}.json"
                )

                feedback_files[f"imu:{name}"] = feedback_file

                command.extend([
                    "--feedback-file",
                    str(feedback_file),
                ])

                sensor_processes.append(
                    start_process(command)
                )

                # Load robot-specific EKF configuration.
                config = (
                    Path(EKF_CONFIG)
                    .read_text()
                    .replace("/tb0_1/", f"/{name}/")
                )

                config = config.replace(
                    "ekf_filter_node:\n",
                    "/**:\n",
                    1,
                )

                # Preserve the existing wheel odometry
                # configuration used in IMU tests.
                config, matches = re.subn(
                    r"odom0_config:\s*\[[^]]*\]",
                    (
                        "odom0_config: ["
                        "true, true, false, "
                        "false, false, true, "
                        "true, false, false, "
                        "false, false, false, "
                        "false, false, false]"
                    ),
                    config,
                    count=1,
                    flags=re.S,
                )

                if matches != 1:
                    raise RuntimeError(
                        "odom0_config not found "
                        "in EKF config"
                    )

                if test_case.get("application", "internal") == "nav2":
                    config = config.replace(
                        "publish_tf: false",
                        "publish_tf: true",
                        1,
                    )

                config_file = Path(
                    f"/tmp/ekf_{name}.yaml"
                )

                config_file.write_text(config)

                # Start robot_localization EKF.
                sensor_processes.append(
                    start_process([
                        "ros2",
                        "run",
                        "robot_localization",
                        "ekf_node",
                        "--ros-args",
                        "--params-file",
                        str(config_file),
                        "-r",
                        f"__node:=ekf_{name}",
                        "-r",
                        (
                            "/odometry/filtered:="
                            f"/{name}/odometry/filtered"
                        ),
                    ])
                )

            # Allow sensor nodes to initialize.
            time.sleep(2.0)

        # Collect network faults.
        network_faults = [
            fault
            for fault in faults
            if fault.get("domain") == "network"
        ]

        network_fault_by_target = {
            (fault["target"], fault["topic"]): fault
            for fault in network_faults
        }

        imu_targets = {
            fault["target"]
            for fault in imu_faults
        }

        # Configure odometry routing.
        odom_topics = {
            fault["target"]: f"/{fault['target']}/odom_faulty"
            for fault in network_faults
            if fault["topic"] == "odom"
        }

        # Prepare executor.
        application = test_case.get("application", "internal")

        if application == "internal":
            mission_executor = MissionExecutor(
                mission_spec,
                timeout=120.0,
                odom_topics=odom_topics,
            )

        elif application == "nav2":
            robot_name = robots[0]["name"]
            world = scenario_spec["world"]

            lidar_targets = {
                fault["target"]
                for fault in lidar_faults
            }

            scan_topic = (
                f"/{robot_name}/scan_faulty"
                if robot_name in lidar_targets
                else f"/{robot_name}/scan"
            )

            odom_topic = odom_topics.get(
                robot_name,
                (
                    f"/{robot_name}/odometry/filtered"
                    if robot_name in imu_targets
                    else f"/{robot_name}/odom"
                ),
            )

            application_processes.append(
                start_process(
                    get_robot_state_publisher_command(robot_name),
                    log_file="/workspace/logs/robot_state_publisher.log",
                )
            )

            application_processes.append(
                start_process(
                    get_nav2_command(
                        robot_name=robot_name,
                        world=world,
                        scan_topic=scan_topic,
                        odom_topic=odom_topic,
                        cmd_vel_topic=f"/{robot_name}/cmd_vel_raw",
                    ),
                    log_file="/workspace/logs/nav2.log",
                )
            )

            execution_monitor.watch_application(
                application_processes[-1],
                "/workspace/logs/nav2.log",
            )

            mission_executor = ApplicationExecutor(
                application=Nav2Interface(),
                mission_spec=mission_spec,
                scenario_spec=scenario_spec,
                timeout=mission_spec.get(
                    "observation_duration", 120.0
                ),
            )

        else:
            raise ValueError(
                f"Unsupported application: {application}"
            )

        def prepare(execution):
            nonlocal ros_executor, ros_thread

            def create_network_injector(
                name,
                topic,
                input_topic,
                output_topic,
                fault=None,
            ):
                feedback_file = None

                if fault is not None:
                    feedback_file = (
                        feedback_dir
                        / f"network_{name}_{topic}.json"
                    )

                    feedback_files[
                        f"network:{name}:{topic}"
                    ] = feedback_file

                    print(
                        f"[Network Attack] "
                        f"robot={name}, "
                        f"topic={topic}, "
                        f"type={fault['type']}, "
                        f"parameters={fault['parameters']}"
                    )

                injector = NetworkFaultInjector(
                    robot_name=name,
                    target_topic=topic,
                    attack_type=(
                        fault["type"] if fault else None
                    ),
                    parameters=(
                        fault["parameters"] if fault else None
                    ),
                    input_topic=input_topic,
                    output_topic=output_topic,
                    seed=network_seed,
                    feedback_file=feedback_file,
                )

                injectors.append(injector)

            # Create command velocity injectors.
            for robot in robots:
                name = robot["name"]

                fault = network_fault_by_target.get(
                    (name, "cmd_vel")
                )

                create_network_injector(
                    name=name,
                    topic="cmd_vel",
                    input_topic=execution.input_topic(name),
                    output_topic=f"/{name}/cmd_vel",
                    fault=fault,
                )

            # Create odometry injectors for targeted robots.
            for fault in network_faults:
                if fault["topic"] != "odom":
                    continue

                name = fault["target"]

                input_topic = (
                    f"/{name}/odometry/filtered"
                    if name in imu_targets
                    else f"/{name}/odom"
                )

                create_network_injector(
                    name=name,
                    topic="odom",
                    input_topic=input_topic,
                    output_topic=f"/{name}/odom_faulty",
                    fault=fault,
                )

            ros_executor = MultiThreadedExecutor(
                num_threads=max(
                    2,
                    len(injectors),
                )
            )

            for injector in injectors:
                ros_executor.add_node(injector)

            # Collect original LiDAR data for the exploration oracle.
            if execution_monitor.record_scans:
                monitor_node = rclpy.create_node(
                    f"oracle_scan_monitor_{test_number}",
                    use_global_arguments=False,
                )

                start_nodes.append(monitor_node)

                for robot in robots:
                    name = robot["name"]

                    monitor_node.create_subscription(
                        LaserScan,
                        f"/{name}/scan",
                        lambda msg, robot_name=name:
                            execution_monitor.record_scan(
                                robot_name,
                                msg,
                            ),
                        qos_profile_sensor_data,
                    )

                ros_executor.add_node(monitor_node)

            ros_thread = threading.Thread(
                target=ros_executor.spin,
                daemon=True,
            )

            ros_thread.start()

        # Publish a shared mission start timestamp.
        def signal_mission_start(execution):
            execution_monitor.begin_mission()
            active_faults = (
                imu_faults
                + lidar_faults
                + network_faults
            )

            if not active_faults:
                return

            qos = QoSProfile(
                depth=1,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            )

            publishers = []

            robot_names = set(
                fault["target"] for fault in active_faults
            )

            for name in sorted(robot_names):
                node = rclpy.create_node(
                    f"mission_start_{name}_{test_number}"
                )
                start_nodes.append(node)

                publisher = node.create_publisher(
                    Float64,
                    f"/{name}/mission_start",
                    qos,
                )

                publishers.append(publisher)

            timestamp = time.monotonic()

            for publisher in publishers:
                msg = Float64()
                msg.data = timestamp
                publisher.publish(msg)

        # Stop network injectors at mission termination.
        def signal_mission_end(execution):
            execution_monitor.end_mission()
            for injector in injectors:
                injector.end_mission()

        def start_target():
            target_log = Path("/workspace/logs/target.log")

            log_offset = (
                target_log.stat().st_size
                if target_log.exists()
                else 0
            )

            with target_log.open("a") as log:
                process = subprocess.Popen(
                    mission_spec["target_command"],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )

            application_processes.append(process)

            execution_monitor.watch_target(
                process,
                str(target_log),
                log_offset,
            )

            return process

        # Start execution monitor.
        execution_monitor.start()

        # Execute mission.
        execution_callbacks = {
            "on_prepared": prepare,
            "on_started": signal_mission_start,
            "on_finished": signal_mission_end,
        }

        if mission_spec["name"] == "target_defined":
            execution_callbacks["start_target"] = start_target

        execution_result = mission_executor.execute(
            **execution_callbacks,
        )

        # Collect ground truth for all robots.
        observation = {
            "final_poses": {},
            "errors": {},
        }

        for robot in robots:
            robot_name = robot["name"]

            try:
                observation["final_poses"][robot_name] = (
                    get_ground_truth_pose(robot_name)
                )

            except Exception as exc:
                observation["final_poses"][robot_name] = None
                observation["errors"][robot_name] = repr(exc)

        # Preserve compatibility with the existing single-robot oracle.
        if len(robots) == 1:
            observation["final_pose"] = observation[
                "final_poses"
            ][robots[0]["name"]]

        execution_result["behavior_results"][
            "ground_truth"
        ] = observation

    except Exception as exc:
        execution_result = {
            "status": "ERROR",
            "reason": repr(exc),
            "behavior_results": execution_result.get(
                "behavior_results", {}
            ),
            "execution_time": (
                time.monotonic() - start_time
            ),
        }

        print(
            f"Test #{test_number} execution error: "
            f"{exc}"
        )

    finally:
        # Collect execution monitoring results.
        execution_result["behavior_results"][
            "collision_monitor"
        ] = execution_monitor.stop()

        execution_result["behavior_results"][
            "application_status"
        ] = execution_monitor.collect_application_status()

        execution_result["behavior_results"][
            "robot_state_monitor"
        ] = execution_monitor.collect_robot_states()

        execution_result["behavior_results"][
            "mission_observations"
        ] = execution_monitor.collect_mission_observations()

        # Stop external application processes.
        for proc in reversed(application_processes):
            stop_process(proc)

        # Ensure network injectors are stopped.
        for injector in injectors:
            try:
                injector.end_mission()
            except Exception as exc:
                print(
                    f"Network injector stop error: {exc}"
                )

        # Stop ROS executor.
        executor_stopped = True

        if ros_executor is not None:
            executor_stopped = ros_executor.shutdown(
                timeout_sec=5.0
            )

        if ros_thread is not None:
            ros_thread.join(timeout=5.0)

            if ros_thread.is_alive():
                executor_stopped = False

        # Finalize network feedback.
        if executor_stopped:
            for injector in injectors:
                try:
                    injector.finalize_feedback()
                except Exception as exc:
                    print(
                        f"Network feedback error: {exc}"
                    )
                finally:
                    injector.destroy_node()

        else:
            print("Network ROS executor did not stop")

        # Stop IMU and EKF processes.
        for proc in reversed(sensor_processes):
            stop_process(proc)

        for node in start_nodes:
            node.destroy_node()

        scenario.stop_simulation()
        time.sleep(2)

    fault_feedback = {}

    for key, feedback_file in feedback_files.items():
        if not feedback_file.exists():
            fault_feedback[key] = {
                "feedback_status": "missing",
                "feedback_file": str(feedback_file),
            }
            continue

        try:
            with open(
                feedback_file,
                "r",
                encoding="utf-8",
            ) as file:
                data = json.load(file)

            data["feedback_status"] = (
                "complete"
                if data.get("feedback_complete", False)
                else "partial"
            )

            data["feedback_file"] = str(feedback_file)
            fault_feedback[key] = data

        except (OSError, ValueError) as exc:
            fault_feedback[key] = {
                "feedback_status": "read_error",
                "feedback_file": str(feedback_file),
                "error": repr(exc),
            }

    # Evaluate test result.
    oracle = BugOracle()

    result = oracle.evaluate_test(
        application=test_case.get("application", "internal"),
        mission_spec=mission_spec,
        execution_result=execution_result,
        robot_names=[robot["name"] for robot in robots],
        world=scenario_spec["world"],
    )

    print(
        f"Test #{test_number}: "
        f"{result['result']} "
        f"(Mission: {execution_result['status']}, "
        f"Reason: {result['reason']})"
    )

    # Keep oracle metrics instead of raw observation histories.
    execution_result["behavior_results"].pop(
        "mission_observations",
        None,
    )

    save_result(
        result_file,
        test_number,
        test_case,
        result,
        execution_result,
        fault_feedback,
    )

    return result


def choose_parameter(value, bounds, mode):
    low, high = bounds

    if not all(
        math.isfinite(v) for v in (low, high)
    ):
        raise ValueError(
            f"Non-finite parameter range: {bounds}"
        )

    if low < 0 or high < low:
        raise ValueError(
            f"Invalid parameter range: {bounds}"
        )

    if value is not None:
        if (
            not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(
                f"Invalid parameter: {value}"
            )

        return value

    if mode == "fixed":
        return low

    return random.uniform(low, high)

def choose_discrete_parameter(value, bounds, mode, minimum, maximum, step):
    candidates = [
        float(v)
        for v in range(minimum, maximum + 1, step)
        if bounds[0] <= v <= bounds[1]
    ]

    if not candidates:
        raise ValueError(f"No valid candidates in range: {bounds}")

    if value is not None:
        if not math.isfinite(value) or not any(
            math.isclose(value, v, abs_tol=1e-9) for v in candidates
        ):
            raise ValueError(f"Invalid discrete parameter: {value}")
        return value

    if mode == "fixed":
        return candidates[0]

    return random.choice(candidates)


def parse_args(args=None):
    parser = argparse.ArgumentParser(
        description="Run multi-robot mission tests"
    )

    parser.add_argument(
        "--mode",
        choices=["random", "fixed"],
        default="random",
    )

    parser.add_argument(
        "--application",
        choices=["internal", "nav2"],
        default="internal",
    )

    parser.add_argument(
        "--target-command",
        default=None,
    )

    parser.add_argument(
        "--target-duration",
        type=float,
        default=120.0,
    )

    parser.add_argument(
        "--mission",
        default="leader_follower",
    )

    parser.add_argument(
        "--world",
        default="dqn_stage4",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--count",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--result-file",
        default=RESULT_FILE,
    )

    # IMU attack type.
    parser.add_argument(
        "--imu-fault",
        choices=["acoustic", "gyro_acoustic"],
        default=None,
    )

    # Explicit acoustic attack parameters.
    parser.add_argument(
        "--imu-amplitude",
        type=float,
        default=None,
        help="Accelerometer error amplitude (m/s^2)",
    )

    parser.add_argument(
        "--imu-frequency",
        type=float,
        default=None,
        help="Acoustic frequency (Hz)",
    )

    parser.add_argument(
        "--imu-phase",
        type=float,
        default=None,
        help="Acoustic phase (degrees)",
    )

    parser.add_argument(
        "--imu-start-time",
        type=float,
        default=None,
        help="Attack start time (seconds)",
    )

    # Temporary parameter ranges for initial testing.
    parser.add_argument(
        "--imu-amplitude-range",
        type=float,
        nargs=2,
        default=[0.0, 90.0],
        metavar=("MIN", "MAX"),
    )

    parser.add_argument(
        "--imu-frequency-range",
        type=float,
        nargs=2,
        default=[5000.0, 5200.0],
        metavar=("MIN", "MAX"),
    )

    parser.add_argument(
        "--gyro-amplitude-range",
        type=float,
        nargs=2,
        default=[0.0, 4.0],
        metavar=("MIN", "MAX"),
    )

    parser.add_argument(
        "--gyro-frequency-range",
        type=float,
        nargs=2,
        default=[0.0, 200.0],
        metavar=("MIN", "MAX"),
    )    

    parser.add_argument(
        "--imu-start-time-range",
        type=float,
        nargs=2,
        default=[0.0, 10.0],
        metavar=("MIN", "MAX"),
    )

    parser.add_argument(
        "--lidar-fault",
        choices=["ghost", "removal"],
        default=None,
    )

    parser.add_argument(
        "--lidar-sector",
        choices=["global", "front", "left", "right", "rear"],
        default="front",
    )

    parser.add_argument(
        "--lidar-attack-angle",
        type=float,
        default=0.0,
    )

    parser.add_argument(
        "--lidar-angular-width",
        type=float,
        choices=[0.0, 1.0],
        default=0.0,
    )

    parser.add_argument(
        "--lidar-ghost-distance",
        type=float,
        default=0.3,
    )

    parser.add_argument(
        "--lidar-start-time",
        type=float,
        default=5.0,
    )

    # Network fault configuration.
    parser.add_argument(
        "--network-fault",
        choices=NETWORK_FAULT_TYPES,
        default=None,
    )

    parser.add_argument(
        "--network-target-robot",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--network-target-topic",
        choices=NETWORK_TARGET_TOPICS,
        default=None,
    )

    # Network attack parameters.
    parser.add_argument(
        "--network-delay-ms",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--network-loss-probability",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--network-jitter-ms",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--network-reorder-probability",
        type=float,
        default=None,
    )

    # Network attack timing.
    parser.add_argument(
        "--network-start-time",
        type=float,
        default=None,
    )

    duration_group = parser.add_mutually_exclusive_group()

    duration_group.add_argument(
        "--network-duration",
        type=float,
        default=None,
    )

    duration_group.add_argument(
        "--network-continuous",
        action="store_true",
    )

    return parser.parse_args(args)


def main(args=None):
    options = parse_args(args)  

    target_command = None

    if options.target_command is not None:
        if options.application != "nav2":
            raise ValueError(
                "External target requires Nav2"
            )

        target_command = shlex.split(options.target_command)

        if not target_command:
            raise ValueError("Empty target command")

        if (
            not math.isfinite(options.target_duration)
            or options.target_duration <= 0
        ):
            raise ValueError("Invalid target duration")

        options.mission = "target_defined"

    elif options.mission == "target_defined":
        raise ValueError("--target-command is required")

    test_count = (
        options.count
        if options.count is not None
        else (
            1
            if options.mode == "fixed"
            else TEST_COUNT
        )
    )

    if test_count < 1:
        raise ValueError(
            "--count must be at least 1"
        )

    ros_args = [
        "--ros-args",
        "--log-level",
        "fatal",
    ]

    # Route behavior odometry through EKF
    # when IMU attack is enabled.
    if options.imu_fault:
        for name in (
            "tb0_0",
            "tb0_1",
            "tb0_2",
        ):
            ros_args += [
                "-r",
                (
                    f"/{name}/odom:="
                    f"/{name}/odometry/filtered"
                ),
            ]

    # Route behavior LiDAR subscriptions through faulty scans.
    if options.lidar_fault:
        for name in ("tb0_0", "tb0_1", "tb0_2"):
            ros_args += [
                "-r",
                f"/{name}/scan:=/{name}/scan_faulty",
            ]

    rclpy.init(args=ros_args)

    success_count = 0
    failure_count = 0
    inconclusive_count = 0

    generator = TestCaseGenerator()

    if options.mode == "random":
        random.seed(options.seed)

    try:
        for index in range(
            1,
            test_count + 1,
        ):
            try:
                if target_command is not None:
                    if options.mode == "fixed":
                        random.seed(options.seed)

                    test_case = generator.generate(
                        mission_name="target_defined",
                        world=options.world,
                        application=options.application,
                    )

                    test_case["mission"]["target_command"] = (
                        target_command
                    )
                    test_case["mission"]["observation_duration"] = (
                        options.target_duration
                    )

                elif options.mode == "fixed":
                    random.seed(options.seed)
                    test_case = generator.generate(
                        mission_name=options.mission,
                        world=options.world,
                        application=options.application,
                    )
                else:
                    if options.imu_fault:
                        test_case = generator.generate(
                            mission_name=options.mission,
                            world=options.world,
                            application=options.application,
                        )
                    else:
                        test_case = generator.generate(
                            application=options.application,
                        )

                # Add acoustic IMU faults.
                if options.imu_fault:

                    if options.imu_fault == "gyro_acoustic":
                        amplitude_range = options.gyro_amplitude_range
                        frequency_range = options.gyro_frequency_range
                    else:
                        amplitude_range = options.imu_amplitude_range
                        frequency_range = options.imu_frequency_range

                    amplitude = choose_parameter(
                        options.imu_amplitude,
                        amplitude_range,
                        options.mode,
                    )

                    frequency = choose_parameter(
                        options.imu_frequency,
                        frequency_range,
                        options.mode,
                    )

                    phase = (
                        options.imu_phase
                        if options.imu_phase is not None
                        else (
                            0.0 if options.mode == "fixed"
                            else random.uniform(0.0, 360.0)
                        )
                    )

                    if not math.isfinite(phase) or not 0.0 <= phase < 360.0:
                        raise ValueError("IMU phase must be in [0, 360) degrees")

                    duration = None

                    if options.mode == "fixed":
                        attack_start = (
                            options.imu_start_time
                            if options.imu_start_time is not None
                            else 0.0
                        )

                    else:
                        # 80% continuous, 20% finite attack.
                        finite = random.random() < 0.2

                        if finite:
                            duration = random.uniform(2.0, 10.0)

                        attack_start = (
                            options.imu_start_time
                            if options.imu_start_time is not None
                            else choose_parameter(
                                None,
                                options.imu_start_time_range,
                                options.mode,
                            )
                        )

                    if not math.isfinite(attack_start) or attack_start < 0:
                        raise ValueError("Invalid IMU attack start time")

                    generator.add_imu_faults(
                        test_case,
                        amplitude=amplitude,
                        frequency=frequency,
                        start_time=attack_start,
                    )

                    for fault in test_case["faults"]:
                        if (
                            fault.get("domain") == "sensor"
                            and fault.get("sensor") == "imu"
                        ):
                            fault["parameters"]["phase"] = phase
                            fault["parameters"]["duration"] = duration
                            fault["parameters"]["imu_target"] = (
                                "gyroscope"
                                if options.imu_fault == "gyro_acoustic"
                                else "accelerometer"
                            )

                # Add LiDAR faults.
                if options.lidar_fault:
                    generator.add_lidar_faults(
                        test_case,
                        attack_type=options.lidar_fault,
                        sector=options.lidar_sector,
                        attack_angle=options.lidar_attack_angle,
                        angular_width=options.lidar_angular_width,
                        ghost_distance=options.lidar_ghost_distance,
                        start_time=options.lidar_start_time,
                    )

                # Add network faults.
                if options.network_fault:
                    parameters = {}

                    parameter_map = {
                        "delay": (
                            "delay_ms",
                            options.network_delay_ms,
                        ),
                        "packet_loss": (
                            "loss_probability",
                            options.network_loss_probability,
                        ),
                        "jitter": (
                            "jitter_ms",
                            options.network_jitter_ms,
                        ),
                        "reordering": (
                            "reorder_probability",
                            options.network_reorder_probability,
                        ),
                    }

                    if options.network_fault in parameter_map:
                        key, value = parameter_map[
                            options.network_fault
                        ]

                        if value is not None:
                            parameters[key] = value

                    if options.network_start_time is not None:
                        parameters["start_time"] = (
                            options.network_start_time
                        )
                    elif options.mode == "fixed":
                        parameters["start_time"] = 0.0

                    if options.network_continuous:
                        if options.network_fault == "interruption":
                            raise ValueError(
                                "Interruption requires a finite duration"
                            )

                        parameters["duration"] = None

                    elif options.network_duration is not None:
                        parameters["duration"] = (
                            options.network_duration
                        )

                    elif (
                        options.mode == "fixed"
                        and options.network_fault != "interruption"
                    ):
                        parameters["duration"] = None

                    generator.add_network_faults(
                        test_case,
                        attack_type=options.network_fault,
                        target_robot=options.network_target_robot,
                        target_topic=options.network_target_topic,
                        parameters=parameters,
                    )

                # Run test.
                result = run_test(
                    index,
                    test_case,
                    options.result_file,
                    seed=options.seed,
                )

                if result["result"] == "SUCCESS":
                    success_count += 1
                elif result["result"] == "INCONCLUSIVE":
                    inconclusive_count += 1
                else:
                    failure_count += 1

            except Exception as exc:
                failure_count += 1

                print(
                    f"\n[Test #{index}] ERROR: {exc}"
                )

        print("\n================================")
        print("Test Summary")
        print("================================")
        print(f"Mode        : {options.mode}")
        print(f"Total Tests : {test_count}")
        print(f"SUCCESS     : {success_count}")
        print(f"FAILURE     : {failure_count}")
        print(f"INCONCLUSIVE: {inconclusive_count}")
        print(f"Results     : {options.result_file}")
        print("================================")

    finally:
        rclpy.shutdown()


if __name__ == "__main__":
    main()