import time
import math
from pathlib import Path
import rclpy

from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from rclpy.action import ActionClient

from nav2_msgs.action import NavigateToPose
from nav2_msgs.srv import ManageLifecycleNodes
from geometry_msgs.msg import PoseWithCovarianceStamped
from action_msgs.msg import GoalStatus

TURTLEBOT3_URDF = (
    "/opt/ros/humble/share/turtlebot3_description/"
    "urdf/turtlebot3_burger.urdf"
)

NAV2_LAUNCH = (
    "/opt/ros/humble/share/nav2_bringup/"
    "launch/bringup_launch.py"
)

MAP_DIR = "/workspace/src/multi_robot_fuzzer/config/maps"

NAV2_PARAMS = (
    "/opt/ros/humble/share/turtlebot3_navigation2/"
    "param/humble/burger.yaml"
)


def get_robot_state_publisher_command(robot_name):
    with open(TURTLEBOT3_URDF, "r") as f:
        robot_description = f.read().replace("${namespace}", "")

    return [
        "ros2",
        "run",
        "robot_state_publisher",
        "robot_state_publisher",
        "--ros-args",
        "--disable-stdout-logs",
        "-p", "use_sim_time:=true",
        "-r", f"__ns:=/{robot_name}",
        "-p", f"robot_description:={robot_description}",
    ]


def get_nav2_command(
    robot_name,
    world,
    scan_topic=None,
    odom_topic=None,
    cmd_vel_topic=None,
):
    map_path = Path(MAP_DIR) / f"{world}.yaml"

    if not map_path.is_file():
        raise FileNotFoundError(map_path)

    scan_topic = scan_topic or f"/{robot_name}/scan"
    odom_topic = odom_topic or f"/{robot_name}/odom"
    cmd_vel_topic = cmd_vel_topic or f"/{robot_name}/cmd_vel_raw"

    launch_code = f"""
from launch import LaunchDescription, LaunchService
from launch.actions import GroupAction, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import SetRemap, SetParameter

ld = LaunchDescription([
    GroupAction([
        SetParameter(name='use_sim_time', value=True),
        SetRemap(src='/scan', dst={scan_topic!r}),
        SetRemap(src='/odom', dst={odom_topic!r}),
        SetRemap(src='behavior_server:cmd_vel', dst={cmd_vel_topic!r}),
        SetRemap(src='velocity_smoother:cmd_vel_smoothed', dst={cmd_vel_topic!r}),

        IncludeLaunchDescription(
            PythonLaunchDescriptionSource({NAV2_LAUNCH!r}),
            launch_arguments={{
                'map': {str(map_path)!r},
                'params_file': {NAV2_PARAMS!r},
                'use_sim_time': 'True',
                'autostart': 'False',
                'slam': 'False',
                'use_composition': 'True',
                'log_level': 'info',
            }}.items(),
        ),
    ]),
])

ls = LaunchService()
ls.include_launch_description(ld)
ls.run()
"""

    return ["python3", "-c", launch_code]


class Nav2Application:
    def __init__(self, node):
        self.node = node

        self.action_client = ActionClient(
            node,
            NavigateToPose,
            '/navigate_to_pose'
        )

        self.initial_pose_pub = node.create_publisher(
            PoseWithCovarianceStamped,
            '/initialpose',
            10
        )

    def wait_until_ready(self, timeout=10.0):
        return self.action_client.wait_for_server(
            timeout_sec=timeout
        )

    def set_initial_pose(self, x, y, yaw=0.0):
        msg = PoseWithCovarianceStamped()

        msg.header.frame_id = 'map'
        msg.header.stamp = self.node.get_clock().now().to_msg()

        msg.pose.pose.position.x = float(x)
        msg.pose.pose.position.y = float(y)

        msg.pose.pose.orientation.z = math.sin(yaw / 2.0)
        msg.pose.pose.orientation.w = math.cos(yaw / 2.0)

        msg.pose.covariance[0] = 0.25
        msg.pose.covariance[7] = 0.25
        msg.pose.covariance[35] = 0.0685

        self.initial_pose_pub.publish(msg)

    def navigate_to_pose(
        self, x, y, yaw=0.0, feedback_callback=None
    ):
        goal = NavigateToPose.Goal()

        goal.pose.header.frame_id = 'map'
        goal.pose.header.stamp = (
            self.node.get_clock().now().to_msg()
        )

        goal.pose.pose.position.x = float(x)
        goal.pose.pose.position.y = float(y)

        goal.pose.pose.orientation.z = math.sin(yaw / 2.0)
        goal.pose.pose.orientation.w = math.cos(yaw / 2.0)

        return self.action_client.send_goal_async(
            goal,
            feedback_callback=feedback_callback,
        )

    def get_result(self, goal_handle):
        return goal_handle.get_result_async()

    def cancel_goal(self, goal_handle):
        return goal_handle.cancel_goal_async()

    @staticmethod
    def is_succeeded(status):
        return status == GoalStatus.STATUS_SUCCEEDED

    def destroy(self):
        self.action_client.destroy()
        self.node.destroy_publisher(self.initial_pose_pub)

class Nav2Interface:
    """Manage Nav2-specific mission execution."""

    SUPPORTED_MISSIONS = ("navigation", "target_defined")

    def __init__(self, startup_timeout=120.0):
        self.startup_timeout = startup_timeout

        self.spec = None
        self.robot = None

        self.node = None
        self.executor = None
        self.app = None

        self.goal_future = None
        self.goal_handle = None
        self.action_status = None

        self.last_response_time = None
        self.feedback_count = 0

    def input_topic(self, robot_name):
        return f"/{robot_name}/cmd_vel_raw"

    def _validate(self, mission_spec, scenario_spec):
        if mission_spec["name"] not in self.SUPPORTED_MISSIONS:
            raise ValueError(
                f"Unsupported Nav2 mission: "
                f"{mission_spec['name']}"
            )

        robots = scenario_spec["robots"]

        if len(robots) != 1:
            raise ValueError(
                "Nav2 currently supports one robot only"
            )

        if mission_spec["name"] == "navigation":
            params = mission_spec["parameters"]

            if params["robot"] != robots[0]["name"]:
                raise ValueError("Robot name mismatch")

        self.spec = mission_spec
        self.robot = robots[0]

    def _wait_future(self, future, timeout):
        self.executor.spin_until_future_complete(
            future,
            timeout_sec=max(0.0, timeout),
        )

        if not future.done():
            return None

        return future.result()

    def _startup(self, manager_name, deadline):
        client = self.node.create_client(
            ManageLifecycleNodes,
            f"/{manager_name}/manage_nodes",
        )

        try:
            remaining = deadline - time.monotonic()

            if remaining <= 0 or not client.wait_for_service(
                timeout_sec=remaining
            ):
                raise TimeoutError(
                    f"{manager_name} service unavailable"
                )

            request = ManageLifecycleNodes.Request()
            request.command = ManageLifecycleNodes.Request.STARTUP

            future = client.call_async(request)

            response = self._wait_future(
                future,
                deadline - time.monotonic(),
            )

            if response is None:
                raise TimeoutError(
                    f"{manager_name} startup timeout"
                )

            if not response.success:
                raise RuntimeError(
                    f"{manager_name} startup failed"
                )

        finally:
            self.node.destroy_client(client)

    def prepare(self, mission_spec, scenario_spec):
        self._validate(mission_spec, scenario_spec)

        self.node = rclpy.create_node(
            "nav2_interface",
            use_global_arguments=False,
            parameter_overrides=[
                Parameter("use_sim_time", value=True)
            ],
        )

        self.executor = SingleThreadedExecutor(
            context=self.node.context
        )

        self.executor.add_node(self.node)

        self.app = Nav2Application(self.node)

        deadline = (
            time.monotonic() + self.startup_timeout
        )

        # Initialize localization.
        self._startup(
            "lifecycle_manager_localization",
            deadline,
        )

        while rclpy.ok():
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    "Initial pose initialization timeout"
                )

            self.executor.spin_once(timeout_sec=0.1)

            if (
                self.app.initial_pose_pub
                .get_subscription_count() > 0
                and self.node.get_clock()
                .now().nanoseconds > 0
            ):
                break
        else:
            raise RuntimeError("ROS shutdown")

        # Initialize robot localization.
        spawn = self.robot["spawn"]

        self.app.set_initial_pose(
            spawn["x"],
            spawn["y"],
            spawn["yaw"],
        )

        # Initialize navigation.
        self._startup(
            "lifecycle_manager_navigation",
            deadline,
        )

        remaining = deadline - time.monotonic()

        if remaining <= 0 or not self.app.wait_until_ready(
            timeout=remaining
        ):
            raise TimeoutError(
                "NavigateToPose action server unavailable"
            )

        print("[Nav2] Application ready")

    def _make_result(self, status, reason, elapsed):
        return {
            "status": status,
            "reason": reason,
            "behavior_results": {
                "nav2_0": {
                    "status": status,
                    "success": status == "COMPLETED",
                    "metric": None,
                    "execution_time": elapsed,
                    "error": (
                        reason if status == "ERROR"
                        else None
                    ),
                    "action_status": self.action_status,
                },
                "application_response": {
                    "execution_status": status,
                    "feedback_count": self.feedback_count,
                    "last_response_age": (
                        time.monotonic()
                        - self.last_response_time
                    ),
                },
            },
        }

    def execute(self, timeout=120.0):
        start_time = time.monotonic()
        deadline = start_time + timeout

        self.last_response_time = start_time
        self.feedback_count = 0

        params = self.spec["parameters"]

        print(
            f"[Nav2] Navigation goal: "
            f"({params['goal_x']}, {params['goal_y']})"
        )

        self.goal_future = self.app.navigate_to_pose(
            params["goal_x"],
            params["goal_y"],
            params.get("goal_yaw", 0.0),
            feedback_callback=self._feedback_callback,
        )

        self.goal_handle = self._wait_future(
            self.goal_future,
            deadline - time.monotonic(),
        )

        if self.goal_handle is not None:
            self.last_response_time = time.monotonic()

        if self.goal_handle is None:
            status = "TIMEOUT"
            reason = "goal_response_timeout"

        elif not self.goal_handle.accepted:
            status = "FAILED"
            reason = "goal_rejected"

        else:
            print("[Nav2] Goal accepted")

            result_future = self.app.get_result(
                self.goal_handle
            )

            result = self._wait_future(
                result_future,
                deadline - time.monotonic(),
            )

            if result is None:
                status = "TIMEOUT"
                reason = "mission_timeout"

            else:
                self.last_response_time = time.monotonic()
                self.action_status = result.status

                if self.app.is_succeeded(result.status):
                    status = "COMPLETED"
                    reason = "nav2_goal_succeeded"

                elif result.status == GoalStatus.STATUS_ABORTED:
                    status = "FAILED"
                    reason = "nav2_goal_aborted"

                elif result.status == GoalStatus.STATUS_CANCELED:
                    status = "FAILED"
                    reason = "nav2_goal_canceled"

                else:
                    status = "ERROR"
                    reason = (
                        f"unexpected_action_status: "
                        f"{result.status}"
                    )

        print(f"[Nav2] {status}: {reason}")

        return self._make_result(
            status,
            reason,
            time.monotonic() - start_time,
        )

    def stop(self):
        if self.app is None:
            return

        if (
            self.goal_handle is None
            and self.goal_future is not None
        ):
            self.goal_handle = self._wait_future(
                self.goal_future,
                3.0,
            )

            if self.goal_handle is None:
                raise RuntimeError(
                    "Goal state could not be determined"
                )

        if (
            self.goal_handle is None
            or not self.goal_handle.accepted
        ):
            return

        terminal_states = (
            GoalStatus.STATUS_SUCCEEDED,
            GoalStatus.STATUS_ABORTED,
            GoalStatus.STATUS_CANCELED,
        )

        if (
            self.action_status in terminal_states
            or self.goal_handle.status in terminal_states
        ):
            return

        future = self.app.cancel_goal(
            self.goal_handle
        )

        response = self._wait_future(future, 3.0)

        if response is None:
            raise RuntimeError("Goal cancellation timeout")

        result_future = self.app.get_result(
            self.goal_handle
        )

        result = self._wait_future(result_future, 3.0)

        if (
            result is None
            or result.status not in terminal_states
        ):
            raise RuntimeError(
                "Goal termination not confirmed"
            )

        self.action_status = result.status

    def destroy(self):
        try:
            if self.app is not None:
                self.app.destroy()
        finally:
            try:
                if self.executor is not None:
                    if self.node is not None:
                        self.executor.remove_node(self.node)

                    self.executor.shutdown()
            finally:
                if self.node is not None:
                    self.node.destroy_node()

    def _feedback_callback(self, feedback):
        self.last_response_time = time.monotonic()
        self.feedback_count += 1