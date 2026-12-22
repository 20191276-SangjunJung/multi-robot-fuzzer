import math

from rclpy.action import ActionClient
from nav2_msgs.action import NavigateToPose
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

NAV2_MAP = (
    "/opt/ros/humble/share/turtlebot3_navigation2/"
    "map/map.yaml"
)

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
        "-p", "use_sim_time:=true",
        "-r", f"__ns:=/{robot_name}",
        "-p", f"robot_description:={robot_description}",
    ]


def get_nav2_command(
    robot_name,
    scan_topic=None,
    odom_topic=None,
    cmd_vel_topic=None,
):
    scan_topic = scan_topic or f"/{robot_name}/scan"
    odom_topic = odom_topic or f"/{robot_name}/odom"
    cmd_vel_topic = cmd_vel_topic or f"/{robot_name}/cmd_vel"

    launch_code = f"""
from launch import LaunchDescription, LaunchService
from launch.actions import IncludeLaunchDescription, GroupAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import SetRemap

ld = LaunchDescription([
    GroupAction([
        SetRemap(src='/scan', dst={scan_topic!r}),
        SetRemap(src='/odom', dst={odom_topic!r}),
        SetRemap(src='/cmd_vel', dst={cmd_vel_topic!r}),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource({NAV2_LAUNCH!r}),
            launch_arguments={{
                'map': {NAV2_MAP!r},
                'params_file': {NAV2_PARAMS!r},
                'use_sim_time': 'True',
                'autostart': 'True',
                'slam': 'False',
                'use_composition': 'False',
            }}.items()
        )
    ])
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

    def navigate_to_pose(self, x, y, yaw=0.0):
        goal = NavigateToPose.Goal()

        goal.pose.header.frame_id = 'map'
        goal.pose.header.stamp = (
            self.node.get_clock().now().to_msg()
        )

        goal.pose.pose.position.x = float(x)
        goal.pose.pose.position.y = float(y)

        goal.pose.pose.orientation.z = math.sin(yaw / 2.0)
        goal.pose.pose.orientation.w = math.cos(yaw / 2.0)

        return self.action_client.send_goal_async(goal)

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