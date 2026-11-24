from rclpy.executors import SingleThreadedExecutor
import math
import time
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry


class Follow(Node):

    def __init__(
        self,
        leader_name="tb0_0",
        follower_name="tb0_1",
        follow_distance=0.8,
        tolerance=0.1,
        timeout=15.0,
        odom_topics=None,
    ):
        super().__init__("follow_node")
        self._local_executor = SingleThreadedExecutor(context=self.context)
        self.leader_name = leader_name
        self.follower_name = follower_name
        self.follow_distance = follow_distance
        self.tolerance = tolerance
        self.timeout = timeout
        self.stop_requested = False
        self.leader_position = None
        self.follower_position = None
        self.follower_yaw = None
        self.cmd_pub = self.create_publisher(
            Twist,
            f"/{follower_name}/cmd_vel_raw",
            10,
        )
        odom_topics = odom_topics or {}

        self.leader_odom_sub = self.create_subscription(
            Odometry,
            odom_topics.get(
                leader_name,
                f"/{leader_name}/odom",
            ),
            self.leader_odom_callback,
            10,
        )
        self.follower_odom_sub = self.create_subscription(
            Odometry,
            odom_topics.get(
                follower_name,
                f"/{follower_name}/odom",
            ),
            self.follower_odom_callback,
            10,
        )

    def leader_odom_callback(self, msg):
        self.leader_position = (
            msg.pose.pose.position.x,
            msg.pose.pose.position.y,
        )

    def follower_odom_callback(self, msg):
        self.follower_position = (
            msg.pose.pose.position.x,
            msg.pose.pose.position.y,
        )
        q = msg.pose.pose.orientation
        siny_cosp = 2.0 * (
            q.w * q.z
            + q.x * q.y
        )
        cosy_cosp = 1.0 - 2.0 * (
            q.y * q.y
            + q.z * q.z
        )
        self.follower_yaw = math.atan2(
            siny_cosp,
            cosy_cosp,
        )

    def distance_to_leader(self):
        if (
            self.leader_position is None
            or self.follower_position is None
        ):
            return None

        leader_x, leader_y = self.leader_position
        follower_x, follower_y = self.follower_position
        return math.sqrt(
            (leader_x - follower_x) ** 2
            + (leader_y - follower_y) ** 2
        )

    def normalize_angle(self, angle):
        while angle > math.pi:
            angle -= 2.0 * math.pi

        while angle < -math.pi:
            angle += 2.0 * math.pi

        return angle

    def stop_robot(self):
        self.cmd_pub.publish(Twist())

    def execute(self):
        print(
            f"Follow started: leader={self.leader_name}, "
            f"follower={self.follower_name}, "
            f"distance={self.follow_distance}"
        )
        start_time = time.monotonic()
        # Wait for the first odometry messages.
        while rclpy.ok() and not self.stop_requested:
            rclpy.spin_once(
                self,
                executor=self._local_executor,
                timeout_sec=0.05,
            )

            if (
                self.leader_position is not None
                and self.follower_position is not None
                and self.follower_yaw is not None
            ):
                break

            if time.monotonic() - start_time > self.timeout:
                self.stop_robot()
                print("Follow failed: odometry timeout")
                return False, None, time.monotonic() - start_time
        # Follow until the mission requests a stop.
        while rclpy.ok() and not self.stop_requested:
            rclpy.spin_once(
                self,
                executor=self._local_executor,
                timeout_sec=0.05,
            )
            distance = self.distance_to_leader()

            if distance is None:
                continue

            if distance <= self.follow_distance + self.tolerance:
                self.stop_robot()
            else:
                leader_x, leader_y = self.leader_position
                follower_x, follower_y = self.follower_position
                target_angle = math.atan2(
                    leader_y - follower_y,
                    leader_x - follower_x,
                )
                angle_error = self.normalize_angle(
                    target_angle - self.follower_yaw
                )
                msg = Twist()

                if abs(angle_error) > 0.1:
                    msg.linear.x = 0.0
                    msg.angular.z = 0.8 * angle_error
                else:
                    msg.linear.x = 0.3
                    msg.angular.z = 0.0

                self.cmd_pub.publish(msg)

        self.stop_robot()
        elapsed = time.monotonic() - start_time
        final_distance = self.distance_to_leader()

        if final_distance is None:
            print("Follow finished: missing odometry")
            return False, None, elapsed

        success = (
            final_distance <= self.follow_distance + self.tolerance
        )
        print(
            f"Follow finished: distance={final_distance:.3f} m, "
            f"success={success}"
        )
        return success, final_distance, elapsed
