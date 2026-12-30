import math

NAV2_POSITION_TOLERANCE = 0.25
NAV2_YAW_TOLERANCE = 0.25
HANG_RESPONSE_TIMEOUT = 10.0
MAX_LINEAR_SPEED = 0.35
MAX_ANGULAR_SPEED = 3.0
MAX_TILT = 45.0

WORLD_OPERATION_BOUNDS = {
    "empty": (-5.0, 5.0, -5.0, 5.0),
    "turtlebot3_world": (-4.0, 4.0, -4.0, 4.0),
    "dqn_stage4": (-2.5, 2.5, -2.5, 2.5),
}

class BugOracle:
    """Evaluate mission semantics; never manage ROS threads or lifecycle."""

    @staticmethod
    def _matching(results, prefix):
        return [v for k, v in results.items() if k.startswith(prefix + '_')]

    @classmethod
    def _all_succeeded(cls, results, prefix, minimum=1):
        values = cls._matching(results, prefix)
        return len(values) >= minimum and all(v.get('success') is True for v in values)

    @staticmethod
    def _formation_ready(nodes):
        formations = [v for k, v in nodes.items() if k.startswith('maintain_formation_')]
        if not formations:
            return False
        for formation in formations:
            if not formation.all_odom_received():
                return False
            for name in formation.follower_names:
                target = formation.get_target_position(name)
                if target is None:
                    return False
                error = formation.distance_to_target(name, *target)
                if error is None or error > formation.tolerance:
                    return False
        return True

    @staticmethod
    def _follow_ready(nodes):
        followers = [v for k, v in nodes.items() if k.startswith('follow_')]
        if not followers:
            return False
        for follower in followers:
            distance = follower.distance_to_leader()
            if distance is None or distance > follower.follow_distance + follower.tolerance:
                return False
        return True

    def assess_progress(self, mission_spec, behavior_results, nodes):
        """Return (status, reason, stop_support). None means keep running.

        This is a semantic decision only. The executor applies stop_support.
        """
        name = mission_spec['name']
        results = behavior_results
        primary = [k for k in nodes if k.startswith(('move_to_goal_', 'explore_area_'))]
        support = [k for k in nodes if k.startswith(('follow_', 'maintain_formation_'))]

        if name == 'search':
            if any(k.startswith('search_target_') and v.get('success') is True
                   for k, v in results.items()):
                return 'COMPLETED', 'target_found', False
            if any(results[k].get('success') is False for k in primary):
                return 'FAILED', 'exploration_failed', False
            if all(results[k].get('status') != 'PENDING' for k in primary):
                return 'FAILED', 'target_not_found', False
            return None, None, False

        if any(results[k].get('success') is False for k in primary):
            return 'FAILED', 'movement_failed', False
        if any(results[k].get('success') is False for k in support):
            return 'FAILED', 'support_failed', False
        if not all(results[k].get('success') is True for k in primary):
            return None, None, False

        if name in ('formation_navigation', 'formation_obstacle_avoidance'):
            if not self._formation_ready(nodes):
                return None, None, False
        if name == 'leader_follower' and not self._follow_ready(nodes):
            return None, None, False

        if any(results[k].get('status') == 'PENDING' for k in support):
            return None, None, True

        # Recheck at completion: odometry can change while support threads stop.
        if name in ('formation_navigation', 'formation_obstacle_avoidance'):
            if not self._formation_ready(nodes):
                return 'FAILED', 'formation_error', False
        if name == 'leader_follower' and not self._follow_ready(nodes):
            return 'FAILED', 'follow_distance_exceeded', False
        return 'COMPLETED', 'primary_behaviors_completed', False

    def evaluate(self, mission_spec, execution_result):
        """Final public result format consumed by fuzzer.py."""
        name = mission_spec['name']
        status = execution_result.get('status', 'ERROR')
        reason = execution_result.get('reason')
        behaviors = execution_result.get('behavior_results', {})

        def outcome(result, explanation):
            return {'result': result, 'reason': explanation, 'mission_status': status}

        if status != 'COMPLETED':
            return outcome('FAILURE', f"{status}: {reason or 'mission_not_completed'}")

        if name == 'navigation':
            if self._all_succeeded(behaviors, 'move_to_goal'):
                return outcome('SUCCESS', 'goal_reached')
            return outcome('FAILURE', 'navigation_not_verified')

        if name == 'leader_follower':
            if self._all_succeeded(behaviors, 'move_to_goal') and reason == 'primary_behaviors_completed':
                return outcome('SUCCESS', 'leader_goal_and_final_follow_condition_met')
            return outcome('FAILURE', 'leader_follower_not_verified')

        if name in ('formation_navigation', 'formation_obstacle_avoidance'):
            if self._all_succeeded(behaviors, 'move_to_goal') and reason == 'primary_behaviors_completed':
                return outcome('SUCCESS', 'goal_and_final_formation_condition_met')
            return outcome('FAILURE', 'formation_not_verified')

        if name == 'exploration':
            if self._all_succeeded(behaviors, 'explore_area'):
                return outcome('SUCCESS', 'waypoints_completed')
            return outcome('FAILURE', 'exploration_not_verified')

        if name == 'search':
            if reason == 'target_found' and self._all_succeeded(behaviors, 'search_target'):
                return outcome('SUCCESS', 'target_found')
            return outcome('FAILURE', 'target_not_verified')

        if name == 'rendezvous':
            robot_count = len({b['robot'] for b in mission_spec['behaviors']
                               if b['type'] == 'move_to_goal'})
            if self._all_succeeded(behaviors, 'move_to_goal', minimum=robot_count):
                return outcome('SUCCESS', 'all_robots_reached_rendezvous')
            return outcome('FAILURE', 'rendezvous_not_verified')

        return outcome('FAILURE', f'unknown_mission: {name}')

    def evaluate_nav2(self, mission_spec, execution_result):
        status = execution_result.get('status', 'ERROR')
        reason = execution_result.get('reason')

        def outcome(result, explanation):
            return {
                'result': result,
                'reason': explanation,
                'mission_status': status,
            }

        if mission_spec['name'] != 'navigation':
            return outcome('FAILURE', 'unsupported_nav2_mission')

        parameters = mission_spec['parameters']

        observation = execution_result.get(
            'behavior_results', {}
        ).get('ground_truth', {})

        pose = observation.get('final_pose')

        if pose is not None:
            position_error = math.hypot(
                pose['x'] - parameters['goal_x'],
                pose['y'] - parameters['goal_y'],
            )

            yaw_diff = pose['yaw'] - parameters['goal_yaw']

            yaw_error = abs(
                math.atan2(
                    math.sin(yaw_diff),
                    math.cos(yaw_diff),
                )
            )

            observation['position_error'] = position_error
            observation['yaw_error'] = yaw_error

            print(
                f"[Oracle] Actual pose: "
                f"({pose['x']:.3f}, "
                f"{pose['y']:.3f}, "
                f"{pose['yaw']:.3f})"
            )

            print(
                f"[Oracle] Position error: "
                f"{position_error:.3f} m"
            )

            print(
                f"[Oracle] Yaw error: "
                f"{yaw_error:.3f} rad"
            )

        if status != 'COMPLETED':
            return outcome(
                'FAILURE',
                f"{status}: {reason or 'mission_not_completed'}",
            )

        if pose is None:
            return outcome('FAILURE', 'ground_truth_unavailable')

        if position_error > NAV2_POSITION_TOLERANCE:
            return outcome(
                'FAILURE',
                'nav2_position_tolerance_exceeded',
            )

        if yaw_error > NAV2_YAW_TOLERANCE:
            return outcome(
                'FAILURE',
                'nav2_yaw_tolerance_exceeded',
            )

        return outcome('SUCCESS', 'navigation_verified')

    @staticmethod
    def evaluate_collision(execution_result, robot_names):
        observation = execution_result.get(
            "behavior_results", {}
        ).get("collision_monitor", {})

        robot_names = set(robot_names)

        normal_ground_links = {
            "wheel_left_link",
            "wheel_right_link",
            "caster_back_link",
        }

        collisions = []

        for collision1, collision2 in observation.get("contacts", []):
            parts1 = collision1.split("::")
            parts2 = collision2.split("::")

            model1 = parts1[0]
            model2 = parts2[0]

            # Ignore contacts unrelated to robots.
            if model1 not in robot_names and model2 not in robot_names:
                continue

            # Ignore self-contact.
            if model1 == model2:
                continue

            # Ignore normal ground contact.
            if model1 == "ground_plane":
                if len(parts2) > 1 and parts2[1] in normal_ground_links:
                    continue

            if model2 == "ground_plane":
                if len(parts1) > 1 and parts1[1] in normal_ground_links:
                    continue

            collisions.append([collision1, collision2])

        observation["collisions"] = collisions

        if collisions:
            print("[Oracle] Collision detected")

            for collision1, collision2 in collisions:
                print(f"  {collision1} <-> {collision2}")

            return {
                "result": "FAILURE",
                "reason": "collision_detected",
                "mission_status": execution_result["status"],
            }

        if observation.get("status") != "complete":
            print("[Oracle] Collision monitoring unavailable")

            if execution_result["status"] == "COMPLETED":
                return {
                    "result": "FAILURE",
                    "reason": "collision_monitor_unavailable",
                    "mission_status": execution_result["status"],
                }

            return None

        print("[Oracle] No collision detected")
        return None

    def evaluate_test(
        self,
        application,
        mission_spec,
        execution_result,
        robot_names,
        world,
    ):
        if application == "nav2":
            mission_result = self.evaluate_nav2(
                mission_spec,
                execution_result,
            )
        else:
            mission_result = self.evaluate(
                mission_spec,
                execution_result,
            )

        general_result = self.evaluate_general(
            execution_result,
            robot_names,
            world,
        )

        if general_result is not None:
            return general_result

        return mission_result

    @staticmethod
    def evaluate_software_crash(execution_result):
        observation = execution_result.get(
            "behavior_results", {}
        ).get("application_status", {})

        if observation.get("status") in (
            "not_applicable",
            "not_started",
        ):
            return None

        returncode = observation.get("returncode")

        abnormal_exits = [
            process
            for process in observation.get("process_exits", [])
            if process["exit_code"] != 0
        ]

        if returncode not in (None, 0) or abnormal_exits:
            print("[Oracle] Software crash detected")

            if returncode not in (None, 0):
                print(f"  Application exit code: {returncode}")

            for process in abnormal_exits:
                print(
                    f"  {process['process']}: "
                    f"exit code={process['exit_code']}"
                )

            return {
                "result": "FAILURE",
                "reason": "software_crash_detected",
                "mission_status": execution_result["status"],
            }

        if observation.get("status") != "complete":
            print("[Oracle] Software crash monitoring unavailable")

            if execution_result["status"] == "COMPLETED":
                return {
                    "result": "FAILURE",
                    "reason": "crash_monitor_unavailable",
                    "mission_status": execution_result["status"],
                }

            return None

        print("[Oracle] No software crash detected")
        return None

    def evaluate_general(self, execution_result, robot_names, world):
        collision_result = self.evaluate_collision(
            execution_result,
            robot_names,
        )

        crash_result = self.evaluate_software_crash(
            execution_result,
        )

        if (
            crash_result is not None
            and crash_result["reason"] == "software_crash_detected"
        ):
            hang_result = None
        else:
            hang_result = self.evaluate_hang(
                execution_result,
            )

        safety_result = self.evaluate_safety(
            execution_result,
            world,
        )

        execution_result["behavior_results"][
            "general_oracle_results"
        ] = {
            "collision": collision_result,
            "software_crash": crash_result,
            "hang": hang_result,
            "safety": safety_result,
        }

        return (
            crash_result
            or hang_result
            or collision_result
            or safety_result
        )

    @staticmethod
    def evaluate_hang(execution_result):
        behaviors = execution_result.get(
            "behavior_results", {}
        )

        response = behaviors.get("application_response")
        application = behaviors.get("application_status", {})

        if response is None:
            return None

        if application.get("status") != "complete":
            return None

        if application.get("returncode") is not None:
            return None

        response_age = response["last_response_age"]

        if (
            response["execution_status"] == "TIMEOUT"
            and response_age >= HANG_RESPONSE_TIMEOUT
        ):
            print(
                f"[Oracle] Hang detected: "
                f"no response for {response_age:.2f} s"
            )

            return {
                "result": "FAILURE",
                "reason": "hang_detected",
                "mission_status": execution_result["status"],
            }

        print("[Oracle] No hang detected")
        return None

    @staticmethod
    def evaluate_safety(execution_result, world):
        observation = execution_result.get(
            "behavior_results", {}
        ).get("robot_state_monitor", {})

        violations = []

        bounds = WORLD_OPERATION_BOUNDS.get(world)

        for name, state in observation.get("robots", {}).items():

            if state["samples"] == 0:
                continue

            if state["max_linear_speed"] > MAX_LINEAR_SPEED:
                violations.append({
                    "robot": name,
                    "type": "excessive_linear_speed",
                    "value": state["max_linear_speed"],
                })

            if state["max_angular_speed"] > MAX_ANGULAR_SPEED:
                violations.append({
                    "robot": name,
                    "type": "excessive_angular_speed",
                    "value": state["max_angular_speed"],
                })

            if state["max_tilt"] > MAX_TILT:
                violations.append({
                    "robot": name,
                    "type": "excessive_tilt",
                    "value": state["max_tilt"],
                })

            if bounds is not None:
                xmin, xmax, ymin, ymax = bounds

                if (
                    state["min_x"] < xmin
                    or state["max_x"] > xmax
                    or state["min_y"] < ymin
                    or state["max_y"] > ymax
                ):
                    violations.append({
                        "robot": name,
                        "type": "operation_area_violation",
                    })

        observation["violations"] = violations
        observation["area_checked"] = bounds is not None

        if violations:
            print("[Oracle] Safety violation detected")

            for violation in violations:
                print(
                    f"  {violation['robot']}: "
                    f"{violation['type']}"
                )

            return {
                "result": "FAILURE",
                "reason": "safety_violation_detected",
                "mission_status": execution_result["status"],
            }

        if observation.get("status") != "complete":
            print("[Oracle] Safety monitoring unavailable")

            if execution_result["status"] == "COMPLETED":
                return {
                    "result": "FAILURE",
                    "reason": "safety_monitor_unavailable",
                    "mission_status": execution_result["status"],
                }

            return None

        print("[Oracle] No safety violation detected")
        return None