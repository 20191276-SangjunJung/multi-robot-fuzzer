import math
from bisect import bisect_left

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

        if mission_spec["name"] == "target_defined":
            status = execution_result.get("status", "ERROR")

            return {
                "result": "INCONCLUSIVE",
                "reason": (
                    execution_result.get("reason", "execution_error")
                    if status == "ERROR"
                    else "mission_outcome_not_verified"
                ),
                "mission_status": status,
            }
        name = mission_spec['name']
        status = execution_result.get('status', 'ERROR')
        reason = execution_result.get('reason')
        behaviors = execution_result.get('behavior_results', {})

        def outcome(result, explanation):
            return {'result': result, 'reason': explanation, 'mission_status': status}

        if name == 'navigation':
            return self.evaluate_navigation(
                mission_spec,
                execution_result,
            )

        if name == 'search':
            return self.evaluate_search(
                mission_spec,
                execution_result,
            )

        if name == 'exploration':
            return self.evaluate_exploration(
                mission_spec,
                execution_result,
            )

        if status != 'COMPLETED':
            return outcome(
                'FAILURE',
                f"{status}: {reason or 'mission_not_completed'}",
            )

        if name in (
            'leader_follower',
            'formation_navigation',
            'formation_obstacle_avoidance',
            'rendezvous',
        ):
            return self.evaluate_multi_robot(
                mission_spec,
                execution_result,
            )

        return outcome('FAILURE', f'unknown_mission: {name}')

    def evaluate_navigation(
        self,
        mission_spec,
        execution_result,
    ):
        status = execution_result.get('status', 'ERROR')
        reason = execution_result.get('reason')

        def outcome(result, explanation):
            return {
                'result': result,
                'reason': explanation,
                'mission_status': status,
            }

        parameters = mission_spec.get('parameters', {})

        if 'goal_x' not in parameters:
            movement = next(
                (
                    b for b in mission_spec.get('behaviors', [])
                    if b['type'] == 'move_to_goal'
                ),
                None,
            )

            if movement is None:
                return outcome('FAILURE', 'navigation_goal_unavailable')

            parameters = movement['parameters']

        oracle = mission_spec.get('oracle', {})
        goal_yaw = parameters.get('goal_yaw')

        position_tolerance = oracle.get(
            'position_tolerance',
            0.25 if goal_yaw is not None else 0.1,
        )

        yaw_tolerance = oracle.get(
            'yaw_tolerance',
            0.25 if goal_yaw is not None else None,
        )

        observation = execution_result.get(
            'behavior_results', {}
        ).get('ground_truth', {})

        pose = observation.get('final_pose')

        if pose is not None:
            position_error = math.hypot(
                pose['x'] - parameters['goal_x'],
                pose['y'] - parameters['goal_y'],
            )

            observation['position_error'] = position_error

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

            yaw_error = None

            if goal_yaw is not None:
                yaw_diff = pose['yaw'] - goal_yaw

                yaw_error = abs(
                    math.atan2(
                        math.sin(yaw_diff),
                        math.cos(yaw_diff),
                    )
                )

                observation['yaw_error'] = yaw_error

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

        if position_error > position_tolerance:
            return outcome(
                'FAILURE',
                'position_tolerance_exceeded',
            )

        if (
            yaw_tolerance is not None
            and yaw_error is not None
            and yaw_error > yaw_tolerance
        ):
            return outcome(
                'FAILURE',
                'yaw_tolerance_exceeded',
            )

        return outcome('SUCCESS', 'navigation_verified')

    def evaluate_multi_robot(
        self,
        mission_spec,
        execution_result,
    ):
        name = mission_spec['name']
        status = execution_result.get('status', 'ERROR')

        def outcome(result, explanation):
            return {
                'result': result,
                'reason': explanation,
                'mission_status': status,
            }

        observation = execution_result.get(
            'behavior_results', {}
        ).get('ground_truth', {})

        poses = observation.get('final_poses', {})
        behaviors = mission_spec.get('behaviors', [])
        config = mission_spec.get('oracle', {})

        # Verify actual goal positions.
        moves = [
            b for b in behaviors
            if b['type'] == 'move_to_goal'
        ]

        if not moves:
            return outcome('FAILURE', 'mission_goal_unavailable')

        goal_errors = {}
        tolerance = config.get('position_tolerance', 0.1)

        for move in moves:
            robot = move['robot']
            pose = poses.get(robot)
            params = move['parameters']

            if pose is None:
                return outcome(
                    'FAILURE',
                    'ground_truth_unavailable',
                )

            goal_errors[robot] = math.hypot(
                pose['x'] - params['goal_x'],
                pose['y'] - params['goal_y'],
            )

        observation['goal_errors'] = goal_errors

        if any(error > tolerance for error in goal_errors.values()):
            return outcome('FAILURE', 'goal_tolerance_exceeded')

        # Verify rendezvous.
        if name == 'rendezvous':
            return outcome(
                'SUCCESS',
                'all_robots_reached_rendezvous',
            )

        # Verify leader-follower distance.
        if name == 'leader_follower':
            followers = [
                b for b in behaviors
                if b['type'] == 'follow'
            ]

            if not followers:
                return outcome('FAILURE', 'follow_condition_unavailable')

            distances = {}

            for behavior in followers:
                params = behavior['parameters']

                leader = poses.get(params['leader_name'])
                follower = poses.get(params['follower_name'])

                if leader is None or follower is None:
                    return outcome(
                        'FAILURE',
                        'ground_truth_unavailable',
                    )

                distance = math.hypot(
                    leader['x'] - follower['x'],
                    leader['y'] - follower['y'],
                )

                distances[params['follower_name']] = distance
                observation['follow_distances'] = distances

                limit = (
                    params['follow_distance']
                    + config.get('follow_tolerance', 0.1)
                )

                if distance > limit:
                    return outcome(
                        'FAILURE',
                        'follow_distance_exceeded',
                    )

            return outcome(
                'SUCCESS',
                'leader_goal_and_final_follow_condition_met',
            )

        # Verify final formation.
        formations = [
            b for b in behaviors
            if b['type'] == 'maintain_formation'
        ]

        if not formations:
            return outcome('FAILURE', 'formation_condition_unavailable')

        formation_errors = {}

        for behavior in formations:
            params = behavior['parameters']
            leader = poses.get(params['leader_name'])

            if leader is None:
                return outcome(
                    'FAILURE',
                    'ground_truth_unavailable',
                )

            spacing = params['spacing']
            yaw = leader['yaw']

            offsets = [
                (-spacing, spacing),
                (-spacing, -spacing),
            ]

            followers = params['follower_names']

            if len(followers) != len(offsets):
                return outcome(
                    'FAILURE',
                    'unsupported_formation',
                )

            for follower_name, (dx, dy) in zip(followers, offsets):
                follower = poses.get(follower_name)

                if follower is None:
                    return outcome(
                        'FAILURE',
                        'ground_truth_unavailable',
                    )

                target_x = (
                    leader['x']
                    + dx * math.cos(yaw)
                    - dy * math.sin(yaw)
                )

                target_y = (
                    leader['y']
                    + dx * math.sin(yaw)
                    + dy * math.cos(yaw)
                )

                error = math.hypot(
                    follower['x'] - target_x,
                    follower['y'] - target_y,
                )

                formation_errors[follower_name] = error
                observation['formation_errors'] = formation_errors

                if error > config.get('formation_tolerance', 0.15):
                    return outcome(
                        'FAILURE',
                        'formation_error',
                    )

        return outcome(
            'SUCCESS',
            'goal_and_final_formation_condition_met',
        )

        def outcome(result, explanation):
            return {
                'result': result,
                'reason': explanation,
                'mission_status': status,
            }

        # Obtain navigation goal from the mission specification.
        parameters = mission_spec.get('parameters')

        if parameters is None:
            moves = [
                behavior
                for behavior in mission_spec.get('behaviors', [])
                if behavior['type'] == 'move_to_goal'
            ]

            if len(moves) != 1:
                return outcome(
                    'FAILURE',
                    'navigation_goal_unavailable',
                )

            parameters = {
                **moves[0]['parameters'],
                'robot': moves[0]['robot'],
            }

        goal_yaw = parameters.get('goal_yaw')

        # Preserve existing tolerances until mission parameters
        # are explicitly configured in the input generator.
        oracle_config = mission_spec.get('oracle', {})

        position_tolerance = oracle_config.get(
            'position_tolerance',
            0.1 if goal_yaw is None else NAV2_POSITION_TOLERANCE,
        )

        yaw_tolerance = oracle_config.get(
            'yaw_tolerance',
            NAV2_YAW_TOLERANCE if goal_yaw is not None else None,
        )

        observation = execution_result.get(
            'behavior_results', {}
        ).get('ground_truth', {})

        pose = observation.get('final_poses', {}).get(
            parameters['robot']
        )

        if pose is None:
            if not observation.get('final_poses'):
                pose = observation.get('final_pose')

        if pose is not None:
            position_error = math.hypot(
                pose['x'] - parameters['goal_x'],
                pose['y'] - parameters['goal_y'],
            )

            observation['position_error'] = position_error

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

            yaw_error = None

            if goal_yaw is not None:
                yaw_diff = pose['yaw'] - goal_yaw

                yaw_error = abs(
                    math.atan2(
                        math.sin(yaw_diff),
                        math.cos(yaw_diff),
                    )
                )

                observation['yaw_error'] = yaw_error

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
            return outcome(
                'FAILURE',
                'ground_truth_unavailable',
            )

        if position_error > position_tolerance:
            return outcome(
                'FAILURE',
                'position_tolerance_exceeded',
            )

        if (
            yaw_error is not None
            and yaw_tolerance is not None
            and yaw_error > yaw_tolerance
        ):
            return outcome(
                'FAILURE',
                'yaw_tolerance_exceeded',
            )

        return outcome(
            'SUCCESS',
            'navigation_verified',
        )

    def evaluate_search(
        self,
        mission_spec,
        execution_result,
    ):
        status = execution_result.get('status', 'ERROR')
        reason = execution_result.get('reason')

        def outcome(result, explanation):
            return {
                'result': result,
                'reason': explanation,
                'mission_status': status,
            }

        results = execution_result.get('behavior_results', {})

        observations = results.get('mission_observations', {})
        histories = observations.get('pose_history', {})

        searches = [
            b for b in mission_spec.get('behaviors', [])
            if b['type'] == 'search_target'
        ]

        if not searches:
            return outcome('FAILURE', 'search_condition_unavailable')

        distances = {}
        verified = []

        for behavior in searches:
            robot = behavior['robot']
            params = behavior['parameters']
            history = histories.get(robot, [])

            if not history:
                return outcome('FAILURE', 'trajectory_unavailable')

            distance = min(
                math.hypot(
                    pose['x'] - params['target_x'],
                    pose['y'] - params['target_y'],
                )
                for pose in history
            )

            distances[robot] = distance

            verified.append(
                distance <= params.get('detection_range', 0.5)
            )

        results.setdefault('ground_truth', {})[
            'search_min_distances'
        ] = distances

        if status != 'COMPLETED':
            return outcome(
                'FAILURE',
                f"{status}: {reason or 'mission_not_completed'}",
            )

        if not all(verified):
            return outcome('FAILURE', 'target_not_verified')

        return outcome('SUCCESS', 'target_found_verified')

    def evaluate_exploration(
        self,
        mission_spec,
        execution_result,
    ):
        status = execution_result.get('status', 'ERROR')
        reason = execution_result.get('reason')

        def outcome(result, explanation):
            return {
                'result': result,
                'reason': explanation,
                'mission_status': status,
            }

        results = execution_result.get('behavior_results', {})
        observations = results.get('mission_observations', {})

        histories = observations.get('pose_history', {})
        scans = observations.get('scan_history', {})

        explorations = [
            b for b in mission_spec.get('behaviors', [])
            if b['type'] == 'explore_area'
        ]

        if not explorations:
            return outcome(
                'FAILURE',
                'exploration_condition_unavailable',
            )

        coverage_results = {}
        verified = []

        for behavior in explorations:
            robot = behavior['robot']
            params = behavior['parameters']

            history = histories.get(robot, [])
            measurements = scans.get(robot, [])

            if not history or not measurements:
                return outcome(
                    'FAILURE',
                    'exploration_observation_unavailable',
                )

            resolution = params.get('resolution', 0.25)
            sensor_range = params.get('sensor_range', 2.0)
            target_coverage = params.get('target_coverage', 0.75)

            bounds = params.get('bounds')

            if bounds is None:
                waypoints = params.get('waypoints', [])

                if not waypoints:
                    return outcome(
                        'FAILURE',
                        'exploration_bounds_unavailable',
                    )

                xs = [p['x'] for p in waypoints]
                ys = [p['y'] for p in waypoints]

                bounds = (
                    min(xs) - sensor_range,
                    max(xs) + sensor_range,
                    min(ys) - sensor_range,
                    max(ys) + sensor_range,
                )

            xmin, xmax, ymin, ymax = bounds

            nx = math.ceil((xmax - xmin) / resolution)
            ny = math.ceil((ymax - ymin) / resolution)

            if nx <= 0 or ny <= 0:
                return outcome('FAILURE', 'invalid_exploration_bounds')

            observed = set()

            def mark_cell(x, y):
                i = math.floor((x - xmin) / resolution)
                j = math.floor((y - ymin) / resolution)

                if 0 <= i < nx and 0 <= j < ny:
                    observed.add((i, j))

            history = sorted(history, key=lambda p: p['time'])
            timestamps = [pose['time'] for pose in history]

            matched_scans = 0

            for scan in measurements:
                index = bisect_left(timestamps, scan['time'])

                candidates = [
                    history[i]
                    for i in (index - 1, index)
                    if 0 <= i < len(history)
                ]

                if not candidates:
                    continue

                pose = min(
                    candidates,
                    key=lambda p: abs(p['time'] - scan['time']),
                )

                if abs(pose['time'] - scan['time']) > 0.1:
                    continue

                matched_scans += 1

                x = pose['x']
                y = pose['y']
                yaw = pose['yaw']

                mark_cell(x, y)

                for k, value in enumerate(scan['ranges']):
                    if value is None:
                        continue

                    theta = (
                        yaw
                        + scan['angle_min']
                        + k * scan['angle_increment']
                    )

                    reach = min(value, sensor_range)

                    distance = 0.0

                    while distance < reach:
                        mark_cell(
                            x + distance * math.cos(theta),
                            y + distance * math.sin(theta),
                        )

                        distance += resolution / 2

                    if value <= min(
                        scan['range_max'],
                        sensor_range,
                    ):
                        mark_cell(
                            x + reach * math.cos(theta),
                            y + reach * math.sin(theta),
                        )

            if matched_scans == 0:
                return outcome(
                    'FAILURE',
                    'exploration_observation_unavailable',
                )

            coverage = len(observed) / (nx * ny)

            coverage_results[robot] = {
                'coverage': coverage,
                'target_coverage': target_coverage,
                'matched_scans': matched_scans,
                'total_scans': len(measurements),
            }

            verified.append(coverage >= target_coverage)

            print(
                f"[Oracle] Coverage: {coverage:.3f} "
                f"/ {target_coverage:.3f}"
            )

        results.setdefault('ground_truth', {})[
            'exploration_coverage'
        ] = coverage_results

        if status != 'COMPLETED':
            return outcome(
                'FAILURE',
                f"{status}: {reason or 'mission_not_completed'}",
            )

        if not all(verified):
            return outcome(
                'FAILURE',
                'exploration_coverage_not_verified',
            )

        return outcome('SUCCESS', 'exploration_verified')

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

        target = observation.get("target", {})
        target_returncode = target.get("returncode")

        if target_returncode is not None and target_returncode < 0:
            abnormal_exits.append({
                "process": "target",
                "exit_code": target_returncode,
            })

        abnormal_exits.extend(
            process
            for process in target.get("process_exits", [])
            if process["exit_code"] < 0
        )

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
            if "target_execution" in behaviors:
                print("[Oracle] Hang not evaluated")
                behaviors["target_execution"]["hang_status"] = (
                    "not_evaluated"
                )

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