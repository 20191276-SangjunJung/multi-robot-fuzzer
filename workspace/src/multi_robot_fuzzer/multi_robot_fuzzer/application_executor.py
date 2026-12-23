import time


class ApplicationExecutor:
    """Manage external application execution."""

    def __init__(
        self,
        application,
        mission_spec,
        scenario_spec,
        timeout=120.0,
    ):
        self.application = application
        self.spec = mission_spec
        self.scenario = scenario_spec
        self.timeout = timeout

        self.state = "PENDING"
        self.termination_reason = None
        self.results = {}

    def input_topic(self, robot_name):
        return self.application.input_topic(robot_name)

    def execute(
        self,
        on_prepared=None,
        on_started=None,
        on_finished=None,
    ):
        if self.state != "PENDING":
            raise RuntimeError(
                "ApplicationExecutor can only execute once"
            )

        start_time = time.monotonic()
        mission_start = None
        mission_duration = None

        self.state = "RUNNING"

        try:
            if on_prepared is not None:
                on_prepared(self)

            self.application.prepare(
                self.spec,
                self.scenario,
            )

            if on_started is not None:
                on_started(self)

            mission_start = time.monotonic()

            result = self.application.execute(
                timeout=self.timeout,
            )

            self.state = result["status"]
            self.termination_reason = result["reason"]
            self.results = result.get(
                "behavior_results", {}
            )

        except Exception as exc:
            self.state = "ERROR"
            self.termination_reason = repr(exc)

        finally:
            if mission_start is not None:
                mission_duration = (
                    time.monotonic() - mission_start
                )

            try:
                self.application.stop()

            except Exception as exc:
                self.state = "ERROR"
                self.termination_reason = repr(exc)

            try:
                if on_finished is not None:
                    on_finished(self)

            except Exception as exc:
                self.state = "ERROR"
                self.termination_reason = repr(exc)

            try:
                self.application.destroy()

            except Exception as exc:
                self.state = "ERROR"
                self.termination_reason = repr(exc)

        return {
            "mission": self.spec["name"],
            "status": self.state,
            "reason": self.termination_reason,
            "behavior_results": self.results,
            "execution_time": (
                time.monotonic() - start_time
            ),
            "mission_duration": mission_duration,
        }