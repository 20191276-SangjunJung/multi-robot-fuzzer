import os
import re
import subprocess
import threading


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

    def stop(self):
        self.end_mission()

        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()

                try:
                    self.process.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()

        if self.thread is not None:
            self.thread.join(timeout=3.0)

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