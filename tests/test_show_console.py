import io
import socket
from contextlib import contextmanager
from threading import Event, Thread
import unittest

from aijiu.show_console import ShowroomController, simulate_console
from aijiu.show_workflows import WorkflowCancelled, WorkflowFault


class TestWorkflows:
    def __init__(self):
        self.runs = []
        self.rejected = {}
        self.task_finished = Event()
        self.started_stop = Event()
        self.stop_finished = Event()
        self.stop_finished.set()
        self.stop_calls = 0
        self.stop_confirmed = True
        self.fault = None

    def available(self, task):
        return self.rejected.get(task)

    def run(self, task, report, cancelled):
        self.runs.append(task)
        report(f"正在运行 {task}")
        if self.fault is not None:
            raise self.fault
        if not self.task_finished.wait(2.0):
            raise RuntimeError("测试未释放工作线程")
        if cancelled.is_set():
            raise WorkflowCancelled()

    def request_stop(self):
        self.stop_calls += 1
        self.started_stop.set()
        return self.stop_finished.wait(2.0) and self.stop_confirmed


class Client:
    def __init__(self, conn):
        self.conn = conn
        self.messages = conn.makefile("rb")

    def send(self, command):
        self.conn.sendall(command.encode("ascii") + b"\n")

    def read(self):
        return self.messages.readline().decode("utf-8").strip()

    def close(self):
        self.messages.close()
        self.conn.close()


@contextmanager
def connect(controller):
    client, service = socket.socketpair()
    client.settimeout(2.0)
    handler = Thread(target=controller.handle, args=(service,), daemon=True)
    handler.start()
    endpoint = Client(client)
    try:
        yield endpoint
    finally:
        endpoint.close()
        handler.join(timeout=2.0)


class ShowroomConsoleTests(unittest.TestCase):
    def setUp(self):
        self.workflows = TestWorkflows()
        self.controller = ShowroomController(self.workflows, stop_timeout=1.0)
        self.addCleanup(self.controller.close)
        self.addCleanup(self.workflows.stop_finished.set)
        self.addCleanup(self.workflows.task_finished.set)

    def test_single_window_runs_each_full_task(self):
        self.workflows.task_finished.set()
        moxa_complete = Event()
        massage_complete = Event()

        class Output(io.StringIO):
            def write(self, message):
                if "艾灸演示完成" in message:
                    moxa_complete.set()
                if "按摩完成" in message:
                    massage_complete.set()
                return super().write(message)

        def inputs():
            yield "2\n"
            if moxa_complete.wait(2.0):
                yield "1\n"
                massage_complete.wait(2.0)

        output = Output()
        simulate_console(self.workflows, input_stream=inputs(), output_stream=output)
        self.assertIn("本地模拟", output.getvalue())
        self.assertIn("1  右手按摩", output.getvalue())
        self.assertIn("艾灸演示完成", output.getvalue())
        self.assertIn("按摩完成", output.getvalue())
        self.assertEqual(self.workflows.runs, ["moxa", "massage"])
        self.assertEqual(self.workflows.stop_calls, 0)

    def test_busy_rejects_duplicate_and_second_operator(self):
        with connect(self.controller) as first:
            self.assertIn("已连接", first.read())
            first.send("1")
            self.assertIn("正在检查", first.read())
            self.assertIn("正在运行", first.read())
            first.send("2")
            self.assertIn("当前任务正在进行", first.read())
            with connect(self.controller) as second:
                self.assertIn("另一窗口占用", second.read())
            self.workflows.task_finished.set()
            self.assertIn("按摩完成", first.read())
        self.assertEqual(self.workflows.runs, ["massage"])

    def test_stop_reports_completion_only_after_controller_and_runner_confirm(self):
        self.workflows.stop_finished.clear()
        with connect(self.controller) as client:
            client.read()
            client.send("2")
            client.read()
            self.assertIn("正在运行", client.read())
            client.send("0")
            self.assertIn("等待控制器确认", client.read())
            self.assertTrue(self.workflows.started_stop.wait(1.0))
            client.send("1")
            self.assertIn("状态已锁定", client.read())
            self.workflows.task_finished.set()
            self.workflows.stop_finished.set()
            self.assertIn("已停止", client.read())
        self.assertEqual(self.workflows.stop_calls, 1)

    def test_operator_disconnect_stops_and_next_connection_stays_latched(self):
        with connect(self.controller) as client:
            client.read()
            client.send("1")
            client.read()
            self.assertIn("正在运行", client.read())
        self.assertTrue(self.workflows.started_stop.wait(1.0))
        self.workflows.task_finished.set()
        with connect(self.controller) as next_client:
            status = next_client.read()
            if "正在停止" in status:
                status = next_client.read()
            self.assertIn("已停止", status)
            self.assertIn("连接已断开", status)
            next_client.send("2")
            self.assertIn("状态已锁定", next_client.read())
        self.assertEqual(self.workflows.runs, ["massage"])

    def test_stop_refusal_after_fault_reports_unknown(self):
        self.workflows.fault = WorkflowFault("夹持反馈异常")
        self.workflows.stop_confirmed = False
        with connect(self.controller) as client:
            client.read()
            client.send("2")
            client.read()
            client.read()
            self.assertIn("夹持反馈异常", client.read())
            unknown = client.read()
            self.assertIn("停机状态未知", unknown)
            self.assertIn("实体急停", unknown)
        self.assertEqual(self.workflows.stop_calls, 1)

    def test_blocked_task_does_not_disable_other_task(self):
        self.workflows.rejected["moxa"] = "夹持核验尚未验收"
        self.workflows.task_finished.set()
        with connect(self.controller) as client:
            client.read()
            client.send("2")
            client.read()
            self.assertIn("夹持核验尚未验收", client.read())
            client.send("1")
            client.read()
            client.read()
            self.assertIn("按摩完成", client.read())
        self.assertEqual(self.workflows.runs, ["massage"])
        self.assertEqual(self.workflows.stop_calls, 0)

    def test_stopping_controller_times_out_without_claiming_parked(self):
        self.workflows.stop_finished.clear()
        self.controller = ShowroomController(self.workflows, stop_timeout=0.1)
        with connect(self.controller) as client:
            client.read()
            client.send("1")
            client.read()
            client.read()
            client.send("0")
            self.assertIn("正在停止", client.read())
            self.assertIn("停机状态未知", client.read())
            client.send("1")
            self.assertIn("状态已锁定", client.read())
        self.assertTrue(self.workflows.started_stop.is_set())

    def test_service_shutdown_initiates_stop_before_closing_operator(self):
        with connect(self.controller) as client:
            client.read()
            client.send("1")
            client.read()
            client.read()
            shutdown = Thread(target=self.controller.close, daemon=True)
            shutdown.start()
            self.assertIn("控制服务正在关闭", client.read())
            self.assertTrue(self.workflows.started_stop.wait(1.0))
            self.assertTrue(shutdown.is_alive())
            self.workflows.task_finished.set()
            shutdown.join(timeout=2.0)
            self.assertFalse(shutdown.is_alive())
        self.assertEqual(self.workflows.stop_calls, 1)
