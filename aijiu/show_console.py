"""Single-window operator console and board-local showroom service."""

from dataclasses import dataclass, field
import os
from pathlib import Path
from queue import Empty, Full, Queue
import signal
import socket
import stat
import sys
from threading import Event, Lock, Thread, Timer, current_thread, main_thread
from typing import Optional

from .show_workflows import WorkflowBlocked, WorkflowCancelled


MENU = "1  右手按摩\n2  左手艾灸演示\n0  停止当前动作"
TASKS = {b"1": ("massage", "按摩"), b"2": ("moxa", "艾灸演示")}
STOP_WAIT_SECONDS = 5.0


def default_socket_path() -> Path:
    return Path.home() / ".local" / "state" / "aijiu-showroom" / "operator.sock"


@dataclass
class _Job:
    task: str
    label: str
    cancelled: Event = field(default_factory=Event)
    settled: Event = field(default_factory=Event)
    finished: bool = False
    stop_confirmed: Optional[bool] = None
    stop_timer: Optional[Timer] = None
    stop_reason: str = ""


class _Peer:
    def __init__(self, conn):
        self.conn = conn
        self.messages = Queue(maxsize=64)
        self.closed = Event()

    def send(self, message):
        if not self.closed.is_set():
            try:
                self.messages.put_nowait(message)
            except Full:
                self.close()

    def send_messages(self):
        while not self.closed.is_set():
            try:
                message = self.messages.get(timeout=0.2)
            except Empty:
                continue
            line = " ".join(message.splitlines()) + "\n"
            try:
                self.conn.sendall(line.encode("utf-8"))
            except OSError:
                self.close()

    def close(self):
        self.closed.set()
        try:
            self.conn.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass


class ShowroomController:
    """Own one operator session and one job, including its stop lifecycle."""

    def __init__(self, workflows, stop_timeout=STOP_WAIT_SECONDS):
        self._workflows = workflows
        self._stop_timeout = stop_timeout
        self._lock = Lock()
        self._owner = None
        self._job = None
        self._latched = False
        self._closing = False
        self._message = "已连接展厅控制服务，请选择演示项目。"

    def handle(self, conn):
        with conn:
            peer = _Peer(conn)
            with self._lock:
                accepted = self._owner is None and not self._closing
                if accepted:
                    self._owner = peer
                    peer.send(self._message)
            if not accepted:
                try:
                    conn.sendall("控制服务已由另一窗口占用或正在关闭。\n".encode("utf-8"))
                except OSError:
                    pass
                return

            sender = Thread(target=peer.send_messages, daemon=True)
            sender.start()
            try:
                with conn.makefile("rb") as source:
                    while request := source.readline(16):
                        if not request.endswith(b"\n"):
                            break
                        self._submit(peer, request.strip())
            except OSError:
                pass
            finally:
                with self._lock:
                    if self._owner is peer:
                        self._owner = None
                        if self._job is not None:
                            self._begin_stop(self._job, "操作窗口连接已断开")
                peer.close()
                sender.join(timeout=0.5)

    def _publish(self, message):
        self._message = message
        if self._owner is not None:
            self._owner.send(message)

    def _submit(self, peer, request):
        with self._lock:
            if self._owner is not peer or self._closing:
                return
            if request == b"0":
                if self._job is not None:
                    self._begin_stop(self._job, "导览员请求停止")
                else:
                    peer.send(self._message if self._latched else "当前没有正在运行的动作。")
                return
            if request not in TASKS:
                peer.send("请输入 1、2 或 0。")
                return
            if self._latched:
                peer.send("停止或故障状态已锁定，请联系技术人员检查并复位。")
                return
            if self._job is not None:
                peer.send("当前任务正在进行，请等待完成或输入 0 停止。")
                return

            job = _Job(*TASKS[request])
            self._job = job
            self._publish(f"正在检查{job.label}的启动条件。")
            Thread(target=self._run, args=(job,), daemon=True).start()

    def _progress(self, job, message):
        with self._lock:
            if self._job is job and not job.cancelled.is_set():
                self._publish(message)

    def _run(self, job):
        blocked = None
        fault = None
        try:
            if not job.cancelled.is_set():
                blocked = self._workflows.available(job.task)
                if not blocked and not job.cancelled.is_set():
                    self._workflows.run(job.task, lambda message: self._progress(job, message), job.cancelled)
        except WorkflowBlocked as exc:
            blocked = str(exc) or "启动条件不满足"
        except WorkflowCancelled:
            if not job.cancelled.is_set():
                fault = "动作异常中断"
        except Exception as exc:
            fault = str(exc) or type(exc).__name__

        with self._lock:
            job.finished = True
            if self._job is not job:
                return
            if fault:
                self._begin_stop(job, f"{job.label}中断：{fault}")
            if job.cancelled.is_set():
                self._settle_stop(job)
                return

            self._job = None
            if blocked:
                self._publish(f"{job.label}未启动：{blocked}")
            else:
                self._publish(f"{job.label}完成。")

    def _begin_stop(self, job, reason):
        if job.cancelled.is_set():
            return
        job.cancelled.set()
        job.stop_reason = reason
        self._latched = True
        self._publish(f"{reason}。正在停止，等待控制器确认。")
        job.stop_timer = Timer(self._stop_timeout, self._stop_expired, args=(job,))
        job.stop_timer.daemon = True
        job.stop_timer.start()
        Thread(target=self._request_stop, args=(job,), daemon=True).start()

    def _request_stop(self, job):
        try:
            confirmed = self._workflows.request_stop() is True
        except Exception:
            confirmed = False
        with self._lock:
            job.stop_confirmed = confirmed
            self._settle_stop(job)

    def _settle_stop(self, job):
        if self._job is not job:
            return
        if job.stop_confirmed is False:
            self._finalize_stop(job, confirmed=False)
        elif job.stop_confirmed is True and job.finished:
            self._finalize_stop(job, confirmed=True)

    def _stop_expired(self, job):
        with self._lock:
            if self._job is job:
                self._finalize_stop(job, confirmed=False)

    def _finalize_stop(self, job, confirmed):
        job.stop_timer.cancel()
        self._job = None
        if confirmed:
            self._publish(f"已停止。原因：{job.stop_reason}。请联系技术人员检查并复位。")
        else:
            self._publish(f"停机状态未知。原因：{job.stop_reason}。请使用现场实体急停并联系技术人员。")
        job.settled.set()

    def close(self):
        with self._lock:
            self._closing = True
            job = self._job
            if job is not None:
                self._begin_stop(job, "控制服务正在关闭")
        if job is not None:
            job.settled.wait(self._stop_timeout + 0.1)
        with self._lock:
            if self._owner is not None:
                self._owner.close()


def _private_socket_directory(path):
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    info = path.parent.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise RuntimeError(f"控制套接字目录必须由当前用户拥有并且仅对当前用户开放：{path.parent}")


def serve(workflows, socket_path=None):
    """Run the Linux control service independently of the operator's SSH session."""
    if not hasattr(socket, "AF_UNIX") or os.name != "posix":
        raise RuntimeError("板端控制服务需要 Linux Unix 域套接字。")
    import fcntl

    path = Path(socket_path) if socket_path is not None else default_socket_path()
    _private_socket_directory(path)
    lock_flags = os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW
    with os.fdopen(os.open(path.with_suffix(".lock"), lock_flags, 0o600), "rb") as lock_file:
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("展厅控制服务已在运行。") from exc

        if path.exists() or path.is_symlink():
            if not stat.S_ISSOCK(path.lstat().st_mode):
                raise RuntimeError(f"控制套接字路径已被其他文件占用：{path}")
            path.unlink()

        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
            listener.bind(os.fspath(path))
            controller = ShowroomController(workflows)
            previous_signal = None
            try:
                path.chmod(0o600)
                listener.listen(4)
                if current_thread() is main_thread():
                    previous_signal = signal.signal(signal.SIGTERM, _interrupt_service)
                while True:
                    conn, _ = listener.accept()
                    Thread(target=controller.handle, args=(conn,), daemon=True).start()
            except KeyboardInterrupt:
                pass
            finally:
                if previous_signal is not None:
                    signal.signal(signal.SIGTERM, previous_signal)
                controller.close()
                path.unlink(missing_ok=True)


def _interrupt_service(_signal, _frame):
    raise KeyboardInterrupt


def _run_console(conn, input_stream, output_stream):
    output_lock = Lock()
    disconnected = Event()
    exiting = Event()

    def display(message):
        with output_lock:
            print(message, file=output_stream, flush=True)

    def receive_messages(messages):
        try:
            for message in messages:
                display(message.decode("utf-8").strip())
        except OSError:
            pass
        finally:
            disconnected.set()
            if not exiting.is_set():
                display("控制服务连接已断开。按回车返回命令行。")

    display(MENU)
    try:
        with conn.makefile("rb") as messages:
            first = messages.readline()
            if first:
                display(first.decode("utf-8").strip())
                reader = Thread(target=receive_messages, args=(messages,), daemon=True)
                reader.start()
                try:
                    for line in input_stream:
                        if disconnected.is_set():
                            break
                        command = line.strip()
                        if command in ("1", "2", "0"):
                            conn.sendall(command.encode("ascii") + b"\n")
                        elif command:
                            display("请输入 1、2 或 0，再按回车。")
                finally:
                    exiting.set()
                    try:
                        conn.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    reader.join(timeout=1.0)
    except (OSError, KeyboardInterrupt):
        pass
    display("操作窗口已断开。重新打开窗口可查看主控状态。")


def console(socket_path=None, input_stream=None, output_stream=None):
    """Open the sole operator session in the caller's existing terminal."""
    if not hasattr(socket, "AF_UNIX"):
        raise RuntimeError("请先用 SSH 登录机器人主控，再在同一终端打开展厅菜单。")
    path = Path(socket_path) if socket_path is not None else default_socket_path()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        try:
            conn.connect(os.fspath(path))
        except OSError as exc:
            raise RuntimeError("无法连接展厅控制服务，请联系技术人员。") from exc
        _run_console(conn, input_stream or sys.stdin, output_stream or sys.stdout)


def simulate_console(workflows, input_stream=None, output_stream=None):
    """Use the same console and protocol through a local socket pair."""
    output_stream = output_stream or sys.stdout
    print("本地模拟，所有动作由模拟设备执行。", file=output_stream, flush=True)
    controller = ShowroomController(workflows)
    client, service = socket.socketpair()
    handler = Thread(target=controller.handle, args=(service,), daemon=True)
    handler.start()
    try:
        with client:
            _run_console(client, input_stream or sys.stdin, output_stream)
    finally:
        handler.join(timeout=1.0)
        controller.close()
