"""Persistent spawned workers using pipes, without named OS semaphores.

Only trusted parent/child processes exchange pickled messages. Threads in the
parent wait for pipe replies; all game computation stays in separate processes.
"""
from concurrent.futures import ThreadPoolExecutor
import multiprocessing
from queue import Queue
from time import monotonic
import traceback


class _StopReceiver:
    def __init__(self, connection):
        self.connection = connection
        self.stopped = False

    def is_set(self):
        while self.connection.poll():
            try:
                self.stopped = self.connection.recv()
            except EOFError:
                self.stopped = True
                break
        return self.stopped


class _StopSender:
    def __init__(self, connections):
        self.connections = connections
        self.stopped = None

    def _send(self, stopped):
        if self.stopped is stopped:
            return
        self.stopped = stopped
        for connection in self.connections:
            try:
                connection.send(stopped)
            except (BrokenPipeError, EOFError, OSError):
                # A worker failure is reported by its task future.
                pass

    def set(self):
        self._send(True)

    def clear(self):
        self._send(False)


def _worker_loop(connection, control, initializer):
    try:
        initializer(_StopReceiver(control))
        while True:
            task = connection.recv()
            if task is None:
                break
            function, args, kwargs = task
            try:
                result = (True, function(*args, **kwargs))
            except Exception:
                # Custom grammar exceptions are not necessarily picklable.
                result = (False, traceback.format_exc())
            connection.send(result)
    except (EOFError, BrokenPipeError):
        pass
    finally:
        connection.close()
        control.close()


class PipeWorkers:
    """Small future-based pool with no multiprocessing Queue, Lock or Event."""

    def __init__(self, workers, initializer):
        context = multiprocessing.get_context("spawn")
        self.processes = []
        self.connections = []
        self.controls = []
        self.available = Queue()  # Thread queue: never shared between processes.
        self.threads = None
        self.stop = _StopSender(self.controls)
        try:
            for _ in range(workers):
                parent, child = context.Pipe()
                receiver, sender = context.Pipe(duplex=False)
                process = context.Process(target=_worker_loop, args=(child, receiver, initializer), daemon=True)
                try:
                    process.start()
                except BaseException:
                    parent.close()
                    sender.close()
                    raise
                finally:
                    child.close()
                    receiver.close()
                self.processes.append(process)
                self.connections.append(parent)
                self.controls.append(sender)
                self.available.put((process, parent))
            self.threads = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="game-pipe")
        except BaseException:
            self.shutdown()
            raise

    def _run(self, function, args, kwargs):
        process, connection = self.available.get()
        try:
            connection.send((function, args, kwargs))
            successful, result = connection.recv()
            if not successful:
                raise RuntimeError(f"Game worker {process.pid} failed:\n{result}")
            return result
        except (EOFError, BrokenPipeError, OSError) as error:
            process.join(timeout=.1)
            raise RuntimeError(f"Game worker {process.pid} disconnected (exit code {process.exitcode})") from error
        finally:
            self.available.put((process, connection))

    def submit(self, function, *args, **kwargs):
        return self.threads.submit(self._run, function, args, kwargs)

    def shutdown(self, wait=True, cancel_futures=True):
        self.stop.set()
        if self.threads is not None:
            self.threads.shutdown(wait=wait, cancel_futures=cancel_futures)
        for connection in self.connections:
            try:
                connection.send(None)
            except (BrokenPipeError, EOFError, OSError):
                pass
        deadline = monotonic() + 5
        for process in self.processes:
            process.join(timeout=max(0., deadline - monotonic()))
        for process in self.processes:
            if process.is_alive():
                process.terminate()
        deadline = monotonic() + 5
        for process in self.processes:
            process.join(timeout=max(0., deadline - monotonic()))
            if process.is_alive():
                process.kill()
                process.join(timeout=1)
        for connection in (*self.connections, *self.controls):
            connection.close()
