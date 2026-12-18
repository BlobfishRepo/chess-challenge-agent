"""Run a match in a separate process with live progress and cooperative cancellation."""

from multiprocessing import get_context

from chess_app.orchestration.runner import run_match


def _play(connection, stop, options):
    with connection:
        try:
            game = run_match(**options, on_progress=lambda record: connection.send(("progress", record)),
                             should_stop=stop.is_set)
            connection.send(("complete", game))
        except Exception as exc:
            connection.send(("error", str(exc)))


def run_isolated_match(options, publish, stopped):
    context = get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    stop = context.Event()
    with receiver, sender:
        process = context.Process(target=_play, args=(sender, stop, options))
        process.start()
        sender.close()
        try:
            while True:
                if stopped():
                    stop.set()
                if not receiver.poll(0.1):
                    continue
                try:
                    kind, record = receiver.recv()
                except EOFError as exc:
                    raise RuntimeError("Game worker exited without a result") from exc
                if kind == "complete":
                    return record
                if kind == "error":
                    raise RuntimeError(record)
                publish(record)
        finally:
            stop.set()
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
                process.join()
            process.close()
