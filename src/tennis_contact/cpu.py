"""ONNX Runtime with as many threads as this program may use CPUs.

A container on a server can see every CPU of the machine but use only its share. ONNX Runtime starts
one thread per visible CPU (64 on our server, 8 allowed), and the threads then block each other: the
pose models were four to six times slower than with 8 threads (R16).
"""

from pathlib import Path

CPU_LIMIT_FILE = Path("/sys/fs/cgroup/cpu.max")  # Linux containers: "<quota> <period>" or "max ..."


def cpu_limit(file: Path = CPU_LIMIT_FILE) -> int | None:
    """CPUs this container may use, or None without a limit (our own computer)."""
    if not file.exists():
        return None
    quota, period = file.read_text().split()
    return None if quota == "max" else max(int(quota) // int(period), 1)


def session_options():  # noqa: ANN201 (onnxruntime is imported late)
    import onnxruntime  # imported here: loading is slow

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = cpu_limit() or 0  # 0: the default of ONNX Runtime
    return options


def limit_threads(model) -> None:  # noqa: ANN001
    """Give an rtmlib model on the CPU a session with the right number of threads.

    rtmlib has no setting for it, so its session is replaced.
    """
    import onnxruntime

    if model.device == "cpu" and cpu_limit():
        model.session = onnxruntime.InferenceSession(
            model.onnx_model, session_options(), providers=["CPUExecutionProvider"]
        )
