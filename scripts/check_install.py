"""Local and CI release checks. Run from a disposable checkout with uv on PATH."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ENV = {
    k: v
    for k, v in os.environ.items()
    if not k.startswith(("AGENT_LOOP_", "DEEPSEEK_"))
    and k not in {"VIRTUAL_ENV", "PYTHONPATH", "UV_PROJECT_ENVIRONMENT", "UV_PYTHON"}
}
ENV.update(PYTHONUTF8="1", PYTHONNOUSERSITE="1")


def run(*args, cwd=ROOT, capture=False):
    return subprocess.run(
        args,
        cwd=cwd,
        env=ENV,
        check=True,
        stdout=subprocess.PIPE if capture else None,
        encoding="utf8",
    ).stdout


def require(value, message):
    if not value:
        raise RuntimeError(message)


def smoke(python, directory):
    def invoke(*args):
        return json.loads(
            run(
                python,
                "-I",
                "-X",
                "utf8",
                "-m",
                "agent_loop",
                *args,
                "--json",
                cwd=directory,
                capture=True,
            )
        )

    package = run(
        python,
        "-I",
        "-c",
        "import agent_loop; print(agent_loop.__file__)",
        cwd=directory,
        capture=True,
    )
    require(
        Path(package.strip()).resolve().is_relative_to(directory / "runtime"),
        "source leaked into wheel test",
    )
    demo = invoke("lifecycle", "--lang", "zh")
    require(
        [r["decisions"] for r in demo["rounds"]] == [2, 0, 1, 0, 3, 0],
        "unexpected selection count",
    )
    require(
        all(r["phase"] == "done" and r["writes"] == 1 for r in demo["rounds"]),
        "delivery failed",
    )
    require((Path(demo["root"]) / "report.html").is_file(), "HTML missing")
    for action, extra, expected in [
        ("demo", [], "waiting"),
        ("resume", ["--answer", "CSV"], "done"),
        ("show", [], "done"),
    ]:
        result = invoke("v6", action, "--run-id", "handoff", *extra)
        require(result["task"]["phase"] == expected, f"{action} failed")
    print("Wheel OK: 6 deliveries, 6 writes, waiting -> done -> done")


def main():
    require(sys.version_info[:2] in ((3, 12), (3, 13)), "Use Python 3.12 or 3.13")
    print(sys.platform, sys.version, flush=True)
    run("uv", "sync", "--locked", "--python", sys.executable)
    run("uv", "run", "--offline", "--no-sync", "python", "-m", "pytest")
    for script, archive in [
        ("m5_public.py", "local-01.json"),
        ("m5_flash_report.py", "flash-01.json"),
    ]:
        run(sys.executable, "-B", "scripts/" + script, "benchmarks/m5/" + archive)
    run(sys.executable, "-B", "scripts/m5_charts.py", "--check")
    with TemporaryDirectory(prefix="agent loop wheel ") as folder:
        tmp = Path(folder).resolve()
        run("uv", "build", "--wheel", "--python", sys.executable, "--out-dir", tmp)
        (wheel,) = tmp.glob("*.whl")
        with zipfile.ZipFile(wheel) as archive:
            names = archive.namelist()
            for file in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
                require(
                    any(n.endswith(".dist-info/licenses/" + file) for n in names),
                    "missing " + file,
                )
            require(
                all(n.startswith(("agent_loop/", "agent_loop-")) for n in names),
                "unexpected wheel entry",
            )
        runtime = tmp / "runtime"
        python = runtime / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        run("uv", "venv", "--offline", "--python", sys.executable, runtime, cwd=tmp)
        run(
            "uv",
            "pip",
            "install",
            "--offline",
            "--no-index",
            "--python",
            python,
            wheel,
            cwd=tmp,
        )
        smoke(python, tmp)


if __name__ == "__main__":
    main()
