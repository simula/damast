"""The software a run was made with - recorded next to its results, so that it can be repeated."""
from __future__ import annotations

import importlib.metadata
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, ClassVar

__all__ = [
    "Environment",
]


class Environment:
    """Versions of python, damast and the packages a run depends on, and damast's git commit."""

    #: The packages whose versions are recorded - one that is not installed is left out
    PACKAGES: ClassVar[list[str]] = [
        "keras",
        "numpy",
        "onnxruntime",
        "polars",
        "pyarrow",
        "scikit-learn",
        "scipy",
        "tensorflow",
        "torch",
        "jax",
    ]

    @classmethod
    def describe(cls) -> dict[str, Any]:
        """
        The current environment.

        :return: ``python``, ``platform``, ``damast`` (version, and ``commit`` and ``dirty`` when damast runs
            from a git checkout), the keras ``backend`` and the versions of the installed :attr:`PACKAGES`
        """
        import damast

        description = {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "damast": {"version": damast.__version__, **cls.git_state(Path(damast.__file__).parent)},
        }

        backend = cls.keras_backend()
        if backend is not None:
            description["backend"] = backend

        packages = {}
        for package in cls.PACKAGES:
            try:
                packages[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                continue

        description["packages"] = packages
        return description

    @classmethod
    def git_state(cls, directory: Path) -> dict[str, Any]:
        """
        The git commit of a directory, and whether it has uncommitted changes.

        :param directory: A directory, e.g. of a package
        :return: ``commit`` and ``dirty`` - empty if the directory is not in a git checkout or git is missing
        """
        try:
            commit = subprocess.run(["git", "-C", str(directory), "rev-parse", "HEAD"],
                                    capture_output=True, text=True, timeout=10, check=True).stdout.strip()
            status = subprocess.run(["git", "-C", str(directory), "status", "--porcelain", "--untracked-files=no"],
                                    capture_output=True, text=True, timeout=10, check=True).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return {}

        return {"commit": commit, "dirty": bool(status)}

    @classmethod
    def keras_backend(cls) -> str | None:
        """The keras backend in use, None if keras is not loaded - it is not imported for this."""
        keras = sys.modules.get("keras")
        if keras is None:
            return None

        return keras.backend.backend()
