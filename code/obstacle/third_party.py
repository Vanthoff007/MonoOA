"""Make the upstream repos under third_party/ importable."""
import sys

from .config import resolve


def add_to_path(cfg: dict, name: str) -> None:
    path = resolve(cfg["third_party"][name])
    if not path.is_dir():
        raise FileNotFoundError(
            f"third-party repo '{name}' not found at {path}; see third_party/README.md"
        )
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
