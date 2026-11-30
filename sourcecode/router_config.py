import json
import pathlib

CONFIG_PATH = pathlib.Path(__file__).with_name("router_config.json")


def save_config(min_sim: float, min_margin: float, chosen_on: str, n_dev: int) -> None:
    CONFIG_PATH.write_text(
        json.dumps(
            {
                "min_sim": min_sim,
                "min_margin": min_margin,
                "chosen_on": chosen_on,
                "n_dev": n_dev,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def load_config() -> tuple[float, float]:
    if not CONFIG_PATH.exists():
        return 0.10, 0.06
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    return float(cfg["min_sim"]), float(cfg["min_margin"])
