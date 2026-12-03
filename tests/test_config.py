from pathlib import Path

import pytest
import yaml

from OTVision import config
from OTVision.application.config import Config, TrackConfig
from OTVision.application.config_parser import ConfigParser
from OTVision.plugin.yaml_serialization import YamlDeserializer


@pytest.fixture
def user_config(test_data_dir: Path) -> Path:
    return test_data_dir / "config" / "user_config.otvision.yaml"


@pytest.fixture
def json_file(test_data_dir: Path) -> Path:
    return test_data_dir / "config" / "example.json"


@pytest.fixture
def default_config() -> dict:
    return config.CONFIG.copy()


class TestConfig:
    def test_legacy_and_example_configs_include_tracker_type(self) -> None:
        example_path = Path(__file__).resolve().parents[1] / "user_config.otvision.yaml"
        example = YamlDeserializer().deserialize(example_path)

        for track in (config.CONFIG["TRACK"], example["TRACK"]):
            assert track["TRACKER_TYPE"] == "iou"
            keys = list(track)
            assert keys.index("TRACKER_TYPE") < keys.index("IOU")

    def test_legacy_and_example_configs_only_include_active_tracker_block(
        self, default_config: dict
    ) -> None:
        example_path = Path(__file__).resolve().parents[1] / "user_config.otvision.yaml"
        example = YamlDeserializer().deserialize(example_path)

        assert "BOT_SORT" not in default_config["TRACK"]
        assert "BOT_SORT" not in example["TRACK"]
        parsed_example = ConfigParser(YamlDeserializer()).parse(example_path)
        assert parsed_example.track.tracker_type == "iou"

    def test_example_config_commented_bot_sort_block_matches_defaults(self) -> None:
        example_path = Path(__file__).resolve().parents[1] / "user_config.otvision.yaml"
        lines = example_path.read_text().splitlines()
        start = lines.index("  # BOT_SORT:")
        commented_block: list[str] = []
        for line in lines[start:]:
            if not line.startswith("  # "):
                break
            commented_block.append(line.removeprefix("  # "))

        parsed = yaml.safe_load("\n".join(commented_block))
        expected = TrackConfig().bot_sort.to_dict()
        assert parsed == {"BOT_SORT": expected}
        config_obj = ConfigParser(YamlDeserializer()).parse_from_dict(
            {"TRACK": {"TRACKER_TYPE": "botsort", **parsed}}
        )
        assert config_obj.track.bot_sort == TrackConfig().bot_sort

    def test_bot_sort_config_serializes_only_bot_sort_block(self) -> None:
        bot_sort_track = Config(track=TrackConfig(tracker_type="botsort")).to_dict()[
            "TRACK"
        ]
        assert "IOU" not in bot_sort_track
        assert bot_sort_track["BOT_SORT"] == TrackConfig().bot_sort.to_dict()

    def test_default_config_from_parser_identical_to_dict(
        self, default_config: dict
    ) -> None:
        result = Config().to_dict()
        assert result == default_config

    def test_parse_user_config_overwrite_default(
        self, default_config: dict, user_config: Path
    ) -> None:
        assert config.CONFIG == default_config
        config.parse_user_config(str(user_config))
        assert config.CONFIG != default_config
        default_config["DETECT"]["YOLO"]["WEIGHTS"] = "my_weights"
        assert config.CONFIG == default_config
