from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import Mock, call, patch

import pytest

from OTVision import version
from OTVision.application.config import Config
from OTVision.dataformat import (
    EXPECTED_DURATION,
    FILENAME,
    FIRST_TRACKED_VIDEO_START,
    LAST_TRACKED_VIDEO_END,
    LENGTH,
    METADATA,
    OTTRACK_VERSION,
    OTVISION_VERSION,
    RECORDED_START_DATE,
    TRACKER,
    TRACKING,
    VIDEO,
)
from OTVision.detect.otdet import MISSING_START_DATE
from OTVision.helpers.files import InproperFormattedFilename
from OTVision.track.model.filebased.frame_group import FrameGroup
from OTVision.track.parser.frame_group_parser_plugins import (
    TimeThresholdFrameGroupParser,
)
from tests.track.helper.data_builder import (
    DEFAULT_HOSTNAME,
    DEFAULT_START_DATE,
    DataBuilder,
)

THRESHOLD = timedelta(minutes=1)
JUST_OVER_THRESHOLD = THRESHOLD + timedelta(microseconds=1)
START = datetime(2022, 5, 4, 12, 0, 1, tzinfo=timezone.utc)
FILE_A = Path("file/a.otdet")
FILE_B = Path("file/b.otdet")
EXPECTED_TRACK_METADATA = {
    "name": "IOU",
    "sigma_l": 0.27,
    "sigma_h": 0.42,
    "sigma_iou": 0.38,
    "t_min": 5,
    "t_miss_max": 51,
}


@pytest.fixture
def parser() -> TimeThresholdFrameGroupParser:
    return create_target()


def create_target() -> TimeThresholdFrameGroupParser:
    given = Mock()
    given.get.return_value = Config()
    return TimeThresholdFrameGroupParser(given, THRESHOLD)


def frame_group(
    id_: int,
    file: Path,
    start: datetime,
    length: timedelta,
    hostname: str = DEFAULT_HOSTNAME,
    metadata: dict | None = None,
) -> FrameGroup:
    return FrameGroup(
        id=id_,
        start_date=start,
        end_date=start + length,
        hostname=hostname,
        files=[file],
        metadata_by_file={file: metadata if metadata is not None else {}},
    )


def dummy_frame_groups(
    time_diff: timedelta,
    hostname_a: str = DEFAULT_HOSTNAME,
    hostname_b: str = DEFAULT_HOSTNAME,
) -> tuple[FrameGroup, FrameGroup]:
    """Group a lasts 15 minutes; group b starts `time_diff` after a ends."""
    a = frame_group(
        1,
        FILE_A,
        START,
        timedelta(minutes=15),
        hostname_a,
        {"test": 1, OTTRACK_VERSION: "V_XY"},
    )
    b = frame_group(
        2,
        FILE_B,
        a.end_date + time_diff,
        timedelta(minutes=20),
        hostname_b,
        {"test": 2, OTTRACK_VERSION: "V_ZA"},
    )
    return a, b


def expected_metadata(test: int, first_start: datetime, last_end: datetime) -> dict:
    return {
        "test": test,
        OTTRACK_VERSION: version.ottrack_version(),
        TRACKING: {
            OTVISION_VERSION: version.otvision_version(),
            FIRST_TRACKED_VIDEO_START: first_start.timestamp(),
            LAST_TRACKED_VIDEO_END: last_end.timestamp(),
            TRACKER: EXPECTED_TRACK_METADATA,
        },
    }


def expected_merged(
    a: FrameGroup, b: FrameGroup, id_: int = 1, with_tracking: bool = False
) -> FrameGroup:
    if with_tracking:
        metadata_by_file = {
            FILE_A: expected_metadata(1, a.start_date, b.end_date),
            FILE_B: expected_metadata(2, a.start_date, b.end_date),
        }
    else:
        metadata_by_file = {**a.metadata_by_file, **b.metadata_by_file}
    return FrameGroup(
        id=id_,
        start_date=a.start_date,
        end_date=b.end_date,
        hostname=DEFAULT_HOSTNAME,
        files=a.files + b.files,
        metadata_by_file=metadata_by_file,
    )


class TestTimeThresholdFrameGroupParser:
    def test_convert(self, parser: TimeThresholdFrameGroupParser) -> None:
        file_path = Path(f"order-key/{DEFAULT_HOSTNAME}_2022-05-04_12-00-01.otdet")
        builder = DataBuilder(input_file_path=file_path, start_date=START)
        builder.append_classified_frame()
        metadata = builder.build_ot_det()[METADATA]

        result = parser.convert(file_path, metadata)

        assert result == frame_group(
            1, file_path, START, timedelta(seconds=1), metadata=metadata
        )

    def test_merge_empty(self, parser: TimeThresholdFrameGroupParser) -> None:
        assert parser.merge([]) == []

    @pytest.mark.parametrize(
        "time_diff",
        [
            pytest.param(timedelta(seconds=5), id="gap_within_threshold"),
            # Consecutive OTCamera clips report a nominal end one second past
            # the next clip's start (rounded length): one recording stream.
            pytest.param(timedelta(seconds=-1), id="nominal_overlap"),
            pytest.param(-THRESHOLD, id="overlap_at_threshold"),
        ],
    )
    def test_merge_to_single_group(
        self, parser: TimeThresholdFrameGroupParser, time_diff: timedelta
    ) -> None:
        a, b = dummy_frame_groups(time_diff)
        expected = [expected_merged(a, b)]

        assert parser.merge([a, b]) == expected
        assert parser.merge([b, a]) == expected  # merge sorts its input

    @pytest.mark.parametrize(
        "time_diff, hostname_b",
        [
            pytest.param(JUST_OVER_THRESHOLD, DEFAULT_HOSTNAME, id="gap_too_large"),
            pytest.param(
                -JUST_OVER_THRESHOLD, DEFAULT_HOSTNAME, id="overlap_too_large"
            ),
            pytest.param(timedelta(microseconds=5), "otherHost", id="host_changes"),
        ],
    )
    def test_merge_keeps_groups_separate(
        self,
        parser: TimeThresholdFrameGroupParser,
        time_diff: timedelta,
        hostname_b: str,
    ) -> None:
        a, b = dummy_frame_groups(time_diff, hostname_b=hostname_b)

        assert parser.merge([a, b]) == [a, b]
        assert parser.merge([b, a]) == [a, b]  # merge sorts its input

    def test_merge_same_start_clips_stay_separate(
        self, parser: TimeThresholdFrameGroupParser
    ) -> None:
        """Two clips of one host starting at the same instant are duplicates,
        not a continuation, even though their nominal gap is within threshold.
        """
        a = frame_group(1, FILE_A, START, timedelta(seconds=3))
        b = frame_group(2, FILE_B, START, timedelta(seconds=3))

        assert parser.merge([a, b]) == [a, b]

    def test_merge_duplicate_after_continuation_stays_separate(
        self, parser: TimeThresholdFrameGroupParser
    ) -> None:
        """A duplicate of the last merged clip must be compared against that
        clip's start, not the start of the merged group."""
        clip_b_start = START + timedelta(minutes=15)
        clip_a = frame_group(1, FILE_A, START, timedelta(minutes=15, seconds=1))
        clip_b = frame_group(2, FILE_B, clip_b_start, timedelta(seconds=3))
        duplicate = frame_group(3, Path("b2.otdet"), clip_b_start, timedelta(seconds=3))

        result = parser.merge([clip_a, clip_b, duplicate])

        assert result == [clip_a.merge(clip_b), duplicate]

    def test_update_metadata(self, parser: TimeThresholdFrameGroupParser) -> None:
        a, b = dummy_frame_groups(timedelta(microseconds=5))
        merged = parser.merge([a, b])[0]

        result = parser.update_metadata(merged)

        assert result == expected_merged(a, b, with_tracking=True).metadata_by_file

    def test_updated_metadata_copy(self, parser: TimeThresholdFrameGroupParser) -> None:
        a, b = dummy_frame_groups(timedelta(seconds=5))
        merged = parser.merge([a, b])[0]

        result = parser.updated_metadata_copy(merged)

        assert result == expected_merged(a, b, with_tracking=True)

    def test_get_hostname(self, parser: TimeThresholdFrameGroupParser) -> None:
        metadata = {VIDEO: {FILENAME: "order-key/HOSTXYZ_2022-05-04_13-00-01.otdet"}}
        assert parser.get_hostname(metadata) == "HOSTXYZ"

    def test_get_hostname_error(self, parser: TimeThresholdFrameGroupParser) -> None:
        with pytest.raises(InproperFormattedFilename):
            parser.get_hostname({VIDEO: {FILENAME: "somevideofile.mp4"}})

    def test_extract_start_date_from(
        self, parser: TimeThresholdFrameGroupParser
    ) -> None:
        metadata = {VIDEO: {RECORDED_START_DATE: DEFAULT_START_DATE.timestamp()}}
        assert parser.extract_start_date_from(metadata) == DEFAULT_START_DATE

    def test_extract_start_date_from_missing(
        self, parser: TimeThresholdFrameGroupParser
    ) -> None:
        assert parser.extract_start_date_from({VIDEO: {}}) == MISSING_START_DATE

    @pytest.mark.parametrize(
        "video",
        [
            pytest.param({EXPECTED_DURATION: 42}, id="expected_duration"),
            pytest.param(
                {LENGTH: "00:00:42", EXPECTED_DURATION: None}, id="fallback_to_length"
            ),
        ],
    )
    def test_extract_expected_duration_from(
        self, parser: TimeThresholdFrameGroupParser, video: dict
    ) -> None:
        result = parser.extract_expected_duration_from({VIDEO: video})
        assert result == timedelta(seconds=42)

    @patch.object(TimeThresholdFrameGroupParser, "parse")
    def test_process_all_merged(self, mock_parse: Any) -> None:
        a, b = dummy_frame_groups(timedelta(seconds=5))
        mock_parse.side_effect = [a, b]

        result = create_target().process_all([FILE_A, FILE_B])

        mock_parse.assert_has_calls([call(FILE_A), call(FILE_B)])
        assert result == [expected_merged(a, b, id_=0, with_tracking=True)]

    @patch.object(TimeThresholdFrameGroupParser, "parse")
    def test_process_all_separate(self, mock_parse: Any) -> None:
        a, b = dummy_frame_groups(timedelta(minutes=5))
        mock_parse.side_effect = [a, b]

        result = create_target().process_all([FILE_A, FILE_B])

        mock_parse.assert_has_calls([call(FILE_A), call(FILE_B)])
        assert result == [
            replace(
                a,
                id=0,
                metadata_by_file={
                    FILE_A: expected_metadata(1, a.start_date, a.end_date)
                },
            ),
            replace(
                b,
                id=1,
                metadata_by_file={
                    FILE_B: expected_metadata(2, b.start_date, b.end_date)
                },
            ),
        ]

    @patch("OTVision.track.parser.frame_group_parser_plugins.read_json_bz2_metadata")
    def test_process_all_merges_overlapping_otcamera_clips(
        self, mock_read_metadata: Any
    ) -> None:
        """Real OTCamera metadata: starts 15 minutes apart, the first clip holds
        18011 frames at 20 fps so its length serializes to 0:15:01.
        """
        file_a = Path("OTCamera04_FR20_2025-09-03_18-45-00.otdet")
        file_b = Path("OTCamera04_FR20_2025-09-03_19-00-00.otdet")
        start_a = datetime(2025, 9, 3, 18, 45, tzinfo=timezone.utc)
        start_b = start_a + timedelta(minutes=15)
        metadata_a = {
            VIDEO: {
                FILENAME: "OTCamera04_FR20_2025-09-03_18-45-00.mp4",
                RECORDED_START_DATE: start_a.timestamp(),
                LENGTH: "0:15:01",
            }
        }
        metadata_b = {
            VIDEO: {
                FILENAME: "OTCamera04_FR20_2025-09-03_19-00-00.mp4",
                RECORDED_START_DATE: start_b.timestamp(),
                LENGTH: "0:15:00",
            }
        }
        mock_read_metadata.side_effect = [metadata_a, metadata_b]

        result = create_target().process_all([file_a, file_b])

        assert len(result) == 1
        group = result[0]
        assert group.files == [file_a, file_b]
        assert group.start_date == start_a
        assert group.end_date == start_b + timedelta(minutes=15)
        for metadata in group.metadata_by_file.values():
            tracking = metadata[TRACKING]
            assert tracking[FIRST_TRACKED_VIDEO_START] == start_a.timestamp()
            assert tracking[LAST_TRACKED_VIDEO_END] == group.end_date.timestamp()
