"""Tests for UnfinishedTracksBuffer."""

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import datetime
from itertools import count

import pytest

from OTVision.domain.detection import Detection, TrackedDetection, TrackId
from OTVision.domain.frame import (
    DetectedFrame,
    FinishedFrame,
    FrameNo,
    IsLastFrame,
    TrackedFrame,
)
from OTVision.track.model.tracking_interfaces import (
    IdGenerator,
    Tracker,
    UnfinishedFramesBuffer,
    UnfinishedTracksBuffer,
)

_Step = tuple[list[TrackedDetection], set[TrackId], set[TrackId]]


class ScriptedTracker(Tracker):
    """Returns prepared detections, finished ids and discarded ids per frame."""

    def __init__(self, steps: list[_Step]) -> None:
        self._steps = iter(steps)

    def reset(self) -> None:
        pass

    def track_frame(
        self, frame: DetectedFrame, id_generator: IdGenerator
    ) -> TrackedFrame:
        detections, finished, discarded = next(self._steps)
        return TrackedFrame(
            no=frame.no,
            occurrence=frame.occurrence,
            source=frame.source,
            output=frame.output,
            detections=detections,
            finished_tracks=finished,
            discarded_tracks=discarded,
        )


async def _frame_group(frame_count: int) -> AsyncIterator[DetectedFrame]:
    for no in range(1, frame_count + 1):
        yield DetectedFrame(
            no=no,
            occurrence=datetime(2020, 1, 1),
            source="source",
            output="output",
            detections=[],
        )


async def _track(buffer: UnfinishedFramesBuffer, frame_count: int) -> list[int]:
    finished: list[FinishedFrame] = [
        frame async for frame in buffer.track(_frame_group(frame_count), count(1))
    ]
    return [d.track_id for frame in finished for d in frame.detections]


@pytest.mark.asyncio
async def test_discarded_track_does_not_drop_same_id_in_next_frame_group() -> None:
    car = Detection("car", 0.9, 50, 50, 20, 20)
    first_group: list[_Step] = [
        ([car.of_track(1, True)], set(), set()),
        # An empty frame is finished at once, while track 1 is still open.
        ([], set(), set()),
        ([], set(), {1}),
    ]
    # Track ids restart with every frame group.
    second_group: list[_Step] = [
        ([car.of_track(1, True)], set(), set()),
        ([], {1}, set()),
    ]
    buffer = UnfinishedFramesBuffer(
        ScriptedTracker(first_group + second_group), keep_discarded=False
    )

    first_ids = await _track(buffer, len(first_group))
    second_ids = await _track(buffer, len(second_group))

    assert first_ids == []
    assert second_ids == [1]


@dataclass
class MockContainer:
    name: str
    last_frame: FrameNo
    # track_id -> last frame in this container where the track was observed
    last_track_frame: dict[TrackId, FrameNo] = field(default_factory=dict)
    finished_tracks: set[TrackId] = field(default_factory=set)
    discarded_tracks: set[TrackId] = field(default_factory=set)

    @property
    def observed_tracks(self) -> set[TrackId]:
        return set(self.last_track_frame)


@dataclass
class FinishedMockContainer:
    name: str
    # (track_id, frame_no) -> result of the is_last callback
    is_last: dict[tuple[TrackId, FrameNo], bool]


class MockBuffer(UnfinishedTracksBuffer[MockContainer, FinishedMockContainer]):
    def _get_last_track_frames(
        self, container: MockContainer
    ) -> dict[TrackId, FrameNo]:
        return container.last_track_frame

    def _get_unfinished_tracks(self, container: MockContainer) -> set[TrackId]:
        return (
            container.observed_tracks
            - container.finished_tracks
            - container.discarded_tracks
        )

    def _get_observed_tracks(self, container: MockContainer) -> set[TrackId]:
        return container.observed_tracks

    def _get_newly_finished_tracks(self, container: MockContainer) -> set[TrackId]:
        return container.finished_tracks

    def _get_newly_discarded_tracks(self, container: MockContainer) -> set[TrackId]:
        return container.discarded_tracks

    def _get_last_frame_of_container(self, container: MockContainer) -> FrameNo:
        return container.last_frame

    def _finish(
        self,
        container: MockContainer,
        is_last: IsLastFrame,
        discarded_tracks: set[TrackId],
        keep_discarded: bool,
    ) -> FinishedMockContainer:
        return FinishedMockContainer(
            name=container.name,
            is_last={
                (track_id, frame_no): is_last(frame_no, track_id)
                for track_id, frame_no in container.last_track_frame.items()
            },
        )


async def _stream(*items: MockContainer) -> AsyncIterator[MockContainer]:
    for item in items:
        yield item


# Last frame of each chunk. Tracks are observed at their chunk's last frame.
END_A, END_B, END_C, END_D, END_E = 10, 100, 200, 300, 400

# Only seen in A and finished in B. This is the track that used to be evicted.
EVICTED = 1
# Seen in A and B, finished in C. Finishing it makes B ready before A.
CONTINUED = 2
# Only seen in A, finished in D. Keeps A unfinished while B is finished.
BLOCKING = 3
# Only seen in C, finished in E.
LATE = 4


@pytest.mark.asyncio
async def test_no_keyerror_when_track_evicted_before_container_finishes() -> None:
    """Regression test for a KeyError in _finish_containers (OP#9887).

    Chunk B becomes ready (CONTINUED finishes in C) while chunk A is still
    waiting on BLOCKING. Finishing B used to evict EVICTED (END_A <= END_B)
    from _merged_last_track_frame, so finishing A later raised KeyError on
    is_last(END_A, EVICTED).
    """
    chunks = [
        MockContainer("A", END_A, {EVICTED: END_A, CONTINUED: END_A, BLOCKING: END_A}),
        MockContainer("B", END_B, {CONTINUED: END_B}, finished_tracks={EVICTED}),
        MockContainer("C", END_C, {LATE: END_C}, finished_tracks={CONTINUED}),
        MockContainer("D", END_D, finished_tracks={BLOCKING}),
        MockContainer("E", END_E, finished_tracks={LATE}),
    ]

    buffer = MockBuffer(keep_discarded=True)
    finished = {f.name: f async for f in buffer.track_and_finish(_stream(*chunks))}

    assert finished.keys() == {"A", "B", "C", "D", "E"}
    assert finished["A"].is_last == {
        (EVICTED, END_A): True,
        (CONTINUED, END_A): False,  # seen again in B
        (BLOCKING, END_A): True,
    }
