"""Tests for UnfinishedTracksBuffer."""

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from itertools import count
from pathlib import Path
from typing import TypeVar
from unittest.mock import Mock

import pytest

from OTVision.domain.detection import Detection, TrackedDetection, TrackId
from OTVision.domain.frame import (
    DetectedFrame,
    FinishedFrame,
    FrameNo,
    IsLastFrame,
    TrackedFrame,
)
from OTVision.track.model.filebased.frame_chunk import FinishedChunk, TrackedChunk
from OTVision.track.model.tracking_interfaces import (
    IdGenerator,
    Tracker,
    UnfinishedFramesBuffer,
    UnfinishedTracksBuffer,
)
from OTVision.track.tracker.filebased_tracking import (
    GroupedFilesTracker,
    UnfinishedChunksBuffer,
)
from tests.track.helper.data_builder import DEFAULT_START_DATE

T = TypeVar("T")


async def _stream(*containers: T) -> AsyncIterator[T]:
    for container in containers:
        yield container


def _tracked_frame(
    no: int,
    *tracks: tuple[int, bool],
    finished: tuple[int, ...] = (),
    discarded: tuple[int, ...] = (),
) -> TrackedFrame:
    return TrackedFrame(
        no=no,
        occurrence=DEFAULT_START_DATE + timedelta(seconds=no),
        source=f"clip-{no}.otdet",
        output=f"clip-{no}.ottrk",
        detections=[
            TrackedDetection(
                label="car",
                conf=0.9,
                x=track_id,
                y=5,
                w=5,
                h=5,
                is_first=is_first,
                track_id=track_id,
            )
            for track_id, is_first in tracks
        ],
        finished_tracks=set(finished),
        discarded_tracks=set(discarded),
    )


def _tracked_chunk(
    frame: TrackedFrame, *, is_last_chunk: bool, frame_group_id: int = 1
) -> TrackedChunk:
    return TrackedChunk(
        file=Path(frame.source),
        metadata={},
        is_last_chunk=is_last_chunk,
        frames=[frame],
        frame_group_id=frame_group_id,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("keep_discarded", [False, True])
@pytest.mark.parametrize("as_chunks", [False, True], ids=["frames", "chunks"])
async def test_finishes_pending_containers_after_later_ready_container(
    keep_discarded: bool, as_chunks: bool
) -> None:
    first = _tracked_frame(1, (1, True), (2, True), (3, True))
    second = _tracked_frame(2, (1, False), (2, False))
    # Track 1 is still pending at EOF. Track 2 was discarded, and track 3
    # finishes in the short final container after also appearing in the first.
    last = _tracked_frame(3, (3, False), (4, True), finished=(3, 4), discarded=(2,))

    buffer: UnfinishedChunksBuffer | UnfinishedFramesBuffer
    results: AsyncIterator[FinishedChunk | FinishedFrame]
    if as_chunks:
        buffer = UnfinishedChunksBuffer(Mock(spec=GroupedFilesTracker), keep_discarded)
        chunks = [
            _tracked_chunk(frame, is_last_chunk=frame is last)
            for frame in (first, second, last)
        ]
        results = buffer.track_and_finish(_stream(*chunks))
    else:
        buffer = UnfinishedFramesBuffer(Mock(spec=Tracker), keep_discarded)
        results = buffer.track_and_finish(_stream(first, second, last))

    ready: FinishedChunk | FinishedFrame = await anext(results)
    ready_frames = ready.frames if isinstance(ready, FinishedChunk) else [ready]
    assert [frame.no for frame in ready_frames] == [3]
    assert ready_frames[0].detections == [
        last.detections[0].as_last_detection(is_discarded=False),
        last.detections[1].as_last_detection(is_discarded=False),
    ]
    last_frames_after_ready = buffer._merged_last_track_frame.copy()

    pending = [
        frame
        async for result in results
        for frame in (result.frames if isinstance(result, FinishedChunk) else [result])
    ]
    assert [frame.no for frame in pending] == [1, 2]
    expected_first = [first.detections[0].as_intermediate_detection(is_discarded=False)]
    expected_second = [second.detections[0].as_last_detection(is_discarded=False)]
    if keep_discarded:
        expected_first.append(
            first.detections[1].as_intermediate_detection(is_discarded=True)
        )
        expected_second.append(
            second.detections[1].as_last_detection(is_discarded=True)
        )
    expected_first.append(
        first.detections[2].as_intermediate_detection(is_discarded=False)
    )
    assert pending[0].detections == expected_first
    assert pending[1].detections == expected_second
    assert last_frames_after_ready == {1: 2, 2: 2, 3: 3}
    assert not buffer._unfinished_containers
    assert not buffer._merged_last_track_frame
    assert not buffer._discarded_tracks


@pytest.mark.asyncio
@pytest.mark.parametrize("keep_discarded", [False, True])
async def test_discarded_track_id_can_be_reused_in_next_group(
    keep_discarded: bool,
) -> None:
    buffer = UnfinishedChunksBuffer(Mock(spec=GroupedFilesTracker), keep_discarded)
    # The discard event has no matching detection in this group.
    empty = _tracked_frame(1, discarded=(1,))
    first_group = [
        chunk
        async for chunk in buffer.track_and_finish(
            _stream(_tracked_chunk(empty, is_last_chunk=True))
        )
    ]
    assert len(first_group) == 1
    assert first_group[0].frames[0].detections == []

    discarded_after_first_group = buffer._discarded_tracks.copy()
    restarted = _tracked_frame(1, (1, True))
    next_group = [
        chunk
        async for chunk in buffer.track_and_finish(
            _stream(_tracked_chunk(restarted, is_last_chunk=True, frame_group_id=2))
        )
    ]
    assert len(next_group) == 1
    assert next_group[0].frames[0].detections == [
        restarted.detections[0].as_last_detection(is_discarded=False)
    ]
    assert not discarded_after_first_group
    assert not buffer._discarded_tracks


@pytest.mark.asyncio
async def test_aborted_group_does_not_leak_state_into_next_group() -> None:
    buffer = UnfinishedChunksBuffer(Mock(spec=GroupedFilesTracker), False)
    # Track 2 keeps the chunk pending while track 1 is marked as discarded.
    pending = _tracked_frame(1, (2, True), discarded=(1,))

    async def aborted_group() -> AsyncIterator[TrackedChunk]:
        yield _tracked_chunk(pending, is_last_chunk=False)
        raise RuntimeError("reading the next file failed")

    with pytest.raises(RuntimeError):
        _ = [chunk async for chunk in buffer.track_and_finish(aborted_group())]

    restarted = _tracked_frame(1, (1, True))
    next_group = [
        chunk
        async for chunk in buffer.track_and_finish(
            _stream(_tracked_chunk(restarted, is_last_chunk=True, frame_group_id=2))
        )
    ]
    assert [chunk.frames[0].no for chunk in next_group] == [1]
    assert next_group[0].frames[0].detections == [
        restarted.detections[0].as_last_detection(is_discarded=False)
    ]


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
