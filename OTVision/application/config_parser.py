from collections.abc import Mapping
from datetime import datetime, timedelta
from pathlib import Path

from OTVision.application.config import (
    BOT_SORT,
    COL_WIDTH,
    CONF,
    CONVERT,
    CRF,
    DATETIME_FORMAT,
    DEFAULT_FILETYPE,
    DELETE_INPUT,
    DETECT,
    DETECT_END,
    DETECT_START,
    ENCODING_SPEED,
    EXPECTED_DURATION,
    FLUSH_BUFFER_SIZE,
    FONT,
    FONT_SIZE,
    FPS_FROM_FILENAME,
    FRAME_WIDTH,
    FUSE_SCORE,
    GUI,
    HALF_PRECISION,
    IMG,
    IMG_SIZE,
    INPUT_FPS,
    IOU,
    LOCATION_X,
    LOCATION_Y,
    LOG,
    LOG_LEVEL_CONSOLE,
    LOG_LEVEL_FILE,
    MATCH_THRESH,
    NEW_TRACK_THRESH,
    NORMALIZED,
    OUTPUT_FILETYPE,
    OUTPUT_FPS,
    OVERWRITE,
    PATHS,
    REFPTS,
    ROTATION,
    RUN_CHAINED,
    SEARCH_SUBDIRS,
    SIGMA_H,
    SIGMA_IOU,
    SIGMA_L,
    START_TIME,
    STREAM,
    STREAM_NAME,
    STREAM_SAVE_DIR,
    STREAM_SOURCE,
    T_MIN,
    T_MISS_MAX,
    TRACK,
    TRACK_HIGH_THRESH,
    TRACK_LOW_THRESH,
    TRACKER_TYPE,
    TRACKER_TYPE_BOT_SORT,
    TRACKER_TYPE_IOU,
    TRACKER_TYPES,
    TRANSFORM,
    UNDISTORT,
    VID,
    VIDEO_CODEC,
    WEIGHTS,
    WINDOW,
    WRITE_VIDEO,
    YOLO,
    Config,
    ConvertConfig,
    DetectConfig,
    StreamConfig,
    TrackConfig,
    YoloConfig,
    _DefaultFiletype,
    _GuiConfig,
    _GuiWindowConfig,
    _LogConfig,
    _TrackBotSortConfig,
    _TrackIouConfig,
    _TransformConfig,
    _UndistortConfig,
)
from OTVision.domain.serialization import Deserializer
from OTVision.plugin.ffmpeg_video_writer import (
    ConstantRateFactor,
    EncodingSpeed,
    VideoCodec,
)


class InvalidOtvisionConfigError(Exception):
    pass


def validate_tracker_type(tracker_type: object) -> None:
    if tracker_type not in TRACKER_TYPES:
        valid_options = ", ".join(TRACKER_TYPES)
        raise InvalidOtvisionConfigError(
            f"Unknown TRACK.TRACKER_TYPE {tracker_type!r}. "
            f"Valid options: {valid_options}."
        )


class ConfigParser:
    def __init__(self, deserializer: Deserializer) -> None:
        self._deserialize = deserializer

    def parse(self, file: Path) -> Config:
        raw_data = self._deserialize.deserialize(file)
        config = self.parse_from_dict(raw_data)

        self.validate_config(config)
        return config

    def parse_from_dict(self, d: dict) -> Config:
        log_dict = d.get(LOG)
        default_filtetype_dict = d.get(DEFAULT_FILETYPE)
        convert_dict = d.get(CONVERT)
        detect_dict = d.get(DETECT)
        track_dict = d.get(TRACK)
        undistort_dict = d.get(UNDISTORT)
        transform_dict = d.get(TRANSFORM)
        gui_dict = d.get(GUI)
        stream_config_dict = d.get(STREAM)

        log_config = self.parse_log_config(log_dict) if log_dict else Config.log
        default_filetype = (
            self.parse_default_filetype(default_filtetype_dict)
            if default_filtetype_dict
            else Config.default_filetype
        )
        convert_config = (
            self.parse_convert_config(convert_dict) if convert_dict else Config.convert
        )
        detect_config = (
            self.parse_detect_config(detect_dict) if detect_dict else Config.detect
        )
        track_config = (
            self.parse_track_config(track_dict) if track_dict else Config.track
        )
        undistort_config = (
            self.parse_undistort_config(undistort_dict)
            if undistort_dict
            else Config.undistort
        )
        transform_config = (
            self.parse_transform_config(transform_dict)
            if transform_dict
            else Config.transform
        )
        gui_config = self.parse_gui_config(gui_dict) if gui_dict else Config.gui
        stream_config = None
        if stream_config_dict is not None:
            stream_config = self.parse_stream_config(stream_config_dict)

        return Config(
            log=log_config,
            search_subdirs=d.get(SEARCH_SUBDIRS, Config.search_subdirs),
            default_filetype=default_filetype,
            convert=convert_config,
            detect=detect_config,
            track=track_config,
            undistort=undistort_config,
            transform=transform_config,
            gui=gui_config,
            stream=stream_config,
        )

    def parse_log_config(self, data: dict) -> _LogConfig:
        return _LogConfig(
            data.get(LOG_LEVEL_CONSOLE, _LogConfig.log_level_console),
            data.get(LOG_LEVEL_FILE, _LogConfig.log_level_file),
        )

    def parse_default_filetype(self, data: dict) -> _DefaultFiletype:
        return _DefaultFiletype(
            data.get(VID, _DefaultFiletype.video),
            data.get(IMG, _DefaultFiletype.image),
            data.get(DETECT, _DefaultFiletype.detect),
            data.get(TRACK, _DefaultFiletype.track),
            data.get(REFPTS, _DefaultFiletype.refpts),
        )

    def parse_convert_config(self, data: dict) -> ConvertConfig:
        sources = self.parse_sources(data.get(PATHS, []))
        return ConvertConfig(
            sources,
            data.get(RUN_CHAINED, ConvertConfig.run_chained),
            data.get(OUTPUT_FILETYPE, ConvertConfig.output_filetype),
            data.get(INPUT_FPS, ConvertConfig.input_fps),
            data.get(OUTPUT_FPS, ConvertConfig.output_fps),
            data.get(FPS_FROM_FILENAME, ConvertConfig.fps_from_filename),
            data.get(DELETE_INPUT, ConvertConfig.delete_input),
            data.get(ROTATION, ConvertConfig.rotation),
            data.get(OVERWRITE, ConvertConfig.overwrite),
        )

    def parse_sources(self, sources: list[str]) -> list[str]:
        return [str(Path(source).expanduser()) for source in sources]

    def parse_detect_config(self, data: dict) -> DetectConfig:
        yolo_config_dict = data.get(YOLO)
        yolo_config = (
            self.parse_yolo_config(yolo_config_dict)
            if yolo_config_dict
            else DetectConfig.yolo_config
        )
        sources = self.parse_sources(data.get(PATHS, []))

        expected_duration = data.get(EXPECTED_DURATION, None)
        if expected_duration is not None:
            expected_duration = timedelta(seconds=int(expected_duration))

        if video_codec := data.get(VIDEO_CODEC, None):
            video_codec = VideoCodec(video_codec)
        else:
            video_codec = DetectConfig.video_codec

        if encoding_speed := data.get(ENCODING_SPEED, None):
            encoding_speed = EncodingSpeed(encoding_speed)
        else:
            encoding_speed = DetectConfig.encoding_speed

        if data.get(CRF, None) is not None:
            crf = ConstantRateFactor[data[CRF]]
        else:
            crf = DetectConfig.crf

        start_time = self._parse_start_time(data)
        return DetectConfig(
            paths=sources,
            run_chained=data.get(RUN_CHAINED, DetectConfig.run_chained),
            yolo_config=yolo_config,
            expected_duration=expected_duration,
            overwrite=data.get(OVERWRITE, DetectConfig.overwrite),
            half_precision=data.get(HALF_PRECISION, DetectConfig.half_precision),
            start_time=start_time,
            detect_start=data.get(DETECT_START, DetectConfig.detect_start),
            detect_end=data.get(DETECT_END, DetectConfig.detect_end),
            write_video=data.get(WRITE_VIDEO, DetectConfig.write_video),
            video_codec=video_codec,
            encoding_speed=encoding_speed,
            crf=crf,
        )

    def parse_yolo_config(self, data: dict) -> YoloConfig:
        return YoloConfig(
            weights=data.get(WEIGHTS, YoloConfig.weights),
            conf=data.get(CONF, YoloConfig.conf),
            iou=data.get(IOU, YoloConfig.iou),
            img_size=data.get(IMG_SIZE, YoloConfig.img_size),
            normalized=data.get(NORMALIZED, YoloConfig.normalized),
        )

    @staticmethod
    def _parse_start_time(d: dict) -> datetime | None:
        if start_time := d.get(START_TIME, DetectConfig.start_time):
            return datetime.strptime(start_time, DATETIME_FORMAT)
        return start_time

    def parse_track_config(self, data: dict) -> TrackConfig:
        tracker_type = data.get(TRACKER_TYPE, TrackConfig.tracker_type)
        validate_tracker_type(tracker_type)
        self._validate_tracker_config_block(data, tracker_type)

        iou_config_dict = data.get(IOU)
        iou_config = (
            self.parse_track_iou_config(iou_config_dict)
            if iou_config_dict
            else TrackConfig.iou
        )
        bot_sort_config_dict = data.get(BOT_SORT)
        bot_sort_config = self._parse_track_bot_sort_config(bot_sort_config_dict)
        sources = self.parse_sources(data.get(PATHS, []))

        return TrackConfig(
            paths=sources,
            run_chained=data.get(RUN_CHAINED, TrackConfig.run_chained),
            iou=iou_config,
            overwrite=data.get(OVERWRITE, TrackConfig.overwrite),
            bot_sort=bot_sort_config,
            tracker_type=tracker_type,
        )

    @staticmethod
    def _validate_tracker_config_block(data: dict, tracker_type: str) -> None:
        has_iou = IOU in data
        has_bot_sort = BOT_SORT in data
        default_note = "" if TRACKER_TYPE in data else " (default)"
        active_block = BOT_SORT if tracker_type == TRACKER_TYPE_BOT_SORT else IOU
        if has_iou and has_bot_sort:
            raise InvalidOtvisionConfigError(
                f"TRACK cannot contain both {IOU} and {BOT_SORT} blocks. "
                f"Keep only TRACK.{active_block} "
                f"(TRACK.{TRACKER_TYPE} is {tracker_type!r}{default_note})."
            )
        if tracker_type == TRACKER_TYPE_IOU and has_bot_sort:
            raise InvalidOtvisionConfigError(
                f"TRACK.{BOT_SORT} cannot be set when TRACK.{TRACKER_TYPE} is "
                f"{TRACKER_TYPE_IOU!r}{default_note}. Remove TRACK.{BOT_SORT}, "
                f"or set TRACK.{TRACKER_TYPE} to {TRACKER_TYPE_BOT_SORT!r}."
            )
        if tracker_type == TRACKER_TYPE_BOT_SORT and has_iou:
            raise InvalidOtvisionConfigError(
                f"TRACK.{IOU} cannot be set when TRACK.{TRACKER_TYPE} is "
                f"{TRACKER_TYPE_BOT_SORT!r}. Remove TRACK.{IOU}, or set "
                f"TRACK.{TRACKER_TYPE} to {TRACKER_TYPE_IOU!r}."
            )

    def parse_track_iou_config(self, data: dict) -> _TrackIouConfig:
        return _TrackIouConfig(
            data.get(SIGMA_L, _TrackIouConfig.sigma_l),
            data.get(SIGMA_H, _TrackIouConfig.sigma_h),
            data.get(SIGMA_IOU, _TrackIouConfig.sigma_iou),
            data.get(T_MIN, _TrackIouConfig.t_min),
            data.get(T_MISS_MAX, _TrackIouConfig.t_miss_max),
        )

    def _parse_track_bot_sort_config(self, data: object) -> _TrackBotSortConfig:
        if data is None:
            data = {}
        if not isinstance(data, Mapping):
            raise InvalidOtvisionConfigError("TRACK.BOT_SORT must be a mapping.")

        defaults = TrackConfig.bot_sort
        known_keys = defaults.to_dict()
        for key in data:
            if key not in known_keys:
                raise InvalidOtvisionConfigError(
                    f"Unknown key in TRACK.BOT_SORT: {key!r}."
                )

        config = _TrackBotSortConfig(
            t_min=data.get(T_MIN, defaults.t_min),
            t_miss_max=data.get(T_MISS_MAX, defaults.t_miss_max),
            track_high_thresh=data.get(TRACK_HIGH_THRESH, defaults.track_high_thresh),
            track_low_thresh=data.get(TRACK_LOW_THRESH, defaults.track_low_thresh),
            new_track_thresh=data.get(NEW_TRACK_THRESH, defaults.new_track_thresh),
            match_thresh=data.get(MATCH_THRESH, defaults.match_thresh),
            fuse_score=data.get(FUSE_SCORE, defaults.fuse_score),
        )
        self.validate_track_bot_sort_config(config)
        return config

    @staticmethod
    def validate_track_bot_sort_config(config: _TrackBotSortConfig) -> None:
        for key, value in ((T_MIN, config.t_min), (T_MISS_MAX, config.t_miss_max)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise InvalidOtvisionConfigError(
                    f"TRACK.BOT_SORT.{key} must be a non-negative integer."
                )

        thresholds = (
            (TRACK_HIGH_THRESH, config.track_high_thresh),
            (TRACK_LOW_THRESH, config.track_low_thresh),
            (NEW_TRACK_THRESH, config.new_track_thresh),
            (MATCH_THRESH, config.match_thresh),
        )
        for key, threshold in thresholds:
            if (
                isinstance(threshold, bool)
                or not isinstance(threshold, (int, float))
                or not 0 <= threshold <= 1
            ):
                raise InvalidOtvisionConfigError(
                    f"TRACK.BOT_SORT.{key} must be a number between 0 and 1."
                )

        if config.track_low_thresh >= config.track_high_thresh:
            raise InvalidOtvisionConfigError(
                "TRACK.BOT_SORT.TRACK_LOW_THRESH must be less than TRACK_HIGH_THRESH."
            )

        if not isinstance(config.fuse_score, bool):
            raise InvalidOtvisionConfigError(
                "TRACK.BOT_SORT.FUSE_SCORE must be a boolean."
            )

    def parse_undistort_config(self, data: dict) -> _UndistortConfig:
        return _UndistortConfig(
            data.get(OVERWRITE, _UndistortConfig.overwrite),
        )

    def parse_transform_config(self, d: dict) -> _TransformConfig:
        sources = self.parse_sources(d.get(PATHS, []))
        return _TransformConfig(
            sources,
            d.get(RUN_CHAINED, _TransformConfig.run_chained),
            d.get(OVERWRITE, _TransformConfig.overwrite),
        )

    def parse_gui_config(self, data: dict) -> _GuiConfig:
        window_config_dict = data.get(WINDOW)
        window_config = (
            self.parse_gui_window_config(window_config_dict)
            if window_config_dict
            else _GuiConfig.window_config
        )

        return _GuiConfig(
            font=data.get(FONT, _GuiConfig.font),
            font_size=data.get(FONT_SIZE, _GuiConfig.font_size),
            window_config=window_config,
            frame_width=data.get(FRAME_WIDTH, _GuiConfig.frame_width),
            col_width=data.get(COL_WIDTH, _GuiConfig.col_width),
        )

    def parse_gui_window_config(self, data: dict) -> _GuiWindowConfig:
        return _GuiWindowConfig(
            data.get(LOCATION_X, _GuiWindowConfig.location_x),
            data.get(LOCATION_Y, _GuiWindowConfig.location_y),
        )

    def parse_stream_config(self, data: dict) -> StreamConfig:
        name = data[STREAM_NAME]
        source = data[STREAM_SOURCE]
        save_dir = Path(data[STREAM_SAVE_DIR])
        flush_buffer_size = int(data[FLUSH_BUFFER_SIZE])
        return StreamConfig(
            name=name,
            source=source,
            save_dir=save_dir,
            flush_buffer_size=flush_buffer_size,
        )

    def validate_config(self, config: Config) -> None:
        self.validate_flush_buffer_support_track_lifecycle(config)

    @staticmethod
    def validate_flush_buffer_support_track_lifecycle(config: Config) -> None:
        """Validate that the flush buffer size supports complete track lifecycle.

        In streaming mode, the flush buffer size must be larger than the tracking
        parameters t_min and t_miss_max to ensure tracks can complete their full
        lifecycle before being flushed. This prevents premature flushing of
        unfinished tracks.

        Args:
            config (Config): The configuration to validate

        Raises:
            InvalidOtvisionConfigError: If the flush buffer size is not greater
                than both t_min and t_miss_max values

        Note:
            This validation only applies when stream configuration is present.
            The constraint ensures that:
            - Tracks have enough frames to reach minimum track length (t_min)
            - Tracks can handle maximum missing frames (t_miss_max) before completion
        """

        if config.stream is None:
            return

        flush_buffer_size = config.stream.flush_buffer_size
        if (
            config.track.t_min < flush_buffer_size
            and config.track.t_miss_max < flush_buffer_size
        ):
            return

        raise InvalidOtvisionConfigError(
            f"The flush buffer size ({flush_buffer_size}) must be greater than the "
            f"t_min ({config.track.t_min}) and t_miss_max "
            f"({config.track.t_miss_max}) values to allow tracks to complete "
            "before flushing."
        )
