# OTVision

[![PyPI version](https://img.shields.io/pypi/v/OTVision.svg)](https://pypi.org/project/OTVision/)
[![Tests](https://github.com/OpenTrafficCam/OTVision/actions/workflows/test.yml/badge.svg?tag=latest)](https://github.com/OpenTrafficCam/OTVision/actions/workflows/test.yml?query=tag%3Alatest)
[![Tests](https://github.com/OpenTrafficCam/OTVision/actions/workflows/build-release.yml/badge.svg)](https://github.com/OpenTrafficCam/OTVision/actions/workflows/build-release.yml)

OTVision is a core module of the [OpenTrafficCam framework](https://github.com/OpenTrafficCam)
designed to detect and track objects (road users) in videos recorded by
[OTCamera](https://github.com/OpenTrafficCam/OTCamera) or other camera systems.
The resulting trajectories can be used for traffic analysis using [OTAnalytics](https://github.com/OpenTrafficCam/OTAnalytics).

## Features

- **Video Conversion**: Convert video files (h264 to mp4) with options to set frame rate and rotation
- **Object Detection**: Detect road users in videos using state-of-the-art YOLO models
- **Object Tracking**: Track detected objects through video frames using IOU-based tracking algorithms

## Requirements

### System Requirements

- Python 3.12
- [uv for dependency management](https://docs.astral.sh/uv/)
- CUDA-capable GPU (recommended for faster processing)
- ffmpeg (optional for video conversion)

## Installation

### Installation from GitHub Releases

Pre-built releases are available on GitHub for easy installation:

1. Go to the [OTVision Releases page](https://github.com/OpenTrafficCam/OTVision/releases) on GitHub
2. Download the appropriate release for your platform:
   - **Windows**: Choose between `OTVision-win-{vX.Y.Z}.zip` (standard) or `OTVision-win-cuda-{vX.Y.Z}.zip` (with CUDA support)
   - **Linux**: Choose between `OTVision-linux-{vX.Y.Z}.zip` (standard) or `OTVision-linux-cuda-{vX.Y.Z}.zip` (with CUDA support)
   - **macOS**: Choose `OTVision-macos-{vX.Y.Z}.zip`
3. Extract the downloaded ZIP file
4. Run the installation script:
   - On Windows: Double-click `install.cmd`
   - On Linux: Run `./install.sh`
   - On macOS: Double-click `install.command`

### Manual Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/OpenTrafficCam/OTVision.git
   cd OTVision
   ```

2. Install the package:
   - On Windows:
     ```cmd
     install.cmd
     ```
   - On Linux/macOS:
     ```bash
     ./install.sh
     ```

### Manual Development Installation

For development purposes, if you want to contribute to the project:

1. Clone the repository:

   ```bash
   git clone https://github.com/OpenTrafficCam/OTVision.git
   cd OTVision
   ```

2. Install the development version:
   - On Windows:
     ```cmd
     install_dev.cmd
     ```
   - On Linux/macOS:
     ```bash
     ./install_dev.sh
     ```

## Usage

OTVision provides several command-line scripts for different functionalities:

### Video Conversion

Convert video files (e.g., h264 to mp4):

```bash
uv run convert.py --paths /path/to/videos/*.h264 --input-fps 20.0 --rotation 0
```

### Object Detection

Detect objects in videos:

```bash
uv run detect.py --paths /path/to/videos/*.mp4 --weights yolov8s
```

### Object Tracking

Track detected objects:

```bash
uv run track.py --paths /path/to/detections/*.otdet
```

IOU is the default. To select BoT-SORT, set `TRACKER_TYPE` to `botsort` under
`TRACK` in your YAML config or pass `--tracker botsort` on the command line.
The command-line selection takes precedence.

Set BoT-SORT parameters under `TRACK.BOT_SORT` in YAML. Only include the
parameter block matching the YAML's `TRACKER_TYPE` (`IOU` or `BOT_SORT`):
configuring `TRACK.BOT_SORT` requires `TRACKER_TYPE: botsort` in the YAML, and
combining both blocks or configuring the inactive tracker's block is rejected
at parse time. Passing `--tracker botsort` against a valid IOU YAML still works
and uses the BoT-SORT defaults.

- `T_MIN` (`5`), minimum track span in frames.
- `T_MISS_MAX` (`60`), maximum consecutive missed frames before a track expires.
- `TRACK_HIGH_THRESH` (`0.2`), minimum confidence for first-stage matching.
- `TRACK_LOW_THRESH` (`0.1`), lower confidence bound for second-stage matching.
- `NEW_TRACK_THRESH` (`0.2`), minimum confidence to start a track.
- `MATCH_THRESH` (`0.9`), maximum cost for first-stage matching. With
  `FUSE_SCORE` the cost is 1 - IoU × confidence, so `0.9` needs
  IoU × confidence above 0.1: an IoU above 0.2 at confidence 0.5. Without
  `FUSE_SCORE` the cost is 1 - IoU, so `0.9` needs an IoU above 0.1.
- `FUSE_SCORE` (`true`), multiply the IoU by the detection confidence before
  matching, so that low-confidence detections need more overlap.

The IOU flags `--sigma-l`, `--sigma-h`, `--sigma-iou`, `--t-min`, and
`--t-miss-max` cannot be combined with BoT-SORT.

### Coordinate Transformation

Transform pixel coordinates to UTM coordinates:

```bash
uv run transform.py --paths /path/to/tracks/*.ottrk --refpts-file /path/to/reference_points.json
```

### Configuration

OTVision can be configured using a YAML configuration file. A default configuration is provided in `user_config.otvision.yaml`. You can specify a custom configuration file using the `--config` option:

```bash
uv run detect.py --config /path/to/custom_config.yaml
```

## Documentation

For detailed documentation, visit:

- [OTVision Documentation](https://opentrafficcam.org/OTVision/)
- [Getting Started Guide](https://opentrafficcam.org/OTVision/gettingstarted/firstuse/)
- [Requirements](https://opentrafficcam.org/OTVision/gettingstarted/requirements/)
- [Installation Guide](https://opentrafficcam.org/OTVision/gettingstarted/installation/)

## Contributing

We appreciate your support in the form of both code and comments. Please have a look at the [contribute](https://opentrafficcam.org/contribute) section of the OpenTrafficCam documentation for guidelines on how to contribute to the project.

To set up a development environment, see [docs/dev.md](docs/dev.md).

## License

This software is licensed under the [GPL-3.0 License](LICENSE).

## Contact

- GitHub: [https://github.com/OpenTrafficCam](https://github.com/OpenTrafficCam)
- Email: [team@opentrafficcam.org](mailto:team@opentrafficcam.org)
