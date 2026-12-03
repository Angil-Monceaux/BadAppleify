# BadAppleify

Turn any image into any video (defaulting to *Bad Apple!!*) by optimally rearranging its pixels frame-by-frame using a hybrid **GPU + multi-core CPU** solver.

> **Credits:** Built on top of **[obamify](https://github.com/Spu7Nix/obamify)** ([obamify.com](https://obamify.com/)) by **[Spu7Nix](https://github.com/Spu7Nix)**. All original single-image transformation, Voronoi JFA rendering, and morph simulation technology comes from Spu7Nix's `obamify`.

![example](example.gif)

# Features

- **Video Mode (Main Mode):**
  - **Select any video** (`.mp4`, `.mov`, `.mkv`, `.webm`, `.avi`, `.gif`) — automatically detects `badapple.mp4` in the project/app folder by default.
  - **Select any input image** (defaults to Obama, with optional zoom/crop) — every output frame is made strictly by rearranging the exact pixels of your input image.
  - **Frame range selection:** render any slice of a video such as `45-165`, `3-88`, `1-120`, `50-`, or `all`.
  - **Bad Apple Mode (brightness only)** *(default)* — optimized for black & white videos like *Bad Apple!!*: matches pixels strictly by perceived brightness (Rec.601 luminance) instead of 3D RGB color while preserving all original colors of your input image. At `proximity importance = 0`, uses exact 1D optimal transport (~2 ms/frame!). Uncheck for full-color videos.
  - **Multi-worker parallel GPU + CPU pipeline:** solves multiple video frames concurrently across all CPU cores and pipelined GPU compute slots while overlapping FFmpeg decoding and H.264 encoding (compatible with Windows, Linux, and Intel macOS Metal).
  - **Hybrid GPU + CPU solver modes:**
    - `fast video (GPU + CPU, warm-start)` *(default)* — warm-starts dual prices across consecutive frames and stops at visually-exact precision for 5–15× faster video generation.
    - `exact optimal (GPU + CPU, eps=1)` — full exact optimal assignment solver per frame.
  - **Native video aspect ratio** *(default)* — solves on a rectangular pixel grid matching the video's native aspect ratio (e.g., 4:3, 16:9, 9:16) with no black bars or cropping, or switch to square `fit`, `fill`, or `stretch`.
  - **Built-in video player & MP4 download:** watch live frame-by-frame solving, play/scrub/loop the finished video in-app, and click **download mp4** (with trimmed original audio muxed in).
  - **Zero-setup FFmpeg:** uses `ffmpeg` from `PATH` if installed, or automatically downloads a standalone `ffmpeg` binary once into your local cache.
- **Image Mode (Secondary Mode):**
  - Access the `BadAppleify` single-image transformation mode (`🖼 image mode`, with GIF export and custom presets) anytime from the top bar.

# How to use

## Video Mode (Main Mode)
Use the left settings panel to configure your video, then click **generate video!**:

| Setting | Description |
| :--- | :--- |
| **video file** | Automatically loads `badapple.mp4` if present, or click `select video...` to pick any video file. |
| **input image** | The source image whose pixels are rearranged into each video frame (defaults to Obama, with optional crop/zoom). |
| **frame range** | 1-based inclusive frame range to render — e.g. `45-165`, `3-88`, `1-120`, or `all`. *(Tip: `badapple.mp4` starts with 41 solid-black intro frames, so animation starts at frame 42.)* |
| **solver mode** | `fast video (GPU + CPU, warm-start)` for fast visually-exact video rendering, or `exact optimal (GPU + CPU, eps=1)` for exact per-frame optimality. |
| **quality / grid resolution** | Presets from Low (`64`) to Ultra (`256`) plus custom slider (`32..=256`). Higher resolution captures finer details at longer per-frame solve times. |
| **mp4 max side** | Output MP4 resolution (`512px`, `768px`, `1024px`), upscaled cleanly with nearest-neighbor filtering to keep pixels sharp. |
| **framing** | `native video aspect ratio` (default), `fit (letterbox square)`, `fill (square center crop)`, or `stretch to square`. |
| **bad apple mode** | Matches pixels by perceived brightness (luminance) instead of RGB color for B&W videos while keeping your input image's full colors (instant exact 1D sort when `proximity importance = 0`). Uncheck for full-color videos. |
| **proximity importance** | `0` = purest brightness/color match per frame (instant in Bad Apple Mode!); higher values keep pixels closer to their starting positions. |
| **smooth frame-to-frame flow** | Off by default. When enabled, each frame rearranges from the previous frame's pixel layout (still an exact permutation of your original input image). |
| **include original audio** | Trims and muxes the source video's audio track into the exported `.mp4`. |

## Single-Image Mode (`🖼 image mode`)
Click **`🖼 image mode`** in the top bar to use `BadAppleify`'s single-image transformation mode, choose presets, or export GIFs (powered by the `optimal (GPU + CPU)` solver).

| Setting | Description |
| :--- | :--- |
| **resolution** | How many cells the images will be divided into (`64..=256`). Higher resolution captures more high-frequency details. |
| **proximity importance** | How much the algorithm changes the original image to make it look like the target image. Increase this for a more subtle transformation. |

# Installation

Download the latest build for **Windows**, **macOS (Apple Silicon & Intel)**, or **Linux** from [Releases](https://github.com/Angil-Monceaux/BadAppleify/releases).

- **Windows:** unzip and run `badappleify-windows.exe`.
- **macOS (Apple Silicon & Intel):** unzip `badappleify-macos.zip` (Apple Silicon) or `badappleify-macos-intel.zip` (Intel Mac). If macOS shows a damaged/unidentified developer warning, run this once in Terminal:
  ```bash
  xattr -cr /path/to/BadAppleify.app
  ```
- **Linux:** extract the tarball or run the AppImage.

### Building from source

1. Install [Rust](https://www.rust-lang.org/tools/install)
2. Run `cargo run --release` in the project folder (or `cargo build --release` to produce the optimized binary in `target/release/`)

#### Running the web version locally (single-image mode)
1. Install [Rust](https://www.rust-lang.org/tools/install)
2. Install the WebAssembly target: `rustup target add wasm32-unknown-unknown`
3. Install Trunk: `cargo install --locked trunk`
4. Run `trunk serve --release --open`

# Credits & License

- Original **obamify** by **[Spu7Nix](https://github.com/Spu7Nix)** ([github.com/Spu7Nix/obamify](https://github.com/Spu7Nix/obamify) · [obamify.com](https://obamify.com/)).
- Licensed under the [MIT License](LICENSE).

# How it works

Hybrid GPU compute (`wgpu` WGSL Top-K auction shader) + multi-core CPU (`rayon`) optimal assignment solving, Jump Flooding Voronoi rendering, and a bit of magic.
