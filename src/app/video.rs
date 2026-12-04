use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{
    Arc, Condvar, Mutex, OnceLock,
    atomic::{AtomicBool, Ordering},
    mpsc,
};
use std::time::{Duration, Instant};

use egui_wgpu::wgpu;
use image::{RgbImage, imageops};
use uuid::Uuid;

use crate::app::calculate::optimal_fast::{
    OptimalFastSession, SharedGpuEngine, VideoSolverMode, rgb_to_luma_u8,
};
use crate::app::calculate::util::CropScale;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoQuality {
    Low,
    Medium,
    High,
    VeryHigh,
    Ultra,
    Super384,
    Max512,
    Custom,
}

impl VideoQuality {
    pub fn label(self) -> &'static str {
        match self {
            VideoQuality::Low => "low (64 - fastest)",
            VideoQuality::Medium => "medium (96)",
            VideoQuality::High => "high (128)",
            VideoQuality::VeryHigh => "very high (192)",
            VideoQuality::Ultra => "ultra (256)",
            VideoQuality::Super384 => "super (384)",
            VideoQuality::Max512 => "max (512)",
            VideoQuality::Custom => "custom",
        }
    }

    pub fn sidelen(self) -> Option<u32> {
        match self {
            VideoQuality::Low => Some(64),
            VideoQuality::Medium => Some(96),
            VideoQuality::High => Some(128),
            VideoQuality::VeryHigh => Some(192),
            VideoQuality::Ultra => Some(256),
            VideoQuality::Super384 => Some(384),
            VideoQuality::Max512 => Some(512),
            VideoQuality::Custom => None,
        }
    }

    pub fn from_sidelen(sidelen: u32) -> Self {
        match sidelen {
            64 => VideoQuality::Low,
            96 => VideoQuality::Medium,
            128 => VideoQuality::High,
            192 => VideoQuality::VeryHigh,
            256 => VideoQuality::Ultra,
            384 => VideoQuality::Super384,
            512 => VideoQuality::Max512,
            _ => VideoQuality::Custom,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoFraming {
    NativeAspect,
    Fit,
    Crop,
    Stretch,
}

impl VideoFraming {
    pub fn label(self) -> &'static str {
        match self {
            VideoFraming::NativeAspect => "native video aspect ratio",
            VideoFraming::Fit => "fit (letterbox square)",
            VideoFraming::Crop => "fill (square center crop)",
            VideoFraming::Stretch => "stretch to square",
        }
    }

    pub fn grid_dims(self, sidelen: u32, video_w: u32, video_h: u32) -> (u32, u32) {
        let s = sidelen.clamp(32, 1024);
        match self {
            VideoFraming::NativeAspect if video_w > 0 && video_h > 0 => {
                scale_dims_to_max(video_w, video_h, s, 16)
            }
            _ => (s, s),
        }
    }

    pub fn output_dims(self, output_size: u32, grid_w: u32, grid_h: u32) -> (u32, u32) {
        let target = output_size.max(grid_w.max(grid_h));
        let (w, h) = match self {
            VideoFraming::NativeAspect => scale_dims_to_max(grid_w, grid_h, target, 16),
            _ => (target, target),
        };
        (ensure_even(w), ensure_even(h))
    }

    fn ffmpeg_filter(self, grid_w: u32, grid_h: u32) -> String {
        match self {
            VideoFraming::NativeAspect => {
                format!("scale={grid_w}:{grid_h}:flags=lanczos")
            }
            VideoFraming::Fit => format!(
                "scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:black",
                w = grid_w,
                h = grid_h
            ),
            VideoFraming::Crop => format!(
                "crop=min(iw\\,ih):min(iw\\,ih),scale={w}:{h}:flags=lanczos",
                w = grid_w,
                h = grid_h
            ),
            VideoFraming::Stretch => format!("scale={grid_w}:{grid_h}:flags=lanczos"),
        }
    }
}

fn ensure_even(v: u32) -> u32 {
    let v = v.max(2);
    if v % 2 == 0 { v } else { v + 1 }
}

fn scale_dims_to_max(src_w: u32, src_h: u32, max_side: u32, min_side: u32) -> (u32, u32) {
    if src_w == 0 || src_h == 0 {
        return (max_side, max_side);
    }
    if src_w >= src_h {
        let h = ((max_side as f64 * src_h as f64) / src_w as f64).round() as u32;
        let h = ensure_even(h.clamp(min_side, max_side));
        (ensure_even(max_side), h)
    } else {
        let w = ((max_side as f64 * src_w as f64) / src_h as f64).round() as u32;
        let w = ensure_even(w.clamp(min_side, max_side));
        (w, ensure_even(max_side))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameRange {
    All,
    Range { start: u32, end: u32 },
    From { start: u32 },
}

impl FrameRange {
    /// Resolves this user-specified range into `(start_1based, end_1based_inclusive)`.
    pub fn resolve(self, total_frames: Option<u32>) -> Result<(u32, Option<u32>), String> {
        match self {
            FrameRange::All => Ok((1, total_frames)),
            FrameRange::Range { start, end } => {
                if start == 0 {
                    return Err("start frame must be at least 1".to_owned());
                }
                if end < start {
                    return Err(format!(
                        "end frame ({end}) must be >= start frame ({start})"
                    ));
                }
                if let Some(total) = total_frames {
                    if total > 0 && start > total {
                        return Err(format!(
                            "start frame ({start}) exceeds video length (~{total} frames)"
                        ));
                    }
                    let clamped_end = if total > 0 { end.min(total) } else { end };
                    Ok((start, Some(clamped_end)))
                } else {
                    Ok((start, Some(end)))
                }
            }
            FrameRange::From { start } => {
                if start == 0 {
                    return Err("start frame must be at least 1".to_owned());
                }
                if let Some(total) = total_frames {
                    if total > 0 && start > total {
                        return Err(format!(
                            "start frame ({start}) exceeds video length (~{total} frames)"
                        ));
                    }
                }
                Ok((start, total_frames))
            }
        }
    }

    pub fn suffix(self) -> String {
        match self {
            FrameRange::All => "all".to_owned(),
            FrameRange::Range { start, end } => format!("{start}-{end}"),
            FrameRange::From { start } => format!("{start}-end"),
        }
    }
}

/// Parses a frame range string such as `"all"`, `"3-88"`, `"1-120"`, `"42"`, or `"50-"`.
pub fn parse_frame_range(input: &str) -> Result<FrameRange, String> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Err("enter a frame range (e.g. 3-88, 1-120, or all)".to_owned());
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower == "all" || lower == "*" {
        return Ok(FrameRange::All);
    }

    let normalized = lower.replace("..=", "-").replace("..", "-");
    if let Some((lhs, rhs)) = normalized.split_once('-') {
        let start_str = lhs.trim();
        let end_str = rhs.trim();
        let start: u32 = start_str
            .parse()
            .map_err(|_| format!("invalid start frame '{start_str}'"))?;
        if start == 0 {
            return Err("frame numbers start at 1".to_owned());
        }
        if end_str.is_empty() || end_str == "end" || end_str == "all" {
            return Ok(FrameRange::From { start });
        }
        let end: u32 = end_str
            .parse()
            .map_err(|_| format!("invalid end frame '{end_str}'"))?;
        if end < start {
            return Err(format!(
                "end frame ({end}) must be >= start frame ({start})"
            ));
        }
        return Ok(FrameRange::Range { start, end });
    }

    let single: u32 = normalized
        .parse()
        .map_err(|_| "use format 'start-end' (e.g. 3-88, 1-120) or 'all'".to_owned())?;
    if single == 0 {
        return Err("frame numbers start at 1".to_owned());
    }
    Ok(FrameRange::Range {
        start: single,
        end: single,
    })
}

#[derive(Clone, Debug)]
pub struct VideoInfo {
    pub width: u32,
    pub height: u32,
    pub fps: f32,
    pub duration_secs: f64,
    pub estimated_frames: u32,
    pub has_audio: bool,
}

#[derive(Clone)]
pub struct VideoJobConfig {
    pub video_path: PathBuf,
    pub source_image: RgbImage,
    pub source_crop: CropScale,
    pub sidelen: u32,
    pub output_size: u32,
    pub proximity_importance: i64,
    pub solver_mode: VideoSolverMode,
    pub chain_frames: bool,
    pub bad_apple_mode: bool,
    pub framing: VideoFraming,
    pub frame_range: FrameRange,
    pub include_audio: bool,
    pub desktop_friendly: Arc<AtomicBool>,
}

pub struct GeneratedVideo {
    pub mp4_path: PathBuf,
    pub fps: f32,
    pub source_start_frame: u32,
    pub preview_width: u32,
    pub preview_height: u32,
    pub frames: Vec<Vec<u8>>,
    pub output_width: u32,
    pub output_height: u32,
    pub suggested_filename: String,
    pub used_gpu: bool,
    pub total_elapsed_secs: f32,
}

pub enum VideoProgressMsg {
    Status(String),
    LiveMp4Path(PathBuf),
    Probed {
        path: PathBuf,
        info: Result<VideoInfo, String>,
    },
    FrameSolved {
        frame_index: u32,
        backlog_frames: u32,
        total_expected: Option<u32>,
        source_frame_number: u32,
        preview_width: u32,
        preview_height: u32,
        preview_rgb: Vec<u8>,
        using_gpu: bool,
        avg_ms_per_frame: f32,
    },
    BacklogUpdate {
        backlog_frames: u32,
        total_expected: Option<u32>,
        using_gpu: bool,
        avg_ms_per_frame: f32,
    },
    Done(GeneratedVideo),
    Cancelled,
    Error(String),
}

pub fn default_obama_image() -> RgbImage {
    image::load_from_memory(include_bytes!("calculate/target256.png"))
        .expect("embedded default target256.png")
        .to_rgb8()
}

/// Locates `badapple.mp4` in the working directory or near the executable.
pub fn find_default_video() -> Option<PathBuf> {
    let names = [
        "badapple.mp4",
        "bad_apple.mp4",
        "BadApple.mp4",
        "bad apple.mp4",
    ];
    let mut dirs: Vec<PathBuf> = Vec::new();

    if let Ok(cwd) = std::env::current_dir() {
        dirs.push(cwd.clone());
        dirs.push(cwd.join("BadAppleify"));
        dirs.push(cwd.join("badappleify"));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            dirs.push(exe_dir.to_path_buf());
            dirs.push(exe_dir.join("BadAppleify"));
            dirs.push(exe_dir.join("badappleify"));
            let mut ancestor = exe_dir.parent();
            for _ in 0..4 {
                if let Some(a) = ancestor {
                    dirs.push(a.to_path_buf());
                    ancestor = a.parent();
                } else {
                    break;
                }
            }
        }
    }

    for dir in dirs {
        for name in names {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn configure_cmd(cmd: &mut Command) {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let _ = cmd;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HwH264Encoder {
    Nvenc,
    VideoToolboxQ,
    VideoToolboxBitrate,
    Amf,
    Qsv,
    Libx264,
}

impl HwH264Encoder {
    fn tag(self) -> &'static str {
        match self {
            HwH264Encoder::Nvenc => " + NVENC",
            HwH264Encoder::VideoToolboxQ | HwH264Encoder::VideoToolboxBitrate => " + VideoToolbox",
            HwH264Encoder::Amf => " + AMF",
            HwH264Encoder::Qsv => " + QSV",
            HwH264Encoder::Libx264 => "",
        }
    }

    fn codec_args(self) -> &'static [&'static str] {
        match self {
            HwH264Encoder::Nvenc => &[
                "-c:v",
                "h264_nvenc",
                "-preset",
                "p4",
                "-rc",
                "vbr",
                "-cq",
                "18",
                "-b:v",
                "0",
            ],
            HwH264Encoder::VideoToolboxQ => {
                &["-c:v", "h264_videotoolbox", "-q:v", "65", "-allow_sw", "1"]
            }
            HwH264Encoder::VideoToolboxBitrate => {
                &["-c:v", "h264_videotoolbox", "-b:v", "12M", "-allow_sw", "1"]
            }
            HwH264Encoder::Amf => &[
                "-c:v", "h264_amf", "-quality", "balanced", "-rc", "cqp", "-qp_i", "18", "-qp_p",
                "18",
            ],
            HwH264Encoder::Qsv => &["-c:v", "h264_qsv", "-global_quality", "18"],
            HwH264Encoder::Libx264 => &["-c:v", "libx264", "-preset", "veryfast", "-crf", "18"],
        }
    }
}

fn probe_h264_encoder(ffmpeg: &Path, encoder: HwH264Encoder) -> bool {
    let mut cmd = Command::new(ffmpeg);
    configure_cmd(&mut cmd);
    cmd.args([
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=black:s=64x64:d=0.04",
        "-frames:v",
        "1",
    ])
    .args(encoder.codec_args())
    .args(["-pix_fmt", "yuv420p", "-f", "null", "-"])
    .stdin(Stdio::null())
    .stdout(Stdio::null())
    .stderr(Stdio::null());
    cmd.status().is_ok_and(|s| s.success())
}

/// Probes once for the best working hardware H.264 encoder on this OS/GPU
/// (VideoToolbox on macOS, NVENC/AMF/QSV on Windows, NVENC on Linux), with libx264 fallback.
fn detect_hw_h264_encoder(ffmpeg: &Path) -> HwH264Encoder {
    static HW_ENC: OnceLock<HwH264Encoder> = OnceLock::new();
    *HW_ENC.get_or_init(|| {
        let candidates: &[HwH264Encoder] = if cfg!(target_os = "macos") {
            &[
                HwH264Encoder::VideoToolboxQ,
                HwH264Encoder::VideoToolboxBitrate,
            ]
        } else if cfg!(target_os = "windows") {
            &[HwH264Encoder::Nvenc, HwH264Encoder::Amf, HwH264Encoder::Qsv]
        } else {
            &[HwH264Encoder::Nvenc]
        };
        for &enc in candidates {
            if probe_h264_encoder(ffmpeg, enc) {
                return enc;
            }
        }
        HwH264Encoder::Libx264
    })
}

fn ffmpeg_exe_name() -> &'static str {
    if cfg!(target_os = "windows") {
        "ffmpeg.exe"
    } else {
        "ffmpeg"
    }
}

fn ffmpeg_cache_dir() -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            return PathBuf::from(local).join("BadAppleify").join("ffmpeg");
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home)
                .join(".cache")
                .join("badappleify")
                .join("ffmpeg");
        }
    }
    std::env::temp_dir().join("badappleify_ffmpeg")
}

fn is_working_ffmpeg(path: &Path) -> bool {
    let mut cmd = Command::new(path);
    configure_cmd(&mut cmd);
    cmd.arg("-version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

pub fn find_installed_ffmpeg() -> Option<PathBuf> {
    let exe_name = ffmpeg_exe_name();

    let cached = ffmpeg_cache_dir().join(exe_name);
    if cached.is_file() && is_working_ffmpeg(&cached) {
        return Some(cached);
    }

    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let local = dir.join(exe_name);
            if local.is_file() && is_working_ffmpeg(&local) {
                return Some(local);
            }
        }
    }

    let path_bin = PathBuf::from(exe_name);
    if is_working_ffmpeg(&path_bin) {
        return Some(path_bin);
    }

    // Finder-launched macOS .app bundles do not inherit Homebrew/MacPorts PATH.
    #[cfg(target_os = "macos")]
    for candidate in [
        "/opt/homebrew/bin/ffmpeg",
        "/usr/local/bin/ffmpeg",
        "/opt/local/bin/ffmpeg",
    ] {
        let p = Path::new(candidate);
        if p.is_file() && is_working_ffmpeg(p) {
            return Some(p.to_path_buf());
        }
    }

    None
}

fn find_file_recursive(dir: &Path, filename: &str) -> Option<PathBuf> {
    let entries = fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if let Some(found) = find_file_recursive(&path, filename) {
                return Some(found);
            }
        } else if path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.eq_ignore_ascii_case(filename))
        {
            return Some(path);
        }
    }
    None
}

#[derive(Clone, Copy)]
enum FfmpegDownloadKind {
    Archive(&'static str),
    RawBinary,
}

fn try_download_ffmpeg_source(
    cache_dir: &Path,
    url: &str,
    kind: FfmpegDownloadKind,
) -> Result<PathBuf, String> {
    let tmp_dir = cache_dir.join(format!("dl_{}", Uuid::new_v4()));
    fs::create_dir_all(&tmp_dir).map_err(|e| format!("failed to create temp dir: {e}"))?;

    let exe_name = ffmpeg_exe_name();
    let download_path = match kind {
        FfmpegDownloadKind::Archive(archive_name) => tmp_dir.join(archive_name),
        FfmpegDownloadKind::RawBinary => tmp_dir.join(exe_name),
    };

    let curl_bin = if cfg!(target_os = "windows") {
        "curl.exe"
    } else {
        "curl"
    };
    let mut dl_cmd = Command::new(curl_bin);
    configure_cmd(&mut dl_cmd);
    let dl_out = dl_cmd
        .args(["-fsSL", "--retry", "3", "--connect-timeout", "20", "-o"])
        .arg(&download_path)
        .arg(url)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| {
            let _ = fs::remove_dir_all(&tmp_dir);
            format!("failed to run {curl_bin} to download ffmpeg: {e}")
        })?;

    if !dl_out.status.success() {
        let _ = fs::remove_dir_all(&tmp_dir);
        let stderr = String::from_utf8_lossy(&dl_out.stderr);
        return Err(format!(
            "failed to download ffmpeg (install ffmpeg on PATH or check internet): {}",
            stderr.trim()
        ));
    }

    let found = match kind {
        FfmpegDownloadKind::RawBinary => download_path,
        FfmpegDownloadKind::Archive(_) => {
            let extract_dir = tmp_dir.join("extracted");
            fs::create_dir_all(&extract_dir).map_err(|e| {
                let _ = fs::remove_dir_all(&tmp_dir);
                format!("failed to create extract dir: {e}")
            })?;

            let tar_bin = if cfg!(target_os = "windows") {
                "tar.exe"
            } else {
                "tar"
            };
            let mut extract_cmd = Command::new(tar_bin);
            configure_cmd(&mut extract_cmd);
            let extract_out = extract_cmd
                .arg("-xf")
                .arg(&download_path)
                .arg("-C")
                .arg(&extract_dir)
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .output()
                .map_err(|e| {
                    let _ = fs::remove_dir_all(&tmp_dir);
                    format!("failed to run {tar_bin} to unpack ffmpeg: {e}")
                })?;

            if !extract_out.status.success() {
                let _ = fs::remove_dir_all(&tmp_dir);
                let stderr = String::from_utf8_lossy(&extract_out.stderr);
                return Err(format!(
                    "failed to unpack ffmpeg archive: {}",
                    stderr.trim()
                ));
            }

            find_file_recursive(&extract_dir, exe_name).ok_or_else(|| {
                let _ = fs::remove_dir_all(&tmp_dir);
                format!("downloaded archive did not contain {exe_name}")
            })?
        }
    };

    let final_path = cache_dir.join(exe_name);
    fs::copy(&found, &final_path).map_err(|e| {
        let _ = fs::remove_dir_all(&tmp_dir);
        format!("failed to install ffmpeg to {}: {e}", final_path.display())
    })?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = fs::metadata(&final_path) {
            let mut perms = meta.permissions();
            perms.set_mode(0o755);
            let _ = fs::set_permissions(&final_path, perms);
        }
    }

    let _ = fs::remove_dir_all(&tmp_dir);

    if is_working_ffmpeg(&final_path) {
        Ok(final_path)
    } else {
        let _ = fs::remove_file(&final_path);
        Err("downloaded ffmpeg binary failed to execute".to_owned())
    }
}

fn download_ffmpeg() -> Result<PathBuf, String> {
    let cache_dir = ffmpeg_cache_dir();
    fs::create_dir_all(&cache_dir)
        .map_err(|e| format!("failed to create ffmpeg cache dir: {e}"))?;

    let sources: &[(&str, FfmpegDownloadKind)] = if cfg!(target_os = "windows") {
        &[(
            "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip",
            FfmpegDownloadKind::Archive("ffmpeg.zip"),
        )]
    } else if cfg!(target_os = "macos") && cfg!(target_arch = "aarch64") {
        &[
            (
                "https://github.com/eugeneware/ffmpeg-static/releases/latest/download/ffmpeg-darwin-arm64",
                FfmpegDownloadKind::RawBinary,
            ),
            (
                "https://ffmpeg.martin-riedl.de/redirect/latest/macos/arm64/snapshot/ffmpeg.zip",
                FfmpegDownloadKind::Archive("ffmpeg.zip"),
            ),
        ]
    } else if cfg!(target_os = "macos") {
        &[
            (
                "https://github.com/eugeneware/ffmpeg-static/releases/latest/download/ffmpeg-darwin-x64",
                FfmpegDownloadKind::RawBinary,
            ),
            (
                "https://ffmpeg.martin-riedl.de/redirect/latest/macos/amd64/release/ffmpeg.zip",
                FfmpegDownloadKind::Archive("ffmpeg.zip"),
            ),
        ]
    } else if cfg!(target_arch = "aarch64") {
        &[(
            "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linuxarm64-gpl.tar.xz",
            FfmpegDownloadKind::Archive("ffmpeg.tar.xz"),
        )]
    } else {
        &[(
            "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linux64-gpl.tar.xz",
            FfmpegDownloadKind::Archive("ffmpeg.tar.xz"),
        )]
    };

    let mut last_err = String::from("no ffmpeg download sources configured");
    for &(url, kind) in sources {
        match try_download_ffmpeg_source(&cache_dir, url, kind) {
            Ok(path) => return Ok(path),
            Err(err) => last_err = err,
        }
    }
    Err(last_err)
}

pub fn ensure_ffmpeg(status_cb: &mut impl FnMut(&str)) -> Result<PathBuf, String> {
    if let Some(path) = find_installed_ffmpeg() {
        return Ok(path);
    }
    status_cb("downloading ffmpeg (one-time setup)...");
    download_ffmpeg()
}

fn parse_duration_secs(stderr: &str) -> Option<f64> {
    let idx = stderr.find("Duration:")?;
    let rest = stderr[idx + "Duration:".len()..].trim_start();
    let token = rest.split([',', ' ', '\r', '\n']).next()?;
    let mut parts = token.split(':');
    let hours: f64 = parts.next()?.parse().ok()?;
    let mins: f64 = parts.next()?.parse().ok()?;
    let secs: f64 = parts.next()?.parse().ok()?;
    Some(hours * 3600.0 + mins * 60.0 + secs)
}

fn parse_dimensions(video_line: &str) -> Option<(u32, u32)> {
    for raw_token in video_line.split([',', ' ', '\t']) {
        let token = raw_token.trim();
        if let Some((w_str, h_str)) = token.split_once('x') {
            if !w_str.is_empty()
                && !h_str.is_empty()
                && w_str.chars().all(|c| c.is_ascii_digit())
                && h_str.chars().all(|c| c.is_ascii_digit())
            {
                if let (Ok(w), Ok(h)) = (w_str.parse::<u32>(), h_str.parse::<u32>()) {
                    if w >= 16 && h >= 16 {
                        return Some((w, h));
                    }
                }
            }
        }
    }
    None
}

fn parse_fps_from_line(video_line: &str) -> Option<f32> {
    for tag in [" fps", " tbr"] {
        if let Some(pos) = video_line.find(tag) {
            let before = video_line[..pos].trim_end();
            if let Some(num_str) = before.rsplit([',', ' ']).next() {
                if let Ok(v) = num_str.parse::<f32>() {
                    if v > 0.1 && v < 1000.0 {
                        return Some(v);
                    }
                }
            }
        }
    }
    None
}

pub fn parse_ffmpeg_probe_stderr(stderr: &str) -> Result<VideoInfo, String> {
    let duration_secs = parse_duration_secs(stderr).unwrap_or(0.0);
    let mut width = 0u32;
    let mut height = 0u32;
    let mut fps = 30.0f32;
    let mut found_video = false;
    let mut has_audio = false;

    for line in stderr.lines() {
        if line.contains("Stream #") && line.contains("Video:") && !found_video {
            found_video = true;
            if let Some((w, h)) = parse_dimensions(line) {
                width = w;
                height = h;
            }
            if let Some(parsed_fps) = parse_fps_from_line(line) {
                fps = parsed_fps;
            }
        } else if line.contains("Stream #") && line.contains("Audio:") {
            has_audio = true;
        }
    }

    if !found_video {
        return Err("no video stream found in file".to_owned());
    }

    let estimated_frames = if duration_secs > 0.0 {
        (duration_secs * fps as f64).round().max(1.0) as u32
    } else {
        0
    };

    Ok(VideoInfo {
        width,
        height,
        fps,
        duration_secs,
        estimated_frames,
        has_audio,
    })
}

pub fn probe_video(ffmpeg_path: &Path, video_path: &Path) -> Result<VideoInfo, String> {
    let mut cmd = Command::new(ffmpeg_path);
    configure_cmd(&mut cmd);
    let output = cmd
        .args(["-hide_banner", "-i"])
        .arg(video_path)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| format!("failed to run ffmpeg: {e}"))?;

    let stderr = String::from_utf8_lossy(&output.stderr);
    parse_ffmpeg_probe_stderr(&stderr)
}

pub fn spawn_probe_video(video_path: PathBuf, tx: mpsc::Sender<VideoProgressMsg>) {
    std::thread::spawn(move || {
        let info = (|| -> Result<VideoInfo, String> {
            let ffmpeg = find_installed_ffmpeg().ok_or_else(|| {
                "ffmpeg will download automatically when you click generate".to_owned()
            })?;
            probe_video(&ffmpeg, &video_path)
        })();
        let _ = tx.send(VideoProgressMsg::Probed {
            path: video_path,
            info,
        });
    });
}

fn spawn_stderr_drain(
    stderr: Option<std::process::ChildStderr>,
) -> std::thread::JoinHandle<String> {
    std::thread::spawn(move || {
        let Some(mut pipe) = stderr else {
            return String::new();
        };
        let mut collected = Vec::new();
        let mut chunk = [0u8; 4096];
        const MAX_CAPTURE: usize = 64 * 1024;
        while let Ok(n) = pipe.read(&mut chunk) {
            if n == 0 {
                break;
            }
            if collected.len() < MAX_CAPTURE {
                let take = (MAX_CAPTURE - collected.len()).min(n);
                collected.extend_from_slice(&chunk[..take]);
            }
        }
        String::from_utf8_lossy(&collected).into_owned()
    })
}

fn read_exact_or_eof<R: Read>(reader: &mut R, buf: &mut [u8]) -> std::io::Result<bool> {
    let mut offset = 0usize;
    while offset < buf.len() {
        let n = reader.read(&mut buf[offset..])?;
        if n == 0 {
            return Ok(false);
        }
        offset += n;
    }
    Ok(true)
}

fn make_preview_frame(
    rgb: &[u8],
    src_w: u32,
    src_h: u32,
    preview_w: u32,
    preview_h: u32,
) -> Vec<u8> {
    if src_w == preview_w && src_h == preview_h {
        return rgb.to_vec();
    }
    let img = RgbImage::from_raw(src_w, src_h, rgb.to_vec()).expect("valid rgb frame");
    imageops::resize(&img, preview_w, preview_h, imageops::FilterType::Nearest).into_raw()
}

pub fn spawn_video_generation(
    config: VideoJobConfig,
    tx: mpsc::Sender<VideoProgressMsg>,
    cancel: Arc<AtomicBool>,
    gpu_ctx: Option<(wgpu::Device, wgpu::Queue)>,
) {
    std::thread::spawn(move || {
        if let Err(err) = run_video_generation(config, &tx, &cancel, gpu_ctx) {
            if cancel.load(Ordering::Relaxed) {
                let _ = tx.send(VideoProgressMsg::Cancelled);
            } else {
                let _ = tx.send(VideoProgressMsg::Error(err));
            }
        }
    });
}

fn run_video_generation(
    config: VideoJobConfig,
    tx: &mpsc::Sender<VideoProgressMsg>,
    cancel: &Arc<AtomicBool>,
    gpu_ctx: Option<(wgpu::Device, wgpu::Queue)>,
) -> Result<(), String> {
    let started = Instant::now();
    if !config.video_path.is_file() {
        return Err(format!(
            "video file not found: {}",
            config.video_path.display()
        ));
    }

    let ffmpeg = ensure_ffmpeg(&mut |msg| {
        let _ = tx.send(VideoProgressMsg::Status(msg.to_owned()));
    })?;

    if cancel.load(Ordering::Relaxed) {
        let _ = tx.send(VideoProgressMsg::Cancelled);
        return Ok(());
    }

    let _ = tx.send(VideoProgressMsg::Status("probing video...".to_owned()));
    let info = probe_video(&ffmpeg, &config.video_path)?;
    let _ = tx.send(VideoProgressMsg::Probed {
        path: config.video_path.clone(),
        info: Ok(info.clone()),
    });

    let total_hint = (info.estimated_frames > 0).then_some(info.estimated_frames);
    let (start_1based, end_1based) = config.frame_range.resolve(total_hint)?;
    let expected_count = end_1based.map(|e| e.saturating_sub(start_1based) + 1);

    let (grid_w, grid_h) = config
        .framing
        .grid_dims(config.sidelen, info.width, info.height);
    let n_pixels = (grid_w * grid_h) as usize;
    let frame_bytes = n_pixels * 3;
    let (output_w, output_h) = config
        .framing
        .output_dims(config.output_size, grid_w, grid_h);

    // Prepare source pixels from user's input image
    let cropped_source = config
        .source_crop
        .apply_rect(&config.source_image, grid_w, grid_h);
    let mut current_source_pixels: Vec<(u8, u8, u8)> = cropped_source
        .pixels()
        .map(|p| (p[0], p[1], p[2]))
        .collect();
    let weights = vec![255i64; n_pixels];
    let avg_side = ((grid_w * grid_h) as f32).sqrt();
    let scaled_prox = if config.proximity_importance <= 0 {
        0
    } else {
        ((config.proximity_importance as f32 / (avg_side / 128.0)).round() as i64).max(1)
    };

    // Build decoder filter chain
    let framing_vf = config.framing.ffmpeg_filter(grid_w, grid_h);
    let vf = match (start_1based, end_1based) {
        (1, None) => framing_vf,
        (s, None) => format!(
            "trim=start_frame={},setpts=PTS-STARTPTS,{}",
            s - 1,
            framing_vf
        ),
        (s, Some(e)) => format!(
            "trim=start_frame={}:end_frame={},setpts=PTS-STARTPTS,{}",
            s - 1,
            e,
            framing_vf
        ),
    };

    let mut dec_cmd = Command::new(&ffmpeg);
    configure_cmd(&mut dec_cmd);
    dec_cmd
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(&config.video_path)
        .args(["-map", "0:v:0", "-vf", &vf]);
    if let Some(count) = expected_count {
        dec_cmd.args(["-frames:v", &count.to_string()]);
    }
    dec_cmd
        .args(["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut decoder = dec_cmd
        .spawn()
        .map_err(|e| format!("failed to start video decoder: {e}"))?;
    let dec_stderr_handle = spawn_stderr_drain(decoder.stderr.take());
    let dec_stdout = decoder
        .stdout
        .take()
        .ok_or_else(|| "failed to capture decoder stdout".to_owned())?;
    let mut dec_reader = BufReader::with_capacity(frame_bytes * 2, dec_stdout);

    // Prepare output MP4 temp path
    let out_dir = std::env::temp_dir().join("badappleify_videos");
    fs::create_dir_all(&out_dir).map_err(|e| format!("failed to create output dir: {e}"))?;
    let mp4_path = out_dir.join(format!("badappleify_video_{}.mp4", Uuid::new_v4()));

    let fps_str = format!("{:.4}", info.fps.max(1.0));
    let size_str = format!("{grid_w}x{grid_h}");
    let out_scale = format!("scale={output_w}:{output_h}:flags=neighbor");
    let use_audio = config.include_audio && info.has_audio;

    let mut enc_cmd = Command::new(&ffmpeg);
    configure_cmd(&mut enc_cmd);
    enc_cmd.args([
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        &size_str,
        "-framerate",
        &fps_str,
        "-i",
        "pipe:0",
    ]);

    if use_audio {
        let start_secs = (start_1based.saturating_sub(1) as f64) / (info.fps.max(1.0) as f64);
        enc_cmd
            .args(["-ss", &format!("{start_secs:.6}"), "-i"])
            .arg(&config.video_path)
            .args(["-map", "0:v:0", "-map", "1:a:0?"]);
    } else {
        enc_cmd.args(["-map", "0:v:0"]);
    }

    let hw_enc = detect_hw_h264_encoder(&ffmpeg);
    enc_cmd
        .args(["-vf", &out_scale])
        .args(hw_enc.codec_args())
        .args(["-g", "60", "-pix_fmt", "yuv420p"]);

    if use_audio {
        enc_cmd.args(["-c:a", "aac", "-b:a", "192k", "-shortest"]);
    }

    // Fragmented MP4 (+frag_keyframe+empty_moov+default_base_moof) has zero speed cost and
    // flushes playable fragments every 60 frames (~2s), allowing live mid-render preview!
    enc_cmd
        .args(["-movflags", "+frag_keyframe+empty_moov+default_base_moof"])
        .arg(&mp4_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

    let mut encoder = enc_cmd
        .spawn()
        .map_err(|e| format!("failed to start MP4 encoder: {e}"))?;
    let _ = tx.send(VideoProgressMsg::LiveMp4Path(mp4_path.clone()));
    let enc_stderr_handle = spawn_stderr_drain(encoder.stderr.take());
    let enc_stdin = encoder
        .stdin
        .take()
        .ok_or_else(|| "failed to capture encoder stdin".to_owned())?;
    let mut enc_writer = BufWriter::with_capacity(frame_bytes * 2, enc_stdin);

    // Cap in-app scrubber preview resolution on long videos so 8 GB laptops stay memory-safe
    // (the exported MP4 always encodes at full crisp grid resolution scaled to `output_size`).
    let preview_cap = match expected_count.unwrap_or(1000) {
        0..=600 => 384,
        601..=2000 => 256,
        _ => 192,
    };
    let (preview_w, preview_h) = if grid_w.max(grid_h) > preview_cap {
        scale_dims_to_max(grid_w, grid_h, preview_cap, 16)
    } else {
        (grid_w, grid_h)
    };

    let mut playback_frames: Vec<Vec<u8>> =
        Vec::with_capacity(expected_count.unwrap_or(120).min(2048) as usize);

    let solve_start = Instant::now();
    let mut frame_idx: u32 = 0;

    let needs_gpu_solver = !(config.bad_apple_mode && scaled_prox <= 0);
    let shared_gpu_src: Vec<(u8, u8, u8)> = if config.bad_apple_mode {
        current_source_pixels
            .iter()
            .map(|&(r, g, b)| {
                let l = rgb_to_luma_u8(r, g, b);
                (l, l, l)
            })
            .collect()
    } else {
        current_source_pixels.clone()
    };

    let shared_gpu = if needs_gpu_solver {
        SharedGpuEngine::try_new_with_pacing(
            grid_w,
            grid_h,
            if config.chain_frames {
                None
            } else {
                Some(&shared_gpu_src)
            },
            gpu_ctx,
            Arc::clone(&config.desktop_friendly),
        )
    } else {
        None
    };
    let used_gpu = shared_gpu.is_some();

    let cpu_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let worker_count = if config.chain_frames {
        1
    } else if !needs_gpu_solver {
        cpu_threads.clamp(2, 8)
    } else if let Some(gpu) = &shared_gpu {
        gpu.recommended_worker_count_for(config.solver_mode)
    } else {
        (cpu_threads / 2).clamp(2, 6)
    }
    .min(expected_count.unwrap_or(u32::MAX).max(1) as usize)
    .max(1);

    let has_ultra_swap = shared_gpu.as_ref().is_some_and(|g| g.has_ultra_fast_swap());
    let enc_tag = hw_enc.tag();
    let solver_tag = match config.solver_mode {
        VideoSolverMode::UltraFastGpu if has_ultra_swap => "ultra-fast 100% GPU (~99% look)",
        VideoSolverMode::CoarseToFine => "coarse-to-fine pyramid",
        _ => config.solver_mode.label(),
    };
    let mode_tag = if config.bad_apple_mode {
        if scaled_prox <= 0 {
            format!("bad apple mode — exact 1D brightness sort{enc_tag}")
        } else {
            format!("bad apple mode — {solver_tag}{enc_tag}")
        }
    } else {
        format!("{solver_tag}{enc_tag}")
    };
    let _ = tx.send(VideoProgressMsg::Status(format!(
        "solving {grid_w}x{grid_h} frames ({mode_tag}, {worker_count}x workers)...",
    )));

    // Dedicated background MP4 encoder writer thread so H.264 encoding overlaps with solving
    let internal_stop = Arc::new(AtomicBool::new(false));
    let (enc_tx, enc_rx) = mpsc::sync_channel::<Vec<u8>>(32);
    let enc_stop = Arc::clone(&internal_stop);
    let enc_cancel = Arc::clone(cancel);
    let enc_thread = std::thread::spawn(move || -> Result<(), String> {
        while let Ok(rgb) = enc_rx.recv() {
            if enc_cancel.load(Ordering::Relaxed) || enc_stop.load(Ordering::Relaxed) {
                break;
            }
            if let Err(e) = enc_writer.write_all(&rgb) {
                enc_stop.store(true, Ordering::Relaxed);
                return Err(format!("error writing frame to MP4 encoder: {e}"));
            }
        }
        if !enc_cancel.load(Ordering::Relaxed) && !enc_stop.load(Ordering::Relaxed) {
            enc_writer
                .flush()
                .map_err(|e| format!("failed to flush encoder: {e}"))?;
        }
        drop(enc_writer);
        Ok(())
    });

    if worker_count == 1 {
        // Sequential frame-chained or single-frame path (still overlaps H.264 encoding!)
        let mut session = OptimalFastSession::from_shared_gpu(grid_w, grid_h, shared_gpu.clone());
        let mut raw_target_buf = vec![0u8; frame_bytes];
        let mut target_pixels = vec![(0u8, 0u8, 0u8); n_pixels];

        while read_exact_or_eof(&mut dec_reader, &mut raw_target_buf)
            .map_err(|e| format!("error reading decoded video frame: {e}"))?
        {
            if cancel.load(Ordering::Relaxed) || internal_stop.load(Ordering::Relaxed) {
                break;
            }

            for (dst, chunk) in target_pixels.iter_mut().zip(raw_target_buf.chunks_exact(3)) {
                *dst = (chunk[0], chunk[1], chunk[2]);
            }

            let Some(assignments) = session.solve_frame(
                &current_source_pixels,
                &target_pixels,
                &weights,
                scaled_prox,
                config.solver_mode,
                config.chain_frames,
                config.bad_apple_mode,
                cancel,
            ) else {
                break;
            };

            let mut solved_rgb = vec![0u8; frame_bytes];
            let mut next_source_pixels = if config.chain_frames {
                Vec::with_capacity(n_pixels)
            } else {
                Vec::new()
            };

            for (target_idx, &source_idx) in assignments.iter().enumerate() {
                let (r, g, b) = current_source_pixels[source_idx];
                let base = target_idx * 3;
                solved_rgb[base] = r;
                solved_rgb[base + 1] = g;
                solved_rgb[base + 2] = b;
                if config.chain_frames {
                    next_source_pixels.push((r, g, b));
                }
            }

            if config.chain_frames {
                current_source_pixels = next_source_pixels;
            }

            let preview_rgb = make_preview_frame(&solved_rgb, grid_w, grid_h, preview_w, preview_h);
            if enc_tx.send(solved_rgb).is_err() {
                internal_stop.store(true, Ordering::Relaxed);
                break;
            }
            playback_frames.push(preview_rgb.clone());

            frame_idx += 1;
            let avg_ms = solve_start.elapsed().as_secs_f32() * 1000.0 / frame_idx as f32;
            let _ = tx.send(VideoProgressMsg::FrameSolved {
                frame_index: frame_idx,
                backlog_frames: 0,
                total_expected: expected_count,
                source_frame_number: start_1based + frame_idx - 1,
                preview_width: preview_w,
                preview_height: preview_h,
                preview_rgb,
                using_gpu: session.is_using_gpu() && needs_gpu_solver,
                avg_ms_per_frame: avg_ms,
            });
        }

        drop(enc_tx);
        let enc_thread_res = enc_thread
            .join()
            .unwrap_or_else(|_| Err("encoder thread panicked".to_owned()));

        if cancel.load(Ordering::Relaxed) {
            let _ = decoder.kill();
            let _ = encoder.kill();
            let _ = decoder.wait();
            let _ = encoder.wait();
            let _ = fs::remove_file(&mp4_path);
            let _ = tx.send(VideoProgressMsg::Cancelled);
            return Ok(());
        }
        enc_thread_res?;
    } else {
        // Multi-worker parallel frame solver + shared multi-slot pipelined GPU engine + bounded RAM window
        struct WorkChunk {
            start_seq: u32,
            frames: Vec<Vec<(u8, u8, u8)>>,
        }
        struct WorkQueue {
            chunks: VecDeque<WorkChunk>,
            closed: bool,
        }
        struct SolvedFrame {
            seq: u32,
            solved_rgb: Vec<u8>,
            preview_rgb: Vec<u8>,
            using_gpu: bool,
        }

        let chunk_size: usize = if needs_gpu_solver {
            match config.solver_mode {
                VideoSolverMode::UltraFastGpu => {
                    if let Some(total) = expected_count {
                        ((total as usize) / worker_count).clamp(1, 16)
                    } else {
                        16
                    }
                }
                VideoSolverMode::FastVideo | VideoSolverMode::CoarseToFine => {
                    if let Some(total) = expected_count {
                        ((total as usize) / worker_count).clamp(1, 12)
                    } else {
                        12
                    }
                }
                VideoSolverMode::ExactOptimal => 2,
            }
        } else {
            2
        };
        // No emitted-window backpressure cap on 32 GB RAM: workers never pause waiting on a slow frame!
        let max_queued_chunks: usize = worker_count * 2 + 4;

        let work_queue = Arc::new((
            Mutex::new(WorkQueue {
                chunks: VecDeque::new(),
                closed: false,
            }),
            Condvar::new(),
        ));
        let (result_tx, result_rx) = mpsc::channel::<SolvedFrame>();

        // Background Decoder Thread: streams decoded video frames into contiguous chunks
        let dec_queue = Arc::clone(&work_queue);
        let dec_cancel = Arc::clone(cancel);
        let dec_stop = Arc::clone(&internal_stop);
        let dec_thread = std::thread::spawn(move || -> Result<(), String> {
            let mut raw_target_buf = vec![0u8; frame_bytes];
            let mut seq: u32 = 0;
            let mut cur_chunk_start: u32 = 0;
            let mut cur_chunk: Vec<Vec<(u8, u8, u8)>> = Vec::with_capacity(chunk_size);

            loop {
                if dec_cancel.load(Ordering::Relaxed) || dec_stop.load(Ordering::Relaxed) {
                    break;
                }

                let got_frame = match read_exact_or_eof(&mut dec_reader, &mut raw_target_buf) {
                    Ok(v) => v,
                    Err(e) => {
                        dec_stop.store(true, Ordering::Relaxed);
                        let (ql, qc) = &*dec_queue;
                        ql.lock().unwrap().closed = true;
                        qc.notify_all();
                        return Err(format!("error reading decoded video frame: {e}"));
                    }
                };
                if !got_frame {
                    break;
                }

                let mut target_pixels = Vec::with_capacity(n_pixels);
                for chunk in raw_target_buf.chunks_exact(3) {
                    target_pixels.push((chunk[0], chunk[1], chunk[2]));
                }
                if cur_chunk.is_empty() {
                    cur_chunk_start = seq;
                }
                cur_chunk.push(target_pixels);
                seq += 1;

                if cur_chunk.len() >= chunk_size {
                    let batch = std::mem::replace(&mut cur_chunk, Vec::with_capacity(chunk_size));
                    let (ql, qc) = &*dec_queue;
                    let mut q = ql.lock().unwrap();
                    while q.chunks.len() >= max_queued_chunks
                        && !dec_cancel.load(Ordering::Relaxed)
                        && !dec_stop.load(Ordering::Relaxed)
                    {
                        let (g, _) = qc.wait_timeout(q, Duration::from_millis(25)).unwrap();
                        q = g;
                    }
                    if dec_cancel.load(Ordering::Relaxed) || dec_stop.load(Ordering::Relaxed) {
                        break;
                    }
                    q.chunks.push_back(WorkChunk {
                        start_seq: cur_chunk_start,
                        frames: batch,
                    });
                    qc.notify_one();
                }
            }

            if !cur_chunk.is_empty()
                && !dec_cancel.load(Ordering::Relaxed)
                && !dec_stop.load(Ordering::Relaxed)
            {
                let (ql, qc) = &*dec_queue;
                let mut q = ql.lock().unwrap();
                q.chunks.push_back(WorkChunk {
                    start_seq: cur_chunk_start,
                    frames: cur_chunk,
                });
                qc.notify_one();
            }

            let (ql, qc) = &*dec_queue;
            ql.lock().unwrap().closed = true;
            qc.notify_all();
            Ok(())
        });

        // Spawn W parallel solver workers, each owning an independent GPU slot + warm-start state
        let source_arc = Arc::new(current_source_pixels);
        let weights_arc = Arc::new(weights);
        let mut worker_handles = Vec::with_capacity(worker_count);
        for _ in 0..worker_count {
            let w_queue = Arc::clone(&work_queue);
            let w_result_tx = result_tx.clone();
            let w_source = Arc::clone(&source_arc);
            let w_weights = Arc::clone(&weights_arc);
            let w_shared_gpu = shared_gpu.clone();
            let w_cancel = Arc::clone(cancel);
            let w_stop = Arc::clone(&internal_stop);
            let solver_mode = config.solver_mode;
            let bad_apple_mode = config.bad_apple_mode;

            worker_handles.push(std::thread::spawn(move || {
                let mut session = OptimalFastSession::from_shared_gpu(grid_w, grid_h, w_shared_gpu);
                let mut last_seq_plus_one: Option<u32> = None;

                loop {
                    let chunk = {
                        let (ql, qc) = &*w_queue;
                        let mut q = ql.lock().unwrap();
                        loop {
                            if w_cancel.load(Ordering::Relaxed) || w_stop.load(Ordering::Relaxed) {
                                return;
                            }
                            if let Some(c) = q.chunks.pop_front() {
                                qc.notify_all();
                                break Some(c);
                            }
                            if q.closed {
                                break None;
                            }
                            let (g, _) = qc.wait_timeout(q, Duration::from_millis(25)).unwrap();
                            q = g;
                        }
                    };

                    let Some(chunk) = chunk else {
                        break;
                    };

                    if last_seq_plus_one != Some(chunk.start_seq) {
                        session.reset_warm_state();
                    }

                    for (offset, target_pixels) in chunk.frames.into_iter().enumerate() {
                        if w_cancel.load(Ordering::Relaxed) || w_stop.load(Ordering::Relaxed) {
                            return;
                        }
                        let Some(assignments) = session.solve_frame(
                            &w_source,
                            &target_pixels,
                            &w_weights,
                            scaled_prox,
                            solver_mode,
                            false,
                            bad_apple_mode,
                            &w_cancel,
                        ) else {
                            return;
                        };

                        let mut solved_rgb = vec![0u8; frame_bytes];
                        for (target_idx, &source_idx) in assignments.iter().enumerate() {
                            let (r, g, b) = w_source[source_idx];
                            let base = target_idx * 3;
                            solved_rgb[base] = r;
                            solved_rgb[base + 1] = g;
                            solved_rgb[base + 2] = b;
                        }
                        let preview_rgb =
                            make_preview_frame(&solved_rgb, grid_w, grid_h, preview_w, preview_h);
                        let seq = chunk.start_seq + offset as u32;
                        last_seq_plus_one = Some(seq + 1);
                        let _ = w_result_tx.send(SolvedFrame {
                            seq,
                            solved_rgb,
                            preview_rgb,
                            using_gpu: session.is_using_gpu() && needs_gpu_solver,
                        });
                    }
                }
            }));
        }
        drop(result_tx);

        // Main Coordinator: reorders frames strictly in sequence, streams to Encoder + UI preview
        let mut pending: BTreeMap<u32, SolvedFrame> = BTreeMap::new();
        loop {
            if cancel.load(Ordering::Relaxed) || internal_stop.load(Ordering::Relaxed) {
                break;
            }
            match result_rx.recv_timeout(Duration::from_millis(50)) {
                Ok(solved) => {
                    let solved_using_gpu = solved.using_gpu;
                    pending.insert(solved.seq, solved);
                    let mut emitted_any = false;
                    while let Some(next_frame) = pending.remove(&frame_idx) {
                        if enc_tx.send(next_frame.solved_rgb).is_err() {
                            internal_stop.store(true, Ordering::Relaxed);
                            break;
                        }
                        playback_frames.push(next_frame.preview_rgb.clone());
                        frame_idx += 1;
                        emitted_any = true;

                        let backlog = pending.len() as u32;
                        let total_done = (frame_idx + backlog).max(1);
                        let avg_ms =
                            solve_start.elapsed().as_secs_f32() * 1000.0 / total_done as f32;
                        let _ = tx.send(VideoProgressMsg::FrameSolved {
                            frame_index: frame_idx,
                            backlog_frames: backlog,
                            total_expected: expected_count,
                            source_frame_number: start_1based + frame_idx - 1,
                            preview_width: preview_w,
                            preview_height: preview_h,
                            preview_rgb: next_frame.preview_rgb,
                            using_gpu: next_frame.using_gpu,
                            avg_ms_per_frame: avg_ms,
                        });
                    }
                    if !emitted_any && !pending.is_empty() {
                        let backlog = pending.len() as u32;
                        let total_done = (frame_idx + backlog).max(1);
                        let avg_ms =
                            solve_start.elapsed().as_secs_f32() * 1000.0 / total_done as f32;
                        let _ = tx.send(VideoProgressMsg::BacklogUpdate {
                            backlog_frames: backlog,
                            total_expected: expected_count,
                            using_gpu: solved_using_gpu,
                            avg_ms_per_frame: avg_ms,
                        });
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }

        if cancel.load(Ordering::Relaxed) || internal_stop.load(Ordering::Relaxed) {
            internal_stop.store(true, Ordering::Relaxed);
            {
                let (ql, qc) = &*work_queue;
                ql.lock().unwrap().closed = true;
                qc.notify_all();
            }
            let _ = decoder.kill();
        }

        drop(enc_tx);
        for h in worker_handles {
            let _ = h.join();
        }
        let dec_thread_res = dec_thread
            .join()
            .unwrap_or_else(|_| Err("decoder thread panicked".to_owned()));
        let enc_thread_res = enc_thread
            .join()
            .unwrap_or_else(|_| Err("encoder thread panicked".to_owned()));

        if cancel.load(Ordering::Relaxed) {
            let _ = decoder.kill();
            let _ = encoder.kill();
            let _ = decoder.wait();
            let _ = encoder.wait();
            let _ = fs::remove_file(&mp4_path);
            let _ = tx.send(VideoProgressMsg::Cancelled);
            return Ok(());
        }
        dec_thread_res?;
        enc_thread_res?;
    }

    let _ = tx.send(VideoProgressMsg::Status("finalizing mp4...".to_owned()));

    let _ = decoder.wait();
    let enc_status = encoder
        .wait()
        .map_err(|e| format!("encoder wait failed: {e}"))?;
    let dec_err = dec_stderr_handle.join().unwrap_or_default();
    let enc_err = enc_stderr_handle.join().unwrap_or_default();

    if frame_idx == 0 {
        let _ = fs::remove_file(&mp4_path);
        return Err(format!(
            "no frames were decoded for range {} ({})",
            config.frame_range.suffix(),
            dec_err.trim()
        ));
    }

    if !enc_status.success() {
        let _ = fs::remove_file(&mp4_path);
        return Err(format!("MP4 encoding failed: {}", enc_err.trim()));
    }

    let stem = config
        .video_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("video");
    let suggested_filename = format!(
        "BadAppleified_{}_{}_{}x{}.mp4",
        stem,
        config.frame_range.suffix(),
        grid_w,
        grid_h
    );

    let _ = tx.send(VideoProgressMsg::Done(GeneratedVideo {
        mp4_path,
        fps: info.fps.max(1.0),
        source_start_frame: start_1based,
        preview_width: preview_w,
        preview_height: preview_h,
        frames: playback_frames,
        output_width: output_w,
        output_height: output_h,
        suggested_filename,
        used_gpu,
        total_elapsed_secs: started.elapsed().as_secs_f32(),
    }));

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_frame_range_variants() {
        assert_eq!(parse_frame_range("all").unwrap(), FrameRange::All);
        assert_eq!(parse_frame_range("  ALL  ").unwrap(), FrameRange::All);
        assert_eq!(parse_frame_range("*").unwrap(), FrameRange::All);
        assert_eq!(
            parse_frame_range("3-88").unwrap(),
            FrameRange::Range { start: 3, end: 88 }
        );
        assert_eq!(
            parse_frame_range(" 1 - 120 ").unwrap(),
            FrameRange::Range { start: 1, end: 120 }
        );
        assert_eq!(
            parse_frame_range("10..=25").unwrap(),
            FrameRange::Range { start: 10, end: 25 }
        );
        assert_eq!(
            parse_frame_range("42").unwrap(),
            FrameRange::Range { start: 42, end: 42 }
        );
        assert_eq!(
            parse_frame_range("50-").unwrap(),
            FrameRange::From { start: 50 }
        );
        assert!(parse_frame_range("0-10").is_err());
        assert!(parse_frame_range("20-10").is_err());
        assert!(parse_frame_range("").is_err());
        assert!(parse_frame_range("abc").is_err());
    }

    #[test]
    fn test_parse_ffmpeg_probe_stderr() {
        let sample = r#"
Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'badapple.mp4':
  Duration: 00:03:52.13, start: 0.000000, bitrate: 1146 kb/s
  Stream #0:0[0x1](und): Video: h264 (High) (avc1 / 0x31637661), yuv420p(tv, bt709, progressive), 1444x1080 [SAR 1:1 DAR 361:270], 1012 kb/s, 30 fps, 30 tbr, 15360 tbn (default)
  Stream #0:1[0x2](und): Audio: aac (LC) (mp4a / 0x6134706D), 44100 Hz, stereo, fltp, 128 kb/s (default)
"#;
        let info = parse_ffmpeg_probe_stderr(sample).unwrap();
        assert_eq!(info.width, 1444);
        assert_eq!(info.height, 1080);
        assert!((info.fps - 30.0).abs() < 0.01);
        assert!((info.duration_secs - 232.13).abs() < 0.01);
        assert_eq!(info.estimated_frames, 6964);
        assert!(info.has_audio);
    }

    #[test]
    fn test_native_aspect_dimensions() {
        // 1444x1080 (~4:3) at sidelen=128 -> 128x96
        let (gw, gh) = VideoFraming::NativeAspect.grid_dims(128, 1444, 1080);
        assert_eq!((gw, gh), (128, 96));
        let (ow, oh) = VideoFraming::NativeAspect.output_dims(512, gw, gh);
        assert_eq!((ow, oh), (512, 384));
        assert_eq!(ow % 2, 0);
        assert_eq!(oh % 2, 0);

        // Portrait 1080x1920 (9:16) at sidelen=128 -> 72x128
        let (pw, ph) = VideoFraming::NativeAspect.grid_dims(128, 1080, 1920);
        assert_eq!((pw, ph), (72, 128));
    }

    #[test]
    #[ignore]
    fn benchmark_badapple_video_profile() {
        let video_path = PathBuf::from("badapple.mp4");
        assert!(video_path.is_file(), "badapple.mp4 missing");
        let source_img = default_obama_image();

        let configs = [
            (
                "128x96 BadApple FastVideo prox=2 (45-64)",
                128u32,
                2i64,
                VideoSolverMode::FastVideo,
                true,
                FrameRange::Range { start: 45, end: 64 },
            ),
            (
                "256x192 BadApple UltraFastGpu prox=50 (450-499)",
                256u32,
                50i64,
                VideoSolverMode::UltraFastGpu,
                true,
                FrameRange::Range {
                    start: 450,
                    end: 499,
                },
            ),
            (
                "256x192 BadApple UltraFastGpu prox=2 (450-499)",
                256u32,
                2i64,
                VideoSolverMode::UltraFastGpu,
                true,
                FrameRange::Range {
                    start: 450,
                    end: 499,
                },
            ),
            (
                "384x288 BadApple UltraFastGpu prox=50 (450-499)",
                384u32,
                50i64,
                VideoSolverMode::UltraFastGpu,
                true,
                FrameRange::Range {
                    start: 450,
                    end: 499,
                },
            ),
            (
                "512x384 BadApple UltraFastGpu prox=50 (450-499)",
                512u32,
                50i64,
                VideoSolverMode::UltraFastGpu,
                true,
                FrameRange::Range {
                    start: 450,
                    end: 499,
                },
            ),
            (
                "256x192 BadApple FastVideo prox=50 (450-467)",
                256u32,
                50i64,
                VideoSolverMode::FastVideo,
                true,
                FrameRange::Range {
                    start: 450,
                    end: 467,
                },
            ),
            (
                "256x192 BadApple CoarseToFine prox=50 (450-467)",
                256u32,
                50i64,
                VideoSolverMode::CoarseToFine,
                true,
                FrameRange::Range {
                    start: 450,
                    end: 467,
                },
            ),
        ];

        for (label, sidelen, prox, mode, bad_apple_mode, range) in configs {
            let (tx, rx) = mpsc::channel();
            let cancel = Arc::new(AtomicBool::new(false));
            let cfg = VideoJobConfig {
                video_path: video_path.clone(),
                source_image: source_img.clone(),
                source_crop: CropScale::identity(),
                sidelen,
                output_size: 512,
                proximity_importance: prox,
                solver_mode: mode,
                chain_frames: false,
                bad_apple_mode,
                framing: VideoFraming::NativeAspect,
                frame_range: range,
                include_audio: true,
                desktop_friendly: Arc::new(AtomicBool::new(false)),
            };
            let t0 = Instant::now();
            let consumer = std::thread::spawn(move || {
                let mut frames = 0usize;
                while let Ok(msg) = rx.recv() {
                    match msg {
                        VideoProgressMsg::FrameSolved {
                            frame_index,
                            avg_ms_per_frame,
                            using_gpu,
                            ..
                        } => {
                            if frame_index == 1 || frame_index % 5 == 0 {
                                eprintln!(
                                    "  [{label}] frame {frame_index} avg={avg_ms_per_frame:.1}ms/f gpu={using_gpu}"
                                );
                            }
                        }
                        VideoProgressMsg::Done(done) => {
                            frames = done.frames.len();
                            let _ = fs::remove_file(&done.mp4_path);
                        }
                        VideoProgressMsg::Error(e) => eprintln!("  [{label}] ERROR: {e}"),
                        _ => {}
                    }
                }
                frames
            });
            run_video_generation(cfg, &tx, &cancel, None).expect("video generation failed");
            drop(tx);
            let frames = consumer.join().unwrap();
            let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "VIDEO [{label}]: {frames} frames in {wall_ms:.1}ms ({:.1} ms/f)",
                wall_ms / frames.max(1) as f64
            );
        }
    }
}
