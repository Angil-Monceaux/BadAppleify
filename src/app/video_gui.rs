use std::path::PathBuf;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
    mpsc,
};

use egui::{Color32, TextureHandle};
use egui_wgpu::wgpu;

use crate::app::calculate::optimal_fast::VideoSolverMode;
use crate::app::calculate::util::{CropScale, SourceImg};
use crate::app::video::{
    self, GeneratedVideo, VideoFraming, VideoInfo, VideoJobConfig, VideoProgressMsg, VideoQuality,
    parse_frame_range,
};

pub(crate) enum VideoTopBarAction {
    None,
    OpenImageMode,
}

pub(crate) struct VideoModeState {
    initialized: bool,
    show_controls: bool,

    // Video file selection & metadata
    video_path: Option<PathBuf>,
    default_video_path: Option<PathBuf>,
    video_info: Option<VideoInfo>,
    probe_status: Option<String>,

    // Input image whose pixels are rearranged into each video frame
    source_image: SourceImg,
    source_name: String,
    source_crop: CropScale,
    source_thumb: Option<TextureHandle>,

    // Settings
    quality: VideoQuality,
    sidelen: u32,
    output_size: u32,
    framing: VideoFraming,
    solver_mode: VideoSolverMode,
    frame_range_text: String,
    proximity_importance: i64,
    chain_frames: bool,
    bad_apple_mode: bool,
    include_audio: bool,
    desktop_friendly: Arc<AtomicBool>,

    // Worker communication & progress
    tx: mpsc::Sender<VideoProgressMsg>,
    rx: mpsc::Receiver<VideoProgressMsg>,
    is_generating: bool,
    cancel_flag: Arc<AtomicBool>,
    status_text: String,
    frames_solved: u32,
    backlog_frames: u32,
    total_expected: Option<u32>,
    last_source_frame: u32,
    using_gpu: bool,
    avg_ms_per_frame: f32,
    error_text: Option<String>,

    // Playback state
    generated: Option<GeneratedVideo>,
    playing: bool,
    loop_playback: bool,
    playback_speed: f32,
    current_frame: usize,
    playback_accum_secs: f32,
    last_uploaded_frame: Option<usize>,
    display_tex: Option<TextureHandle>,
    display_dims: (u32, u32),
    saved_mp4_path: Option<PathBuf>,
    live_mp4_path: Option<PathBuf>,
}

impl Default for VideoModeState {
    fn default() -> Self {
        let (tx, rx) = mpsc::channel();
        Self {
            initialized: false,
            show_controls: true,
            video_path: None,
            default_video_path: None,
            video_info: None,
            probe_status: None,
            source_image: video::default_obama_image(),
            source_name: "obama (default)".to_owned(),
            source_crop: CropScale::identity(),
            source_thumb: None,
            quality: VideoQuality::Ultra,
            sidelen: 256,
            output_size: 1024,
            framing: VideoFraming::NativeAspect,
            solver_mode: VideoSolverMode::UltraFastGpu,
            frame_range_text: "45-165".to_owned(),
            proximity_importance: 2,
            chain_frames: false,
            bad_apple_mode: true,
            include_audio: true,
            desktop_friendly: Arc::new(AtomicBool::new(true)),
            tx,
            rx,
            is_generating: false,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            status_text: String::new(),
            frames_solved: 0,
            backlog_frames: 0,
            total_expected: None,
            last_source_frame: 0,
            using_gpu: true,
            avg_ms_per_frame: 0.0,
            error_text: None,
            generated: None,
            playing: false,
            loop_playback: true,
            playback_speed: 1.0,
            current_frame: 0,
            playback_accum_secs: 0.0,
            last_uploaded_frame: None,
            display_tex: None,
            display_dims: (128, 128),
            saved_mp4_path: None,
            live_mp4_path: None,
        }
    }
}

impl Drop for VideoModeState {
    fn drop(&mut self) {
        self.cancel_flag.store(true, Ordering::Relaxed);
        if let Some(video_out) = self.generated.take() {
            let _ = std::fs::remove_file(&video_out.mp4_path);
        }
    }
}

impl VideoModeState {
    pub fn enter_mode(&mut self) {
        if !self.initialized {
            self.initialized = true;
            let default_vid = video::find_default_video();
            self.default_video_path = default_vid.clone();
            if let Some(path) = default_vid {
                self.set_video_path(path);
            } else {
                self.probe_status =
                    Some("badapple.mp4 not found in folder — select a video file".to_owned());
            }
        }
    }

    pub fn leave_mode(&mut self) {
        self.playing = false;
    }

    fn set_video_path(&mut self, path: PathBuf) {
        self.video_path = Some(path.clone());
        self.video_info = None;
        self.probe_status = Some("probing video...".to_owned());
        self.error_text = None;
        video::spawn_probe_video(path, self.tx.clone());
    }

    fn upload_display_frame(&mut self, ctx: &egui::Context, width: u32, height: u32, rgb: &[u8]) {
        let size = [width as usize, height as usize];
        let image = egui::ColorImage::from_rgb(size, rgb);
        if self.display_dims == (width, height) {
            if let Some(tex) = self.display_tex.as_mut() {
                tex.set(image, egui::TextureOptions::NEAREST);
                return;
            }
        }
        let tex = ctx.load_texture("video_display_frame", image, egui::TextureOptions::NEAREST);
        self.display_tex = Some(tex);
        self.display_dims = (width, height);
    }

    fn ensure_source_thumb(&mut self, ctx: &egui::Context) -> TextureHandle {
        if let Some(tex) = &self.source_thumb {
            return tex.clone();
        }
        let preview = self.source_crop.apply(&self.source_image, 128);
        let tex = ctx.load_texture(
            "video_source_thumb",
            egui::ColorImage::from_rgb([128, 128], preview.as_raw()),
            egui::TextureOptions::LINEAR,
        );
        self.source_thumb = Some(tex.clone());
        tex
    }

    fn poll_messages(&mut self, ctx: &egui::Context) {
        while let Ok(msg) = self.rx.try_recv() {
            match msg {
                VideoProgressMsg::Status(s) => {
                    self.status_text = s;
                }
                VideoProgressMsg::LiveMp4Path(p) => {
                    self.live_mp4_path = Some(p);
                }
                VideoProgressMsg::Probed { path, info } => {
                    if self.video_path.as_ref() == Some(&path) {
                        match info {
                            Ok(vinfo) => {
                                self.video_info = Some(vinfo);
                                self.probe_status = None;
                            }
                            Err(msg) => {
                                self.probe_status = Some(msg);
                            }
                        }
                    }
                }
                VideoProgressMsg::FrameSolved {
                    frame_index,
                    backlog_frames,
                    total_expected,
                    source_frame_number,
                    preview_width,
                    preview_height,
                    preview_rgb,
                    using_gpu,
                    avg_ms_per_frame,
                } => {
                    self.frames_solved = frame_index;
                    self.backlog_frames = backlog_frames;
                    self.total_expected = total_expected;
                    self.last_source_frame = source_frame_number;
                    self.using_gpu = using_gpu;
                    self.avg_ms_per_frame = avg_ms_per_frame;
                    self.upload_display_frame(ctx, preview_width, preview_height, &preview_rgb);
                }
                VideoProgressMsg::BacklogUpdate {
                    backlog_frames,
                    total_expected,
                    using_gpu,
                    avg_ms_per_frame,
                } => {
                    self.backlog_frames = backlog_frames;
                    self.total_expected = total_expected;
                    self.using_gpu = using_gpu;
                    self.avg_ms_per_frame = avg_ms_per_frame;
                }
                VideoProgressMsg::Done(video_out) => {
                    if let Some(old) = self.generated.take() {
                        let _ = std::fs::remove_file(&old.mp4_path);
                    }
                    self.is_generating = false;
                    self.backlog_frames = 0;
                    self.live_mp4_path = None;
                    self.status_text = format!(
                        "done! {} frames ({}x{} mp4) in {:.1}s ({})",
                        video_out.frames.len(),
                        video_out.output_width,
                        video_out.output_height,
                        video_out.total_elapsed_secs,
                        if video_out.used_gpu {
                            "GPU + CPU"
                        } else {
                            "CPU"
                        }
                    );
                    self.generated = Some(video_out);
                    self.current_frame = 0;
                    self.playback_accum_secs = 0.0;
                    self.playing = true;
                    self.last_uploaded_frame = None;
                    self.saved_mp4_path = None;
                    self.error_text = None;
                }
                VideoProgressMsg::Cancelled => {
                    self.is_generating = false;
                    self.backlog_frames = 0;
                    self.live_mp4_path = None;
                    self.status_text = "cancelled".to_owned();
                }
                VideoProgressMsg::Error(err) => {
                    self.is_generating = false;
                    self.backlog_frames = 0;
                    self.live_mp4_path = None;
                    self.error_text = Some(err);
                    self.status_text.clear();
                }
            }
        }
    }

    fn advance_playback(&mut self, ctx: &egui::Context) {
        if self.is_generating {
            return;
        }
        let Some(video_out) = &self.generated else {
            return;
        };
        if video_out.frames.is_empty() {
            return;
        }

        if !ctx.wants_keyboard_input() && ctx.input(|i| i.key_pressed(egui::Key::Space)) {
            self.playing = !self.playing;
        }

        let frame_count = video_out.frames.len();
        let fps = video_out.fps;
        if self.playing {
            let dt = ctx.input(|i| i.stable_dt).clamp(0.0, 0.1);
            let frame_duration = 1.0 / (fps * self.playback_speed).max(0.5);
            self.playback_accum_secs += dt;
            while self.playback_accum_secs >= frame_duration {
                self.playback_accum_secs -= frame_duration;
                if self.current_frame + 1 < frame_count {
                    self.current_frame += 1;
                } else if self.loop_playback {
                    self.current_frame = 0;
                } else {
                    self.playing = false;
                    self.playback_accum_secs = 0.0;
                    break;
                }
            }
        }

        self.current_frame = self.current_frame.min(frame_count - 1);
        if self.last_uploaded_frame != Some(self.current_frame) {
            let w = video_out.preview_width;
            let h = video_out.preview_height;
            let rgb = video_out.frames[self.current_frame].clone();
            self.upload_display_frame(ctx, w, h, &rgb);
            self.last_uploaded_frame = Some(self.current_frame);
        }
    }

    fn download_mp4(&mut self) {
        let Some(video_out) = &self.generated else {
            return;
        };
        let suggested = video_out.suggested_filename.clone();
        let src_mp4 = video_out.mp4_path.clone();

        if let Some(dest) = rfd::FileDialog::new()
            .set_title("save BadAppleified video")
            .add_filter("MP4 video", &["mp4"])
            .set_file_name(&suggested)
            .save_file()
        {
            match std::fs::copy(&src_mp4, &dest) {
                Ok(_) => {
                    self.saved_mp4_path = Some(dest);
                    self.error_text = None;
                }
                Err(e) => {
                    self.error_text = Some(format!("failed to save mp4: {e}"));
                }
            }
        }
    }

    fn start_generation(&mut self, gpu_ctx: Option<(wgpu::Device, wgpu::Queue)>) {
        let Some(video_path) = self.video_path.clone() else {
            self.error_text = Some("select a video file first".to_owned());
            return;
        };
        let frame_range = match parse_frame_range(&self.frame_range_text) {
            Ok(r) => r,
            Err(e) => {
                self.error_text = Some(e);
                return;
            }
        };

        self.cancel_flag.store(false, Ordering::Relaxed);
        self.is_generating = true;
        self.playing = false;
        self.frames_solved = 0;
        self.backlog_frames = 0;
        self.total_expected = None;
        self.last_source_frame = 0;
        self.avg_ms_per_frame = 0.0;
        self.error_text = None;
        self.saved_mp4_path = None;
        self.live_mp4_path = None;
        self.status_text = "starting...".to_owned();

        let config = VideoJobConfig {
            video_path,
            source_image: self.source_image.clone(),
            source_crop: self.source_crop,
            sidelen: self.sidelen,
            output_size: self.output_size,
            proximity_importance: self.proximity_importance,
            solver_mode: self.solver_mode,
            chain_frames: self.chain_frames,
            bad_apple_mode: self.bad_apple_mode,
            framing: self.framing,
            frame_range,
            include_audio: self.include_audio,
            desktop_friendly: Arc::clone(&self.desktop_friendly),
        };

        video::spawn_video_generation(config, self.tx.clone(), self.cancel_flag.clone(), gpu_ctx);
    }

    /// Renders top toolbar controls for Video mode (the main mode).
    pub fn show_top_bar(&mut self, ui: &mut egui::Ui) -> VideoTopBarAction {
        let mut action = VideoTopBarAction::None;

        ui.label(egui::RichText::new("🎬 BadAppleify video").strong());
        ui.separator();

        let controls_label = if self.show_controls {
            "hide settings"
        } else {
            "show settings"
        };
        if ui.button(controls_label).clicked() {
            self.show_controls = !self.show_controls;
        }

        if !self.is_generating && self.generated.is_some() {
            ui.separator();
            if ui
                .button(egui::RichText::new("download mp4").strong())
                .on_hover_text("save generated MP4 video to disk")
                .clicked()
            {
                self.download_mp4();
            }
            if ui
                .button("open mp4")
                .on_hover_text("open MP4 in system media player (with audio)")
                .clicked()
            {
                if let Some(video_out) = &self.generated {
                    let _ = opener::open(&video_out.mp4_path);
                }
            }
        }

        ui.separator();
        if ui
            .small_button("🖼 image mode")
            .on_hover_text("switch to single-image transform mode")
            .clicked()
        {
            action = VideoTopBarAction::OpenImageMode;
        }

        action
    }

    /// Renders the left controls panel, bottom playback bar, and central video canvas.
    pub fn show_workspace(
        &mut self,
        ctx: &egui::Context,
        gpu_ctx: Option<(wgpu::Device, wgpu::Queue)>,
    ) {
        self.poll_messages(ctx);
        self.advance_playback(ctx);

        if self.show_controls {
            egui::SidePanel::left("video_controls_panel")
                .resizable(true)
                .default_width(250.0)
                .min_width(210.0)
                .max_width(380.0)
                .show(ctx, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        self.show_controls_ui(ui, gpu_ctx);
                    });
                });
        }

        if !self.is_generating && self.generated.is_some() {
            egui::TopBottomPanel::bottom("video_playback_bar").show(ctx, |ui| {
                self.show_playback_bar(ui);
            });
        }

        let display_tex = self.display_tex.clone();
        let (disp_w, disp_h) = self.display_dims;
        egui::CentralPanel::default()
            .frame(egui::Frame::new())
            .show(ctx, |ui| {
                ui.with_layout(
                    egui::Layout::centered_and_justified(egui::Direction::TopDown),
                    |ui| {
                        if let Some(tex) = &display_tex {
                            let full = ui.available_size();
                            let aspect = disp_w.max(1) as f32 / disp_h.max(1) as f32;
                            let desired = if full.x / full.y.max(1.0) > aspect {
                                egui::vec2((full.y * aspect).max(64.0), full.y.max(64.0))
                            } else {
                                egui::vec2(full.x.max(64.0), (full.x / aspect).max(64.0))
                            };
                            ui.add(
                                egui::Image::new((tex.id(), desired)).maintain_aspect_ratio(true),
                            );
                        } else {
                            let thumb = self.ensure_source_thumb(ctx);
                            ui.vertical_centered(|ui| {
                                ui.add_space(24.0);
                                ui.add(
                                    egui::Image::new((thumb.id(), egui::vec2(192.0, 192.0)))
                                        .maintain_aspect_ratio(true),
                                );
                                ui.add_space(12.0);
                                ui.label(
                                    egui::RichText::new("video mode — optimal (GPU + CPU)")
                                        .heading(),
                                );
                                ui.add_space(4.0);
                                ui.label(
                                    "choose a video, input image, quality, and frame range, then click generate!",
                                );
                            });
                        }
                    },
                );
            });
    }

    fn show_controls_ui(
        &mut self,
        ui: &mut egui::Ui,
        gpu_ctx: Option<(wgpu::Device, wgpu::Queue)>,
    ) {
        let controls_enabled = !self.is_generating;

        // === 1. Video file ===
        ui.label(egui::RichText::new("1. video file").strong());
        ui.add_enabled_ui(controls_enabled, |ui| {
            if let Some(path) = &self.video_path {
                let fname = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("selected video");
                ui.label(egui::RichText::new(fname).monospace())
                    .on_hover_text(path.display().to_string());
            } else {
                ui.colored_label(Color32::LIGHT_RED, "no video selected");
            }

            if let Some(info) = &self.video_info {
                let audio_tag = if info.has_audio { "audio" } else { "no audio" };
                ui.small(format!(
                    "{}x{} · {:.2} fps · {:.1}s (~{} frames) · {}",
                    info.width,
                    info.height,
                    info.fps,
                    info.duration_secs,
                    info.estimated_frames,
                    audio_tag
                ));
            } else if let Some(status) = &self.probe_status {
                ui.small(status);
            }

            ui.horizontal_wrapped(|ui| {
                if ui.button("select video...").clicked() {
                    if let Some(file) = rfd::FileDialog::new()
                        .set_title("select video file")
                        .add_filter("video files", &["mp4", "mov", "mkv", "webm", "avi", "gif"])
                        .pick_file()
                    {
                        self.set_video_path(file);
                    }
                }
                if let Some(default_path) = self.default_video_path.clone() {
                    if self.video_path.as_ref() != Some(&default_path)
                        && ui.button("use badapple.mp4").clicked()
                    {
                        self.set_video_path(default_path);
                    }
                }
            });
        });

        ui.separator();

        // === 2. Input image ===
        ui.label(egui::RichText::new("2. input image").strong());
        ui.small("each video frame rearranges this image's pixels");
        ui.add_enabled_ui(controls_enabled, |ui| {
            let thumb = self.ensure_source_thumb(ui.ctx());
            ui.horizontal(|ui| {
                ui.add(
                    egui::Image::new((thumb.id(), egui::vec2(64.0, 64.0)))
                        .maintain_aspect_ratio(true),
                );
                ui.vertical(|ui| {
                    ui.label(&self.source_name);
                    ui.horizontal_wrapped(|ui| {
                        if ui.button("select image...").clicked() {
                            if let Some(file) = rfd::FileDialog::new()
                                .set_title("select input image")
                                .add_filter("image files", &["png", "jpg", "jpeg", "webp"])
                                .pick_file()
                            {
                                let name = file
                                    .file_name()
                                    .and_then(|n| n.to_str())
                                    .unwrap_or("custom image")
                                    .to_owned();
                                match image::open(&file) {
                                    Ok(img) => {
                                        self.source_image = img.to_rgb8();
                                        self.source_name = name;
                                        self.source_crop = CropScale::identity();
                                        self.source_thumb = None;
                                        self.error_text = None;
                                    }
                                    Err(e) => {
                                        let msg = format!("failed to load image: {e}");
                                        self.error_text = Some(msg);
                                    }
                                }
                            }
                        }
                        if ui.button("obama").clicked() {
                            self.source_image = video::default_obama_image();
                            self.source_name = "obama (default)".to_owned();
                            self.source_crop = CropScale::identity();
                            self.source_thumb = None;
                        }
                    });
                });
            });

            egui::CollapsingHeader::new("crop input image")
                .default_open(false)
                .show(ui, |ui| {
                    let prev = self.source_crop;
                    ui.add(
                        egui::Slider::new(&mut self.source_crop.scale, 1.0..=5.0)
                            .show_value(false)
                            .text("zoom"),
                    );
                    ui.add(
                        egui::Slider::new(&mut self.source_crop.x, -1.0..=1.0)
                            .show_value(false)
                            .text("x-off."),
                    );
                    ui.add(
                        egui::Slider::new(&mut self.source_crop.y, -1.0..=1.0)
                            .show_value(false)
                            .text("y-off."),
                    );
                    if prev != self.source_crop {
                        self.source_thumb = None;
                    }
                });
        });

        ui.separator();

        // === 3. Frame range ===
        ui.label(egui::RichText::new("3. frame range").strong());
        let parsed_range = parse_frame_range(&self.frame_range_text);
        let total_hint = self
            .video_info
            .as_ref()
            .and_then(|i| (i.estimated_frames > 0).then_some(i.estimated_frames));
        let resolved_range = parsed_range.and_then(|r| r.resolve(total_hint));

        ui.add_enabled_ui(controls_enabled, |ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.frame_range_text)
                    .hint_text("e.g. 3-88, 1-120, or all"),
            );
            ui.horizontal_wrapped(|ui| {
                for preset in ["45-165", "3-88", "1-120", "all"] {
                    if ui.small_button(preset).clicked() {
                        self.frame_range_text = preset.to_owned();
                    }
                }
            });
        });

        match &resolved_range {
            Ok((start, Some(end))) => {
                let count = end.saturating_sub(*start) + 1;
                if let Some(info) = &self.video_info {
                    let secs = count as f32 / info.fps.max(1.0);
                    ui.small(format!(
                        "frames {start}-{end} ({count} frames, {secs:.2}s @ {:.1} fps)",
                        info.fps
                    ));
                } else {
                    ui.small(format!("frames {start}-{end} ({count} frames)"));
                }
            }
            Ok((start, None)) => {
                if *start == 1 {
                    ui.small("all frames in video");
                } else {
                    ui.small(format!("from frame {start} to end"));
                }
            }
            Err(msg) => {
                ui.colored_label(Color32::LIGHT_RED, msg);
            }
        }

        ui.separator();

        // === 4. Quality & solver ===
        ui.label(egui::RichText::new("4. quality & settings").strong());
        let (vid_w, vid_h) = self
            .video_info
            .as_ref()
            .map_or((0, 0), |i| (i.width, i.height));
        let (eff_grid_w, eff_grid_h) = self.framing.grid_dims(self.sidelen, vid_w, vid_h);
        let (eff_out_w, eff_out_h) =
            self.framing
                .output_dims(self.output_size, eff_grid_w, eff_grid_h);

        ui.add_enabled_ui(controls_enabled, |ui| {
            egui::ComboBox::from_id_salt("video_solver_mode")
                .selected_text(self.solver_mode.label())
                .show_ui(ui, |ui| {
                    ui.selectable_value(
                        &mut self.solver_mode,
                        VideoSolverMode::UltraFastGpu,
                        VideoSolverMode::UltraFastGpu.label(),
                    )
                    .on_hover_text(
                        "~99% optimal look & cleaner frame-to-frame stability, 100% GPU multi-scale disjoint pairwise swaps + 16x16 shared-memory tile refiner (strict 1-to-1 pixel bijection, works on Metal, DX12, and Vulkan — finishes full videos in under a minute!)",
                    );
                    ui.selectable_value(
                        &mut self.solver_mode,
                        VideoSolverMode::CoarseToFine,
                        VideoSolverMode::CoarseToFine.label(),
                    )
                    .on_hover_text(
                        "100% exact multiscale pyramid (solves half-res first with 4x spatial weight, bilinearly upsamples prices & bijection into full-res solver, with automatic scene-cut triggers)",
                    );
                    ui.selectable_value(
                        &mut self.solver_mode,
                        VideoSolverMode::FastVideo,
                        VideoSolverMode::FastVideo.label(),
                    )
                    .on_hover_text(
                        "exact warm-start GPU + multi-core CPU auction solver",
                    );
                    ui.selectable_value(
                        &mut self.solver_mode,
                        VideoSolverMode::ExactOptimal,
                        VideoSolverMode::ExactOptimal.label(),
                    )
                    .on_hover_text(
                        "full exact eps=1 optimal solver per frame (slower on flat black/white frames)",
                    );
                });

            egui::ComboBox::from_id_salt("video_quality_preset")
                .selected_text(self.quality.label())
                .show_ui(ui, |ui| {
                    for preset in [
                        VideoQuality::Low,
                        VideoQuality::Medium,
                        VideoQuality::High,
                        VideoQuality::VeryHigh,
                        VideoQuality::Ultra,
                        VideoQuality::Super384,
                        VideoQuality::Max512,
                    ] {
                        if ui
                            .selectable_label(self.quality == preset, preset.label())
                            .clicked()
                        {
                            self.quality = preset;
                            if let Some(s) = preset.sidelen() {
                                self.sidelen = s;
                            }
                        }
                    }
                });

            if ui
                .add(egui::Slider::new(&mut self.sidelen, 32..=512).text("grid resolution"))
                .changed()
            {
                self.quality = VideoQuality::from_sidelen(self.sidelen);
            }
            ui.small(format!(
                "grid: {}x{} ({} px) · mp4: {}x{}",
                eff_grid_w,
                eff_grid_h,
                eff_grid_w * eff_grid_h,
                eff_out_w,
                eff_out_h
            ));

            egui::ComboBox::from_id_salt("video_output_size")
                .selected_text(format!("mp4 max side: {}px", self.output_size))
                .show_ui(ui, |ui| {
                    for sz in [512u32, 768, 1024, 1440, 1920] {
                        ui.selectable_value(&mut self.output_size, sz, format!("{sz}px"));
                    }
                });

            egui::ComboBox::from_id_salt("video_framing_select")
                .selected_text(self.framing.label())
                .show_ui(ui, |ui| {
                    for mode in [
                        VideoFraming::NativeAspect,
                        VideoFraming::Fit,
                        VideoFraming::Crop,
                        VideoFraming::Stretch,
                    ] {
                        ui.selectable_value(&mut self.framing, mode, mode.label());
                    }
                });

            ui.checkbox(&mut self.bad_apple_mode, "bad apple mode (brightness only)")
                .on_hover_text(
                    "for black & white videos like Bad Apple: matches pixels by perceived brightness instead of RGB color while preserving your input image's full colors. At proximity = 0, solves instantaneously via exact 1D optimal transport!",
                );
            if self.bad_apple_mode {
                if self.proximity_importance == 0 {
                    ui.small("brightness-only: instant exact 1D optimal transport");
                } else {
                    ui.horizontal_wrapped(|ui| {
                        ui.small("brightness-only (uncheck for color videos) ·");
                        if ui
                            .small_button("instant (prox=0)")
                            .on_hover_text("set proximity importance to 0 for <3 ms/frame exact brightness matching")
                            .clicked()
                        {
                            self.proximity_importance = 0;
                        }
                    });
                }
            }

            ui.add(
                egui::Slider::new(&mut self.proximity_importance, 0..=50)
                    .text("proximity importance"),
            )
            .on_hover_text(
                "0 = purest brightness/color match per frame (instant in bad apple mode!); higher = pixels stay closer to previous positions",
            );

            ui.checkbox(&mut self.chain_frames, "smooth frame-to-frame flow")
                .on_hover_text(
                    "rearranges each frame from the previous frame's pixel layout (still exact pixels of the input image; runs frames sequentially)",
                );
            ui.checkbox(&mut self.include_audio, "include original audio");
        });

        let mut smooth_ui = self.desktop_friendly.load(Ordering::Relaxed);
        if ui
            .checkbox(&mut smooth_ui, "keep UI smooth (leave GPU headroom)")
            .on_hover_text(
                "live toggle (works mid-render!): caps GPU queue depth and adds tiny 2ms compositor breathers so browsers and desktop apps stay glitch-free. Uncheck when walking away for 100% max GPU speed!",
            )
            .changed()
        {
            self.desktop_friendly.store(smooth_ui, Ordering::Relaxed);
        }

        ui.separator();

        // === 5. Generate / Progress / Download ===
        if !self.is_generating {
            let can_start = self.video_path.is_some() && resolved_range.is_ok();
            let mut clicked_generate = false;
            ui.add_enabled_ui(can_start, |ui| {
                if ui
                    .add_sized(
                        [ui.available_width(), 32.0],
                        egui::Button::new(egui::RichText::new("generate video!").strong()),
                    )
                    .clicked()
                {
                    clicked_generate = true;
                }
            });
            if clicked_generate {
                self.start_generation(gpu_ctx);
            }
        } else {
            let cancelling = self.cancel_flag.load(Ordering::Relaxed);
            if cancelling {
                ui.label("cancelling...");
            } else if !self.status_text.is_empty() {
                ui.label(&self.status_text);
            }

            let total_done = self.frames_solved + self.backlog_frames;
            let frac = match self.total_expected {
                Some(total) if total > 0 => (total_done as f32 / total as f32).clamp(0.0, 1.0),
                _ => 0.0,
            };
            ui.add(egui::ProgressBar::new(frac).show_percentage());

            if total_done > 0 {
                let backend = if self.using_gpu { "GPU + CPU" } else { "CPU" };
                let eta_str = match self.total_expected {
                    Some(total) if total > total_done => {
                        let rem = total - total_done;
                        let eta_secs = (rem as f32 * self.avg_ms_per_frame) / 1000.0;
                        format!(" · ~{eta_secs:.1}s left")
                    }
                    _ => String::new(),
                };
                let backlog_str = if self.backlog_frames > 0 {
                    format!(
                        " · backlog: +{} ready ({} solved)",
                        self.backlog_frames, total_done
                    )
                } else {
                    " · backlog: 0".to_owned()
                };
                ui.small(format!(
                    "frame {} (src #{}){} · {:.0} ms/f · {}{}",
                    self.frames_solved,
                    self.last_source_frame,
                    backlog_str,
                    self.avg_ms_per_frame,
                    backend,
                    eta_str
                ));
            }

            ui.horizontal(|ui| {
                if ui.button("cancel").clicked() {
                    self.cancel_flag.store(true, Ordering::Relaxed);
                }
                if let Some(live_path) = self.live_mp4_path.clone() {
                    if self.frames_solved >= 60
                        && ui
                            .button("preview live mp4")
                            .on_hover_text(
                                "copies a quick snapshot of the live fragmented MP4 so you can watch everything rendered so far without disturbing or slowing the active render",
                            )
                            .clicked()
                    {
                        let snap = std::env::temp_dir()
                            .join("badappleify_videos")
                            .join("live_preview_snapshot.mp4");
                        if std::fs::copy(&live_path, &snap).is_ok() {
                            let _ = opener::open(&snap);
                        }
                    }
                }
            });
        }

        if !self.is_generating && !self.status_text.is_empty() {
            ui.add_space(4.0);
            ui.small(&self.status_text);
        }

        if !self.is_generating && self.generated.is_some() {
            ui.add_space(6.0);
            if ui
                .add_sized(
                    [ui.available_width(), 28.0],
                    egui::Button::new(egui::RichText::new("download mp4").strong()),
                )
                .clicked()
            {
                self.download_mp4();
            }
        }

        if let Some(saved) = self.saved_mp4_path.clone() {
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.colored_label(Color32::LIGHT_GREEN, "mp4 saved!");
                if ui.small_button("reveal in folder").clicked() {
                    let _ = opener::reveal(&saved);
                }
            });
        }

        if let Some(err) = self.error_text.clone() {
            ui.add_space(4.0);
            ui.colored_label(Color32::LIGHT_RED, err);
            if ui.small_button("dismiss").clicked() {
                self.error_text = None;
            }
        }
    }

    fn show_playback_bar(&mut self, ui: &mut egui::Ui) {
        let Some(video_out) = &self.generated else {
            return;
        };
        let frame_count = video_out.frames.len();
        if frame_count == 0 {
            return;
        }
        let fps = video_out.fps;
        let source_start = video_out.source_start_frame;
        let mp4_path = video_out.mp4_path.clone();

        ui.horizontal_wrapped(|ui| {
            let play_label = if self.playing {
                "⏸ pause"
            } else {
                "▶ play"
            };
            if ui.button(play_label).clicked() {
                if !self.playing && self.current_frame + 1 >= frame_count {
                    self.current_frame = 0;
                    self.playback_accum_secs = 0.0;
                }
                self.playing = !self.playing;
            }
            if ui
                .button("⏮")
                .on_hover_text("restart from first frame")
                .clicked()
            {
                self.current_frame = 0;
                self.playback_accum_secs = 0.0;
                self.last_uploaded_frame = None;
            }

            let mut frame_1based = (self.current_frame + 1) as u32;
            let slider =
                egui::Slider::new(&mut frame_1based, 1..=(frame_count as u32)).show_value(false);
            if ui.add(slider).changed() {
                self.current_frame = (frame_1based as usize).saturating_sub(1);
                self.playback_accum_secs = 0.0;
                self.last_uploaded_frame = None;
            }

            let cur_secs = self.current_frame as f32 / fps;
            let total_secs = frame_count as f32 / fps;
            let src_frame = source_start + self.current_frame as u32;
            ui.label(format!(
                "{}/{} (src #{}) · {:.1}s / {:.1}s",
                self.current_frame + 1,
                frame_count,
                src_frame,
                cur_secs,
                total_secs
            ));

            egui::ComboBox::from_id_salt("video_playback_speed")
                .width(60.0)
                .selected_text(format!("{}x", self.playback_speed))
                .show_ui(ui, |ui| {
                    for spd in [0.25f32, 0.5, 1.0, 1.5, 2.0] {
                        ui.selectable_value(&mut self.playback_speed, spd, format!("{spd}x"));
                    }
                });

            ui.checkbox(&mut self.loop_playback, "loop");

            ui.separator();
            if ui
                .button(egui::RichText::new("download mp4").strong())
                .clicked()
            {
                self.download_mp4();
            }
            if ui
                .button("open mp4")
                .on_hover_text("open in system media player (with audio)")
                .clicked()
            {
                let _ = opener::open(&mp4_path);
            }
        });
    }
}
