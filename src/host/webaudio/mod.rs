//! Web Audio backend implementation.
//!
//! Default backend on WebAssembly.

extern crate js_sys;
extern crate wasm_bindgen;
extern crate web_sys;

#[cfg(target_feature = "atomics")]
use std::sync::atomic::AtomicU64;
use std::{
    fmt,
    ops::DerefMut,
    sync::{atomic::Ordering, Arc, Mutex, RwLock},
    time::Duration,
};

#[cfg(not(target_feature = "atomics"))]
use std::sync::atomic::AtomicBool;

#[cfg(target_feature = "atomics")]
use futures_channel::mpsc;
#[cfg(target_feature = "atomics")]
use futures_util::StreamExt as _;

type OutputDataCallbackArc = Arc<Mutex<dyn FnMut(&mut Data, &OutputCallbackInfo) + Send>>;

use self::{
    wasm_bindgen::{prelude::*, JsCast},
    web_sys::{AudioContext, AudioContextOptions},
};
use crate::{
    host::ErrorCallbackArc,
    traits::{DeviceTrait, HostTrait, StreamTrait},
    BufferSize, ChannelCount, Data, DeviceDescription, DeviceDescriptionBuilder, DeviceDirection,
    DeviceId, Error, ErrorKind, FrameCount, InputCallbackInfo, OutputCallbackInfo,
    OutputStreamTimestamp, Sample, SampleFormat, SampleRate, StreamConfig, StreamInstant,
    SupportedBufferSize, SupportedStreamConfig, SupportedStreamConfigRange,
};

/// Type alias for shared closure handles used in audio callbacks
type ClosureHandle = Arc<RwLock<Option<Closure<dyn FnMut()>>>>;

#[cfg(target_feature = "atomics")]
enum Command {
    Play,
    Pause,
}

/// Content is false if the iterator is empty.
pub struct Devices(bool);

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Device;

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let desc = self.description().map_err(|_| fmt::Error)?;
        f.write_str(desc.name())
    }
}

pub struct Host;

pub struct Stream {
    buffer_size_frames: usize,

    // Single-threaded WASM: hold JS types directly. Safe because there is only one thread.
    #[cfg(not(target_feature = "atomics"))]
    config: StreamConfig,
    #[cfg(not(target_feature = "atomics"))]
    ctx: Arc<AudioContext>,
    /// The lookahead tick that renders and schedules buffers ahead of the audio clock, and the
    /// interval id that drives it (cleared on drop).
    #[cfg(not(target_feature = "atomics"))]
    tick_closure: Arc<RwLock<Option<Closure<dyn FnMut()>>>>,
    #[cfg(not(target_feature = "atomics"))]
    interval: std::cell::Cell<Option<i32>>,
    #[cfg(not(target_feature = "atomics"))]
    is_started: Arc<AtomicBool>,

    // Multi-threaded WASM (+atomics): all fields are Send+Sync; JS types are owned by a
    // spawn_local future on the local thread and are never stored here.
    #[cfg(target_feature = "atomics")]
    command_tx: mpsc::UnboundedSender<Command>,
    #[cfg(target_feature = "atomics")]
    current_time_bits: Arc<AtomicU64>,
}

// Without atomics, WASM is single-threaded, so there are no thread boundaries to cross.
#[cfg(not(target_feature = "atomics"))]
unsafe impl Send for Stream {}
#[cfg(not(target_feature = "atomics"))]
unsafe impl Sync for Stream {}
// With atomics, all Stream fields auto-derive Send+Sync.

// Compile-time assertion that Stream is Send and Sync
crate::assert_stream_send!(Stream);
crate::assert_stream_sync!(Stream);

pub use crate::iter::{SupportedInputConfigs, SupportedOutputConfigs};

// https://webaudio.github.io/web-audio-api/#dom-baseaudiocontext-createbuffer
const MIN_CHANNELS: ChannelCount = 1;
const MAX_CHANNELS: ChannelCount = 32;

// https://webaudio.github.io/web-audio-api/#supported-sample-rates
const MIN_SAMPLE_RATE: SampleRate = 3_000;
const MAX_SAMPLE_RATE: SampleRate = 768_000;

// https://webaudio.github.io/web-audio-api/#audio-processing-model
const SUPPORTED_SAMPLE_FORMAT: SampleFormat = SampleFormat::F32;

const DEFAULT_BUFFER_SIZE: usize = 2048;

/// How many buffers the lookahead scheduler keeps scheduled ahead of the audio clock. Audio
/// renders on the page's main thread; when a frame of the page's own work delays a tick, the
/// ring absorbs it and playback continues instead of dropping out. Eight buffers (≈0.68 s at
/// the web build's 4096-frame default) covers a main thread that only runs a few times a
/// second, like a software-rendered page in a constrained tab.
const LOOKAHEAD_BUFFERS: f64 = 8.0;

/// The most buffers one tick may render, so catching up after a long stall (a background tab,
/// a frozen page) shares the main thread with the page instead of starving it. One tick can
/// refill the whole ring.
const MAX_BUFFERS_PER_TICK: usize = 8;

impl Host {
    pub fn new() -> Result<Self, Error> {
        if Self::is_available() {
            Ok(Self)
        } else {
            Err(Error::with_message(
                ErrorKind::HostUnavailable,
                "WebAudio is not available in this context",
            ))
        }
    }
}

impl HostTrait for Host {
    type Devices = Devices;
    type Device = Device;

    fn is_available() -> bool {
        is_webaudio_available()
    }

    fn devices(&self) -> Result<Self::Devices, Error> {
        Self::Devices::new()
    }

    fn default_input_device(&self) -> Option<Self::Device> {
        default_input_device()
    }

    fn default_output_device(&self) -> Option<Self::Device> {
        default_output_device()
    }
}

impl Devices {
    fn new() -> Result<Self, Error> {
        Ok(Devices(is_webaudio_available()))
    }
}

impl Device {
    fn description(&self) -> Result<DeviceDescription, Error> {
        Ok(DeviceDescriptionBuilder::new("Default Device")
            .direction(DeviceDirection::Output)
            .build())
    }

    fn id(&self) -> Result<DeviceId, Error> {
        Ok(DeviceId::new(crate::platform::HostId::WebAudio, "default"))
    }

    fn supported_input_configs(&self) -> Result<SupportedInputConfigs, Error> {
        // TODO
        Ok(Vec::new().into_iter())
    }

    fn supported_output_configs(&self) -> Result<SupportedOutputConfigs, Error> {
        let buffer_size = SupportedBufferSize::Range {
            min: 1,
            max: FrameCount::MAX,
        };
        let configs: Vec<_> = (MIN_CHANNELS..=MAX_CHANNELS)
            .flat_map(|channels| {
                crate::COMMON_SAMPLE_RATES
                    .iter()
                    .copied()
                    .filter(|&r| (MIN_SAMPLE_RATE..=MAX_SAMPLE_RATE).contains(&r))
                    .map(move |rate| SupportedStreamConfigRange {
                        channels,
                        min_sample_rate: rate,
                        max_sample_rate: rate,
                        buffer_size,
                        sample_format: SUPPORTED_SAMPLE_FORMAT,
                    })
            })
            .collect();
        Ok(configs.into_iter())
    }

    fn default_input_config(&self) -> Result<SupportedStreamConfig, Error> {
        Err(Error::with_message(
            ErrorKind::UnsupportedOperation,
            "Device does not support input",
        ))
    }

    fn default_output_config(&self) -> Result<SupportedStreamConfig, Error> {
        let range = self
            .supported_output_configs()?
            .max_by(|a, b| a.cmp_default_heuristics(b))
            .ok_or_else(|| {
                Error::with_message(
                    ErrorKind::UnsupportedConfig,
                    "No supported output configuration",
                )
            })?;
        let config = range
            .try_with_standard_sample_rate()
            .unwrap_or_else(|| range.with_max_sample_rate());

        Ok(config)
    }
}

impl DeviceTrait for Device {
    type SupportedInputConfigs = SupportedInputConfigs;
    type SupportedOutputConfigs = SupportedOutputConfigs;
    type Stream = Stream;

    fn description(&self) -> Result<DeviceDescription, Error> {
        Self::description(self)
    }

    fn id(&self) -> Result<DeviceId, Error> {
        Self::id(self)
    }

    fn supported_input_configs(&self) -> Result<Self::SupportedInputConfigs, Error> {
        Self::supported_input_configs(self)
    }

    fn supported_output_configs(&self) -> Result<Self::SupportedOutputConfigs, Error> {
        Self::supported_output_configs(self)
    }

    fn default_input_config(&self) -> Result<SupportedStreamConfig, Error> {
        Self::default_input_config(self)
    }

    fn default_output_config(&self) -> Result<SupportedStreamConfig, Error> {
        Self::default_output_config(self)
    }

    fn build_input_stream_raw<D, E>(
        &self,
        _config: StreamConfig,
        _sample_format: SampleFormat,
        _data_callback: D,
        _error_callback: E,
        _timeout: Option<Duration>,
    ) -> Result<Self::Stream, Error>
    where
        D: FnMut(&Data, &InputCallbackInfo) + Send + 'static,
        E: FnMut(Error) + Send + 'static,
    {
        Err(Error::with_message(
            ErrorKind::UnsupportedOperation,
            "Device does not support input",
        ))
    }

    /// Create an output stream.
    fn build_output_stream_raw<D, E>(
        &self,
        config: StreamConfig,
        sample_format: SampleFormat,
        data_callback: D,
        error_callback: E,
        _timeout: Option<Duration>,
    ) -> Result<Self::Stream, Error>
    where
        D: FnMut(&mut Data, &OutputCallbackInfo) + Send + 'static,
        E: FnMut(Error) + Send + 'static,
    {
        crate::validate_stream_config(&config)?;
        if config.channels > MAX_CHANNELS {
            return Err(Error::with_message(
                ErrorKind::UnsupportedConfig,
                format!(
                    "Channel count {} exceeds the maximum of {MAX_CHANNELS}",
                    config.channels
                ),
            ));
        }
        if sample_format != SUPPORTED_SAMPLE_FORMAT {
            return Err(Error::with_message(
                ErrorKind::UnsupportedConfig,
                format!(
                    "Sample format {sample_format} is not supported; required format is {SUPPORTED_SAMPLE_FORMAT}"
                ),
            ));
        }
        if !(MIN_SAMPLE_RATE..=MAX_SAMPLE_RATE).contains(&config.sample_rate) {
            return Err(Error::with_message(
                ErrorKind::UnsupportedConfig,
                format!(
                    "Sample rate {} Hz is not in the supported range {MIN_SAMPLE_RATE}..={MAX_SAMPLE_RATE} Hz",
                    config.sample_rate
                ),
            ));
        }

        let n_channels = config.channels as usize;

        let buffer_size_frames = match config.buffer_size {
            BufferSize::Fixed(v) => v as usize,
            BufferSize::Default => DEFAULT_BUFFER_SIZE,
        };
        let buffer_size_samples = buffer_size_frames.checked_mul(n_channels).ok_or_else(|| {
            Error::with_message(
                ErrorKind::UnsupportedConfig,
                format!(
                    "Buffer size {} * channel count {} overflows on this platform",
                    buffer_size_frames, config.channels
                ),
            )
        })?;
        let buffer_time_step_secs = buffer_time_step_secs(buffer_size_frames, config.sample_rate);

        // Keep `playback` monotonic: outputLatency can drop (e.g. the page calls `setSinkId()` to
        // switch output devices), which would pull `playback` backward.
        let data_callback = crate::host::monotonic_output_callback(data_callback);
        let data_callback: OutputDataCallbackArc = Arc::new(Mutex::new(data_callback));
        let error_callback: ErrorCallbackArc = Arc::new(Mutex::new(error_callback));

        #[cfg(not(target_feature = "atomics"))]
        let is_started = Arc::new(AtomicBool::new(false));

        // Create the WebAudio stream.
        let stream_opts = AudioContextOptions::new();
        stream_opts.set_sample_rate(config.sample_rate as f32);
        let ctx = AudioContext::new_with_context_options(&stream_opts).map_err(|_| {
            Error::with_message(
                ErrorKind::UnsupportedConfig,
                "Failed to create audio context",
            )
        })?;

        let destination = ctx.destination();

        if config.channels as u32 > destination.max_channel_count() {
            return Err(Error::with_message(
                ErrorKind::UnsupportedConfig,
                format!(
                    "Channel count {} exceeds the destination's maximum of {}",
                    config.channels,
                    destination.max_channel_count()
                ),
            ));
        }
        destination.set_channel_count(config.channels as u32);

        // SAFETY: AudioContext and Closure are not Send/Sync. In the non-atomics path WASM is
        // single-threaded so there are no thread boundaries to cross. In the atomics path these
        // values are moved into a spawn_local future on the same local thread; they are never
        // stored in Stream (which is Send+Sync) and therefore never escape to another thread.
        #[allow(clippy::arc_with_non_send_sync)]
        let ctx = Arc::new(ctx);

        // A cursor keeping track of the current time at which new frames should be scheduled.
        let time = Arc::new(RwLock::new(0f64));

        // baseLatency is fixed for the lifetime of the AudioContext.
        let base_latency_secs = js_sys::Reflect::get(ctx.as_ref(), &JsValue::from("baseLatency"))
            .ok()
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);

        // Shared current-time counter updated on every callback invocation.
        // Seeded from the live clock so now() is on the correct time base before the first callback.
        #[cfg(target_feature = "atomics")]
        let current_time_bits = Arc::new(AtomicU64::new(ctx.current_time().to_bits()));

        // The lookahead tick: render and schedule buffers ahead of the audio clock, so a busy
        // main thread delays a refill instead of punching a hole in the playback. One
        // AudioBufferSourceNode per buffer, its own AudioBuffer (never mutated in flight).
        #[allow(clippy::arc_with_non_send_sync)]
        let tick_closure: ClosureHandle = Arc::new(RwLock::new(None));
        let tick_handle = tick_closure.clone();
        {
            let data_callback_handle = data_callback.clone();
            let error_callback_handle = error_callback.clone();
            let ctx_handle = ctx.clone();
            let time_handle = time.clone();

            #[cfg(target_feature = "atomics")]
            let current_time_bits_handle = current_time_bits.clone();

            // Scratch for one buffer: interleaved samples as the callback writes them, and
            // one channel's worth while deinterleaving into the AudioBuffer.
            let mut temporary_buffer = vec![f32::EQUILIBRIUM; buffer_size_samples];
            let mut temporary_channel_buffer = vec![f32::EQUILIBRIUM; buffer_size_frames];

            #[cfg(target_feature = "atomics")]
            let temporary_channel_array_view: js_sys::Float32Array;
            #[cfg(target_feature = "atomics")]
            {
                let temporary_channel_array = js_sys::ArrayBuffer::new(
                    (std::mem::size_of::<f32>() * buffer_size_frames) as u32,
                );
                temporary_channel_array_view = js_sys::Float32Array::new(&temporary_channel_array);
            }

            let (channels, frames, rate) = (
                config.channels as u32,
                buffer_size_frames as u32,
                config.sample_rate as f32,
            );

            tick_handle
                .write()
                .unwrap()
                .replace(Closure::wrap(Box::new(move || {
                    let now = ctx_handle.current_time();

                    // Keep the shared clock up to date so Stream::now() has a fresh value.
                    #[cfg(target_feature = "atomics")]
                    current_time_bits_handle.store(now.to_bits(), Ordering::Relaxed);

                    // Refill the ring up to LOOKAHEAD_BUFFERS ahead of the clock, a few
                    // buffers per tick at most so a catch-up cannot starve the page.
                    let target = now + LOOKAHEAD_BUFFERS * buffer_time_step_secs;
                    for _ in 0..MAX_BUFFERS_PER_TICK {
                        let when = {
                            let mut cursor = time_handle
                                .write()
                                .expect("Unable to lock the time cursor");
                            // The first tick starts underrun-free: the browser's internal
                            // pipeline latency (baseLatency) plus two buffers of data.
                            if *cursor <= 0.0 {
                                *cursor = now + base_latency_secs + 2.0 * buffer_time_step_secs;
                            }
                            // A late tick (the page's main thread stalled) must not schedule
                            // behind the clock: a buffer whose whole lifetime already elapsed
                            // ends the instant it starts and is never heard, and a cursor that
                            // only repays what it can per tick falls permanently behind while
                            // the clock keeps running. Jump to the next future slot — the
                            // missed time is a dropout, not a backlog.
                            if *cursor < now {
                                *cursor = now + buffer_time_step_secs;
                            }
                            if *cursor >= target {
                                break;
                            }
                            *cursor
                        };

                        // Populate the sample data into an interleaved temporary buffer.
                        {
                            temporary_buffer.fill(f32::EQUILIBRIUM);
                            let len = temporary_buffer.len();
                            let data = temporary_buffer.as_mut_ptr() as *mut ();
                            let mut data = unsafe { Data::from_parts(data, len, sample_format) };
                            match data_callback_handle.lock() {
                                Ok(mut data_callback) => {
                                    // outputLatency can change at runtime, so read it each callback.
                                    let output_latency_secs = js_sys::Reflect::get(
                                        ctx_handle.as_ref(),
                                        &JsValue::from("outputLatency"),
                                    )
                                    .ok()
                                    .and_then(|v| v.as_f64())
                                    .unwrap_or(0.0);
                                    let total_hw_latency_secs = {
                                        let sum = base_latency_secs + output_latency_secs;
                                        if sum.is_finite() {
                                            sum.max(0.0)
                                        } else {
                                            0.0
                                        }
                                    };
                                    let callback = StreamInstant::from_secs_f64(now);
                                    let playback =
                                        StreamInstant::from_secs_f64(when + total_hw_latency_secs);
                                    let timestamp = OutputStreamTimestamp { callback, playback };
                                    let info = OutputCallbackInfo { timestamp };
                                    (data_callback.deref_mut())(&mut data, &info);
                                }
                                Err(_) => {
                                    (error_callback_handle
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner()))(
                                        Error::with_message(
                                            ErrorKind::StreamInvalidated,
                                            "Stream lock poisoned",
                                        ),
                                    );
                                    return;
                                }
                            }
                        }

                        // Deinterleave the sample data into the buffer this slot will play.
                        // We do not reference the audio context buffer directly e.g. getChannelData.
                        // As wasm-bindgen only gives us a copy, not a direct reference.
                        let buffer = match ctx_handle.create_buffer(channels, frames, rate) {
                            Ok(b) => b,
                            Err(_) => {
                                (error_callback_handle
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner()))(
                                    Error::with_message(
                                        ErrorKind::StreamInvalidated,
                                        "Failed to create audio buffer",
                                    ),
                                );
                                return;
                            }
                        };
                        for channel in 0..n_channels {
                            for i in 0..buffer_size_frames {
                                temporary_channel_buffer[i] =
                                    temporary_buffer[n_channels * i + channel];
                            }

                            #[cfg(not(target_feature = "atomics"))]
                            {
                                if buffer
                                    .copy_to_channel(&temporary_channel_buffer, channel as i32)
                                    .is_err()
                                {
                                    (error_callback_handle
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner()))(
                                        Error::with_message(
                                            ErrorKind::StreamInvalidated,
                                            "Failed to copy audio data",
                                        ),
                                    );
                                    return;
                                }
                            }

                            // copyToChannel cannot be directly copied into from a SharedArrayBuffer,
                            // which WASM memory is backed by if the 'atomics' flag is enabled.
                            // This workaround copies the data into an intermediary buffer first.
                            // There's a chance browsers may eventually relax that requirement.
                            // See this issue: https://github.com/WebAudio/web-audio-api/issues/2565
                            #[cfg(target_feature = "atomics")]
                            {
                                temporary_channel_array_view.copy_from(&temporary_channel_buffer);
                                if buffer
                                    .unchecked_ref::<ExternalArrayAudioBuffer>()
                                    .copy_to_channel(&temporary_channel_array_view, channel as i32)
                                    .is_err()
                                {
                                    (error_callback_handle
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner()))(
                                        Error::with_message(
                                            ErrorKind::StreamInvalidated,
                                            "Failed to copy audio data",
                                        ),
                                    );
                                    return;
                                }
                            }
                        }

                        // One source per slot, scheduled at its own time, playing its own buffer.
                        let source = match ctx_handle.create_buffer_source() {
                            Ok(s) => s,
                            Err(_) => {
                                // create_buffer_source is documented not to throw; defensive only.
                                (error_callback_handle
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner()))(
                                    Error::with_message(
                                        ErrorKind::StreamInvalidated,
                                        "Failed to create audio buffer source",
                                    ),
                                );
                                return;
                            }
                        };
                        source.set_buffer(Some(&buffer));
                        if source
                            .connect_with_audio_node(&ctx_handle.destination())
                            .is_err()
                        {
                            (error_callback_handle
                                .lock()
                                .unwrap_or_else(|e| e.into_inner()))(
                                Error::with_message(
                                    ErrorKind::StreamInvalidated,
                                    "Failed to connect audio node",
                                ),
                            );
                            return;
                        }
                        if source.start_with_when(when).is_err() {
                            (error_callback_handle
                                .lock()
                                .unwrap_or_else(|e| e.into_inner()))(
                                Error::with_message(
                                    ErrorKind::StreamInvalidated,
                                    "Failed to start audio buffer source",
                                ),
                            );
                            return;
                        }

                        // Keep track of when the next buffer worth of samples should be played.
                        *time_handle
                            .write()
                            .expect("Unable to lock the time cursor") = when + buffer_time_step_secs;
                    }
                }) as Box<dyn FnMut()>));
        }

        #[cfg(not(target_feature = "atomics"))]
        {
            Ok(Self::Stream {
                ctx,
                tick_closure,
                interval: std::cell::Cell::new(None),
                config,
                buffer_size_frames,
                is_started,
            })
        }

        #[cfg(target_feature = "atomics")]
        {
            let current_time_bits_stream = current_time_bits.clone();
            let (command_tx, mut command_rx) = mpsc::unbounded::<Command>();
            wasm_bindgen_futures::spawn_local(async move {
                let window = web_sys::window().unwrap();
                let mut started = false;
                let mut interval: Option<i32> = None;
                while let Some(cmd) = command_rx.next().await {
                    match cmd {
                        Command::Play => {
                            if ctx.resume().is_err() {
                                error_callback.lock().unwrap_or_else(|e| e.into_inner())(
                                    Error::with_message(
                                        ErrorKind::DeviceNotAvailable,
                                        "Failed to resume audio context",
                                    ),
                                );
                            } else if !started {
                                started = true;
                                interval = Some(start_lookahead_interval(
                                    &window,
                                    &tick_closure,
                                    buffer_size_frames,
                                    config.sample_rate,
                                ));
                            }
                        }
                        Command::Pause => {
                            if ctx.suspend().is_err() {
                                error_callback.lock().unwrap_or_else(|e| e.into_inner())(
                                    Error::with_message(
                                        ErrorKind::DeviceNotAvailable,
                                        "Failed to suspend audio context",
                                    ),
                                );
                            }
                        }
                    }
                }
                // Stream dropped: stop the tick and close the AudioContext on the main thread.
                if let Some(id) = interval {
                    let _ = window.clear_interval_with_handle(id);
                }
                let _ = ctx.close();
            });
            Ok(Self::Stream {
                command_tx,
                current_time_bits: current_time_bits_stream,
                buffer_size_frames,
            })
        }
    }
}

// Without atomics: AudioContext is accessible directly from Stream.
#[cfg(not(target_feature = "atomics"))]
impl Stream {
    /// Return the [`AudioContext`](https://developer.mozilla.org/docs/Web/API/AudioContext) used
    /// by this stream.
    pub fn audio_context(&self) -> &AudioContext {
        &self.ctx
    }
}

impl StreamTrait for Stream {
    fn play(&self) -> Result<(), Error> {
        #[cfg(not(target_feature = "atomics"))]
        {
            let window = web_sys::window().unwrap();
            match self.ctx.resume() {
                Ok(_) => {
                    // Only start the lookahead tick once.
                    if self
                        .is_started
                        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
                        .is_err()
                    {
                        return Ok(());
                    }
                    let id = start_lookahead_interval(
                        &window,
                        &self.tick_closure,
                        self.buffer_size_frames,
                        self.config.sample_rate,
                    );
                    self.interval.set(Some(id));
                    Ok(())
                }
                Err(_) => Err(Error::with_message(
                    ErrorKind::DeviceNotAvailable,
                    "Failed to resume audio context",
                )),
            }
        }
        #[cfg(target_feature = "atomics")]
        self.command_tx.unbounded_send(Command::Play).map_err(|_| {
            Error::with_message(
                ErrorKind::StreamInvalidated,
                "WebAudio context task stopped unexpectedly",
            )
        })
    }

    fn pause(&self) -> Result<(), Error> {
        #[cfg(not(target_feature = "atomics"))]
        {
            match self.ctx.suspend() {
                Ok(_) => Ok(()),
                Err(_) => Err(Error::with_message(
                    ErrorKind::DeviceNotAvailable,
                    "Failed to suspend audio context",
                )),
            }
        }
        #[cfg(target_feature = "atomics")]
        self.command_tx.unbounded_send(Command::Pause).map_err(|_| {
            Error::with_message(
                ErrorKind::StreamInvalidated,
                "WebAudio context task stopped unexpectedly",
            )
        })
    }

    fn now(&self) -> StreamInstant {
        #[cfg(not(target_feature = "atomics"))]
        let t = self.ctx.current_time();
        #[cfg(target_feature = "atomics")]
        let t = f64::from_bits(self.current_time_bits.load(Ordering::Relaxed));
        StreamInstant::from_secs_f64(t)
    }

    fn buffer_size(&self) -> Result<FrameCount, Error> {
        Ok(self.buffer_size_frames as FrameCount)
    }
}

// Without atomics: stop the tick and close the AudioContext synchronously on drop.
#[cfg(not(target_feature = "atomics"))]
impl Drop for Stream {
    fn drop(&mut self) {
        if let Some(id) = self.interval.take() {
            if let Some(window) = web_sys::window() {
                let _ = window.clear_interval_with_handle(id);
            }
        }
        let _ = self.ctx.close();
    }
}
// With atomics: dropping `command_tx` closes the channel, which signals the
// spawn_local task to call ctx.close() on the main thread.

impl Iterator for Devices {
    type Item = Device;

    fn next(&mut self) -> Option<Self::Item> {
        if self.0 {
            self.0 = false;
            Some(Device)
        } else {
            None
        }
    }
}

fn default_input_device() -> Option<Device> {
    // TODO
    None
}

fn default_output_device() -> Option<Device> {
    if Host::is_available() {
        Some(Device)
    } else {
        None
    }
}

// Detects whether WebAudio is available: requires a window context (not a Worker) with an
// AudioContext constructor present.
fn is_webaudio_available() -> bool {
    web_sys::window()
        .and_then(|w| js_sys::Reflect::get(w.as_ref(), &JsValue::from("AudioContext")).ok())
        .is_some_and(|v| v.is_truthy())
}

fn buffer_time_step_secs(buffer_size_frames: usize, sample_rate: SampleRate) -> f64 {
    buffer_size_frames as f64 / sample_rate as f64
}

/// Start the interval that drives the lookahead tick: every half a buffer, so the ring is
/// refilled promptly while each tick stays cheap. Returns the interval id so it can be cleared.
fn start_lookahead_interval(
    window: &web_sys::Window,
    tick: &ClosureHandle,
    buffer_size_frames: usize,
    sample_rate: SampleRate,
) -> i32 {
    let step_ms = (buffer_time_step_secs(buffer_size_frames, sample_rate) * 500.0).ceil() as i32;
    let step_ms = step_ms.clamp(4, 250);
    window
        .set_interval_with_callback_and_timeout_and_arguments_0(
            tick.read()
                .unwrap()
                .as_ref()
                .unwrap()
                .as_ref()
                .unchecked_ref(),
            step_ms,
        )
        .unwrap()
}

#[cfg(target_feature = "atomics")]
#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_name = AudioBuffer)]
    type ExternalArrayAudioBuffer;

    # [wasm_bindgen(catch, method, structural, js_class = "AudioBuffer", js_name = copyToChannel)]
    pub fn copy_to_channel(
        this: &ExternalArrayAudioBuffer,
        source: &js_sys::Float32Array,
        channel_number: i32,
    ) -> Result<(), JsValue>;
}
