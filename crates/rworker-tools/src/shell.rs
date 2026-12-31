//! Shell execution with explicit stdio isolation and process-group cleanup.

use std::collections::BTreeMap;
use std::io;
use std::path::Path;
use std::process::{ExitStatus, Stdio};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use rworker_wire::{ProgressSink, ToolProgressEvent};
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::{Child, Command};
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

/// Default bash timeout: 120 seconds.
pub const DEFAULT_BASH_TIMEOUT_MS: u64 = 120_000;
/// Maximum bash timeout accepted from a tool call: 600 seconds.
pub const MAX_BASH_TIMEOUT_MS: u64 = 600_000;
/// Grace period between SIGTERM and SIGKILL when tearing down a process group.
pub const KILL_GRACE: Duration = Duration::from_secs(2);
/// Maximum bytes buffered in memory per stream (stdout/stderr) to prevent OOM.
pub const MAX_SHELL_CAPTURE_BYTES: usize = 4 * 1024 * 1024;
/// Safety bound when awaiting piped readers after the shell exited.
const READER_GRACE: Duration = Duration::from_secs(5);

/// Result of running a shell command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShellResult {
    pub stdout: String,
    pub stderr: String,
    /// Chronologically interleaved stdout and stderr output.
    pub combined: String,
    /// Bytes dropped beyond [`MAX_SHELL_CAPTURE_BYTES`] across streams.
    pub truncated_bytes: usize,
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub canceled: bool,
}

#[cfg(unix)]
fn shell_program() -> &'static str {
    static SHELL: OnceLock<&'static str> = OnceLock::new();
    *SHELL.get_or_init(|| {
        for candidate in ["/bin/bash", "/usr/bin/bash"] {
            if Path::new(candidate).is_file() {
                return candidate;
            }
        }
        "/bin/sh"
    })
}

#[cfg(windows)]
fn shell_program() -> &'static str {
    "cmd.exe"
}

/// Incremental UTF-8 decoder that carries incomplete trailing multi-byte
/// sequences across read chunk boundaries without producing spurious U+FFFD.
#[derive(Default)]
struct Utf8StreamDecoder {
    pending: Vec<u8>,
}

impl Utf8StreamDecoder {
    fn push(&mut self, bytes: &[u8]) -> String {
        if bytes.is_empty() {
            return String::new();
        }
        let mut combined_buf;
        let slice: &[u8] = if self.pending.is_empty() {
            bytes
        } else {
            combined_buf = Vec::with_capacity(self.pending.len() + bytes.len());
            combined_buf.extend_from_slice(&self.pending);
            combined_buf.extend_from_slice(bytes);
            self.pending.clear();
            &combined_buf
        };

        let mut out = String::with_capacity(slice.len());
        let mut rest = slice;
        while !rest.is_empty() {
            match std::str::from_utf8(rest) {
                Ok(valid) => {
                    out.push_str(valid);
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        // Safety: guaranteed valid UTF-8 by Utf8Error::valid_up_to.
                        let prefix = std::str::from_utf8(&rest[..valid_up_to]).unwrap();
                        out.push_str(prefix);
                    }
                    match err.error_len() {
                        Some(invalid_len) => {
                            out.push('\u{FFFD}');
                            rest = &rest[valid_up_to + invalid_len..];
                        }
                        None => {
                            // Incomplete trailing sequence; save for next read.
                            self.pending.extend_from_slice(&rest[valid_up_to..]);
                            break;
                        }
                    }
                }
            }
        }
        out
    }

    fn finish(&mut self) -> String {
        if self.pending.is_empty() {
            String::new()
        } else {
            self.pending.clear();
            "\u{FFFD}".to_string()
        }
    }
}

#[derive(Default)]
struct CombinedBuffer {
    text: String,
    dropped_bytes: usize,
    max_bytes: usize,
}

impl CombinedBuffer {
    fn new(max_bytes: usize) -> Self {
        Self {
            text: String::new(),
            dropped_bytes: 0,
            max_bytes,
        }
    }

    fn push(&mut self, chunk: &str) {
        if chunk.is_empty() {
            return;
        }
        let remaining = self.max_bytes.saturating_sub(self.text.len());
        if remaining == 0 {
            self.dropped_bytes = self.dropped_bytes.saturating_add(chunk.len());
            return;
        }
        if chunk.len() <= remaining {
            self.text.push_str(chunk);
        } else {
            let cut = floor_char_boundary(chunk, remaining);
            self.text.push_str(&chunk[..cut]);
            self.dropped_bytes = self.dropped_bytes.saturating_add(chunk.len() - cut);
        }
    }
}

fn floor_char_boundary(s: &str, max_bytes: usize) -> usize {
    if max_bytes >= s.len() {
        return s.len();
    }
    let mut idx = max_bytes;
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

struct StreamCapture {
    text: String,
    dropped_bytes: usize,
}

fn spawn_reader<R>(
    mut reader: R,
    call_id: String,
    progress: Option<ProgressSink>,
    combined: Arc<Mutex<CombinedBuffer>>,
    max_stream_bytes: usize,
) -> tokio::task::JoinHandle<io::Result<StreamCapture>>
where
    R: AsyncRead + Unpin + Send + 'static,
{
    tokio::spawn(async move {
        let mut text = String::new();
        let mut dropped_bytes = 0usize;
        let mut decoder = Utf8StreamDecoder::default();
        let mut buf = [0u8; 8192];

        let mut record_chunk = |chunk: &str| {
            if chunk.is_empty() {
                return;
            }
            let remaining = max_stream_bytes.saturating_sub(text.len());
            if remaining == 0 {
                dropped_bytes = dropped_bytes.saturating_add(chunk.len());
            } else if chunk.len() <= remaining {
                text.push_str(chunk);
            } else {
                let cut = floor_char_boundary(chunk, remaining);
                text.push_str(&chunk[..cut]);
                dropped_bytes = dropped_bytes.saturating_add(chunk.len() - cut);
            }

            if let Ok(mut guard) = combined.lock() {
                guard.push(chunk);
            }

            if let Some(sink) = &progress {
                sink(ToolProgressEvent::OutputChunk {
                    call_id: call_id.clone(),
                    chunk: chunk.to_string(),
                });
            }
        };

        loop {
            let n = reader.read(&mut buf).await?;
            if n == 0 {
                break;
            }
            let decoded = decoder.push(&buf[..n]);
            record_chunk(&decoded);
        }
        let trailing = decoder.finish();
        record_chunk(&trailing);

        Ok(StreamCapture {
            text,
            dropped_bytes,
        })
    })
}

fn flatten_join(
    res: Result<io::Result<StreamCapture>, tokio::task::JoinError>,
) -> io::Result<StreamCapture> {
    match res {
        Ok(inner) => inner,
        Err(err) => Err(io::Error::new(io::ErrorKind::Other, err)),
    }
}

#[cfg(unix)]
fn send_group_signal(pgid: i32, signal: i32) {
    if pgid > 0 {
        unsafe {
            libc::kill(-pgid, signal);
        }
    }
}

#[cfg(unix)]
fn group_alive(pgid: i32) -> bool {
    if pgid <= 0 {
        return false;
    }
    let rc = unsafe { libc::kill(-pgid, 0) };
    if rc == 0 {
        return true;
    }
    std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

#[cfg(unix)]
async fn terminate_process_group(
    pid: Option<u32>,
    child: &mut Child,
    status: &mut Option<ExitStatus>,
) -> io::Result<()> {
    let Some(pid) = pid else {
        if status.is_none() {
            *status = Some(child.wait().await?);
        }
        return Ok(());
    };
    let pgid = pid as i32;

    // Graceful SIGTERM to the whole process group (child and grandchildren).
    send_group_signal(pgid, libc::SIGTERM);
    let grace_deadline = Instant::now() + KILL_GRACE;
    while group_alive(pgid) && Instant::now() < grace_deadline {
        if status.is_none() {
            tokio::select! {
                res = child.wait() => { *status = Some(res?); }
                _ = tokio::time::sleep(Duration::from_millis(25)) => {}
            }
        } else {
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    }

    // Escalate to SIGKILL if anything in the group is still alive.
    if group_alive(pgid) {
        send_group_signal(pgid, libc::SIGKILL);
    }
    if status.is_none() {
        *status = Some(child.wait().await?);
    }

    // Wait briefly for the group to be fully reaped so callers observe it gone.
    let reap_deadline = Instant::now() + Duration::from_secs(2);
    while group_alive(pgid) && Instant::now() < reap_deadline {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    Ok(())
}

#[cfg(windows)]
mod windows_job {
    use super::*;
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, JobObjectExtendedLimitInformation, SetInformationJobObject,
        TerminateJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateJobObjectW(
            lpjobattributes: *const core::ffi::c_void,
            lpname: *const u16,
        ) -> HANDLE;
    }

    pub struct Job {
        handle: usize,
    }

    impl Job {
        pub fn new() -> io::Result<Self> {
            unsafe {
                let handle = CreateJobObjectW(std::ptr::null(), std::ptr::null());
                let handle = handle as usize;
                if handle == 0 {
                    return Err(io::Error::last_os_error());
                }
                let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
                info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                let ok = SetInformationJobObject(
                    handle as HANDLE,
                    JobObjectExtendedLimitInformation,
                    &info as *const _ as *const core::ffi::c_void,
                    std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                );
                if ok == 0 {
                    let err = io::Error::last_os_error();
                    CloseHandle(handle as HANDLE);
                    return Err(err);
                }
                Ok(Self { handle })
            }
        }

        pub fn assign_raw(&self, raw_handle: std::os::windows::io::RawHandle) -> io::Result<()> {
            let process_handle = raw_handle as HANDLE;
            let ok = unsafe { AssignProcessToJobObject(self.handle as HANDLE, process_handle) };
            if ok == 0 {
                Err(io::Error::last_os_error())
            } else {
                Ok(())
            }
        }

        pub fn terminate(&self) {
            unsafe {
                TerminateJobObject(self.handle as HANDLE, 1);
            }
        }
    }

    impl Drop for Job {
        fn drop(&mut self) {
            unsafe {
                CloseHandle(self.handle as HANDLE);
            }
        }
    }
}

/// Runs `cmd` with the platform shell in its own process group/job.
///
/// - stdin is explicitly `/dev/null` (`Stdio::null()`)
/// - stdout and stderr are piped, UTF-8 decoded cleanly across chunk boundaries,
///   memory-bounded at [`MAX_SHELL_CAPTURE_BYTES`] per stream, and streamed to `progress`
/// - On Unix prefers `bash` (falling back to `/bin/sh`) with `process_group(0)`
///   and cancellation/timeout sending SIGTERM -> 2s grace -> SIGKILL to `-pgid`.
pub async fn run_shell_command(
    cmd: &str,
    cwd: &Path,
    env: &BTreeMap<String, String>,
    timeout_ms: u64,
    cancel: CancellationToken,
    call_id: &str,
    progress: Option<ProgressSink>,
) -> io::Result<ShellResult> {
    let mut command = Command::new(shell_program());
    #[cfg(unix)]
    {
        command.arg("-c").arg(cmd);
        command.process_group(0);
    }
    #[cfg(windows)]
    {
        command.arg("/C").arg(cmd);
    }
    command.current_dir(cwd);
    command.envs(env);
    command.stdin(Stdio::null());
    command.stdout(Stdio::piped());
    command.stderr(Stdio::piped());

    let mut child = command.spawn()?;

    #[cfg(windows)]
    let mut job = {
        let job = match windows_job::Job::new() {
            Ok(job) => job,
            Err(err) => {
                let _ = child.start_kill();
                return Err(err);
            }
        };
        match child.raw_handle() {
            Some(raw) => {
                if let Err(err) = job.assign_raw(raw) {
                    let _ = child.start_kill();
                    return Err(err);
                }
            }
            None => {
                let _ = child.start_kill();
                return Err(io::Error::new(
                    io::ErrorKind::Other,
                    "child process handle unavailable for job assignment",
                ));
            }
        }
        Some(job)
    };

    let pid = child.id();

    let stdout = match child.stdout.take() {
        Some(stdout) => stdout,
        None => {
            let _ = child.start_kill();
            return Err(io::Error::new(
                io::ErrorKind::Other,
                "child stdout pipe was not captured",
            ));
        }
    };
    let stderr = match child.stderr.take() {
        Some(stderr) => stderr,
        None => {
            let _ = child.start_kill();
            return Err(io::Error::new(
                io::ErrorKind::Other,
                "child stderr pipe was not captured",
            ));
        }
    };

    let combined = Arc::new(Mutex::new(CombinedBuffer::new(
        MAX_SHELL_CAPTURE_BYTES.saturating_mul(2),
    )));
    let out_task = spawn_reader(
        stdout,
        call_id.to_string(),
        progress.clone(),
        Arc::clone(&combined),
        MAX_SHELL_CAPTURE_BYTES,
    );
    let err_task = spawn_reader(
        stderr,
        call_id.to_string(),
        progress,
        Arc::clone(&combined),
        MAX_SHELL_CAPTURE_BYTES,
    );

    let deadline = Instant::now() + Duration::from_millis(timeout_ms);
    let mut status: Option<ExitStatus> = None;
    let mut timed_out = false;
    let mut canceled = false;

    {
        let wait_fut = child.wait();
        tokio::pin!(wait_fut);
        tokio::select! {
            biased;
            _ = cancel.cancelled() => {
                canceled = true;
            }
            _ = tokio::time::sleep_until(deadline) => {
                timed_out = true;
            }
            res = &mut wait_fut => {
                status = Some(res?);
            }
        }
    }

    if canceled || timed_out {
        #[cfg(unix)]
        terminate_process_group(pid, &mut child, &mut status).await?;
        #[cfg(windows)]
        {
            if let Some(job) = job.as_ref() {
                job.terminate();
            }
            if status.is_none() {
                status = Some(child.wait().await?);
            }
            drop(job.take());
        }
    } else if status.is_some() {
        #[cfg(windows)]
        drop(job.take());
    }

    let mut readers = Box::pin(async {
        let out = flatten_join(out_task.await);
        let err = flatten_join(err_task.await);
        (out, err)
    });

    let mut readers_done: Option<(io::Result<StreamCapture>, io::Result<StreamCapture>)> = None;
    if !canceled && !timed_out {
        let remaining = deadline.saturating_duration_since(Instant::now());
        tokio::select! {
            biased;
            _ = cancel.cancelled() => {
                canceled = true;
            }
            _ = tokio::time::sleep(remaining) => {
                timed_out = true;
            }
            joined = &mut readers => {
                readers_done = Some(joined);
            }
        }
        if readers_done.is_none() {
            #[cfg(unix)]
            terminate_process_group(pid, &mut child, &mut status).await?;
            #[cfg(windows)]
            {
                if let Some(job) = job.as_ref() {
                    job.terminate();
                }
                if status.is_none() {
                    status = Some(child.wait().await?);
                }
                drop(job.take());
            }
        }
    }

    let (out_res, err_res) = match readers_done {
        Some(pair) => pair,
        None => match tokio::time::timeout(READER_GRACE, readers).await {
            Ok(pair) => pair,
            Err(_) => (
                Ok(StreamCapture {
                    text: String::new(),
                    dropped_bytes: 0,
                }),
                Ok(StreamCapture {
                    text: String::new(),
                    dropped_bytes: 0,
                }),
            ),
        },
    };
    let stdout_cap = out_res?;
    let stderr_cap = err_res?;

    if status.is_none() {
        status = Some(child.wait().await?);
    }

    let (combined_text, combined_dropped) = match combined.lock() {
        Ok(mut guard) => (std::mem::take(&mut guard.text), guard.dropped_bytes),
        Err(poisoned) => {
            let mut guard = poisoned.into_inner();
            (std::mem::take(&mut guard.text), guard.dropped_bytes)
        }
    };
    let truncated_bytes = stdout_cap
        .dropped_bytes
        .saturating_add(stderr_cap.dropped_bytes)
        .max(combined_dropped);

    Ok(ShellResult {
        stdout: stdout_cap.text,
        stderr: stderr_cap.text,
        combined: combined_text,
        truncated_bytes,
        exit_code: status.and_then(|s| s.code()),
        timed_out,
        canceled,
    })
}
