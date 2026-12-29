//! Shell execution with explicit stdio isolation and process-group cleanup.

use std::collections::BTreeMap;
use std::io;
use std::path::Path;
use std::process::{ExitStatus, Stdio};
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
/// Safety bound when awaiting piped readers after the shell exited.
const READER_GRACE: Duration = Duration::from_secs(5);

/// Result of running a shell command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShellResult {
    pub stdout: String,
    pub stderr: String,
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub canceled: bool,
}

#[cfg(unix)]
fn shell_program() -> &'static str {
    "/bin/sh"
}

#[cfg(windows)]
fn shell_program() -> &'static str {
    "cmd.exe"
}

fn spawn_reader<R>(
    mut reader: R,
    call_id: String,
    progress: Option<ProgressSink>,
) -> tokio::task::JoinHandle<io::Result<Vec<u8>>>
where
    R: AsyncRead + Unpin + Send + 'static,
{
    tokio::spawn(async move {
        let mut collected = Vec::new();
        let mut buf = [0u8; 8192];
        loop {
            let n = reader.read(&mut buf).await?;
            if n == 0 {
                break;
            }
            collected.extend_from_slice(&buf[..n]);
            if let Some(sink) = &progress {
                let chunk = String::from_utf8_lossy(&buf[..n]).into_owned();
                sink(ToolProgressEvent::OutputChunk {
                    call_id: call_id.clone(),
                    chunk,
                });
            }
        }
        Ok(collected)
    })
}

fn flatten_join(res: Result<io::Result<Vec<u8>>, tokio::task::JoinError>) -> io::Result<Vec<u8>> {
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

    // The workspace enables Win32_Foundation, Win32_System_JobObjects and
    // Win32_System_Threading. windows-sys additionally gates CreateJobObjectW
    // behind Win32_Security because of its SECURITY_ATTRIBUTES pointer, which
    // is unused here; bind the kernel32 entry point directly and pass NULL.
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateJobObjectW(
            lpjobattributes: *const core::ffi::c_void,
            lpname: *const u16,
        ) -> HANDLE;
    }

    /// Owns a Windows Job Object configured with KILL_ON_JOB_CLOSE so all
    /// descendant processes are cleaned up when the job is closed or terminated.
    pub struct Job {
        // Stored as an integer so the handle owner stays Send + Sync across
        // await points; converted back to HANDLE for every Win32 call.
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

        /// Terminates every process currently in the job.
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
/// - stdout and stderr are piped and collected (and streamed to `progress`)
/// - On Unix the child gets `process_group(0)` and cancellation/timeout sends
///   SIGTERM to `-pgid`, waits up to 2s, then SIGKILL.
/// - On Windows the child is assigned to a Job Object with
///   `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`; cancellation/timeout calls
///   `TerminateJobObject`, and closing the handle reaps any stragglers.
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

    let out_task = spawn_reader(stdout, call_id.to_string(), progress.clone());
    let err_task = spawn_reader(stderr, call_id.to_string(), progress);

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
        // Child exited cleanly; close the Windows job so any lingering
        // descendants holding pipes are terminated and readers can finish.
        #[cfg(windows)]
        drop(job.take());
    }

    let mut readers = Box::pin(async {
        let out = flatten_join(out_task.await);
        let err = flatten_join(err_task.await);
        (out, err)
    });

    let mut readers_done: Option<(io::Result<Vec<u8>>, io::Result<Vec<u8>>)> = None;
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
            Err(_) => (Ok(Vec::new()), Ok(Vec::new())),
        },
    };
    let stdout_bytes = out_res?;
    let stderr_bytes = err_res?;

    if status.is_none() {
        status = Some(child.wait().await?);
    }

    Ok(ShellResult {
        stdout: String::from_utf8_lossy(&stdout_bytes).into_owned(),
        stderr: String::from_utf8_lossy(&stderr_bytes).into_owned(),
        exit_code: status.and_then(|s| s.code()),
        timed_out,
        canceled,
    })
}
