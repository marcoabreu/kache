//! Whether the machine's CPUs are oversubscribed, and how many slots compiles
//! may fill while they are.
//!
//! The pool has a slot per logical CPU and an unmeasured compile takes one,
//! but a free slot is not a free CPU: other builds, test runs, an editor and
//! rustc's own codegen threads use the same cores. Once more threads are ready
//! to run than there are cores, another compile does not make the build
//! faster; every process on the machine waits longer for a core instead. So,
//! like the memory ceiling in [`super::pressure`], this module keeps a
//! [`Ceiling`] on the slots compiles hold, shared by the wrappers of one cache
//! in `scheduler/load`. Ordinary admission keeps within the lower of the two.
//!
//! Once per [`INTERVAL`], a wrapper admitting a compile reads how many threads
//! wait for a CPU and how long the CPUs sat idle since the last reading. Both
//! are averaged with the earlier intervals ([`WAIT_SMOOTHING`],
//! [`IDLE_SMOOTHING`]). Then:
//!
//! - At least [`WAIT_HIGH`] waiting threads per core, with less than
//!   [`ROOM_FROM`] idle cores: the CPUs are oversubscribed, and the ceiling
//!   falls by an eighth, at least one slot, down to one. While the slots held
//!   are still above the ceiling, it holds instead: the compiles an earlier
//!   fall left running have not finished yet, and falling again would
//!   overshoot.
//! - Fewer than [`WAIT_LOW`] waiting threads per core, or at least
//!   [`ROOM_FROM`] idle cores, while a compile wants more slots than the
//!   ceiling leaves: it grows by half the idle cores or a quarter of itself,
//!   whichever is more, at least one slot, up to the pool.
//! - In between, or with room and no compile held back: it stays.
//!
//! CPUs that are merely busy are not throttled: a build alone on the machine
//! keeps every core working, and its compiles are only held back once their
//! threads queue for the cores.
//!
//! A thread waits for a CPU whatever its priority, and the cores are busy
//! whatever the priority of the threads on them. A compile admitted beside
//! lower-priority work still shares the cores with it: the other work waits
//! behind the compile, or the compile behind it when the system lifts a
//! starved thread, and neither finishes sooner. So every waiting thread counts,
//! and the idle time is the system's own: time no thread of any priority ran.
//!
//! - Windows: the threads that are ready to run but not running, from
//!   `NtQuerySystemInformation(SystemProcessInformation)`, as Task Manager reads
//!   them, leaving out the idle process, whose threads stand ready whenever
//!   the CPUs are busy; idle time from `GetSystemTimes`.
//! - Linux: `procs_running` of `/proc/stat` above the CPU count, an instant
//!   reading like Windows'. Pressure stall information is not used: its
//!   `some` share saturates once one thread waits per core, below the
//!   thresholds. Idle time is the `cpu` line of `/proc/stat`; time waiting
//!   for I/O is idle.
//! - macOS: the one-minute load average above the CPU count, as the system
//!   exposes no current run queue; the host's `HOST_CPU_LOAD_INFO` ticks for
//!   idle time. The average lags by tens of seconds, so the ceiling moves
//!   later there.
//!
//! The readings are the whole machine's, so they are used only while the
//! pool is the machine's CPU count. A process confined to some of the CPUs (an
//! affinity mask, a cgroup quota) cannot tell its share, and keeps its ceiling
//! at the pool, as does a system with no readings.
//!
//! The check is off unless `[cache] scheduler_cpu_load` turns it on.

use std::path::Path;
use std::time::{Duration, SystemTime};

use crate::store::StoreLock;

/// How often the CPUs are read. Compiles start and end over seconds.
pub(crate) const INTERVAL: Duration = Duration::from_secs(1);

/// Threads waiting for a CPU, per core, from which the ceiling falls. Some
/// queueing is the normal state of a busy build machine: on a 16-core machine
/// one to four concurrent `cargo build -j 16`, with nothing else running,
/// averaged 0.15 to 0.8 waiting threads per core (0.25 to 1.6 at the 90th
/// percentile), and the extra CPU time they cost each compile stayed below
/// 10%. Three per core is reached only once other work fills the cores beside
/// the builds.
pub(crate) const WAIT_HIGH: f64 = 3.0;

/// Waiting threads per core below which there is room for another compile:
/// above every builds-only reading, so builds alone are never held back.
/// Between this and [`WAIT_HIGH`] the ceiling holds, so readings near the
/// threshold do not move it up and down.
pub(crate) const WAIT_LOW: f64 = 2.0;

/// Idle cores with which there is room, whatever the waiting threads say: a
/// burst of wakeups queues threads for an instant on a machine with cores to
/// spare.
pub(crate) const ROOM_FROM: f64 = 1.0;

/// Weight of the newest interval in the averaged idle cores.
pub(crate) const IDLE_SMOOTHING: f64 = 0.5;

/// Weight of the newest reading in the averaged waiting threads. A reading is
/// one instant, so it counts less than a second of idle time.
pub(crate) const WAIT_SMOOTHING: f64 = 0.25;

/// Longest interval whose readings still say something about now. A
/// longer one, when no compile asked for a while, averages a past load in.
pub(crate) const STALE: Duration = Duration::from_secs(5);

thread_local! {
    static INVOCATION_ENABLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `[cache] scheduler_cpu_load` for one synchronous request. Machine
/// readings are shared; a client's opt-out stays with its invocation.
pub(crate) struct InvocationLoadScope {
    previous: bool,
    _thread: std::marker::PhantomData<std::rc::Rc<()>>,
}

impl InvocationLoadScope {
    pub(crate) fn enter(enabled: bool) -> Self {
        Self {
            previous: INVOCATION_ENABLED.with(|slot| slot.replace(enabled)),
            _thread: std::marker::PhantomData,
        }
    }
}

impl Drop for InvocationLoadScope {
    fn drop(&mut self) {
        INVOCATION_ENABLED.with(|slot| slot.set(self.previous));
    }
}

/// A reading of the machine's CPUs: cumulative CPU time in the system's own
/// unit, the threads waiting for a CPU now, and the logical CPUs it covers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Counters {
    pub(crate) idle: u64,
    pub(crate) total: u64,
    pub(crate) waiting: f64,
    pub(crate) cpus: u32,
}

// The readings a test gives its own thread. A test reads none unless it
// asks: slot-count fixtures must not depend on the host's load.
#[cfg(test)]
thread_local! {
    static FORCED: std::cell::Cell<Option<Option<Counters>>> =
        const { std::cell::Cell::new(Some(None)) };
}

/// Pin the readings this thread takes; `None` reads the machine.
#[cfg(test)]
pub(crate) fn force(counters: Option<Option<Counters>>) {
    FORCED.with(|forced| forced.set(counters));
}

fn counters() -> Option<Counters> {
    #[cfg(test)]
    if let Some(counters) = FORCED.with(std::cell::Cell::get) {
        return counters;
    }
    read_counters()
}

/// The most slots compiles may hold, as the readings so far have moved it,
/// and the reading the next interval starts from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Ceiling {
    slots: u32,
    /// The machine's CPU count, the pool the ceiling is for.
    cpus: u32,
    /// When the counters below were read, in milliseconds since the epoch.
    at: u64,
    idle: u64,
    total: u64,
    /// Averaged idle cores in thousandths; none before a whole interval.
    idle_avg: Option<u32>,
    /// Averaged waiting threads per core in thousandths; none before a whole
    /// interval.
    wait_avg: Option<u32>,
}

/// `latest` averaged into `before` (thousandths) with weight `weight`.
fn average(before: Option<u32>, latest: f64, weight: f64) -> f64 {
    before.map_or(latest, |thousandths| {
        f64::from(thousandths) / 1000.0 * (1.0 - weight) + latest * weight
    })
}

fn thousandths(value: f64) -> u32 {
    (value * 1000.0).round() as u32
}

impl Ceiling {
    /// Whether an interval has passed since the last reading. A clock that
    /// went back ends the interval too.
    fn due(self, now: u64) -> bool {
        now.checked_sub(self.at)
            .is_none_or(|elapsed| elapsed >= INTERVAL.as_millis() as u64)
    }

    /// The ceiling after reading `counters` at `now`, from `before`, the
    /// stored one. The pool is the CPUs the counters cover. `demand` counts
    /// the slots held and wanted, the waiting compile's included; it is
    /// asked only when the ceiling may move.
    ///
    /// Without a stored ceiling for this many CPUs, the whole pool: nothing
    /// says the CPUs are oversubscribed yet. An interval the counters cannot
    /// measure (a reboot or a wrap set them back, the clock went back, or no
    /// compile asked for longer than [`STALE`]) keeps the ceiling and starts a
    /// new interval from `now`.
    pub(crate) fn advance(
        before: Option<Self>,
        counters: Counters,
        now: u64,
        demand: impl FnOnce() -> (u32, u32),
    ) -> Self {
        let pool = counters.cpus;
        let restart = |slots| Self {
            slots,
            cpus: pool,
            at: now,
            idle: counters.idle,
            total: counters.total,
            idle_avg: None,
            wait_avg: None,
        };
        let Some(before) = before.filter(|before| before.cpus == pool) else {
            return restart(pool.max(1));
        };
        if !before.due(now) {
            return before;
        }
        let measured = (
            now.checked_sub(before.at)
                .filter(|elapsed| *elapsed <= STALE.as_millis() as u64),
            counters.idle.checked_sub(before.idle),
            counters.total.checked_sub(before.total),
        );
        let (Some(_), Some(idle), Some(total)) = measured else {
            return restart(before.slots);
        };
        if total == 0 {
            // Too short for the counters to tick: the interval goes on.
            return before;
        }
        let pool_f = f64::from(pool);
        let waiting = counters.waiting.max(0.0) / pool_f;
        let idle_avg = average(
            before.idle_avg,
            idle.min(total) as f64 / total as f64 * pool_f,
            IDLE_SMOOTHING,
        );
        let wait_avg = average(before.wait_avg, waiting, WAIT_SMOOTHING);
        let (held, wanted) = demand();
        Self {
            slots: next_slots(before.slots, idle_avg, wait_avg, held, wanted, pool),
            cpus: pool,
            at: now,
            idle: counters.idle,
            total: counters.total,
            idle_avg: Some(thousandths(idle_avg)),
            wait_avg: Some(thousandths(wait_avg)),
        }
    }

    fn parse(text: &str) -> Option<Self> {
        let mut fields = text.split_whitespace();
        let slots = fields.next()?.parse().ok().filter(|slots| *slots > 0)?;
        let cpus = fields.next()?.parse().ok()?;
        let at = fields.next()?.parse().ok()?;
        let idle = fields.next()?.parse().ok()?;
        let total = fields.next()?.parse().ok()?;
        let idle_avg = optional(fields.next()?)?;
        let wait_avg = optional(fields.next()?)?;
        Some(Self {
            slots,
            cpus,
            at,
            idle,
            total,
            idle_avg,
            wait_avg,
        })
    }

    fn render(self) -> String {
        fn optional<T: ToString>(value: Option<T>) -> String {
            value.map_or_else(|| "-".to_string(), |value| value.to_string())
        }
        format!(
            "{} {} {} {} {} {} {}",
            self.slots,
            self.cpus,
            self.at,
            self.idle,
            self.total,
            optional(self.idle_avg),
            optional(self.wait_avg)
        )
    }
}

/// An optional field of a stored ceiling: `-` or a number.
fn optional<T: std::str::FromStr>(field: &str) -> Option<Option<T>> {
    match field {
        "-" => Some(None),
        value => Some(Some(value.parse().ok()?)),
    }
}

/// The ceiling after an interval with `idle` averaged idle cores and
/// `waiting` averaged waiting threads per core, while `held` slots are held and
/// `wanted` are wanted, from `current`. See the module documentation.
pub(crate) fn next_slots(
    current: u32,
    idle: f64,
    waiting: f64,
    held: u32,
    wanted: u32,
    pool: u32,
) -> u32 {
    if waiting >= WAIT_HIGH && idle < ROOM_FROM {
        if held > current {
            return current;
        }
        return current.saturating_sub((current / 8).max(1)).max(1);
    }
    if (waiting < WAIT_LOW || idle >= ROOM_FROM) && wanted > current {
        let step = ((idle / 2.0) as u32).max(current / 4).max(1);
        return current.saturating_add(step).min(pool);
    }
    current
}

/// The ceiling for this wrapper's pool of `pool` slots under the cache's
/// scheduler `root`, or `None` when the check is off or the pool is not the
/// machine's CPU count. `demand` is as for [`Ceiling::advance`].
pub(crate) fn ceiling_observed(
    root: &Path,
    pool: u32,
    demand: impl FnOnce() -> (u32, u32),
) -> Option<u32> {
    if !INVOCATION_ENABLED.with(std::cell::Cell::get) {
        return None;
    }
    shared(
        root,
        pool,
        super::queue::millis(SystemTime::now()),
        counters,
        demand,
    )
}

/// Read the ceiling stored under `root` and, once an interval has passed,
/// move it by a new reading from `read`. The update happens under
/// `load.lock`, from a record read under it, so two wrappers never measure
/// the same interval. When that lock is busy, another wrapper is taking the
/// reading, and the stored ceiling stands. A ceiling that grew wakes the
/// waiters. A record or a reading for another CPU count than `pool` is not
/// this wrapper's: `None`.
pub(crate) fn shared(
    root: &Path,
    pool: u32,
    now: u64,
    read: impl FnOnce() -> Option<Counters>,
    demand: impl FnOnce() -> (u32, u32),
) -> Option<u32> {
    let path = root.join("load");
    let before = stored(&path);
    if let Some(before) = before
        && !before.due(now)
    {
        return (before.cpus == pool).then_some(before.slots);
    }
    let counters = read().filter(|counters| counters.cpus == pool)?;
    let Ok(Some(_lock)) = StoreLock::try_acquire(&root.join("load.lock")) else {
        return Some(
            before
                .filter(|before| before.cpus == pool)
                .map_or(pool, |before| before.slots),
        );
    };
    let before = stored(&path);
    let after = Ceiling::advance(before, counters, now, demand);
    if before != Some(after) {
        if let Err(error) =
            crate::atomic::atomic_replace_deferrable(&path, after.render().as_bytes(), false)
        {
            tracing::debug!("CPU load ceiling not stored: {error:#}");
        }
        if before.is_some_and(|before| after.slots > before.slots) {
            super::permit_wait::notify(root);
        }
    }
    Some(after.slots)
}

fn stored(path: &Path) -> Option<Ceiling> {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|text| Ceiling::parse(&text))
}

/// The aggregate `cpu` line of `/proc/stat` in clock ticks, the CPUs listed after
/// it, and the runnable tasks beyond them. Guest time is already in user and
/// nice time, so only the first eight fields count. `procs_running` counts the
/// running tasks too, so the waiting ones are those above the CPU count.
#[cfg(any(test, target_os = "linux"))]
pub(crate) fn proc_stat_counters(text: &str) -> Option<Counters> {
    let fields = text
        .lines()
        .next()?
        .strip_prefix("cpu ")?
        .split_whitespace()
        .take(8)
        .map(str::parse)
        .collect::<Result<Vec<u64>, _>>()
        .ok()?;
    // user nice system idle iowait irq softirq steal
    let idle = fields
        .get(3)?
        .checked_add(fields.get(4).copied().unwrap_or(0))?;
    let total = fields
        .iter()
        .try_fold(0u64, |sum, field| sum.checked_add(*field))?;
    let cpus = text
        .lines()
        .filter(|line| {
            line.strip_prefix("cpu")
                .is_some_and(|rest| rest.starts_with(|c: char| c.is_ascii_digit()))
        })
        .count();
    let cpus = u32::try_from(cpus).ok()?;
    let running: u32 = text
        .lines()
        .find_map(|line| line.strip_prefix("procs_running "))?
        .trim()
        .parse()
        .ok()?;
    Some(Counters {
        idle,
        total,
        waiting: f64::from(running.saturating_sub(cpus)),
        cpus,
    })
}

#[cfg(target_os = "linux")]
fn read_counters() -> Option<Counters> {
    proc_stat_counters(&std::fs::read_to_string("/proc/stat").ok()?)
}

#[cfg(windows)]
fn read_counters() -> Option<Counters> {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{
        ALL_PROCESSOR_GROUPS, GetActiveProcessorCount, GetSystemTimes,
    };
    let zero = FILETIME {
        dwLowDateTime: 0,
        dwHighDateTime: 0,
    };
    let (mut idle, mut kernel, mut user) = (zero, zero, zero);
    // SAFETY: three valid, writable FILETIMEs.
    if unsafe { GetSystemTimes(&mut idle, &mut kernel, &mut user) } == 0 {
        return None;
    }
    let ticks =
        |time: FILETIME| (u64::from(time.dwHighDateTime) << 32) | u64::from(time.dwLowDateTime);
    // SAFETY: no pointers; counts the CPUs of every processor group, the
    // ones GetSystemTimes sums.
    let cpus = unsafe { GetActiveProcessorCount(ALL_PROCESSOR_GROUPS) };
    Some(Counters {
        idle: ticks(idle),
        // Kernel time includes the idle time.
        total: ticks(kernel).checked_add(ticks(user))?,
        waiting: f64::from(windows_ready_threads()?),
        cpus,
    })
}

/// The `KTHREAD_STATE`s of a thread that is ready to run but is not running:
/// `Ready`, `Standby` (picked to run next on a processor) and `DeferredReady`.
#[cfg(windows)]
const THREAD_READY: [u32; 3] = [1, 3, 7];

/// The threads of every process that are ready to run but not running, from a
/// `SystemProcessInformation` snapshot. It lists every thread of the machine
/// and needs no privileges.
#[cfg(windows)]
fn windows_ready_threads() -> Option<u32> {
    use windows_sys::Wdk::System::SystemInformation::{
        NtQuerySystemInformation, SystemProcessInformation,
    };
    use windows_sys::Win32::Foundation::STATUS_INFO_LENGTH_MISMATCH;
    // Processes and threads can start between asking for the size and
    // taking the snapshot.
    const SLACK: usize = 64 * 1024;
    let mut buffer: Vec<u64> = vec![0; 256 * 1024 / 8];
    for _ in 0..4 {
        let size = u32::try_from(buffer.len() * 8).ok()?;
        let mut needed = 0;
        // SAFETY: the buffer is valid for writes of `size` bytes.
        let status = unsafe {
            NtQuerySystemInformation(
                SystemProcessInformation,
                buffer.as_mut_ptr().cast(),
                size,
                &mut needed,
            )
        };
        if status == STATUS_INFO_LENGTH_MISMATCH {
            let bytes = (needed as usize).max(size as usize) + SLACK;
            buffer.resize(bytes.div_ceil(8), 0);
            continue;
        }
        // Success codes are not negative.
        if status < 0 {
            return None;
        }
        let len = (needed as usize).min(size as usize);
        // SAFETY: the bytes of a u64 are initialized; `len` is within them.
        let bytes = unsafe { std::slice::from_raw_parts(buffer.as_ptr().cast::<u8>(), len) };
        return Some(ready_in_snapshot(bytes));
    }
    None
}

/// Ready threads in a `SystemProcessInformation` snapshot: a chain of
/// `SYSTEM_PROCESS_INFORMATION` entries, each followed by one
/// `SYSTEM_THREAD_INFORMATION` per thread. A truncated entry ends the count.
/// The idle process (process ID 0) is left out: it has a thread per CPU that
/// stands ready whenever that CPU runs something else, which would add about
/// one waiting thread per core to any busy machine.
#[cfg(windows)]
fn ready_in_snapshot(bytes: &[u8]) -> u32 {
    use windows_sys::Win32::System::WindowsProgramming::{
        SYSTEM_PROCESS_INFORMATION, SYSTEM_THREAD_INFORMATION,
    };
    let mut ready = 0;
    let mut offset = 0usize;
    // SAFETY: both structures are plain data, valid for any bit pattern.
    while let Some(process) = unsafe { read_at::<SYSTEM_PROCESS_INFORMATION>(bytes, offset) } {
        let threads_at = offset + size_of::<SYSTEM_PROCESS_INFORMATION>();
        let idle_process = process.UniqueProcessId.is_null();
        ready += (0..process.NumberOfThreads as usize)
            .map_while(|i| {
                let at = threads_at + i * size_of::<SYSTEM_THREAD_INFORMATION>();
                // SAFETY: as above.
                unsafe { read_at::<SYSTEM_THREAD_INFORMATION>(bytes, at) }
            })
            .filter(|thread| !idle_process && THREAD_READY.contains(&thread.ThreadState))
            .count() as u32;
        match offset.checked_add(process.NextEntryOffset as usize) {
            Some(next) if process.NextEntryOffset != 0 => offset = next,
            _ => break,
        }
    }
    ready
}

/// A `T` at `offset` in `bytes`, if it fits.
///
/// # Safety
///
/// `T` must be valid for any bit pattern.
#[cfg(windows)]
unsafe fn read_at<T: Copy>(bytes: &[u8], offset: usize) -> Option<T> {
    let end = offset.checked_add(size_of::<T>())?;
    let bytes = bytes.get(offset..end)?;
    // SAFETY: `bytes` holds a `T`, read without regard to alignment.
    Some(unsafe { bytes.as_ptr().cast::<T>().read_unaligned() })
}

#[cfg(target_os = "macos")]
fn read_counters() -> Option<Counters> {
    use std::sync::OnceLock;
    // One send right for the process: each call to mach_host_self adds one.
    static HOST: OnceLock<libc::mach_port_t> = OnceLock::new();
    // SAFETY: takes no arguments and returns the host's name port.
    #[allow(deprecated)] // libc points at the mach2 crate; one call needs no new dependency.
    let host = *HOST.get_or_init(|| unsafe { libc::mach_host_self() });
    let mut info = libc::host_cpu_load_info {
        cpu_ticks: [0; libc::CPU_STATE_MAX as usize],
    };
    let mut count = libc::HOST_CPU_LOAD_INFO_COUNT;
    // SAFETY: `info` is a host_cpu_load_info and `count` its size in
    // integers, as HOST_CPU_LOAD_INFO writes.
    let rc = unsafe {
        libc::host_statistics(
            host,
            libc::HOST_CPU_LOAD_INFO,
            (&raw mut info).cast(),
            &raw mut count,
        )
    };
    if rc != libc::KERN_SUCCESS {
        return None;
    }
    let [user, system, idle, nice] = info.cpu_ticks.map(u64::from);
    // SAFETY: sysconf takes no pointers.
    let cpus = u32::try_from(unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) }).ok()?;
    let mut load = [0.0f64; 1];
    // SAFETY: `load` has room for the one average asked for.
    if unsafe { libc::getloadavg(load.as_mut_ptr(), 1) } != 1 {
        return None;
    }
    Some(Counters {
        idle,
        total: user + system + idle + nice,
        waiting: macos_waiting(load[0], cpus),
        cpus,
    })
}

/// Threads waiting for a CPU from macOS's one-minute load average, which
/// counts the running threads too.
#[cfg(any(test, target_os = "macos"))]
pub(crate) fn macos_waiting(load: f64, cpus: u32) -> f64 {
    (load - f64::from(cpus)).max(0.0)
}

#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
fn read_counters() -> Option<Counters> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A time well after the epoch, as a wrapper's clock reads.
    const T: u64 = 1_700_000_000_000;
    const SECOND: u64 = 1_000;

    /// A stored ceiling of `slots` on 28 CPUs.
    fn ceiling(
        slots: u32,
        at: u64,
        idle: u64,
        total: u64,
        idle_avg: Option<u32>,
        wait_avg: Option<u32>,
    ) -> Ceiling {
        on(28, slots, at, idle, total, idle_avg, wait_avg)
    }

    fn on(
        cpus: u32,
        slots: u32,
        at: u64,
        idle: u64,
        total: u64,
        idle_avg: Option<u32>,
        wait_avg: Option<u32>,
    ) -> Ceiling {
        Ceiling {
            slots,
            cpus,
            at,
            idle,
            total,
            idle_avg,
            wait_avg,
        }
    }

    fn counters(idle: u64, total: u64, waiting: f64, cpus: u32) -> Counters {
        Counters {
            idle,
            total,
            waiting,
            cpus,
        }
    }

    fn no_demand() -> (u32, u32) {
        panic!("the ceiling cannot move, so the slots held are not counted")
    }

    #[test]
    fn the_constants_are_the_documented_ones() {
        assert_eq!(INTERVAL, Duration::from_secs(1));
        assert_eq!(STALE, Duration::from_secs(5));
        assert_eq!(WAIT_HIGH, 3.0);
        assert_eq!(WAIT_LOW, 2.0);
        assert_eq!(ROOM_FROM, 1.0);
        assert_eq!(IDLE_SMOOTHING, 0.5);
        assert_eq!(WAIT_SMOOTHING, 0.25);
    }

    #[test]
    fn oversubscribed_cpus_cut_an_eighth_down_to_one_slot() {
        assert_eq!(next_slots(28, 0.0, 3.0, 28, 29, 28), 25, "28 less 3");
        assert_eq!(next_slots(16, 0.99, 6.0, 2, 3, 28), 14);
        assert_eq!(
            next_slots(15, 0.0, 4.0, 15, 16, 28),
            14,
            "an eighth rounds down"
        );
        assert_eq!(next_slots(7, 0.0, 4.0, 7, 8, 28), 6, "at least one slot");
        assert_eq!(next_slots(2, 0.0, 4.0, 0, 1, 28), 1);
        assert_eq!(next_slots(1, 0.0, 4.0, 1, 2, 28), 1, "never below one");
        let mut slots = 28;
        let mut cuts = 0;
        while slots > 1 {
            slots = next_slots(slots, 0.0, 5.0, 0, 1, 28);
            cuts += 1;
        }
        assert_eq!(
            cuts, 19,
            "an oversubscribed 28-core machine reaches one slot"
        );
    }

    #[test]
    fn a_cut_waits_for_the_slots_held_above_it() {
        assert_eq!(next_slots(20, 0.0, 4.0, 21, 22, 28), 20, "draining: held");
        assert_eq!(
            next_slots(20, 0.0, 4.0, 20, 21, 28),
            18,
            "drained: cut again"
        );
    }

    #[test]
    fn busy_cpus_without_a_queue_are_not_throttled() {
        assert_eq!(
            next_slots(16, 0.0, 2.99, 16, 17, 16),
            16,
            "full, a few threads waiting: holds"
        );
        assert_eq!(next_slots(16, 0.0, 0.0, 16, 17, 16), 16, "at most the pool");
        assert_eq!(
            next_slots(8, 0.0, 0.0, 8, 9, 16),
            10,
            "full, nothing waiting: a quarter more"
        );
        assert_eq!(
            next_slots(8, 1.0, 9.0, 8, 9, 16),
            10,
            "a queue with a core idle is a burst of wakeups: room"
        );
        assert_eq!(
            next_slots(8, 1.0, 9.0, 8, 8, 16),
            8,
            "room, nobody held back"
        );
        assert_eq!(next_slots(8, 0.99, 9.0, 8, 9, 16), 7);
        assert_eq!(next_slots(8, 0.99, 2.5, 8, 9, 16), 8, "neither: holds");
    }

    #[test]
    fn a_short_queue_grows_it_only_for_a_compile_it_holds_back() {
        assert_eq!(
            next_slots(14, 14.0, 0.0, 14, 15, 28),
            21,
            "half the idle cores"
        );
        assert_eq!(
            next_slots(14, 1.0, 1.99, 14, 15, 28),
            17,
            "a quarter of itself"
        );
        assert_eq!(next_slots(2, 0.0, 0.0, 2, 3, 28), 3, "at least one");
        assert_eq!(
            next_slots(14, 3.9, 0.0, 14, 15, 28),
            17,
            "half the idle rounds down"
        );
        assert_eq!(
            next_slots(26, 20.0, 0.0, 26, 27, 28),
            28,
            "at most the pool"
        );
        assert_eq!(
            next_slots(14, 14.0, 0.0, 13, 14, 28),
            14,
            "room in the ceiling: no growth"
        );
        assert_eq!(
            next_slots(14, 0.0, 2.0, 14, 15, 28),
            14,
            "the low bound holds"
        );
        assert_eq!(next_slots(14, 0.0, 2.99, 14, 15, 28), 14, "between: holds");
    }

    #[test]
    fn a_first_reading_starts_at_the_whole_pool() {
        for cpus in [1, 2, 28] {
            assert_eq!(
                Ceiling::advance(None, counters(5, 10, 3.0, cpus), T, no_demand),
                on(cpus, cpus, T, 5, 10, None, None),
                "{cpus} CPUs"
            );
        }
        assert_eq!(
            Ceiling::advance(
                Some(on(28, 3, T, 0, 0, Some(9), Some(9))),
                counters(5, 10, 0.0, 8),
                T + SECOND,
                no_demand
            ),
            on(8, 8, T + SECOND, 5, 10, None, None),
            "a ceiling for another CPU count is no record"
        );
    }

    #[test]
    fn a_reading_within_the_interval_changes_nothing() {
        let before = ceiling(9, T, 100, 1_000, Some(2_000), Some(700));
        let early = T + SECOND - 1;
        assert_eq!(
            Ceiling::advance(
                Some(before),
                counters(100, 1_100, 99.0, 28),
                early,
                no_demand
            ),
            before
        );
        assert!(!before.due(early));
        assert!(before.due(T + SECOND));
        assert!(
            before.due(T - 1),
            "a clock that went back ends the interval"
        );
    }

    #[test]
    fn queued_and_quiet_intervals_move_the_ceiling() {
        let before = ceiling(14, T, 1_000, 10_000, None, None);
        let after = |idle, waiting| {
            Ceiling::advance(
                Some(before),
                counters(idle, 12_000, waiting, 28),
                T + SECOND,
                || (14, 15),
            )
        };
        assert_eq!(
            after(1_000, 84.0),
            ceiling(13, T + SECOND, 1_000, 12_000, Some(0), Some(3_000)),
            "three threads waiting per core: 14 less one"
        );
        assert_eq!(
            after(1_000, 0.0),
            ceiling(17, T + SECOND, 1_000, 12_000, Some(0), Some(0)),
            "busy without a queue: a quarter more"
        );
        assert_eq!(
            after(2_000, 0.0),
            ceiling(21, T + SECOND, 2_000, 12_000, Some(14_000), Some(0)),
            "half the 28 cores idle: grows by 7"
        );
        assert_eq!(
            after(1_000, -3.0).wait_avg,
            Some(0),
            "a reading below zero is no queue"
        );
    }

    #[test]
    fn waiting_threads_are_averaged_with_earlier_readings() {
        // Six threads waiting per core before, none since: a quarter of each
        // new reading counts, so the queue drains from the average slowly.
        let mut current = ceiling(10, T, 0, 0, Some(0), Some(6_000));
        let mut seen = Vec::new();
        for second in 1..=5 {
            let slots = current.slots;
            current = Ceiling::advance(
                Some(current),
                counters(0, 2_800 * second, 0.0, 28),
                T + second * SECOND,
                || (slots, slots + 1),
            );
            seen.push(current.slots);
            if second <= 3 {
                assert_eq!(
                    current.wait_avg,
                    [Some(4_500), Some(3_375), Some(2_531)][second as usize - 1]
                );
            }
        }
        assert_eq!(
            seen,
            [9, 8, 8, 10, 12],
            "cut while the average is at least three threads per core, grown once below two"
        );
        // Idle above the total (the counters rounding apart) is all idle.
        let over = Ceiling::advance(
            Some(ceiling(10, T, 0, 0, None, None)),
            counters(3_000, 2_800, 0.0, 28),
            T + SECOND,
            || (10, 11),
        );
        assert_eq!((over.slots, over.idle_avg), (24, Some(28_000)));
        let averaged = Ceiling::advance(
            Some(ceiling(10, T, 0, 0, Some(4_000), None)),
            counters(0, 2_800, 0.0, 28),
            T + SECOND,
            || (10, 10),
        );
        assert_eq!(
            averaged.idle_avg,
            Some(2_000),
            "the newest second counts half"
        );
    }

    #[test]
    fn an_interval_that_cannot_be_measured_keeps_the_ceiling_and_restarts() {
        let before = ceiling(6, T, 500, 1_000, Some(3_000), Some(600));
        let restarted = |idle, total, now| ceiling(6, now, idle, total, None, None);
        let late = T + 5 * SECOND + 1;
        assert_eq!(
            Ceiling::advance(Some(before), counters(500, 9_000, 0.0, 28), late, no_demand),
            restarted(500, 9_000, late),
            "stale: a busy past says nothing about now"
        );
        let in_time = Ceiling::advance(
            Some(before),
            counters(500, 9_000, 0.0, 28),
            T + 5 * SECOND,
            || (6, 6),
        );
        assert_eq!(
            (in_time.slots, in_time.idle_avg, in_time.wait_avg),
            (6, Some(1_500), Some(450)),
            "the stale bound itself still counts"
        );
        assert_eq!(
            Ceiling::advance(
                Some(before),
                counters(499, 9_000, 0.0, 28),
                T + SECOND,
                no_demand
            ),
            restarted(499, 9_000, T + SECOND),
            "idle went back"
        );
        assert_eq!(
            Ceiling::advance(
                Some(before),
                counters(600, 999, 0.0, 28),
                T + SECOND,
                no_demand
            ),
            restarted(600, 999, T + SECOND),
            "total went back"
        );
        assert_eq!(
            Ceiling::advance(
                Some(before),
                counters(600, 9_000, 0.0, 28),
                T - 1,
                no_demand
            ),
            restarted(600, 9_000, T - 1),
            "the clock went back"
        );
        assert_eq!(
            Ceiling::advance(
                Some(before),
                counters(500, 1_000, 0.0, 28),
                T + SECOND,
                no_demand
            ),
            before,
            "no tick yet: the interval goes on"
        );
    }

    #[test]
    fn a_ceiling_round_trips_and_rejects_garbage() {
        for value in [
            on(1, 1, 0, 0, 0, None, None),
            ceiling(14, T, 123, 4_567, Some(890), Some(12)),
            ceiling(14, T, 123, 4_567, None, Some(12)),
            on(
                u32::MAX,
                u32::MAX,
                u64::MAX,
                u64::MAX,
                u64::MAX,
                Some(u32::MAX),
                Some(u32::MAX),
            ),
        ] {
            assert_eq!(Ceiling::parse(&value.render()), Some(value));
        }
        assert_eq!(
            on(2, 3, 4, 5, 6, Some(7), Some(8)).render(),
            "3 2 4 5 6 7 8"
        );
        assert_eq!(on(2, 3, 4, 5, 6, None, None).render(), "3 2 4 5 6 - -");
        for garbage in [
            "",
            "3",
            "3 2",
            "3 2 4",
            "3 2 4 5",
            "3 2 4 5 6",
            "3 2 4 5 6 -",
            "0 2 4 5 6 - -",
            "x 2 4 5 6 - -",
            "3 x 4 5 6 - -",
            "3 2 x 5 6 - -",
            "3 2 4 x 6 - -",
            "3 2 4 5 x - -",
            "3 2 4 5 6 x -",
            "3 2 4 5 6 - x",
            "-1 2 4 5 6 - -",
        ] {
            assert_eq!(Ceiling::parse(garbage), None, "{garbage:?}");
        }
    }

    #[test]
    fn wrappers_share_one_reading_per_interval() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let record = root.join("load");
        assert_eq!(
            shared(root, 8, T, || Some(counters(0, 0, 0.0, 8)), no_demand),
            Some(8),
            "the whole pool to start"
        );
        assert_eq!(stored(&record), Some(on(8, 8, T, 0, 0, None, None)));
        assert_eq!(
            shared(root, 8, T + SECOND - 1, || panic!("not due"), no_demand),
            Some(8),
            "within the interval nobody reads the CPUs"
        );
        assert_eq!(
            shared(
                root,
                8,
                T + SECOND,
                || Some(counters(0, 800, 24.0, 8)),
                || (8, 9)
            ),
            Some(7),
            "three threads waiting per core: 8 less one"
        );
        assert_eq!(
            stored(&record),
            Some(on(8, 7, T + SECOND, 0, 800, Some(0), Some(3_000)))
        );
        std::fs::write(&record, "garbage").unwrap();
        assert_eq!(
            shared(
                root,
                8,
                T + 2 * SECOND,
                || Some(counters(0, 0, 0.0, 8)),
                no_demand
            ),
            Some(8),
            "garbage starts over"
        );
    }

    #[test]
    fn a_pool_that_is_not_the_machines_cpus_keeps_out() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        assert_eq!(
            shared(root, 4, T, || Some(counters(0, 0, 0.0, 8)), no_demand),
            None
        );
        assert_eq!(shared(root, 4, T, || None, no_demand), None, "no readings");
        assert!(!root.join("load").exists(), "nothing stored");
        assert_eq!(
            shared(root, 8, T, || Some(counters(0, 0, 0.0, 8)), no_demand),
            Some(8)
        );
        assert_eq!(
            shared(root, 4, T + 1, || panic!("not due"), no_demand),
            None,
            "a confined wrapper does not use the machine's ceiling"
        );
        assert_eq!(
            shared(
                root,
                4,
                T + SECOND,
                || Some(counters(0, 0, 0.0, 8)),
                no_demand
            ),
            None
        );
        assert_eq!(
            stored(&root.join("load")),
            Some(on(8, 8, T, 0, 0, None, None))
        );
    }

    #[test]
    fn a_busy_writer_lock_uses_the_stored_ceiling() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let lock = StoreLock::try_acquire(&root.join("load.lock"))
            .unwrap()
            .unwrap();
        assert_eq!(
            shared(root, 8, T, || Some(counters(0, 0, 0.0, 8)), no_demand),
            Some(8),
            "nothing stored yet: the start"
        );
        assert!(!root.join("load").exists());
        let low = on(8, 2, T, 0, 0, None, None);
        std::fs::write(root.join("load"), low.render()).unwrap();
        let quiet = || Some(counters(800, 800, 0.0, 8));
        assert_eq!(shared(root, 8, T + SECOND, quiet, no_demand), Some(2));
        assert_eq!(stored(&root.join("load")), Some(low));
        std::fs::write(root.join("load"), on(28, 2, T, 0, 0, None, None).render()).unwrap();
        assert_eq!(
            shared(root, 8, T + SECOND, quiet, no_demand),
            Some(8),
            "a record for another CPU count is no record"
        );
        std::fs::write(root.join("load"), low.render()).unwrap();
        drop(lock);
        assert_eq!(shared(root, 8, T + SECOND, quiet, || (2, 3)), Some(6));
    }

    #[test]
    fn the_locked_reread_measures_an_interval_once() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let record = root.join("load");
        std::fs::write(&record, on(8, 5, T, 0, 0, None, None).render()).unwrap();
        // Another wrapper stored this interval's reading after this one
        // found the record due and read the CPUs.
        let fresh = on(8, 4, T + SECOND, 0, 800, Some(0), Some(1_000));
        let read = || {
            std::fs::write(&record, fresh.render()).unwrap();
            Some(counters(0, 800, 8.0, 8))
        };
        assert_eq!(shared(root, 8, T + SECOND, read, no_demand), Some(4));
        assert_eq!(stored(&record), Some(fresh));
    }

    #[test]
    fn an_unwritable_record_still_gives_this_wrapper_a_ceiling() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::create_dir(root.join("load")).unwrap();
        assert_eq!(
            shared(root, 8, T, || Some(counters(0, 0, 0.0, 8)), no_demand),
            Some(8)
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_ceiling_that_grows_wakes_the_waiters() {
        use super::super::permit_wait::snapshot;
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let record = root.join("load");
        let seen = snapshot(root);
        shared(root, 8, T, || Some(counters(0, 0, 0.0, 8)), no_demand);
        assert_eq!(snapshot(root), seen, "a first ceiling wakes nobody");
        std::fs::write(&record, on(8, 4, T, 0, 0, Some(0), Some(4_000)).render()).unwrap();
        shared(
            root,
            8,
            T + SECOND,
            || Some(counters(0, 800, 32.0, 8)),
            || (4, 5),
        );
        assert_eq!(snapshot(root), seen, "a fall wakes nobody");
        std::fs::write(&record, on(8, 3, T, 0, 0, Some(0), Some(0)).render()).unwrap();
        shared(
            root,
            8,
            T + SECOND,
            || Some(counters(0, 800, 0.0, 8)),
            || (3, 4),
        );
        assert_eq!(snapshot(root), seen.wrapping_add(1), "growth does");
    }

    #[test]
    fn the_switch_turns_the_ceiling_on() {
        let dir = tempfile::tempdir().unwrap();
        force(Some(Some(counters(0, 0, 0.0, 8))));
        assert_eq!(
            ceiling_observed(dir.path(), 8, no_demand),
            None,
            "off without a scope"
        );
        assert!(
            !dir.path().join("load").exists(),
            "a switched-off wrapper stores nothing"
        );
        {
            let _on = InvocationLoadScope::enter(true);
            assert_eq!(ceiling_observed(dir.path(), 8, no_demand), Some(8));
            {
                let _off = InvocationLoadScope::enter(false);
                assert_eq!(ceiling_observed(dir.path(), 8, no_demand), None);
            }
            assert_eq!(ceiling_observed(dir.path(), 8, no_demand), Some(8));
        }
        assert_eq!(ceiling_observed(dir.path(), 8, no_demand), None);
        force(Some(None));
    }

    #[test]
    fn a_forced_reading_replaces_the_machine_until_cleared() {
        force(Some(Some(counters(1, 2, 3.0, 4))));
        assert_eq!(super::counters(), Some(counters(1, 2, 3.0, 4)));
        force(Some(None));
        assert_eq!(super::counters(), None, "tests read no machine by default");
        force(None);
        assert_eq!(super::counters().is_some(), read_counters().is_some());
        force(Some(None));
    }

    #[cfg(any(windows, target_os = "linux", target_os = "macos"))]
    #[test]
    fn the_machines_cpus_are_read() {
        let first = read_counters().expect("this host reports its CPU times");
        assert!(first.idle <= first.total, "{first:?}");
        assert!(
            first.waiting >= 0.0 && first.waiting.is_finite(),
            "{first:?}"
        );
        let parallelism = std::thread::available_parallelism().unwrap().get() as u32;
        assert!(first.cpus >= parallelism, "{first:?} < {parallelism}");
        let second = read_counters().unwrap();
        assert!(second.total >= first.total && second.idle >= first.idle);
        assert_eq!(second.cpus, first.cpus);
    }

    #[test]
    fn reads_proc_stat() {
        let text = "cpu  100 20 30 400 50 6 7 8 90 10\ncpu0 1 2 3 4 5 6 7 8 9 10\ncpu1 1 2 3 4 5 6 7 8 9 10\nintr 1 2 3\nctxt 99\nprocs_running 5\nprocs_blocked 0\n";
        assert_eq!(
            proc_stat_counters(text),
            Some(counters(450, 621, 3.0, 2)),
            "iowait is idle; guest time is already in user and nice; 5 running on 2 CPUs"
        );
        assert_eq!(
            proc_stat_counters("cpu  1 2 3 4\ncpu0 1 2 3 4\nprocs_running 1\n"),
            Some(counters(4, 10, 0.0, 1)),
            "a kernel without iowait; no queue"
        );
        assert_eq!(
            proc_stat_counters("cpu  1 2 3 4 5\nprocs_running 2\n"),
            Some(counters(9, 15, 2.0, 0)),
            "no per-CPU lines: no CPUs, so no pool matches"
        );
        for garbage in [
            "",
            "intr 1 2 3\n",
            "cpu0 1 2 3 4\nprocs_running 1\n",
            "cpu  1 2 3\nprocs_running 1\n",
            "cpu  1 2 x 4\nprocs_running 1\n",
            "cpu  18446744073709551615 1 0 0\nprocs_running 1\n",
            "cpu  0 0 0 18446744073709551615 1\nprocs_running 1\n",
            "cpu  1 2 3 4\ncpu0 1 2 3 4\n",
            "cpu  1 2 3 4\ncpu0 1 2 3 4\nprocs_running x\n",
        ] {
            assert_eq!(proc_stat_counters(garbage), None, "{garbage:?}");
        }
        assert_eq!(
            proc_stat_counters("cpu  1 2 3 4 5 6 7 8 x\ncpux 1\ncpu7 1\nprocs_running 0\n"),
            Some(counters(9, 36, 0.0, 1)),
            "fields past the eighth are not read; cpux is no CPU"
        );
    }

    #[test]
    fn reads_the_macos_load_average() {
        assert_eq!(macos_waiting(20.5, 16), 4.5);
        assert_eq!(macos_waiting(16.0, 16), 0.0);
        assert_eq!(macos_waiting(3.0, 16), 0.0, "running threads do not wait");
    }

    #[cfg(windows)]
    #[test]
    fn counts_the_ready_threads_of_a_snapshot() {
        use windows_sys::Win32::System::WindowsProgramming::{
            SYSTEM_PROCESS_INFORMATION, SYSTEM_THREAD_INFORMATION,
        };
        fn bytes<T>(value: &T) -> &[u8] {
            // SAFETY: plain data, read as bytes for its own size.
            unsafe { std::slice::from_raw_parts((value as *const T).cast(), size_of::<T>()) }
        }
        let entry = |pid: usize, states: &[u32], last: bool| {
            // SAFETY: plain data; all zeroes is a valid value.
            let mut process: SYSTEM_PROCESS_INFORMATION = unsafe { std::mem::zeroed() };
            process.UniqueProcessId = pid as _;
            process.NumberOfThreads = states.len() as u32;
            let size = size_of::<SYSTEM_PROCESS_INFORMATION>()
                + states.len() * size_of::<SYSTEM_THREAD_INFORMATION>();
            process.NextEntryOffset = if last { 0 } else { size as u32 };
            let mut out = bytes(&process).to_vec();
            for state in states {
                // SAFETY: as above.
                let mut thread: SYSTEM_THREAD_INFORMATION = unsafe { std::mem::zeroed() };
                thread.ThreadState = *state;
                out.extend_from_slice(bytes(&thread));
            }
            out
        };
        // The idle process, whose threads stand ready while their CPUs are
        // busy, then initialized, ready, running, standby, waiting and
        // deferred ready threads.
        let mut snapshot = entry(0, &[1, 1, 3], false);
        snapshot.extend(entry(4, &[0, 1, 2], false));
        snapshot.extend(entry(8, &[3, 5, 7, 2], true));
        assert_eq!(
            ready_in_snapshot(&snapshot),
            3,
            "the idle process is left out"
        );
        let cut = snapshot.len() - size_of::<SYSTEM_THREAD_INFORMATION>();
        assert_eq!(
            ready_in_snapshot(&snapshot[..cut]),
            3,
            "a truncated last thread is not read"
        );
        let first_only = entry(4, &[1, 1], true);
        assert_eq!(ready_in_snapshot(&first_only), 2);
        assert_eq!(ready_in_snapshot(&[]), 0);
        assert_eq!(ready_in_snapshot(&first_only[..10]), 0, "no whole entry");
    }
}
