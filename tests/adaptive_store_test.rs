//! `cache.adaptive_store`: an adaptive incremental seed is stored as well, so
//! the same sources restore it once its private incremental state is gone,
//! while the unit itself keeps compiling incrementally.

use serde_json::Value;
use std::fs;
use std::path::Path;

#[allow(dead_code)]
mod common;
use common::hermetic_command;

const PACKAGE: &str = "adaptive-store-fixture";
const CRATE: &str = "adaptive_store_fixture";

fn kache_binary() -> &'static str {
    env!("CARGO_BIN_EXE_kache")
}

fn fixture_events(cache_dir: &Path) -> Vec<Value> {
    fs::read_to_string(cache_dir.join("events.jsonl"))
        .unwrap_or_default()
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .filter(|event| event["crate_name"] == CRATE)
        .collect()
}

fn create_fixture(project: &Path) {
    fs::create_dir(project.join("src")).unwrap();
    fs::write(
        project.join("Cargo.toml"),
        format!(
            "[package]\nname = \"{PACKAGE}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[workspace]\n"
        ),
    )
    .unwrap();
}

/// What each build changes and how it runs.
struct Fixture<'a> {
    project: &'a Path,
    cache: &'a Path,
    target: &'a Path,
    /// `KACHE_ADAPTIVE_STORE`.
    store: bool,
    /// `KACHE_DEFERRED_DISCOVERY`: off keys every unit before it compiles,
    /// so a seed takes the lane after the key's lookups.
    deferred: bool,
}

impl Fixture<'_> {
    /// Build the variant answering `answer` and return its one event. The
    /// source keeps an mtime before the build, as an edit has, and Cargo's
    /// fingerprint is cleared so it runs the compiler for every variant.
    fn build(&self, tick: i64, answer: u64) -> Value {
        self.build_with_log(tick, answer).0
    }

    /// [`Self::build`], with the wrapper's debug log.
    fn build_with_log(&self, tick: i64, answer: u64) -> (Value, String) {
        let source = self.project.join("src/lib.rs");
        fs::write(&source, format!("pub fn answer() -> u64 {{ {answer} }}\n")).unwrap();
        let mtime = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs() as i64
            - 3_600
            + tick;
        filetime::set_file_mtime(&source, filetime::FileTime::from_unix_time(mtime, 0)).unwrap();
        for fingerprint in common::cargo_fingerprints(&self.target.join("debug"), PACKAGE) {
            fs::remove_dir_all(fingerprint).unwrap();
        }
        let before = fixture_events(self.cache).len();
        let output = hermetic_command(
            "cargo",
            self.cache,
            Some(&self.project.join("missing-kache.toml")),
        )
        .args(["build", "--offline", "--quiet", "--lib"])
        .current_dir(self.project)
        .env("RUSTC_WRAPPER", kache_binary())
        .env("CARGO_TARGET_DIR", self.target)
        // A configured `build.build-dir` would move the policy state.
        .env("CARGO_BUILD_BUILD_DIR", self.target)
        .env("CARGO_INCREMENTAL", "1")
        .env("KACHE_ADAPTIVE_INCREMENTAL", "1")
        .env("KACHE_ADAPTIVE_STORE", if self.store { "1" } else { "0" })
        .env(
            "KACHE_DEFERRED_DISCOVERY",
            if self.deferred { "1" } else { "0" },
        )
        .env("KACHE_SCHEDULER", "1")
        .env("KACHE_LOG", "kache=debug")
        .env_remove("RUSTC_WORKSPACE_WRAPPER")
        .env_remove("KACHE_CLEAN_INCREMENTAL")
        .env_remove("KACHE_DISABLED")
        .env_remove("KACHE_PRESERVE_INCREMENTAL")
        .env_remove("KACHE_INCREMENTAL_CRATES")
        .env_remove("KACHE_FALLBACK")
        .output()
        .expect("cargo runs");
        assert!(
            output.status.success(),
            "variant {answer} failed\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        // A store the daemon finishes logs its event after Cargo returns.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        let events = loop {
            let events = fixture_events(self.cache);
            if events.len() > before || std::time::Instant::now() > deadline {
                break events;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        };
        assert_eq!(
            events.len(),
            before + 1,
            "variant {answer} should log one event; stderr:\n{}",
            String::from_utf8_lossy(&output.stderr),
        );
        (
            events.into_iter().nth(before).unwrap(),
            String::from_utf8_lossy(&output.stderr).into_owned(),
        )
    }

    fn policy_root(&self) -> std::path::PathBuf {
        self.target.join("debug/incremental.kache-auto")
    }
}

fn assert_result(event: &Value, result: &str) {
    assert_eq!(event["result"], result, "event: {event:#}");
}

fn assert_passthrough(event: &Value, reason: &str) {
    assert_result(event, "passthrough");
    assert!(
        event["passthrough_reason"]
            .as_str()
            .is_some_and(|value| value.contains(reason)),
        "expected passthrough reason containing {reason:?}; event: {event:#}",
    );
}

/// The seed and the next edit compile incrementally and are stored; with the
/// private state gone, both edits' sources restore.
fn seed_is_stored_and_the_lane_kept(deferred: bool) {
    let project = tempfile::tempdir().unwrap();
    let cache = tempfile::tempdir().unwrap();
    let _daemon = common::DaemonGuard::new(kache_binary(), cache.path());
    let target = project.path().join("target");
    create_fixture(project.path());
    let fixture = Fixture {
        project: project.path(),
        cache: cache.path(),
        target: &target,
        store: true,
        deferred,
    };

    assert_result(&fixture.build(0, 1), "miss");
    let (seed, log) = fixture.build_with_log(1, 2);
    assert_result(&seed, "miss");
    assert_eq!(seed["compiler_runs"], 1, "the seed compiles once: {seed:#}");
    assert!(
        log.contains("incremental.kache-auto"),
        "the seed was not incremental:\n{log}"
    );
    assert!(
        fixture.policy_root().is_dir(),
        "the stored seed kept no private state"
    );
    // Storing the seed must not count as a plain build: the next edit
    // still compiles incrementally, and is stored too.
    let (active, log) = fixture.build_with_log(2, 3);
    assert_result(&active, "miss");
    assert!(
        log.contains("incremental.kache-auto"),
        "the edit was not incremental:\n{log}"
    );

    fs::remove_dir_all(fixture.policy_root()).unwrap();
    for (tick, answer) in [(3, 2), (4, 3)] {
        let restored = fixture.build(tick, answer);
        assert_result(&restored, "local_hit");
        assert_eq!(restored["compiler_runs"], 0, "event: {restored:#}");
    }
}

#[test]
fn a_deferred_seed_is_stored_and_keeps_its_lane() {
    seed_is_stored_and_the_lane_kept(true);
}

#[test]
fn a_keyed_seed_is_stored_and_keeps_its_lane() {
    seed_is_stored_and_the_lane_kept(false);
}

/// Without `cache.adaptive_store` a seed stays private: its sources miss
/// once its private state is gone.
#[test]
fn without_adaptive_store_a_seed_is_not_stored() {
    let project = tempfile::tempdir().unwrap();
    let cache = tempfile::tempdir().unwrap();
    let _daemon = common::DaemonGuard::new(kache_binary(), cache.path());
    let target = project.path().join("target");
    create_fixture(project.path());
    let fixture = Fixture {
        project: project.path(),
        cache: cache.path(),
        target: &target,
        store: false,
        deferred: true,
    };

    assert_result(&fixture.build(0, 1), "miss");
    assert_passthrough(&fixture.build(1, 2), "adaptive seed");
    fs::remove_dir_all(fixture.policy_root()).unwrap();
    assert_result(&fixture.build(2, 2), "miss");
}
