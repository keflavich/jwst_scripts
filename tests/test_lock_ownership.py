"""`.auto.lock` is released only by the run that owns it, and goes stale by job.

keflavich/jwst-gc-pipeline#953, measured 2026-12-31:

* A crashed run (gctreasury_auto 57746529) deleted, in its `finally`, the lock
  that run 57770199 had taken from it.  Run 57774273 then found no lock and
  claimed one, so two builders wrote the same HiPS layers at once.
* Both `cmd_auto` and `coadd_lock` took any lock older than 6 h, but the
  gctreasury_auto job has an 8 h wall, so a LIVE run lost its lock between
  hours 6 and 8 (the 10:01 crash: another run rebuilt a layer while the first
  was coadding it, `FileNotFoundError .../properties`).

`squeue` is faked throughout (`G.job_liveness`); nothing here asks SLURM.
"""
import os
import re
import time
import types

import pytest

G = pytest.importorskip("gc_treasury_rgb_images")
REAL_JOB_LIVENESS = G.job_liveness     # the autouse fixture below fakes G's

H = 3600


@pytest.fixture(autouse=True)
def lockdir(tmp_path, monkeypatch):
    """OUTDIR in a tmp dir, outside SLURM, and a fake squeue that records."""
    monkeypatch.setattr(G, "OUTDIR", str(tmp_path))
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    jobs = {}                      # job id -> "alive" | "gone" | "unknown"
    calls = []

    def fake_liveness(job_id):
        calls.append(str(job_id))
        return jobs.get(str(job_id), "unknown")

    monkeypatch.setattr(G, "job_liveness", fake_liveness)
    return types.SimpleNamespace(path=tmp_path / ".auto.lock",
                                 jobs=jobs, calls=calls)


def write_lock(lockdir, text, age_h=0.0):
    lockdir.path.write_text(text)
    t = time.time() - age_h * H
    os.utime(lockdir.path, (t, t))


def nothing_to_build(monkeypatch):
    """Stubs that let cmd_auto run through with no work, as the existing
    stale-lock test does."""
    monkeypatch.setattr(G, "inventory",
                        lambda **k: ({f: {} for f in G.FILTERS}, []))
    monkeypatch.setattr(G, "find_i2d", lambda filt: {})
    monkeypatch.setattr(G, "find_residual_i2d", lambda filt, **k: {})
    monkeypatch.setattr(G, "cmd_coadd", lambda **k: 0)
    monkeypatch.setattr(G, "_pending_summary", lambda: ([], []))


OTHER = "999 2026-12-31T10:01:00 --auto job=57770199\n"


# --- the claim line -------------------------------------------------------------

def test_claim_line_inside_slurm(lockdir, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "57774273")
    claim = G._claim_lock(str(lockdir.path), "--auto")
    assert lockdir.path.read_text() == claim
    assert re.fullmatch(
        rf"{os.getpid()} \d{{4}}-\d\d-\d\dT\d\d:\d\d:\d\d --auto job=57774273\n",
        claim)


def test_claim_line_outside_slurm(lockdir):
    claim = G._claim_lock(str(lockdir.path), "--coadd pct")
    assert claim.endswith(" --coadd pct job=none\n")


def test_claim_line_with_a_non_numeric_job_id_is_none(lockdir, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "not-a-number")
    assert G._claim_lock(str(lockdir.path), "--auto").endswith(" job=none\n")


def test_claim_still_refuses_an_existing_lock(lockdir):
    write_lock(lockdir, OTHER)
    with pytest.raises(FileExistsError):
        G._claim_lock(str(lockdir.path), "--auto")
    assert lockdir.path.read_text() == OTHER


def test_claim_line_is_readable_by_the_publisher(lockdir, monkeypatch):
    """publish_hips_layers.py (keflavich/jwst-gc-pipeline#1288) reads the
    holder's job with `\\bjob=(\\d+)\\b` anywhere in the line and judges
    anything else by file age.  The leading `pid iso what` fields are unchanged
    and `job=` is the trailing token the publisher itself writes.  These are
    the publisher's own parser cases, copied from its test suite.
    """
    publisher_regex = re.compile(r"\bjob=(\d+)\b")

    def publisher_holder_job_id(text):          # holder_job_id in the publisher
        m = publisher_regex.search(text)
        return m.group(1) if m else None

    monkeypatch.setenv("SLURM_JOB_ID", "45045170")
    claim = G._claim_lock(str(lockdir.path), "--coadd miri")
    assert publisher_holder_job_id(claim) == "45045170"
    assert G.lock_job_id(claim) == "45045170"
    for text in ("123 2026-11-13T05:00:00 auto rebuild job=45045170\n",
                 "999999 old\n",
                 "123 2026-11-13T05:00:00 hijob=77\n",
                 "123 2026-11-13T05:00:00 --auto job=none\n"):
        assert G.lock_job_id(text) == publisher_holder_job_id(text), text
    # the leading fields: pid, ISO timestamp, then `what`
    pid, stamp, what = claim.split(None, 2)
    assert pid == str(os.getpid())
    time.strptime(stamp, "%Y-%m-%dT%H:%M:%S")
    assert what == "--coadd miri job=45045170\n"


def test_a_job_none_lock_is_not_read_as_a_job(lockdir):
    assert G.lock_job_id("1 2026-12-31T10:00:00 --auto job=none\n") is None
    assert G.lock_job_id(None) is None


# --- ownership-checked release --------------------------------------------------

def test_release_removes_its_own_lock(lockdir):
    claim = G._claim_lock(str(lockdir.path), "--auto")
    assert G._release_lock(str(lockdir.path), claim) is True
    assert not lockdir.path.exists()


def test_release_leaves_another_runs_lock_in_place(lockdir, capsys):
    claim = G._claim_lock(str(lockdir.path), "--auto")
    # another run took the lock from us (we were judged stale) and holds it
    lockdir.path.unlink()
    write_lock(lockdir, OTHER)
    assert G._release_lock(str(lockdir.path), claim) is False
    assert lockdir.path.read_text() == OTHER
    out = capsys.readouterr().out
    assert "WARNING" in out and "not releasing" in out
    assert "57770199" in out and "999" in out          # whose lock it is
    assert claim.strip() in out                         # and what ours was


def test_release_of_a_lock_that_is_already_gone_warns(lockdir, capsys):
    claim = G._claim_lock(str(lockdir.path), "--auto")
    lockdir.path.unlink()
    assert G._release_lock(str(lockdir.path), claim) is False
    assert "already gone" in capsys.readouterr().out


def test_release_does_not_match_on_pid_alone(lockdir):
    """Same pid, same `what`, different job: another run on another node can
    share a pid, so the whole line has to match."""
    claim = G._claim_lock(str(lockdir.path), "--auto")
    lockdir.path.unlink()
    write_lock(lockdir, claim.replace("job=none", "job=77"))
    assert G._release_lock(str(lockdir.path), claim) is False
    assert lockdir.path.exists()


def test_remove_if_unchanged_leaves_a_replaced_lock(lockdir):
    write_lock(lockdir, "1 old --auto job=5\n")
    assert G._remove_lock_if_unchanged(str(lockdir.path), OTHER) == "changed"
    assert lockdir.path.exists()
    assert G._remove_lock_if_unchanged(str(lockdir.path),
                                       "1 old --auto job=5\n") == "removed"
    assert G._remove_lock_if_unchanged(str(lockdir.path), OTHER) == "gone"


def test_coadd_lock_releases_its_own_lock(lockdir):
    with G.coadd_lock("--coadd pct"):
        assert lockdir.path.exists()
    assert not lockdir.path.exists()


def test_coadd_lock_leaves_another_runs_lock_in_place(lockdir, capsys):
    with G.coadd_lock("--coadd pct"):
        lockdir.path.unlink()
        write_lock(lockdir, OTHER)
    assert lockdir.path.read_text() == OTHER
    out = capsys.readouterr().out
    assert "not releasing" in out and "57770199" in out


def test_coadd_lock_leaves_it_when_the_body_raises_after_a_takeover(lockdir):
    with pytest.raises(ValueError):
        with G.coadd_lock("--coadd pct"):
            lockdir.path.unlink()
            write_lock(lockdir, OTHER)
            raise ValueError("boom")
    assert lockdir.path.read_text() == OTHER


def test_cmd_auto_leaves_another_runs_lock_in_place(lockdir, monkeypatch,
                                                    capsys):
    """The call site, not just the helper: the finally in cmd_auto."""
    nothing_to_build(monkeypatch)

    def inventory_while_lock_is_taken(**k):
        lockdir.path.unlink()
        write_lock(lockdir, OTHER)
        return {f: {} for f in G.FILTERS}, []

    monkeypatch.setattr(G, "inventory", inventory_while_lock_is_taken)
    assert G.cmd_auto() == 0
    assert lockdir.path.read_text() == OTHER
    assert "not releasing" in capsys.readouterr().out


def test_cmd_auto_removes_its_own_lock(lockdir, monkeypatch):
    nothing_to_build(monkeypatch)
    seen = {}
    real = G.inventory

    def inventory_sees_the_lock(**k):
        seen["lock"] = lockdir.path.read_text()
        return real(**k)

    monkeypatch.setattr(G, "inventory", inventory_sees_the_lock)
    monkeypatch.setenv("SLURM_JOB_ID", "123456")
    assert G.cmd_auto() == 0
    assert seen["lock"].endswith(" --auto job=123456\n")
    assert not lockdir.path.exists()


def test_the_2026_12_31_sequence(lockdir, monkeypatch):
    """A crashed run's late release must not delete the lock a later run took
    from it, which is what let a third run claim a lock that did not exist."""
    lock = str(lockdir.path)
    monkeypatch.setenv("SLURM_JOB_ID", "57746529")
    crashed = G.coadd_lock("--coadd pct")
    crashed.__enter__()
    lockdir.jobs["57746529"] = "gone"          # the first job died
    # backdate: the dead job's lock is past the grace period
    t = time.time() - 2 * H
    os.utime(lock, (t, t))

    monkeypatch.setenv("SLURM_JOB_ID", "57770199")
    second = G.coadd_lock("--coadd pct", wait=False)
    second.__enter__()                          # takes it as stale
    assert lockdir.path.read_text().endswith(" job=57770199\n")
    lockdir.jobs["57770199"] = "alive"

    crashed.__exit__(None, None, None)          # the first run's late finally
    assert lockdir.path.exists(), "the first run deleted the second's lock"
    assert lockdir.path.read_text().endswith(" job=57770199\n")

    monkeypatch.setenv("SLURM_JOB_ID", "57774273")
    with pytest.raises(RuntimeError, match="held"):
        with G.coadd_lock("--auto", wait=False):   # third run must not get in
            pytest.fail("the third run took a live run's lock")

    second.__exit__(None, None, None)
    assert not lockdir.path.exists()


# --- staleness: by SLURM job, falling back to age ------------------------------

def test_a_lock_whose_job_is_not_running_is_stale(lockdir):
    lockdir.jobs["57746529"] = "gone"
    stale, why = G.lock_staleness("1 2026-12-31T04:00:00 --auto job=57746529\n",
                                  1 * H)
    assert stale
    assert "57746529" in why and "left the queue" in why
    assert lockdir.calls == ["57746529"]


def test_a_gone_job_inside_the_grace_period_is_not_stale(lockdir):
    """The publisher gives a job 10 min between writing its id and squeue
    listing it (and for a requeue); the builder agrees."""
    lockdir.jobs["5"] = "gone"
    stale, why = G.lock_staleness("1 t --auto job=5\n", 60)
    assert not stale and "grace" in why


def test_a_lock_whose_job_is_running_is_not_stale_at_7_h(lockdir):
    lockdir.jobs["57770199"] = "alive"
    for age_h in (7, 7.9, 9.9):
        stale, why = G.lock_staleness(
            "1 2026-12-31T04:00:00 --auto job=57770199\n", age_h * H)
        assert not stale, age_h
        assert "57770199" in why and "running" in why


def test_a_running_job_is_stale_past_the_publishers_cap(lockdir):
    """A hung node keeps its job listed; the publisher stops honouring it at
    10 h, and the two sides must agree on which lock is stale."""
    lockdir.jobs["5"] = "alive"
    stale, why = G.lock_staleness("1 t --auto job=5\n", 10.5 * H)
    assert stale and "still listed" in why


@pytest.mark.parametrize("text", [
    "1 2026-12-31T04:00:00 --auto\n",                 # old format, no job=
    "1 2026-12-31T04:00:00 --auto job=none\n",        # run outside SLURM
    None,                                             # unreadable
])
def test_no_job_falls_back_to_the_10_h_age_rule(lockdir, text):
    assert G.LOCK_STALE_S == 10 * H > 8 * H, "must outlast the 8 h job wall"
    for age_h in (7, 9.9):
        assert not G.lock_staleness(text, age_h * H)[0], age_h
    stale, why = G.lock_staleness(text, 10.1 * H)
    assert stale and "h old" in why
    assert lockdir.calls == [], "squeue was asked about a lock with no job"


def test_an_unanswerable_squeue_falls_back_to_the_age_rule(lockdir):
    text = "1 2026-12-31T04:00:00 --auto job=4242\n"
    assert lockdir.jobs.get("4242", "unknown") == "unknown"
    assert not G.lock_staleness(text, 7 * H)[0]
    stale, why = G.lock_staleness(text, 11 * H)
    assert stale and "4242" in why


def test_cmd_auto_takes_a_lock_whose_job_is_gone(lockdir, monkeypatch, capsys):
    nothing_to_build(monkeypatch)
    write_lock(lockdir, "1 2026-12-31T04:00:00 --auto job=57746529\n", age_h=1)
    lockdir.jobs["57746529"] = "gone"
    assert G.cmd_auto() == 0
    out = capsys.readouterr().out
    assert "stale lock (" in out and "taking it" in out
    assert "57746529" in out
    assert "another run holds the lock" not in out


def test_cmd_auto_leaves_a_running_jobs_lock_at_7_h(lockdir, monkeypatch,
                                                    capsys):
    """The 10:01 crash: a 6 h age limit took this lock from a live builder."""
    nothing_to_build(monkeypatch)
    text = "1 2026-12-31T04:00:00 --auto job=57770199\n"
    write_lock(lockdir, text, age_h=7)
    lockdir.jobs["57770199"] = "alive"
    built = []
    monkeypatch.setattr(G, "build_obs",
                        lambda *a, **k: built.append("build") or (None, None))
    assert G.cmd_auto() == 0
    out = capsys.readouterr().out
    assert "another run holds the lock" in out and "57770199" in out
    assert "stale lock" not in out
    assert lockdir.path.read_text() == text
    assert built == []


def test_cmd_auto_old_format_lock_at_7_h_is_held_and_at_11_h_taken(
        lockdir, monkeypatch, capsys):
    nothing_to_build(monkeypatch)
    write_lock(lockdir, "1 2026-12-31T04:00:00 --auto\n", age_h=7)
    G.cmd_auto()
    assert "another run holds the lock" in capsys.readouterr().out
    assert lockdir.path.exists()
    write_lock(lockdir, "1 2026-12-31T04:00:00 --auto\n", age_h=11)
    G.cmd_auto()
    out = capsys.readouterr().out
    assert "stale lock (" in out and "taking it" in out
    assert not lockdir.path.exists()                 # taken, run, released


# --- coadd_lock gets the same behaviour ---------------------------------------

def test_coadd_lock_takes_a_lock_whose_job_is_gone(lockdir, capsys):
    write_lock(lockdir, "1 2026-12-31T04:00:00 --auto job=57746529\n", age_h=1)
    lockdir.jobs["57746529"] = "gone"
    with G.coadd_lock("--coadd pct", wait=False):
        assert "--coadd pct" in lockdir.path.read_text()
    out = capsys.readouterr().out
    assert "stale lock (" in out and "57746529" in out and "taking it" in out
    assert not lockdir.path.exists()


def test_coadd_lock_does_not_take_a_running_jobs_lock_at_7_h(lockdir):
    text = "1 2026-12-31T04:00:00 --auto job=57770199\n"
    write_lock(lockdir, text, age_h=7)
    lockdir.jobs["57770199"] = "alive"
    with pytest.raises(RuntimeError, match="held") as exc:
        with G.coadd_lock("--coadd pct", wait=False):
            pytest.fail("took a live run's lock")
    assert "57770199" in str(exc.value)
    assert lockdir.path.read_text() == text


def test_coadd_lock_old_format_lock_follows_the_10_h_rule(lockdir):
    text = "1 2026-12-31T04:00:00 --auto\n"
    write_lock(lockdir, text, age_h=7)
    with pytest.raises(RuntimeError, match="held"):
        with G.coadd_lock("--coadd pct", wait=False):
            pytest.fail("took a lock younger than the 10 h limit")
    assert lockdir.path.read_text() == text
    write_lock(lockdir, text, age_h=11)
    with G.coadd_lock("--coadd pct", wait=False):
        assert "--coadd pct" in lockdir.path.read_text()
    assert not lockdir.path.exists()


def test_coadd_lock_waits_while_the_holders_job_runs(lockdir, monkeypatch):
    """wait=True keeps waiting on a live holder past the old 6 h mark, and
    proceeds once the holder releases."""
    write_lock(lockdir, "1 2026-12-31T04:00:00 --auto job=5\n", age_h=7)
    lockdir.jobs["5"] = "alive"
    sleeps = []

    def fake_sleep(s):
        sleeps.append(s)
        if len(sleeps) == 2:                         # the holder finishes
            lockdir.path.unlink()

    monkeypatch.setattr(time, "sleep", fake_sleep)
    with G.coadd_lock("--coadd pct", poll=60):
        assert "--coadd pct" in lockdir.path.read_text()
    assert len(sleeps) == 2


# --- a takeover only removes the lock that was judged stale ----------------------
#
# `_remove_lock_if_unchanged` is pinned on its own above; these drive the three
# call sites.  A new run claims the lock after the takeover has read it and
# before it unlinks (here: while its holder's job is being judged), and the
# takeover must leave that claim alone.

OLD = "1 2026-12-31T04:00:00 --auto job=5\n"
NEW = "4242 2026-12-31T13:00:00 --auto job=77\n"


@pytest.fixture
def old_lock(lockdir):
    lockdir.path.write_text(OLD)
    t = time.time() - 3 * H
    os.utime(lockdir.path, (t, t))
    return lockdir


def replace_during_judging(lockdir, monkeypatch):
    """Job 5 is gone; while it is being judged a new run (job 77, running)
    claims the lock: after our read, before our unlink."""
    def fake(job_id):
        if str(job_id) == "5":
            lockdir.path.write_text(NEW)
            return "gone"
        return "alive"
    monkeypatch.setattr(G, "job_liveness", fake)


def test_cmd_auto_takeover_leaves_a_lock_claimed_in_the_gap(
        old_lock, monkeypatch, capsys):
    replace_during_judging(old_lock, monkeypatch)
    nothing_to_build(monkeypatch)
    assert G.cmd_auto() == 0
    assert old_lock.path.read_text() == NEW
    assert "another run took the lock" in capsys.readouterr().out


def test_coadd_takeover_leaves_a_lock_claimed_in_the_gap(old_lock,
                                                         monkeypatch):
    replace_during_judging(old_lock, monkeypatch)
    with pytest.raises(RuntimeError):
        with G.coadd_lock("--coadd x", wait=False):
            pytest.fail("the new holder's job is running")
    assert old_lock.path.read_text() == NEW


def test_coadd_takeover_rejudges_the_new_holder_and_waits_for_it(
        old_lock, monkeypatch):
    replace_during_judging(old_lock, monkeypatch)
    sleeps = []

    def fake_sleep(s):
        sleeps.append(s)
        old_lock.path.unlink()                 # the new holder finishes

    monkeypatch.setattr(time, "sleep", fake_sleep)
    with G.coadd_lock("--coadd x", poll=60):
        assert "--coadd x" in old_lock.path.read_text()
    assert sleeps == [60]


# --- job_liveness: the squeue call itself ----------------------------------------

def _run(returncode=0, stdout="", stderr=""):
    return lambda *a, **k: types.SimpleNamespace(
        returncode=returncode, stdout=stdout, stderr=stderr)


def test_job_liveness_reads_squeue(monkeypatch):
    seen = {}

    def run(cmd, **k):
        seen["cmd"] = cmd
        return types.SimpleNamespace(returncode=0, stdout="RUNNING\n", stderr="")

    monkeypatch.setattr(G.subprocess, "run", run)
    assert REAL_JOB_LIVENESS("4242") == "alive"
    assert seen["cmd"][:5] == ["squeue", "-h", "-j", "4242", "-o"]


@pytest.mark.parametrize("kw, expect", [
    (dict(stdout=""), "gone"),                           # prints nothing
    (dict(stdout="COMPLETED\n"), "gone"),
    (dict(stdout="TIMEOUT\n"), "gone"),
    (dict(stdout="RUNNING\n"), "alive"),
    (dict(stdout="COMPLETING\n"), "alive"),
    (dict(stdout="SOMETHING_NEW\n"), "unknown"),
    (dict(returncode=1, stderr="slurm_load_jobs error: Invalid job id "
                               "specified\n"), "gone"),
    (dict(returncode=1, stderr="slurm_load_jobs error: Unable to contact "
                               "slurm controller\n"), "unknown"),
])
def test_job_liveness_classifies(monkeypatch, kw, expect):
    monkeypatch.setattr(G.subprocess, "run", _run(**kw))
    assert REAL_JOB_LIVENESS("4242") == expect


@pytest.mark.parametrize("exc", [FileNotFoundError("squeue"),
                                 PermissionError("squeue")])
def test_job_liveness_is_unknown_when_squeue_is_unavailable(
        monkeypatch, exc):

    def run(*a, **k):
        raise exc

    monkeypatch.setattr(G.subprocess, "run", run)
    assert REAL_JOB_LIVENESS("4242") == "unknown"


def test_job_liveness_is_unknown_when_squeue_times_out(monkeypatch):

    def run(*a, **k):
        raise G.subprocess.TimeoutExpired("squeue", 30)

    monkeypatch.setattr(G.subprocess, "run", run)
    assert REAL_JOB_LIVENESS("4242") == "unknown"


# --- a queued job is not the holder; scrontab reuses one job id (#1534) ----------
#
# keflavich/jwst-gc-pipeline#1534, 2027-01-01: publisher run 55412623 (scrontab)
# was killed at its wall holding the lock.  Between runs scrontab lists the SAME
# id as `PENDING (BeginTime)`, which counted as alive, so the lock held for the
# 10 h cap, and the next run (same id, now RUNNING) waited on a lock that no
# live process held.

SCRON_LOCK = "{pid} 2027-01-01T22:07:43 publishing zz job={job}\n"


def dead_pid():
    """The pid of a process that has run and been reaped."""
    import subprocess
    import sys
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    with pytest.raises(ProcessLookupError):
        os.kill(child.pid, 0)
    return child.pid


@pytest.fixture
def real_squeue(lockdir, monkeypatch):
    """The real `job_liveness` reading a faked `squeue` listing."""
    monkeypatch.setattr(G, "job_liveness", REAL_JOB_LIVENESS)

    def listing(stdout):
        monkeypatch.setattr(G.subprocess, "run", _run(stdout=stdout))

    return listing


@pytest.mark.parametrize("state", ["PENDING", "REQUEUED", "REQUEUE_HOLD",
                                   "REQUEUE_FED"])
def test_job_liveness_a_queued_job_is_not_the_holder(monkeypatch, state):
    """A process that wrote the lock is executing; a job that is only queued
    cannot be it."""
    monkeypatch.setattr(G.subprocess, "run", _run(stdout=state + "\n"))
    assert REAL_JOB_LIVENESS("4242") == "gone"


@pytest.mark.parametrize("state", ["RUNNING", "COMPLETING", "CONFIGURING",
                                   "SUSPENDED", "RESIZING", "SIGNALING",
                                   "STAGE_OUT"])
def test_job_liveness_reads_a_live_state(monkeypatch, state):
    monkeypatch.setattr(G.subprocess, "run", _run(stdout=state + "\n"))
    assert REAL_JOB_LIVENESS("4242") == "alive"


def test_job_liveness_a_running_task_keeps_the_job_alive(monkeypatch):
    """`squeue -j <array id>` lists every task; one running task is a holder."""
    monkeypatch.setattr(G.subprocess, "run",
                        _run(stdout="PENDING\nRUNNING\n"))
    assert REAL_JOB_LIVENESS("4242") == "alive"


@pytest.mark.parametrize("state", ["PENDING", "REQUEUED"])
def test_a_lock_held_by_a_queued_job_is_stale_after_the_grace(
        real_squeue, monkeypatch, state):
    """The 2027-01-01 lock: the killed run's id is listed again, PENDING."""
    monkeypatch.setenv("SLURM_JOB_ID", "999001")      # some OTHER job
    real_squeue(state + "\n")
    text = SCRON_LOCK.format(pid=dead_pid(), job=55412623)
    stale, why = G.lock_staleness(text, 1 * H)
    assert stale and "55412623" in why
    stale, why = G.lock_staleness(text, G.LOCK_JOB_GONE_GRACE_S - 60)
    assert not stale and "grace" in why


def test_cmd_auto_takes_the_lock_of_a_run_killed_at_its_wall(
        lockdir, real_squeue, monkeypatch, capsys):
    nothing_to_build(monkeypatch)
    monkeypatch.setenv("SLURM_JOB_ID", "999001")
    real_squeue("PENDING\n")
    write_lock(lockdir, SCRON_LOCK.format(pid=dead_pid(), job=55412623),
               age_h=1)
    assert G.cmd_auto() == 0
    out = capsys.readouterr().out
    assert "stale lock (" in out and "55412623" in out
    assert "another run holds the lock" not in out


def test_coadd_lock_takes_the_lock_of_a_run_killed_at_its_wall(
        lockdir, real_squeue, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "999001")
    real_squeue("REQUEUED\n")
    write_lock(lockdir, SCRON_LOCK.format(pid=dead_pid(), job=55412623),
               age_h=1)
    with G.coadd_lock("--coadd pct", wait=False):
        assert "--coadd pct" in lockdir.path.read_text()


def test_a_lock_held_by_a_running_job_is_not_stale(real_squeue, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "999001")
    real_squeue("RUNNING\n")
    stale, why = G.lock_staleness(
        SCRON_LOCK.format(pid=dead_pid(), job=55412623), 1 * H)
    assert not stale and "running" in why


def test_our_own_job_id_with_a_dead_holder_is_left_over(real_squeue,
                                                        monkeypatch):
    """The next scrontab run carries the killed run's id, and `squeue` lists
    it RUNNING -- because it is this process.  The dead pid says the lock is
    an earlier run's."""
    monkeypatch.setenv("SLURM_JOB_ID", "55412623")
    real_squeue("RUNNING\n")
    text = SCRON_LOCK.format(pid=dead_pid(), job=55412623)
    stale, why = G.lock_staleness(text, 1 * H)
    assert stale and "earlier run" in why and "55412623" in why


def test_cmd_auto_takes_an_earlier_runs_lock_of_our_own_job_id(
        lockdir, real_squeue, monkeypatch, capsys):
    nothing_to_build(monkeypatch)
    monkeypatch.setenv("SLURM_JOB_ID", "55412623")
    real_squeue("RUNNING\n")
    write_lock(lockdir, SCRON_LOCK.format(pid=dead_pid(), job=55412623),
               age_h=1)
    assert G.cmd_auto() == 0
    out = capsys.readouterr().out
    assert "stale lock (" in out and "earlier run" in out
    assert "another run holds the lock" not in out


def test_our_own_job_id_inside_the_grace_is_still_respected(real_squeue,
                                                            monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "55412623")
    real_squeue("RUNNING\n")
    stale, why = G.lock_staleness(
        SCRON_LOCK.format(pid=dead_pid(), job=55412623), 60)
    assert not stale and "grace" in why


@pytest.mark.parametrize("listing", ["RUNNING\n", ""])
def test_our_own_job_id_with_a_live_holder_is_alive(real_squeue, monkeypatch,
                                                    listing):
    """The holder is a process of this job on this host: a live process is
    positive evidence, whatever `squeue` says at that moment."""
    monkeypatch.setenv("SLURM_JOB_ID", "55412623")
    real_squeue(listing)
    stale, why = G.lock_staleness(
        SCRON_LOCK.format(pid=os.getpid(), job=55412623), 1 * H)
    assert not stale and "running" in why


def test_another_job_id_with_a_dead_pid_is_still_alive(real_squeue,
                                                       monkeypatch):
    """Other jobs run on other nodes, so their pid means nothing here: the
    pid check applies to our own job id only."""
    monkeypatch.setenv("SLURM_JOB_ID", "999001")
    real_squeue("RUNNING\n")
    stale, why = G.lock_staleness(
        SCRON_LOCK.format(pid=dead_pid(), job=55412623), 1 * H)
    assert not stale and "running" in why


@pytest.mark.parametrize("line", [
    "garbage 2027-01-01T22:07:43 publishing zz job=55412623\n",
    "0 2027-01-01T22:07:43 publishing zz job=55412623\n",     # kill(0, 0)
    "-1 2027-01-01T22:07:43 publishing zz job=55412623\n",
])
def test_our_own_job_id_without_a_usable_pid_is_judged_by_squeue(
        lockdir, monkeypatch, line):
    """No pid to ask about: the pid check has nothing to say, and the verdict
    comes from `squeue`.  RUNNING keeps the lock; a queued listing releases
    it."""
    monkeypatch.setenv("SLURM_JOB_ID", "55412623")
    monkeypatch.setattr(G, "job_liveness", REAL_JOB_LIVENESS)
    assert G.own_job_holder_state("55412623", line) is None
    asked = []

    def squeue(listing):
        def run(cmd, **k):
            asked.append(cmd)
            return types.SimpleNamespace(returncode=0, stdout=listing,
                                         stderr="")
        monkeypatch.setattr(G.subprocess, "run", run)

    squeue("RUNNING\n")
    stale, why = G.lock_staleness(line, 1 * H)
    assert not stale and "running" in why
    assert [c[3] for c in asked] == ["55412623"], "squeue was not asked"
    squeue("PENDING\n")
    stale, why = G.lock_staleness(line, 1 * H)
    assert stale and "left the queue" in why
    assert len(asked) == 2


def test_the_holder_pid_is_read_from_the_start_of_the_line_only():
    """`job=55412623` is a number followed by whitespace at the end of the
    line; a search rather than a match would read it as the pid."""
    assert G.lock_holder_pid("garbage job=55412623\n") is None
    assert G.lock_holder_pid("garbage 2027-01-01T22:07:43 publishing zz "
                             "job=55412623\n") is None
    assert G.lock_holder_pid("  4084882 2027-01-01T22:07:43 zz job=1\n") \
        == 4084882


def test_outside_slurm_no_job_id_is_ours(real_squeue, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    real_squeue("RUNNING\n")
    stale, why = G.lock_staleness(
        SCRON_LOCK.format(pid=dead_pid(), job=55412623), 1 * H)
    assert not stale and "running" in why


def test_pid_is_running_reads_kill_zero(monkeypatch):
    assert G.pid_is_running(os.getpid()) is True
    assert G.pid_is_running(dead_pid()) is False
    assert G.pid_is_running(None) is None
    assert G.pid_is_running(0) is None        # kill(0, 0) is the whole group
    assert G.pid_is_running(-1) is None
    assert G.pid_is_running(10 ** 30) is None

    def denied(pid, sig):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(G.os, "kill", denied)
    assert G.pid_is_running(4242) is True, "it exists; it is someone else's"


def test_lock_holder_pid_reads_the_first_field():
    assert G.lock_holder_pid("4084882 2027-01-01T22:07:43 publishing zz "
                             "job=55412623\n") == 4084882
    assert G.lock_holder_pid("999999 old\n") == 999999
    assert G.lock_holder_pid("") is None
    assert G.lock_holder_pid(None) is None
    assert G.lock_holder_pid("not-a-pid x\n") is None
