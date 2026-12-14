import os
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parent
PULL = SRC / "evalfs1_pull.sh"
PLIST = SRC / "evalfs1_pull.plist.template"
AWAKE = SRC / "evalfs1_awake.plist.template"


def _exe(path, text):
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


class PullerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.remote = self.tmp / "remote"
        self.out = self.remote / "out"
        (self.out / "eval-fs1" / "intact").mkdir(parents=True)
        (self.out / "eval-fs1" / "intact" / "summary.json").write_text("{}")
        for n in ("setup.log", "run.log", "timer.log"):
            (self.remote / n).write_text(n)
        self.fakehome = self.tmp / "home"
        self.fakehome.mkdir()
        self.base = self.tmp / "app support" / "123"
        self.base.mkdir(parents=True)
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        self.calls = self.tmp / "calls.log"
        _exe(self.bin / "ssh", "#!/bin/bash\n"
             "echo ssh >> %s\n"
             "[ -e %s/DOWN ] && exit 255\n"
             "cmd=\"${@: -1}\"\n"
             "[ -e %s/RM_FAIL ] && [[ \"$cmd\" == rm* ]] && exit 1\n"
             "[ -e %s/NOISE ] && echo 'Welcome to vast.ai, WORK_DONE soon'\n"
             "echo 'Welcome to vast.ai. If authentication fails, try again' >&2\n"
             "HOME=%s exec bash -c \"$cmd\"\n" % (self.calls, self.tmp, self.tmp, self.tmp, self.fakehome))
        _exe(self.bin / "rsync", "#!/bin/bash\n"
             "echo rsync >> %s\n"
             "[ -e %s/out/COPYING ] && echo copying_held >> %s\n"
             "[ -e %s/RSYNC_FAIL ] && exit 23\n"
             "args=()\n"
             "skip=0\n"
             "for a in \"$@\"; do\n"
             "  if [ $skip = 1 ]; then skip=0; continue; fi\n"
             "  [ \"$a\" = -e ] && { skip=1; continue; }\n"
             "  args+=(\"${a#root@*:}\")\n"
             "done\n"
             "exec /usr/bin/rsync \"${args[@]}\"\n" % (self.calls, self.remote, self.calls, self.tmp))
        _exe(self.bin / "manifest.py", "import sys\nprint('manifest OK', sys.argv[1:])\n")
        self.env = self.base / "pull.env"
        self.write_env(created=1000, start_after=0)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def write_env(self, created, start_after):
        q = lambda s: "'%s'" % s
        self.env.write_text("\n".join([
            "HOST=example.invalid", "PORT=22", "RUN=eval-fs1",
            "REMOTE_BASE=" + q(self.remote), "BASE=" + q(self.base),
            "CREATED_UNIX=%d" % created, "START_AFTER_S=%d" % start_after,
            "PY=/opt/homebrew/bin/python3.11", "MANIFEST_PY=" + q(self.bin / "manifest.py"),
            "SSH_BIN=" + q(self.bin / "ssh"), "RSYNC_BIN=" + q(self.bin / "rsync"),
            "NOW_CMD='echo 5000'", ""]))

    def run_pull(self):
        return subprocess.run(["/bin/bash", str(PULL), str(self.env)], capture_output=True, text=True, timeout=60)

    def calls_list(self):
        return self.calls.read_text().split() if self.calls.exists() else []

    @property
    def state(self):
        return self.base / "results" / "eval-fs1-pull"

    @property
    def pulled(self):
        return self.state / "PULLED"

    def log(self):
        return (self.state / "pull.log").read_text()

    def test_before_start_does_nothing(self):
        self.write_env(created=1000, start_after=10000)
        self.run_pull()
        self.assertEqual(self.calls_list(), [])

    def test_force_once_skips_the_time_gate_once(self):
        self.write_env(created=1000, start_after=10000)
        self.state.mkdir(parents=True)
        (self.state / "FORCE_ONCE").write_text("")
        self.run_pull()
        self.assertEqual(self.calls_list(), ["ssh"])
        self.assertIn("not done", self.log())
        self.assertFalse((self.state / "FORCE_ONCE").exists())

    def test_watches_from_create_for_early_failures(self):
        self.write_env(created=4999, start_after=0)
        (self.out / "SETUP_FAILED").write_text("")
        self.run_pull()
        self.assertIn("markers SETUP_FAILED", self.pulled.read_text())

    def test_not_done_copies_nothing(self):
        self.run_pull()
        self.assertEqual(self.calls_list(), ["ssh"])
        self.assertFalse(self.pulled.exists())

    def test_out_folder_missing_is_not_done(self):
        shutil.rmtree(self.out)
        self.run_pull()
        self.assertIn("not done", self.log())

    def test_stray_output_is_not_a_marker(self):
        (self.tmp / "NOISE").write_text("")
        self.run_pull()
        self.assertIn("not done", self.log())
        self.assertFalse(self.pulled.exists())

    def test_unreachable_is_logged(self):
        (self.out / "WORK_DONE").write_text("")
        (self.tmp / "DOWN").write_text("")
        self.run_pull()
        self.assertFalse(self.pulled.exists())
        self.assertIn("unreachable", self.log())

    def test_done_pulls_with_copying_held_then_released(self):
        (self.out / "WORK_DONE").write_text("")
        self.run_pull()
        dest = self.base / "results" / "eval-fs1"
        self.assertTrue((dest / "intact" / "summary.json").exists())
        self.assertTrue((self.state / "timer.log").exists())
        self.assertEqual(self.calls_list().count("copying_held"), 2)
        self.assertFalse((self.out / "COPYING").exists())
        text = self.pulled.read_text()
        self.assertIn("markers WORK_DONE", text)
        self.assertIn("manifest OK ['results/eval-fs1', '--check']", text)
        self.assertIn("rsync_out 0", text)
        self.assertIn("copying_removed 0", text)

    def test_rsync_failure_releases_copying_and_retries(self):
        (self.out / "WORK_DONE").write_text("")
        (self.tmp / "RSYNC_FAIL").write_text("")
        self.run_pull()
        self.assertFalse(self.pulled.exists())
        self.assertFalse((self.out / "COPYING").exists())
        (self.tmp / "RSYNC_FAIL").unlink()
        self.run_pull()
        self.assertTrue(self.pulled.exists())

    def test_copying_release_failure_is_retried_before_pulled(self):
        (self.out / "WORK_DONE").write_text("")
        (self.tmp / "RM_FAIL").write_text("")
        self.run_pull()
        self.assertFalse(self.pulled.exists())
        self.assertTrue((self.state / "COPIED").exists())
        self.assertTrue((self.out / "COPYING").exists())
        self.run_pull()
        self.assertFalse(self.pulled.exists())
        (self.tmp / "RM_FAIL").unlink()
        self.calls.unlink()
        self.run_pull()
        self.assertTrue(self.pulled.exists())
        self.assertFalse((self.out / "COPYING").exists())
        self.assertNotIn("rsync", self.calls_list())

    def test_after_pulled_same_markers_copy_nothing(self):
        (self.out / "WORK_DONE").write_text("")
        self.run_pull()
        self.calls.unlink()
        self.run_pull()
        self.assertEqual(self.calls_list(), ["ssh"])

    def test_a_new_marker_after_a_recovered_setup_failure_is_pulled_again(self):
        (self.out / "SETUP_FAILED").write_text("")
        self.run_pull()
        self.assertIn("SETUP_FAILED", self.pulled.read_text())
        (self.out / "SETUP_FAILED").unlink()
        self.calls.unlink()
        self.run_pull()
        self.assertEqual(self.calls_list(), ["ssh"])
        (self.out / "eval-fs1" / "intact" / "late.json").write_text("{}")
        (self.out / "WORK_DONE").write_text("")
        self.run_pull()
        self.assertIn("WORK_DONE", self.pulled.read_text())
        self.assertTrue((self.base / "results" / "eval-fs1" / "intact" / "late.json").exists())
        self.assertFalse((self.out / "COPYING").exists())

    def test_unreachable_after_pulled_is_quiet(self):
        (self.out / "WORK_DONE").write_text("")
        self.run_pull()
        before = self.log()
        (self.tmp / "DOWN").write_text("")
        self.run_pull()
        self.assertEqual(self.log(), before)

    def test_live_lock_blocks_a_second_run(self):
        (self.out / "WORK_DONE").write_text("")
        (self.state / "lock").mkdir(parents=True)
        boot = subprocess.run(["/bin/bash", "-c", "sysctl -n kern.boottime | sed -e 's/^{ sec = \\([0-9]*\\).*/\\1/'"],
                              capture_output=True, text=True).stdout.strip()
        (self.state / "lock" / "pid").write_text("%d %s" % (os.getpid(), boot))
        self.run_pull()
        self.assertEqual(self.calls_list(), [])

    def test_lock_from_an_earlier_boot_is_taken_over(self):
        (self.out / "WORK_DONE").write_text("")
        (self.state / "lock").mkdir(parents=True)
        (self.state / "lock" / "pid").write_text("%d 1" % os.getpid())
        self.run_pull()
        self.assertTrue(self.pulled.exists())

    def test_own_lock_holds_this_pid(self):
        (self.out / "WORK_DONE").write_text("")
        (self.tmp / "RSYNC_FAIL").write_text("")
        _exe(self.bin / "rsync", "#!/bin/bash\ncat '%s/results/eval-fs1-pull/lock/pid' >> '%s'\nexit 23\n" % (self.base, self.tmp / "lockseen"))
        self.run_pull()
        pid, boot = (self.tmp / "lockseen").read_text().split()[:2]
        self.assertTrue(pid.isdigit(), pid)
        self.assertTrue(boot.isdigit(), boot)

    def test_ssh_banner_stays_out_of_pull_log(self):
        self.run_pull()
        self.assertNotIn("Welcome", self.log())
        self.assertIn("Welcome", (self.state / "transfer.log").read_text())

    def test_stale_lock_is_taken_over(self):
        (self.out / "WORK_DONE").write_text("")
        (self.state / "lock").mkdir(parents=True)
        (self.state / "lock" / "pid").write_text("999999")
        self.run_pull()
        self.assertTrue(self.pulled.exists())
        self.assertIn("stale lock", self.log())
        self.assertFalse((self.state / "lock").exists())

    def test_never_destroys_or_deletes(self):
        text = PULL.read_text()
        for word in ("destroy", "--delete", "vastai", "stop instance"):
            self.assertNotIn(word, text)
        self.assertIn("ServerAliveInterval", text)
        self.assertIn("--timeout=", text)

    def test_plists(self):
        text = PLIST.read_text()
        self.assertIn("<key>StartInterval</key>\n  <integer>300</integer>", text)
        for k in ("@PULL_SH@", "@ENV_FILE@", "@STATE@"):
            self.assertIn(k, text)
        aw = AWAKE.read_text()
        self.assertIn("<key>KeepAlive</key>\n  <false/>", aw)
        for t in (text, aw):
            r = subprocess.run(["/usr/bin/plutil", "-lint", "-"], input=t, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


class InstallTest(unittest.TestCase):
    def test_install_waits_for_a_slow_first_round(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            home = tmp / "home"
            home.mkdir()
            calls = tmp / "launchctl.log"
            stub = tmp / "launchctl"
            _exe(stub, "#!/bin/bash\n"
                 "echo \"$@\" >> %s\n"
                 "if [ \"$1\" = bootstrap ] && [[ \"$3\" == *pull.plist ]]; then\n"
                 "  env=$(/usr/libexec/PlistBuddy -c 'Print :ProgramArguments:2' \"$3\")\n"
                 "  ( . \"$env\"; st=\"$BASE/results/eval-fs1-pull\"; rm -f \"$st/FORCE_ONCE\"; sleep 4; echo \"t not done\" >> \"$st/pull.log\" ) &\n"
                 "fi\n" % calls)
            mani = tmp / "m.py"
            mani.write_text("")
            env = dict(os.environ, HOME=str(home), LAUNCHCTL_BIN=str(stub), WAIT_S="20")
            r = subprocess.run(["/bin/bash", str(SRC / "evalfs1_pull_install.sh"), "9", "h", "22", "1000", str(mani)],
                               env=env, capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("first launchd round: t not done", r.stdout)
            self.assertIn("awake", calls.read_text())
        finally:
            shutil.rmtree(tmp)


    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.home = self.tmp / "home"
        self.home.mkdir()
        self.calls = self.tmp / "launchctl.log"
        self.stub = self.tmp / "launchctl"
        _exe(self.stub, "#!/bin/bash\n"
             "echo \"$@\" >> %s\n"
             "if [ \"$1\" = bootstrap ] && [[ \"$3\" == *pull.plist ]]; then\n"
             "  sh=$(/usr/libexec/PlistBuddy -c 'Print :ProgramArguments:1' \"$3\")\n"
             "  env=$(/usr/libexec/PlistBuddy -c 'Print :ProgramArguments:2' \"$3\")\n"
             "  HOME=%s /bin/bash \"$sh\" \"$env\"\n"
             "fi\n" % (self.calls, self.home))
        self.mani = self.tmp / "make_manifest.py"
        self.mani.write_text("print('x')\n")

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def install(self):
        env = dict(os.environ, HOME=str(self.home), LAUNCHCTL_BIN=str(self.stub), WAIT_S="5")
        return subprocess.run(["/bin/bash", str(SRC / "evalfs1_pull_install.sh"), "123", "example.invalid", "22", "1000",
                               str(self.mani)], env=env, capture_output=True, text=True, timeout=120)

    def test_install_quotes_paths_and_unloads_when_unreachable(self):
        r = self.install()
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
        base = self.home / "Library" / "Application Support" / "hearlab-evalfs1-pull" / "123"
        got = subprocess.run(["/bin/bash", "-c", '. "$1"; printf "%s|%s" "$MANIFEST_PY" "$BASE"', "_",
                              str(base / "pull.env")], capture_output=True, text=True).stdout
        self.assertEqual(got, "%s|%s" % (base / "make_manifest.py", base))
        plist = (self.home / "Library" / "LaunchAgents" / "hearlab.evalfs1.pull.plist").read_text()
        self.assertIn(str(base / "evalfs1_pull.sh"), plist)
        self.assertNotIn("@", plist.replace("<?xml", ""))
        self.assertIn("unreachable", (base / "results" / "eval-fs1-pull" / "pull.log").read_text())
        lc = self.calls.read_text()
        self.assertIn("bootout gui/", lc)
        self.assertNotIn("awake", lc)
        self.assertIn("FAILED", r.stdout)

    def test_install_refuses_an_earlier_folder(self):
        (self.home / "Library" / "Application Support" / "hearlab-evalfs1-pull" / "123").mkdir(parents=True)
        r = self.install()
        self.assertEqual(r.returncode, 2)
        self.assertIn("REFUSED", r.stdout)


if __name__ == "__main__":
    unittest.main()
