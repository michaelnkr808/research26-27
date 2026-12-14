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
        (self.out / "eval-fs1" / "manifest.sha256").write_text("x")
        for n in ("setup.log", "run.log", "timer.log"):
            (self.remote / n).write_text(n)
        self.fakehome = self.tmp / "home"
        self.fakehome.mkdir()
        self.edir = self.tmp / "exp"
        (self.edir / "results").mkdir(parents=True)
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        self.calls = self.tmp / "calls.log"
        _exe(self.bin / "ssh", "#!/bin/bash\n"
             "echo ssh >> %s\n"
             "[ -e %s/DOWN ] && exit 255\n"
             "cmd=\"${@: -1}\"\n"
             "HOME=%s exec bash -c \"$cmd\"\n" % (self.calls, self.tmp, self.fakehome))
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
        self.env = self.tmp / "pull.env"
        self.write_env(created=1000, start_after=100)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def write_env(self, created, start_after):
        self.env.write_text("\n".join([
            "HOST=example.invalid", "PORT=22", "RUN=eval-fs1",
            "REMOTE_BASE=%s" % self.remote, "E_DIR=%s" % self.edir,
            "CREATED_UNIX=%d" % created, "START_AFTER_S=%d" % start_after,
            "PY=/opt/homebrew/bin/python3.11", "MANIFEST_PY=%s" % (self.bin / "manifest.py"),
            "SSH_BIN=%s" % (self.bin / "ssh"), "RSYNC_BIN=%s" % (self.bin / "rsync"),
            "NOW_CMD='echo 5000'", ""]))

    def run_pull(self):
        return subprocess.run(["/bin/bash", str(PULL), str(self.env)], capture_output=True, text=True, timeout=60)

    def calls_list(self):
        return self.calls.read_text().split() if self.calls.exists() else []

    @property
    def pulled(self):
        return self.edir / "results" / "eval-fs1-pull" / "PULLED"

    def test_before_start_does_nothing(self):
        self.write_env(created=1000, start_after=10000)
        self.assertEqual(self.run_pull().returncode, 0)
        self.assertEqual(self.calls_list(), [])

    def test_not_done_copies_nothing(self):
        self.assertEqual(self.run_pull().returncode, 0)
        self.assertEqual(self.calls_list(), ["ssh"])
        self.assertFalse(self.pulled.exists())

    def test_unreachable_is_logged(self):
        (self.out / "WORK_DONE").write_text("")
        (self.tmp / "DOWN").write_text("")
        self.assertEqual(self.run_pull().returncode, 0)
        self.assertFalse(self.pulled.exists())
        self.assertIn("unreachable", (self.edir / "results" / "eval-fs1-pull" / "pull.log").read_text())

    def test_done_pulls_with_copying_held_then_released(self):
        (self.out / "WORK_DONE").write_text("")
        self.assertEqual(self.run_pull().returncode, 0)
        dest = self.edir / "results" / "eval-fs1"
        self.assertTrue((dest / "intact" / "summary.json").exists())
        self.assertTrue((self.edir / "results" / "eval-fs1-pull" / "timer.log").exists())
        self.assertEqual(self.calls_list().count("copying_held"), 2)
        self.assertFalse((self.out / "COPYING").exists())
        text = self.pulled.read_text()
        self.assertIn("markers WORK_DONE", text)
        self.assertIn("manifest OK ['results/eval-fs1', '--check']", text)
        self.assertIn("rsync_out 0", text)

    def test_failure_marker_also_pulls(self):
        (self.out / "RUN_FAILED").write_text("")
        self.run_pull()
        self.assertIn("markers RUN_FAILED", self.pulled.read_text())

    def test_rsync_failure_releases_copying_and_retries(self):
        (self.out / "WORK_DONE").write_text("")
        (self.tmp / "RSYNC_FAIL").write_text("")
        self.run_pull()
        self.assertFalse(self.pulled.exists())
        self.assertFalse((self.out / "COPYING").exists())
        (self.tmp / "RSYNC_FAIL").unlink()
        self.run_pull()
        self.assertTrue(self.pulled.exists())

    def test_after_pulled_no_contact(self):
        (self.out / "WORK_DONE").write_text("")
        self.run_pull()
        self.calls.unlink()
        self.run_pull()
        self.assertEqual(self.calls_list(), [])

    def test_lock_blocks_a_second_run(self):
        (self.out / "WORK_DONE").write_text("")
        (self.edir / "results" / "eval-fs1-pull" / "lock").mkdir(parents=True)
        self.run_pull()
        self.assertEqual(self.calls_list(), [])

    def test_never_destroys_or_deletes(self):
        text = PULL.read_text()
        self.assertNotIn("destroy", text)
        self.assertNotIn("--delete", text)
        self.assertNotIn("vastai", text)

    def test_plist_polls_every_five_minutes(self):
        text = PLIST.read_text()
        self.assertIn("<key>StartInterval</key>\n  <integer>300</integer>", text)
        for k in ("@PULL_SH@", "@ENV_FILE@", "@DEST_LOGDIR@"):
            self.assertIn(k, text)
        r = subprocess.run(["/usr/bin/plutil", "-lint", "-"], input=text, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


class InstallTest(unittest.TestCase):
    def test_install_renders_and_loads(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            home = tmp / "home"
            home.mkdir()
            edir = tmp / "exp"
            (edir / "results").mkdir(parents=True)
            calls = tmp / "launchctl.log"
            stub = tmp / "launchctl"
            _exe(stub, "#!/bin/bash\necho \"$@\" >> %s\n" % calls)
            mani = tmp / "make_manifest.py"
            mani.write_text("print('x')\n")
            env = dict(os.environ, HOME=str(home), LAUNCHCTL_BIN=str(stub), CAFFEINATE_BIN="/usr/bin/true")
            r = subprocess.run(["/bin/bash", str(SRC / "evalfs1_pull_install.sh"), "123", "example.invalid", "22", "1000",
                                str(edir), str(mani)], env=env, capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            app = home / "Library" / "Application Support" / "hearlab-evalfs1-pull"
            plist = (home / "Library" / "LaunchAgents" / "hearlab.evalfs1.pull.plist").read_text()
            self.assertIn(str(app / "evalfs1_pull.sh"), plist)
            self.assertIn(str(app / "pull.env"), plist)
            self.assertNotIn("@", plist.replace("<?xml", ""))
            pe = (app / "pull.env").read_text()
            self.assertIn("START_AFTER_S=72000", pe)
            self.assertIn("REMOTE_BASE=/workspace/evalfs1", pe)
            self.assertIn("unreachable", (edir / "results" / "eval-fs1-pull" / "pull.log").read_text())
            lc = calls.read_text()
            self.assertIn("bootstrap gui/", lc)
            self.assertIn("submit -l hearlab.evalfs1.awake", lc)
        finally:
            shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main()
