"""Shell scripts, run with stub adb/curl (or DRY_RUN) from a directory outside the repo."""
import hashlib
import json
import os
import subprocess
import sys

import pytest

from bench import runner

ROOT = runner.ROOT
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
import make_plan  # noqa: E402


def stub_bin(tmp_path, log):
    """adb and curl stubs that log their arguments; `adb shell ls` lists one result file."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "adb").write_text(f"""#!/usr/bin/env bash
printf '%s\\n' "$*" >> "{log}"
case "$1 $2" in
  "shell ls "*) echo "run-1.jsonl" ;;
  pull*) printf '{{}}\\n' > "$3" ;;
esac
exit 0
""")
    (bin_dir / "curl").write_text("#!/usr/bin/env bash\necho ok\n")
    for f in bin_dir.iterdir():
        f.chmod(0o755)
    return bin_dir


def run_script(name, args, cwd, env=None):
    full_env = {**os.environ, **(env or {})}
    return subprocess.run(["bash", str(SCRIPTS / name), *args], cwd=cwd, env=full_env,
                          capture_output=True, text=True, timeout=60)


@pytest.fixture
def push_setup(tmp_path):
    work = tmp_path / "work"
    (work / "models").mkdir(parents=True)
    (work / "reqs").mkdir()
    model = work / "models" / "a b.gguf"
    model.write_bytes(b"GGUF fake model")
    (work / "reqs" / "smoke 30.jsonl").write_text('{"item_id": "mmlu-1"}\n')
    plan = {"plan_id": "p", "jobs": [{"file": "a b.gguf", "sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
                                      "requests": "smoke 30.jsonl"}]}
    (work / "plan.json").write_text(json.dumps(plan))
    return work


@pytest.mark.parametrize("platform", ["android", "ios"])
def test_app_push_relative_paths_and_spaces(push_setup, platform):
    res = run_script("app_push.sh", [platform, "plan.json", "models/a b.gguf"], push_setup,
                     {"DRY_RUN": "1", "REQUESTS_DIR": "reqs"})
    assert res.returncode == 0, res.stderr
    assert "smoke 30.jsonl" in res.stdout and "a b.gguf" in res.stdout
    assert "1 requests file(s), 1 model(s)" in res.stdout


def test_app_push_sha_mismatch_with_spaces(push_setup):
    (push_setup / "models" / "a b.gguf").write_bytes(b"changed")
    res = run_script("app_push.sh", ["android", "plan.json", "models/a b.gguf"], push_setup,
                     {"DRY_RUN": "1", "REQUESTS_DIR": "reqs"})
    assert res.returncode == 1 and "sha256 mismatch" in res.stderr


def test_app_push_default_requests_dir_is_the_harness(push_setup):
    res = run_script("app_push.sh", ["android", "plan.json"], push_setup, {"DRY_RUN": "1"})
    assert res.returncode == 1
    assert f"requests file missing: {ROOT}/requests/smoke 30.jsonl" in res.stderr


def test_app_pull_inbox_relative_to_cwd(tmp_path):
    log = tmp_path / "adb.log"
    work = tmp_path / "work"
    work.mkdir()
    env = {"PATH": f"{stub_bin(tmp_path, log)}:{os.environ['PATH']}", "INBOX": "inbox"}
    res = run_script("app_pull.sh", ["android"], work, env)
    assert res.returncode == 0, res.stderr
    assert (work / "inbox" / "run-1.jsonl").exists()


def deploy(tmp_path, *args):
    log = tmp_path / "adb.log"
    env = {"PATH": f"{stub_bin(tmp_path, log)}:{os.environ['PATH']}"}
    res = run_script("android_deploy.sh", ["models/x.gguf", *args], tmp_path, env)
    return res, log.read_text() if log.exists() else ""


def test_android_deploy_defaults_to_app_thread_count(tmp_path):
    res, log = deploy(tmp_path)
    assert res.returncode == 0, res.stderr
    engine = " ".join(make_plan.ENGINE_ARGS["android"])
    assert engine == "-c 4096 -t 8 --jinja --cache-ram 0"
    assert f"--port 8080 {engine} >" in log
    assert f"--engine-args '{engine}'" in res.stdout
    assert "warning" not in res.stderr


def test_android_deploy_warns_on_other_thread_counts(tmp_path):
    res, log = deploy(tmp_path, "4")
    assert res.returncode == 0 and "-t 4 " in log
    assert "differs from the app's -t 8" in res.stderr


def test_android_deploy_rejects_non_numeric_threads(tmp_path):
    res, log = deploy(tmp_path, "eight")
    assert res.returncode == 2 and log == ""
