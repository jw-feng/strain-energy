"""Multi-GPU tests for the AIMNet2 GPU worker pool (see docs/Architecture.md,
"GPU worker pool") -- the checks that need 2+ physical GPUs (not just CUDA-available, which test_cli.py's
test_run_gpu_pool_falls_back_without_cuda already covers): distinct-GPU
pinning, records distributed/returned exactly once, and GPU-worker error
handling without wedging the pool.

Skipped entirely unless torch reports >=2 CUDA devices. Run on a multi-GPU
node, e.g.:

    conda activate strain_energy
    pytest -q tests/test_gpu_pool_multi.py -v
"""
import multiprocessing as mp
import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")

if torch.cuda.device_count() < 2:
    pytest.skip("needs >=2 CUDA devices", allow_module_level=True)

from strain_energy import cli, io
from strain_energy.analysis import Options, _FLAT_LABELS

MOLS = os.path.join(os.path.dirname(__file__), "mols")
FIVE = os.path.join(MOLS, "five_mols.sdf")
N_GPUS = min(4, torch.cuda.device_count())
# Poses per record, same derivation as test_cli.LADDER_POSES (don't hardcode: it has
# gone stale before when the constrained ladder was widened).
LADDER_POSES = 2 + len(_FLAT_LABELS) + 4

# Parses fine (0-atom mol) but throws deep inside analyze_record -- see
# test_cli.py's copy of this fixture. ETKDGv3Generator.generate explicitly
# raises "failed to embed any conformer" on 0 atoms, so this fixture throws
# under every backend, not just MMFF -- safe to reuse for the aimnet2 path.
_ZERO_ATOM_BLOCK = """broken_record
  garbage garbage

  0  0  0  0  0  0  0  0  0  0999 V2000
M  END
$$$$
"""


def test_workers_pin_distinct_physical_gpus():
    """Each of the N worker processes must land on a distinct physical GPU,
    not just report a distinct requested index -- confirmed via every
    worker's own torch.cuda.get_device_properties(0) *after*
    CUDA_VISIBLE_DEVICES is set in that process, which is the only way to
    prove the remapping actually isolated one physical device per worker
    rather than all of them quietly sharing GPU 0.
    """
    ctx = mp.get_context("spawn")
    task_q, result_q, report_q = ctx.Queue(), ctx.Queue(), ctx.Queue()
    for _ in range(N_GPUS):
        task_q.put(None)  # stop sentinel, queued before workers start

    procs = [ctx.Process(target=cli._gpu_worker_loop,
                         args=(i, "aimnet2", Options(max_confs=5),
                               task_q, result_q, report_q))
             for i in range(N_GPUS)]
    for p in procs:
        p.start()

    reports = [report_q.get(timeout=120) for _ in range(N_GPUS)]
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0, f"worker {p.pid} exited with {p.exitcode}"

    gpu_ids = sorted(r[0] for r in reports)
    uuids = {r[2] for r in reports}
    assert gpu_ids == list(range(N_GPUS))
    assert len(uuids) == N_GPUS, f"workers did not land on distinct physical GPUs: {reports}"


def _pose_keys(path):
    recs = list(io.read_records(str(path)))
    return sorted((m.GetProp("PDB_ID"), m.GetProp("type"), round(float(m.GetProp("deltaE")), 1))
                  for m in recs if m is not None)


def test_records_distributed_exactly_once_across_gpus(tmp_path):
    """five_mols.sdf (5 records) through -nGPU N: every record's full ladder
    (LADDER_POSES poses) must appear exactly once in -out -- none dropped, none duplicated
    by the work-queue distribution across processes -- and must match a
    single-GPU (-nGPU 1) run's pose set within the same deltaE tolerance
    used for the CPU nCPU1-vs-nCPU4 comparison in test_cli.py.
    """
    out_multi = tmp_path / "out_multi.sdf"
    out_single = tmp_path / "out_single.sdf"
    assert cli.main(["-in", FIVE, "-out", str(out_multi), "-forcefield", "aimnet2",
                     "-nGPU", str(N_GPUS), "-nCPU", "4", "-maxConfs", "8"]) == 0
    assert cli.main(["-in", FIVE, "-out", str(out_single), "-forcefield", "aimnet2",
                     "-nGPU", "1", "-nCPU", "1", "-maxConfs", "8"]) == 0

    multi = _pose_keys(out_multi)
    single = _pose_keys(out_single)
    assert len(multi) == 5 * LADDER_POSES  # 5 records, none dropped/duplicated
    assert [(k[0], k[1]) for k in multi] == [(k[0], k[1]) for k in single]
    for (_, _, e_multi), (_, _, e_single) in zip(multi, single):
        assert abs(e_multi - e_single) < 1.0


def test_gpu_worker_error_does_not_wedge_pool(tmp_path):
    """A record that throws inside _gpu_worker_loop must land in -bad while
    the batch's good record still completes and the process pool actually
    exits -- run out-of-process with a hard timeout so a wedged
    task_q/result_q (or a hung sibling worker) fails the test instead of
    hanging the whole run indefinitely.
    """
    good = open(os.path.join(MOLS, "4jpe_1M7.sdf")).read()
    mixed = tmp_path / "mixed.sdf"
    mixed.write_text(good + _ZERO_ATOM_BLOCK)
    out_path = tmp_path / "out.sdf"
    bad_path = tmp_path / "bad.sdf"

    cmd = [sys.executable, "-m", "strain_energy.cli",
           "-in", str(mixed), "-out", str(out_path), "-bad", str(bad_path),
           "-forcefield", "aimnet2", "-nGPU", str(N_GPUS), "-maxConfs", "5"]
    try:
        proc = subprocess.run(cmd, timeout=300, capture_output=True, text=True)
    except subprocess.TimeoutExpired:
        pytest.fail("CLI hung -- GPU worker error likely wedged task_q/result_q "
                    "or left a sibling worker waiting forever")
    assert proc.returncode == 0, proc.stderr

    out_recs = list(io.read_records(str(out_path)))
    assert len(out_recs) == 9  # the good record's full ladder made it through
    bad_recs = list(io.read_records(str(bad_path)))
    assert len(bad_recs) == 1  # the 0-atom record was routed to -bad
