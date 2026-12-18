"""End-to-end CLI tests: multiprocessing streaming writes, gzip I/O, and
unparsable-record handling.

Order is intentionally NOT asserted between -nCPU 1 and -nCPU 4 runs: since
main() streams results via a ProcessPoolExecutor / a drained GPU result queue
instead of collecting an input-ordered list first, record order in -out/-bad
reflects completion order, not input order. Tests below compare pose sets
grouped by a stable per-molecule key (PDB_ID) instead of position.

Run: pytest -q (in the strain_energy conda env).
"""
import gzip
import os

import pytest
from rdkit import Chem

from strain_energy import cli, io
from strain_energy.analysis import _FLAT_LABELS

# Poses per input record: input + H opt + one per constrained width + loc Min + glb Min +
# near local Min (0.5A) + near local Min (1A).
# Derived from analysis._FLAT_LABELS rather than hardcoded -- the previous literal 9
# silently went stale when the constrained ladder was widened, and these tests failed.
LADDER_POSES = 2 + len(_FLAT_LABELS) + 4

MOLS = os.path.join(os.path.dirname(__file__), "mols")
FIVE = os.path.join(MOLS, "five_mols.sdf")


def _crash_worker(mol_bytes):
    """Stand-in for _process_pickled that kills its worker abruptly (no
    exception, like a native SIGABRT/SIGSEGV or the OOM killer's SIGKILL) so
    the pool breaks rather than returning a result. os._exit skips cleanup,
    exactly as a signal-killed process would."""
    os._exit(1)

# Parses fine (0-atom mol) but throws deep inside backend processing --
# exercises the try/except in _run_one that DOES have a record to route to
# -bad (as opposed to a record RDKit can't parse into a Mol at all, which
# never reaches _run_one and is only ever warned about, never written --
# see test_io.py's test_unparsable_record_yields_none_plain_and_gz).
_ZERO_ATOM_BLOCK = """broken_record
  garbage garbage

  0  0  0  0  0  0  0  0  0  0999 V2000
M  END
$$$$
"""


def _run_cli(in_path, out_path, *, ncpu=1, bad_path=None, max_confs=8, forcefield=None,
             shard=None, n_shards=None):
    args = ["-in", str(in_path), "-out", str(out_path),
            "-nCPU", str(ncpu), "-maxConfs", str(max_confs)]
    if bad_path is not None:
        args += ["-bad", str(bad_path)]
    if forcefield is not None:
        args += ["-forcefield", forcefield]
    if n_shards is not None:
        args += ["-nShards", str(n_shards), "-shard", str(shard)]
    rc = cli.main(args)
    assert rc == 0


def _pose_keys(path):
    """(PDB_ID, type, rounded deltaE) per pose -- stable across completion order."""
    recs = list(io.read_records(str(path)))
    return sorted((m.GetProp("PDB_ID"), m.GetProp("type"), round(float(m.GetProp("deltaE")), 1))
                  for m in recs if m is not None)


def test_ncpu1_vs_ncpu4_same_pose_set(tmp_path):
    out1 = tmp_path / "out1.sdf"
    out4 = tmp_path / "out4.sdf"
    _run_cli(FIVE, out1, ncpu=1)
    _run_cli(FIVE, out4, ncpu=4)

    keys1 = _pose_keys(out1)
    keys4 = _pose_keys(out4)
    assert len(keys1) == len(keys4)
    # same (molecule, type) pairs present regardless of completion order
    assert [(k[0], k[1]) for k in keys1] == [(k[0], k[1]) for k in keys4]
    # deltaE must be REPRODUCIBLE across -nCPU, not merely close.
    #
    # This assertion used to be `abs(e1 - e4) < 0.5`, and that slack is precisely what hid
    # a real bug: the process pool serialized records with Mol.ToBinary(), which truncates
    # conformer coordinates to float32 (~2e-6 A), so workers began their minimizations from
    # different geometry than the serial path. Usually noise, but it could flip a minimizer
    # into another basin -- 0.04 kcal/mol on MMFF94s and 1.16 kcal/mol on openff-2.2.0,
    # i.e. strain energies silently depended on how many CPUs you ran with. Fixed in
    # cli._dump_record / _load_record. Keep this exact so it cannot regress.
    assert keys1 == keys4


def test_shards_partition_input_and_merge_to_unsharded(tmp_path):
    """`-nShards N -shard i` must process a DISJOINT slice of records, and concatenating all
    shards must reproduce the unsharded run EXACTLY -- same molecules, same poses, same deltaE.
    (Each ligand is scored identically whether or not it is in a shard; sharding only selects
    WHICH ligands a job handles.) This is what makes the parallelized production run correct."""
    out_all = tmp_path / "all.sdf"
    _run_cli(FIVE, out_all, ncpu=1)
    ref = _pose_keys(out_all)

    N = 3
    per_shard = []
    for i in range(N):
        out_i = tmp_path / f"shard_{i}.sdf"
        _run_cli(FIVE, out_i, ncpu=1, shard=i, n_shards=N)
        per_shard.append(_pose_keys(out_i))

    # molecule sets across shards are pairwise disjoint (no ligand scored twice)
    mol_sets = [{k[0] for k in ks} for ks in per_shard]
    for a in range(N):
        for b in range(a + 1, N):
            assert mol_sets[a].isdisjoint(mol_sets[b]), f"shards {a},{b} overlap"
    # union of shards == the unsharded run, pose-for-pose (partition is complete AND scoring is
    # identical -- nothing dropped, nothing changed)
    merged = sorted(k for ks in per_shard for k in ks)
    assert merged == ref


def test_shard_index_out_of_range_errors(tmp_path):
    import pytest
    with pytest.raises(SystemExit):
        _run_cli(FIVE, tmp_path / "x.sdf", shard=3, n_shards=3)   # valid indices are 0,1,2


def test_orig_name_preserved_across_parallel_runs(tmp_path):
    """Real multi-molecule inputs (e.g. ligand SDFs exported from a structure
    database) often carry no SD tags besides a per-record title -- unlike
    five_mols.sdf's PDB_ID-tagged fixtures -- so _orig_name_ must reproduce that title exactly, and must
    survive the -nCPU>1 process-pool path (pickled through ToBinary()), not
    just the serial path."""
    from rdkit import Chem as _Chem
    from rdkit.Chem import AllChem as _AllChem

    names = ["mol_alpha", "mol_beta", "mol_gamma"]
    in_path = tmp_path / "multi.sdf"
    writer = _Chem.SDWriter(str(in_path))
    for i, name in enumerate(names):
        mol = _Chem.AddHs(_Chem.MolFromSmiles("CCO" if i % 2 == 0 else "c1ccccc1"))
        _AllChem.EmbedMolecule(mol, randomSeed=i + 1)
        mol.SetProp("_Name", name)
        writer.write(mol)
    writer.close()

    for ncpu in (1, 4):
        out_path = tmp_path / f"out_{ncpu}.sdf"
        _run_cli(in_path, out_path, ncpu=ncpu, max_confs=5)
        recs = list(io.read_records(str(out_path)))
        by_name = {}
        for r in recs:
            by_name.setdefault(r.GetProp("_orig_name_"), []).append(r)
        assert set(by_name) == set(names)
        assert all(len(poses) == LADDER_POSES for poses in by_name.values())


def test_gzip_in_and_out_through_cli(tmp_path):
    gz_in = tmp_path / "one.sdf.gz"
    with open(os.path.join(MOLS, "4jpe_1M7.sdf")) as src, gzip.open(gz_in, "wt") as dst:
        dst.write(src.read())

    gz_out = tmp_path / "out.sdf.gz"
    _run_cli(gz_in, gz_out, ncpu=1)

    with open(gz_out, "rb") as fh:
        assert fh.read(2) == b"\x1f\x8b"

    recs = list(io.read_records(str(gz_out)))
    assert len(recs) == LADDER_POSES  # full ladder for one input record
    assert all(r is not None for r in recs)


def test_bad_record_routed_and_batch_continues_parallel(tmp_path):
    good_block = open(os.path.join(MOLS, "4jpe_1M7.sdf")).read()
    mixed = tmp_path / "mixed.sdf"
    mixed.write_text(good_block + _ZERO_ATOM_BLOCK)

    out_path = tmp_path / "out.sdf"
    bad_path = tmp_path / "bad.sdf"
    _run_cli(mixed, out_path, ncpu=2, bad_path=bad_path)

    out_recs = list(io.read_records(str(out_path)))
    assert len(out_recs) == LADDER_POSES  # the good record's full ladder made it through
    assert all(r is not None for r in out_recs)

    bad_recs = list(io.read_records(str(bad_path)))
    assert len(bad_recs) == 1  # the unparsable record was routed to -bad


def test_resolve_premin():
    r = cli._resolve_premin
    # aimnet2: NO auto-enable. Measured (n=25, docs/AIMNet2_Backend.md): pre-min is slower
    # (0.85x) and has no effect on the reported glb-Min (95% CI spans zero). Its old benefit
    # was compensating for batched-FIRE under-convergence, which only reached the output
    # because the glb-Min LBFGS polish was a no-op; with that fixed it is redundant.
    assert r(None, "aimnet2") is None
    # gfn2-xtb-alpb: STILL auto-enabled -- and now for a MEASURED reason (n=25),
    # not merely an unexamined default. Its verdict is the opposite of aimnet2's: 1.50x FASTER
    # with pre-min, no accuracy effect (+0.054 kcal/mol, 95% CI [-0.006, +0.130]). ANCopt is far
    # costlier per conformer than batched-GPU FIRE, so pre-min's fixed MMFF cost pays for itself
    # here; and with batch_matches_serial=True it never had the no-op-polish confound.
    # This assertion is the guard against a future *global* pre-min removal.
    assert r(None, "gfn2-xtb-alpb") == "MMFF94s"
    assert r(None, "MMFF94s") is None             # unset -> off
    assert r(None, "openff-2.2.0") is None
    # the flag still works when asked for explicitly
    assert r("MMFF94s", "aimnet2") == "MMFF94s"
    assert r("openff-2.2.0", "aimnet2") == "openff-2.2.0"
    assert r("none", "gfn2-xtb-alpb") is None     # explicit off overrides auto-enable
    assert r("MMFF94s", "MMFF94s") is None        # no-op: pre-min FF == scoring FF


def test_progress_reports_counts(capsys):
    """_Progress tallies done/bad and emits a [progress] line. Uses the
    final-record path (done == total always logs) with a large interval so the
    test is not timing-dependent.
    """
    p = cli._Progress(total=3, interval=1e9)
    p.tick("ok")
    p.tick("error")
    p.tick("ok")  # done == total -> forces the log

    assert p.done == 3
    assert p.bad == 1
    lines = [ln for ln in capsys.readouterr().err.splitlines() if "[progress]" in ln]
    assert len(lines) == 1  # only the final tick logged (interval never elapsed)
    assert "3/3 molecules done" in lines[0]
    assert "(1 bad)" in lines[0]


def test_cpu_pool_fails_loudly_on_worker_death(tmp_path, monkeypatch):
    """A worker dying abruptly (signal, not a caught Python exception) must make
    _run_cpu_pool return non-zero and finish promptly, rather than hang the
    result iterator forever -- the failure mode that wedged the production
    OpenFF run at high -nCPU. Patch _process_pickled to os._exit so every task
    kills its worker; the ProcessPoolExecutor should raise BrokenProcessPool,
    which _run_cpu_pool converts into a clean rc=1.
    """
    from strain_energy.analysis import Options

    monkeypatch.setattr(cli, "_process_pickled", _crash_worker)
    records = list(io.read_records(FIVE))
    out_writer = io.SDFWriter(str(tmp_path / "out.sdf"))
    try:
        rc = cli._run_cpu_pool("MMFF94s", Options(max_confs=5), ncpu=2, device=None,
                               records=records, out_writer=out_writer, bad_writer=None)
    finally:
        out_writer.close()

    assert rc == 1  # did not hang; reported failure instead


def test_run_gpu_pool_falls_back_without_cuda(tmp_path, monkeypatch):
    """_run_gpu_pool must report "no GPUs visible" (return None) rather than
    hang or error when torch reports zero CUDA devices, so the caller falls back
    to the CPU path.

    The zero-CUDA condition is FORCED via monkeypatch rather than inherited from
    the host. Previously this test just assumed the machine had no GPU: on a CUDA
    box `_resolve_gpu_count` returns a real count, `_run_gpu_pool` actually runs
    and returns 0, and the test failed (`assert 0 is None`) without the fallback
    branch ever being exercised. It was passing only by accident of hardware.
    """
    from strain_energy.analysis import Options
    import torch

    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)

    records = [io.read_first_record(os.path.join(MOLS, "4jpe_1M7.sdf"))]
    out_writer = io.SDFWriter(str(tmp_path / "out.sdf"))
    bad_writer = None
    try:
        ran = cli._run_gpu_pool("aimnet2", Options(max_confs=5), ncpu=1, ngpu=2,
                                records=records, out_writer=out_writer,
                                bad_writer=bad_writer)
    finally:
        out_writer.close()

    assert ran is None  # declined (no CUDA) -> caller falls back to the CPU path


def test_resolve_aimnet2_cpu_path():
    """Device/parallelism for a GPU backend without a GPU worker pool (C3 no-CUDA crash,
    R1 forked-workers-on-one-GPU). CUDA present -> serial on the one GPU (device
    None, a CPU pool is downgraded to serial); no CUDA -> device 'cpu' and a CPU
    pool is allowed to stand."""
    r = cli._resolve_gpu_backend_cpu_path
    # CUDA present, would-be CPU pool -> forced serial on the single GPU (R1)
    device, parallel, threads, warn = r(parallel=True, ncpu=8, cuda_available=True)
    assert device is None and parallel is False and threads == 8 and warn
    # CUDA present, already serial -> unchanged, no warning
    device, parallel, threads, warn = r(parallel=False, ncpu=1, cuda_available=True)
    assert device is None and parallel is False and threads == 1 and warn is None
    # No CUDA -> device 'cpu' (never cuda:0), CPU pool preserved (C3)
    device, parallel, threads, warn = r(parallel=True, ncpu=8, cuda_available=False)
    assert device == "cpu" and parallel is True and threads == 1 and warn is None
    # No CUDA, serial -> device 'cpu', ETKDG threaded by -nCPU
    device, parallel, threads, warn = r(parallel=False, ncpu=4, cuda_available=False)
    assert device == "cpu" and parallel is False and threads == 4 and warn is None


def test_drain_gpu_results_normal_and_worker_death(tmp_path):
    """The GPU result drain must (a) write every result when workers stay alive
    and (b) abort promptly (rc=1) rather than hang forever if all workers die
    before posting outstanding results -- the GPU-pool analogue of the CPU
    pool's BrokenProcessPool fail-fast (C1). Exercised with a plain queue and a
    liveness callable, no real processes."""
    import queue as _queue

    # (a) all results present, workers alive -> drains everything, rc 0
    q = _queue.Queue()
    for i in range(3):
        q.put(i)
    got = []
    rc = cli._drain_gpu_results(q, lambda: True, 3, got.append, poll_timeout=0.05)
    assert rc == 0 and got == [0, 1, 2]

    # (b) 2 of 3 results, then all workers dead -> writes the 2, aborts rc 1,
    #     does not block on the missing third
    q = _queue.Queue()
    q.put("a")
    q.put("b")
    got = []
    rc = cli._drain_gpu_results(q, lambda: False, 3, got.append, poll_timeout=0.05)
    assert rc == 1 and got == ["a", "b"]


def test_openff_through_the_cli_pool_ncpu1_matches_ncpu2(tmp_path):
    """OpenFF end-to-end through the CLI, serial vs the process pool.

    COVERAGE GAP THIS CLOSES: every other CLI test relies on the default -forcefield
    (MMFF94s), and test_analysis.py only ever constructs MMFFBackend -- so nothing
    exercised OpenFF through analyze_record inside pool workers. That matters because
    OpenFFBackend caches a live OpenMM Context on its Prepared (_vanilla_context), which
    is created per molecule inside each worker. A stale/shared Context, or one that
    failed to survive the fork/spawn boundary, would show up here as differing energies
    between the serial and pooled runs -- and nowhere else.

    Kept deliberately small: OpenFF is slow (NAGL charge assignment per molecule).
    """
    pytest.importorskip("openff.toolkit")

    out1 = tmp_path / "off_1.sdf"
    out2 = tmp_path / "off_2.sdf"
    _run_cli(FIVE, out1, ncpu=1, max_confs=4, forcefield="openff-2.2.0")
    _run_cli(FIVE, out2, ncpu=2, max_confs=4, forcefield="openff-2.2.0")

    keys1, keys2 = _pose_keys(out1), _pose_keys(out2)
    assert keys1, "no poses written"
    assert len(keys1) == len(keys2)
    # identical (molecule, rung, deltaE) set regardless of worker completion order
    assert keys1 == keys2
