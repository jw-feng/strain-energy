"""Command-line entry point: strain-energy conformational analysis."""
from __future__ import annotations

import argparse
import dataclasses
import os
import sys
import time

from rdkit import Chem

from . import io
from .analysis import Options, analyze_record, poses_to_mols
from .generators import ETKDGv3Generator

# preserve SD properties across pickling (multiprocessing) and copies
Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)

_FORCEFIELDS = ("MMFF94s", "openff-2.2.0", "openff-2.2.0-gbsa", "aimnet2",
                "aimnet2-alpb-sp", "gfn2-xtb-alpb")

# Backends that need a GPU (AIMNet2 NNP scoring): eligible for the -nGPU worker pool, and
# routed through _resolve_gpu_backend_cpu_path when no pool runs. A plain string check on
# "aimnet2" would miss the additive-solvent subclass, which relaxes on the same GPU surface.
_GPU_BACKENDS = ("aimnet2", "aimnet2-alpb-sp")

# how often (wall seconds) the driver emits a [progress] line to stderr
_PROGRESS_INTERVAL_S = 30.0

# per-worker globals (set by _init_worker)
_BACKEND = None
_GENERATOR = None
_OPTIONS = None

_THREAD_ENV_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def _limit_native_threads(n: int = 1) -> None:
    """Cap OpenMP/BLAS/PyTorch thread pools in this process.

    NAGL's PyTorch charge model (OpenFFBackend.prepare) and other native math
    libraries default to a thread pool sized to every detected CPU, without
    regard for how many sibling worker processes exist. Inside a large
    multiprocessing.Pool that becomes N workers x hundreds of threads each,
    exhausting the host's fork/thread capacity (observed: OMP thread-alloc
    errors and fork() EAGAIN). Set before any backend/model is constructed.
    """
    for var in _THREAD_ENV_VARS:
        os.environ[var] = str(n)


def _warn(*msg):
    print(*msg, file=sys.stderr)


def _fmt_duration(seconds: float) -> str:
    """Compact human-readable duration, e.g. '45s', '3m12s', '2h10m'."""
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


class _Progress:
    """Counts finished records and emits a throttled [progress] line to stderr.

    Ticked once per record from ``_write_result`` (the common choke point for
    the serial, CPU-pool, and GPU-pool paths), so it works regardless of output
    format -- important because gzip output is buffered and invisible on disk
    mid-run. Logs at most once per ``interval`` seconds, plus always on the
    final record (``done == total``).
    """

    def __init__(self, total: int, interval: float = _PROGRESS_INTERVAL_S):
        self.total = total
        self.interval = interval
        self.done = 0
        self.bad = 0
        self.start = time.monotonic()
        self.last_log = self.start

    def tick(self, status: str) -> None:
        self.done += 1
        if status in ("error", "bad"):
            self.bad += 1
        now = time.monotonic()
        if self.done >= self.total or now - self.last_log >= self.interval:
            self.last_log = now
            self._log(now)

    def _log(self, now: float) -> None:
        elapsed = now - self.start
        rate = self.done / elapsed if elapsed > 0 else 0.0
        eta = (f", ~{_fmt_duration((self.total - self.done) / rate)} remaining"
               if rate > 0 and self.done < self.total else "")
        _warn(f"[progress] {self.done}/{self.total} molecules done "
              f"({self.bad} bad) -- {_fmt_duration(elapsed)} elapsed{eta}")


def build_backend(forcefield: str, device: str | None = None):
    if forcefield == "MMFF94s":
        from .backends import MMFFBackend
        return MMFFBackend(variant="MMFF94s")
    if forcefield == "openff-2.2.0":
        from .backends import OpenFFBackend
        return OpenFFBackend()
    if forcefield == "openff-2.2.0-gbsa":
        from .backends import OpenFFGBSABackend
        return OpenFFGBSABackend()
    if forcefield == "aimnet2":
        from .backends import AIMNet2Backend
        return AIMNet2Backend(device=device)
    if forcefield == "aimnet2-alpb-sp":
        from .backends import AIMNet2ALPBSinglePointBackend
        return AIMNet2ALPBSinglePointBackend(device=device)
    if forcefield == "gfn2-xtb-alpb":
        from .backends import GFN2XTBALPBBackend
        return GFN2XTBALPBBackend()
    raise ValueError(f"unknown forcefield: {forcefield}")


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="strain-energy",
        description="Conformational strain-energy analysis of 3D molecule poses.")
    p.add_argument("-in", dest="in_path", required=True, help="input SDF")
    p.add_argument("-out", dest="out_path", required=True, help="output SDF")
    p.add_argument("-ref", dest="ref_path", help="3D reference fragment (SDF) for inRMSD/alignment")
    p.add_argument("-bad", dest="bad_path", help="records with problems go here")
    p.add_argument("-nCPU", dest="ncpu", type=int, default=1, help="CPU workers")
    p.add_argument("-nGPU", dest="ngpu", type=int, default=0,
                   help="GPU workers (aimnet2 / aimnet2-alpb-sp)")
    p.add_argument("-maxConfs", dest="max_confs", type=int, default=500,
                   help="ETKDGv3 conformers for the global-min search")
    p.add_argument("-outputBest", dest="max_rmsd", type=float, default=999.0,
                   help="output only the lowest-deltaE pose with inRMSD <= this")
    p.add_argument("-harmonic", action="store_true", help="harmonic instead of flat-bottom restraints")
    p.add_argument("-optH", action="store_true", help="constrained series starts from H-optimized geometry")
    p.add_argument("-forcefield", dest="forcefield", choices=_FORCEFIELDS,
                   default="MMFF94s", help="force field AND backend (default MMFF94s)")
    p.add_argument("-preMin", dest="premin", choices=("none", "MMFF94s", "openff-2.2.0"),
                   default=None,
                   help="pre-relax glb-Min conformers with this FF (flat-bottom heavy-atom "
                        "restrained) before scoring; auto-enabled (MMFF94s) only for "
                        "-forcefield gfn2-xtb-alpb, else none (see _PREMIN_AUTO_BACKENDS)")
    p.add_argument("-debug", action="store_true", help="verbose / keep intermediates")
    p.add_argument("-nShards", dest="n_shards", type=int, default=1,
                   help="split the input across N independent jobs (SLURM array): process only "
                        "records[shard::nShards]. Whole records per shard, so each ligand is scored "
                        "on one machine. Merge the per-shard outputs afterward.")
    p.add_argument("-shard", dest="shard", type=int, default=0,
                   help="this job's shard index in [0, nShards)")
    return p.parse_args(argv)


# Backends whose glb-Min search is the bottleneck AND which measurably benefit from
# starting closer to a relaxed geometry. `-preMin` is auto-enabled for these when unset.
#
# aimnet2 is NOT in this list (measured; see docs/AIMNet2_Backend.md, "Collapsed geometries"):
#   * SLOWER: pre-min costs ~9.7 s/mol on top of the batched-LBFGS glb-Min search, and
#     re-derived on the fixed calculator it is ~1.7x more expensive end to end (15.2 vs 8.8 s/lig).
#   * No accuracy benefit: it is WORSE on 8 of 11 clash-containing ligands. Its only theoretical
#     draw -- repairing an ETKDG clash before the NNP sees it -- is handled instead, and surgically,
#     by analysis._select_physical_glb (rejects a collapsed glb-Min candidate; docs/AIMNet2_Backend.md, "Collapsed geometries"). pre-min
#     perturbs all ~500 conformers to fix ~0.06% of them.
# gfn2-xtb-alpb is KEPT -- measured on its own (n=25) and the verdict is the
# OPPOSITE of aimnet2's:
#   * FASTER (1.50x): 2988 -> 1990 s/mol, of which the pre-min itself is only 23.6 s. ANCopt
#     costs orders of magnitude more per conformer than aimnet2's batched-GPU FIRE, so the
#     same fixed MMFF cost is negligible here and dominant there.
#   * No accuracy effect: +0.054 kcal/mol, 95% CI [-0.006, +0.130] (spans zero). It also has
#     batch_matches_serial=True and properly minimizes ALL ~500 conformers, so it never had
#     the no-op-polish confound that pre-min was silently compensating for on aimnet2.
# aimnet2-alpb-sp is DELIBERATELY excluded too (considered, not overlooked): its geometry search
# is plain aimnet2's batched-LBFGS glb-Min, unchanged, so the same no-benefit-to-worse verdict
# carries over -- the solvent single-point rides on top of the identical gas relaxation.
_PREMIN_AUTO_BACKENDS = ("gfn2-xtb-alpb",)


def _resolve_premin(premin_arg, forcefield):
    """Resolve the -preMin choice to a FF name or None.

    Unset (None) auto-enables MMFF94s for the backends in ``_PREMIN_AUTO_BACKENDS``,
    else none. An explicit ``none`` disables it; an explicit FF name always enables it
    (including for aimnet2, where it is no longer on by default -- see above). A pre-min
    FF equal to the scoring force field is a no-op (pre-minning with the same FF you then
    score with does nothing).
    """
    if premin_arg is None:
        premin = "MMFF94s" if forcefield in _PREMIN_AUTO_BACKENDS else "none"
    else:
        premin = premin_arg
    if premin == "none":
        return None
    if premin == forcefield:
        _warn(f"[premin] -preMin {premin} equals -forcefield {forcefield}; disabling (no-op)")
        return None
    return premin


def _init_worker(forcefield, options, device):
    global _BACKEND, _GENERATOR, _OPTIONS
    _limit_native_threads()
    _BACKEND = build_backend(forcefield, device=device)
    _GENERATOR = ETKDGv3Generator()
    _OPTIONS = options


def _dump_record(mol):
    """Serialize a record for a worker WITHOUT losing coordinate precision.

    ``Mol.ToBinary()`` (and plain ``pickle``, which uses it) stores conformer coordinates
    as **float32**, truncating them by ~2e-6 A. That is enough to change the answer: a
    worker would start its minimizations from slightly different geometry than the serial
    path, and a minimizer can settle into a different stationary point. Measured on
    tests/mols/five_mols.sdf, the truncation ALONE shifts reported deltaE by up to
    0.045 kcal/mol (MMFF94s) and **1.156 kcal/mol** (openff-2.2.0, `4ek6 loc Min`:
    7.071 -> 8.227) -- i.e. strain energies silently depended on -nCPU, since only the
    pooled path pickles. Carry the float64 coordinates alongside and restore them.
    """
    import numpy as np
    conf = mol.GetConformer(0)
    return (mol.ToBinary(),
            np.asarray(conf.GetPositions(), dtype=np.float64))


def _load_record(payload):
    """Inverse of :func:`_dump_record` -- restores full-precision coordinates."""
    mol_bytes, xyz = payload
    mol = Chem.Mol(mol_bytes)
    conf = mol.GetConformer(0)
    for i in range(mol.GetNumAtoms()):
        conf.SetAtomPosition(i, (float(xyz[i][0]), float(xyz[i][1]), float(xyz[i][2])))
    return mol


def _process_pickled(payload):
    """Worker: run the ladder on one pickled record. Returns a result dict."""
    record = _load_record(payload)
    return _run_one(record, _BACKEND, _GENERATOR, _OPTIONS)


def _run_one(record, backend, generator, options):
    if record is None:
        return {"status": "error", "record": None, "msg": "unparsable record"}
    title = record.GetProp("_Name") if record.HasProp("_Name") else ""
    try:
        poses, is_ok = analyze_record(record, backend, generator, options)
        out_mols = poses_to_mols(poses, title, options)
        return {"status": "ok" if is_ok else "bad",
                "mols": [m.ToBinary() for m in out_mols], "title": title}
    except Exception as e:  # noqa: BLE001 - per-record isolation
        return {"status": "error", "record": record.ToBinary(),
                "msg": f"{type(e).__name__}: {e}", "title": title}


def _resolve_gpu_count(requested: int) -> int:
    """Clamp the requested GPU worker count to what CUDA actually reports.

    Import torch lazily here (only entered on the aimnet2+GPU path); querying
    device_count() in the main process is safe even though workers are
    spawned rather than forked (spawn re-execs a fresh interpreter, so it
    never inherits a CUDA context from this query).
    """
    import torch
    visible = torch.cuda.device_count()
    if visible == 0:
        _warn("[gpu] no CUDA devices visible; falling back to CPU/MPS")
        return 0
    if requested > visible:
        _warn(f"[gpu] requested -nGPU {requested} but only {visible} visible; using {visible}")
        return visible
    return requested


def _cuda_available() -> bool:
    """Is a CUDA device visible? Import torch lazily (only called on the aimnet2
    path). Safe before a fork: when this returns True we never fork a CPU pool
    (see `_resolve_gpu_backend_cpu_path`), and `is_available()` does not create a
    primary CUDA context."""
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def _resolve_gpu_backend_cpu_path(parallel, ncpu, cuda_available, forcefield="aimnet2"):
    """Device + parallelism for a GPU backend (``_GPU_BACKENDS``) when NO GPU worker
    pool runs (``-nGPU 0``, or a requested pool that found no CUDA). NNP scoring is
    per-GPU, so:

    - **CUDA present (C3/R1):** run serially on the one visible GPU (device=None
      auto-selects it). A forked CPU pool would put N workers on that single
      device (VRAM blow-up, fragile CUDA-after-fork), so force serial and let
      ``-nCPU`` thread only the CPU-side ETKDG generation.
    - **No CUDA (C3):** run on CPU (never hand out ``cuda:0`` and crash); a CPU
      pool across molecules is fine there.

    Returns ``(device, parallel, inner_threads, warning_or_None)``.
    """
    if cuda_available:
        warning = None
        if parallel:
            warning = (f"-nCPU>1 without -nGPU: {forcefield} runs serially on one GPU "
                       "(-nCPU threads ETKDG generation only); pass -nGPU N for multi-GPU")
            parallel = False
        return None, parallel, max(1, ncpu), warning
    inner_threads = 1 if parallel else max(1, ncpu)
    return "cpu", parallel, inner_threads, None


def _gpu_worker_loop(gpu_id, forcefield, options, task_q, result_q, report_q=None):
    """Long-lived worker pinned to one physical GPU via CUDA_VISIBLE_DEVICES.

    Must be set before torch/CUDA is touched anywhere in this process (hence
    before build_backend, which lazily imports torch); CUDA contexts and
    torch's default device are per-process, so each worker sees its GPU as
    the sole "cuda:0" rather than sharing a device index with siblings.

    ``report_q``, if given, receives one (gpu_id, device_name, uuid, pid)
    tuple after the backend is built -- test-only hook so a multi-GPU test
    can confirm workers actually landed on distinct physical devices rather
    than just trusting the requested count (see tests/test_gpu_pool_multi.py).
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    _limit_native_threads()
    backend = build_backend(forcefield, device="cuda:0")
    if report_q is not None:
        import torch
        props = torch.cuda.get_device_properties(0)
        report_q.put((gpu_id, props.name, str(getattr(props, "uuid", None)), os.getpid()))
    generator = ETKDGv3Generator()
    while True:
        payload = task_q.get()
        if payload is None:        # stop sentinel
            break
        record = _load_record(payload)   # full-precision coords; see _dump_record
        result_q.put(_run_one(record, backend, generator, options))


def _drain_gpu_results(result_q, worker_alive, n_tasks, write, poll_timeout=30.0) -> int:
    """Drain ``n_tasks`` results, writing each, while watching worker liveness.

    A GPU worker that dies *abruptly* (CUDA OOM on a large system, a native
    torch/aimnet crash, or the OOM killer's SIGKILL) consumes its task but never
    posts a result, so a plain ``result_q.get()`` would block forever holding the
    GPU allocation. Instead poll with a timeout: if a get times out while
    ``worker_alive()`` is False (all workers gone) with results still
    outstanding, abort loudly. Mirrors the CPU pool's BrokenProcessPool
    fail-fast. (Results already queued are still drained even after a worker
    exits normally -- the queue outlives the process -- so a timeout only fires
    when a result is genuinely missing.)

    Returns 0 when every result was drained, 1 on a fatal all-workers-dead abort.
    """
    import queue

    got = 0
    while got < n_tasks:
        try:
            result = result_q.get(timeout=poll_timeout)
        except queue.Empty:
            if not worker_alive():
                _warn(f"[fatal] all GPU workers died with {n_tasks - got}/{n_tasks} "
                      f"results outstanding (likely CUDA OOM or a native crash); aborting")
                return 1
            continue
        write(result)
        got += 1
    return 0


def _run_gpu_pool(forcefield, options, ncpu, ngpu, records, out_writer, bad_writer,
                  report_q=None, progress=None):
    """Distribute records across one worker process per GPU (work queue),
    writing each result via ``out_writer``/``bad_writer`` as it arrives.

    Returns ``None`` (caller should fall back to the CPU path) if no CUDA
    devices are visible; otherwise streams every result and returns ``0``, or
    ``1`` if all workers died mid-run before posting their results
    (see ``_drain_gpu_results``).

    ``report_q`` is a test-only pass-through to ``_gpu_worker_loop`` (see
    there) -- unused in normal operation.
    """
    import multiprocessing as mp

    g = _resolve_gpu_count(ngpu)
    if g == 0:
        return None
    g = min(g, max(1, len(records)))

    # -nCPU still governs CPU-side ETKDG conformer generation; split it across
    # the GPU workers so their combined embedding threads don't oversubscribe.
    inner_threads = max(1, ncpu // g)
    gpu_options = dataclasses.replace(options, num_threads=inner_threads)

    ctx = mp.get_context("spawn")
    task_q = ctx.Queue()
    result_q = ctx.Queue()

    n_tasks = 0
    for r in records:
        if r is None:
            _write_result({"status": "error", "record": None,
                           "msg": "unparsable record", "title": ""},
                          out_writer, bad_writer, progress)
            continue
        task_q.put(_dump_record(r))   # NOT ToBinary(): float32 coords, see _dump_record
        n_tasks += 1
    for _ in range(g):
        task_q.put(None)

    procs = [ctx.Process(target=_gpu_worker_loop,
                         args=(i, forcefield, gpu_options, task_q, result_q, report_q))
             for i in range(g)]
    for p in procs:
        p.start()

    rc = _drain_gpu_results(
        result_q,
        lambda: any(p.is_alive() for p in procs),
        n_tasks,
        lambda result: _write_result(result, out_writer, bad_writer, progress),
    )
    if rc != 0:
        for p in procs:
            if p.is_alive():
                p.terminate()
    for p in procs:
        p.join(timeout=5)

    return rc


def _write_result(result, out_writer, bad_writer, progress=None):
    status = result["status"]
    if status == "error":
        _warn(f"[bad] {result.get('title','')}: {result['msg']}")
        if bad_writer is not None and result.get("record") is not None:
            bad_writer.write(Chem.Mol(result["record"]))
        if progress is not None:
            progress.tick(status)
        return
    target = out_writer if status == "ok" else (bad_writer or out_writer)
    if status == "bad":
        _warn(f"[bad] {result.get('title','')}: local min below ETKDG global min")
    for mb in result["mols"]:
        target.write(Chem.Mol(mb))
    if progress is not None:
        progress.tick(status)


def main(argv=None):
    args = parse_args(argv)
    _limit_native_threads()

    ref_query = None
    if args.ref_path:
        ref_query = io.read_first_record(args.ref_path)

    records = list(io.read_records(args.in_path))
    if args.n_shards > 1:
        if not 0 <= args.shard < args.n_shards:
            raise SystemExit(f"-shard {args.shard} out of range for -nShards {args.n_shards}")
        total = len(records)
        records = records[args.shard::args.n_shards]     # strided: whole records, size-balanced
        _warn(f"[shard] {args.shard+1}/{args.n_shards}: {len(records)} of {total} records")
    n = len(records)

    # nested-parallelism policy: single record -> threads on the conformer batch;
    # multiple records -> process pool, one thread per worker.
    if n <= 1 or args.ncpu <= 1:
        inner_threads = max(1, args.ncpu)
        parallel = False
    else:
        inner_threads = 1
        parallel = True

    # Device / parallelism resolution. Only aimnet2 cares about `device`; MMFF and
    # OpenFF ignore it. Use the GPU worker pool only when aimnet2 is requested with
    # -nGPU>0 AND CUDA is actually visible; otherwise resolve a safe CPU/serial path
    # (never hand cuda:0 to a CUDA-less box, never fork N workers onto one GPU).
    needs_gpu = args.forcefield in _GPU_BACKENDS
    cuda = _cuda_available() if needs_gpu else False
    use_gpu_pool = needs_gpu and args.ngpu > 0 and n > 0 and cuda

    device = None
    if needs_gpu and not use_gpu_pool:
        device, parallel, inner_threads, warn = _resolve_gpu_backend_cpu_path(
            parallel, args.ncpu, cuda, args.forcefield)
        if warn:
            _warn(f"[{args.forcefield}] {warn}")

    options = Options(max_confs=args.max_confs, harmonic=args.harmonic,
                      opt_h=args.optH, num_threads=inner_threads,
                      max_rmsd=args.max_rmsd, ref_query=ref_query,
                      premin_ff=_resolve_premin(args.premin, args.forcefield))

    out_writer = io.SDFWriter(args.out_path)
    bad_writer = io.SDFWriter(args.bad_path) if args.bad_path else None
    progress = _Progress(total=n)

    try:
        ran_on_gpu = False
        if use_gpu_pool:
            gpu_rc = _run_gpu_pool(args.forcefield, options, args.ncpu,
                                   args.ngpu, records, out_writer, bad_writer,
                                   progress=progress)
            if gpu_rc is None:
                # CUDA vanished between the check and pool start -> CPU fallback.
                device, parallel, inner_threads, _ = _resolve_gpu_backend_cpu_path(
                    parallel, args.ncpu, False, args.forcefield)
                options = dataclasses.replace(options, num_threads=inner_threads)
            else:
                ran_on_gpu = True
                if gpu_rc != 0:
                    return gpu_rc
        if not ran_on_gpu:
            if not parallel:
                backend = build_backend(args.forcefield, device=device)
                generator = ETKDGv3Generator()
                for rec in records:
                    _write_result(_run_one(rec, backend, generator, options),
                                  out_writer, bad_writer, progress)
            else:
                rc = _run_cpu_pool(args.forcefield, options, args.ncpu, device,
                                   records, out_writer, bad_writer, progress)
                if rc != 0:
                    return rc
    finally:
        out_writer.close()
        if bad_writer is not None:
            bad_writer.close()

    return 0


def _run_cpu_pool(forcefield, options, ncpu, device, records,
                  out_writer, bad_writer, progress=None) -> int:
    """Run the ladder across a process pool, streaming each result as it lands.

    Uses ``ProcessPoolExecutor`` rather than ``multiprocessing.Pool`` so that a
    worker dying *abruptly* -- killed by a signal (SIGABRT from a native C++
    ``terminate``, SIGSEGV, or the OOM killer's SIGKILL), or failing in
    ``_init_worker`` -- surfaces as ``BrokenProcessPool`` instead of hanging the
    result iterator forever. (Per-record Python exceptions never reach here:
    ``_run_one`` catches them and returns an error dict, so the pool only breaks
    on a genuine process death.) On a break we log loudly, cancel the remaining
    work, and return non-zero so the run fails fast instead of holding its
    allocation idle. Returns 0 on success.

    **Start method** defaults to ``fork`` (overridable via
    ``STRAIN_ENERGY_MP_START`` to ``spawn``/``forkserver``). ``fork`` matches the
    proven production path (large OpenFF runs complete under it) and, unlike
    ``spawn``, does not re-import the whole RDKit/OpenFF/torch/OpenMM stack in
    every worker -- a 150-worker ``spawn`` on an NFS-mounted conda env is an
    import storm that stalls startup. The worker crashes originally suspected to
    be fork-related turned out to be PyTorch thread-pool exhaustion instead, fixed
    by ``backends._cap_torch_threads``.
    """
    import concurrent.futures as cf
    import multiprocessing as mp
    from concurrent.futures.process import BrokenProcessPool

    good_payloads = []
    for r in records:
        if r is None:
            _write_result({"status": "error", "record": None,
                           "msg": "unparsable record", "title": ""},
                          out_writer, bad_writer, progress)
        else:
            # NOT r.ToBinary(): that truncates coordinates to float32 and would make the
            # pooled path compute different energies than the serial one. See _dump_record.
            good_payloads.append(_dump_record(r))

    start_method = os.environ.get("STRAIN_ENERGY_MP_START", "fork")
    ctx = mp.get_context(start_method)
    done = 0
    with cf.ProcessPoolExecutor(max_workers=ncpu, mp_context=ctx,
                                initializer=_init_worker,
                                initargs=(forcefield, options, device)) as ex:
        futures = [ex.submit(_process_pickled, p) for p in good_payloads]
        try:
            for fut in cf.as_completed(futures):
                _write_result(fut.result(), out_writer, bad_writer, progress)
                done += 1
        except BrokenProcessPool as e:
            for fut in futures:
                fut.cancel()
            _warn(f"[fatal] a worker process died abruptly after {done}/"
                  f"{len(good_payloads)} records ({e}). This is usually resource "
                  f"exhaustion (thread/process/mmap limits, e.g. EAGAIN) or a "
                  f"native crash, not a per-record error. Aborting instead of "
                  f"hanging -- retry with a lower -nCPU.")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
