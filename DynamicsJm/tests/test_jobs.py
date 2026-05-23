"""Tests del sistema de jobs."""
from __future__ import annotations
import time
from pathlib import Path

import pytest

from dynamicsjm.jobs import (
    JobQueue, JobStore, JobRecord, JobStatus, JobKind, ProgressUpdate,
    register_task, list_tasks,
)


def _tmp_store(tmp_path: Path) -> JobStore:
    return JobStore(db_path=tmp_path / "jobs.db")


def test_store_save_and_get(tmp_path):
    store = _tmp_store(tmp_path)
    rec = JobRecord.new(JobKind.NUMERICAL, "noop", {"x": 1})
    store.save(rec)
    got = store.get(rec.id)
    assert got is not None
    assert got.id == rec.id
    assert got.payload == {"x": 1}
    assert got.status == JobStatus.QUEUED


def test_enqueue_completes_successfully(tmp_path):
    @register_task("__test_double")
    def double(payload, *, report_progress):
        report_progress(ProgressUpdate(0.5, "halfway"))
        return {"out": payload["x"] * 2}

    q = JobQueue(store=_tmp_store(tmp_path), numerical_workers=2)
    try:
        rec = q.enqueue("__test_double", {"x": 21})
        # esperar a que termine
        for _ in range(50):
            r = q.store.get(rec.id)
            if r and r.status in (JobStatus.SUCCESS, JobStatus.FAILED):
                break
            time.sleep(0.05)
        r = q.store.get(rec.id)
        assert r is not None
        assert r.status == JobStatus.SUCCESS, r.error
        assert r.result == {"out": 42}
        assert r.progress == 1.0
    finally:
        q.shutdown(wait=False)


def test_enqueue_unknown_task_raises(tmp_path):
    q = JobQueue(store=_tmp_store(tmp_path), numerical_workers=1)
    try:
        with pytest.raises(ValueError):
            q.enqueue("__no_existe", {})
    finally:
        q.shutdown(wait=False)


def test_failing_task_records_error(tmp_path):
    @register_task("__test_boom")
    def boom(payload, *, report_progress):
        raise RuntimeError("kaboom")

    q = JobQueue(store=_tmp_store(tmp_path), numerical_workers=1)
    try:
        rec = q.enqueue("__test_boom", {})
        for _ in range(50):
            r = q.store.get(rec.id)
            if r and r.status in (JobStatus.SUCCESS, JobStatus.FAILED):
                break
            time.sleep(0.05)
        r = q.store.get(rec.id)
        assert r.status == JobStatus.FAILED
        assert "kaboom" in (r.error or "")
    finally:
        q.shutdown(wait=False)


def test_builtin_compute_modal_smoke(tmp_path):
    assert "compute_modal" in list_tasks()
    q = JobQueue(store=_tmp_store(tmp_path), numerical_workers=1)
    try:
        rec = q.enqueue("compute_modal", {
            "n_stories": 2,
            "mass_per_floor": 1000.0,
            "stiffness_per_floor": 1e7,
            "damping_ratio": 0.05,
        })
        for _ in range(100):
            r = q.store.get(rec.id)
            if r and r.status in (JobStatus.SUCCESS, JobStatus.FAILED):
                break
            time.sleep(0.05)
        r = q.store.get(rec.id)
        assert r.status == JobStatus.SUCCESS, r.error
        assert "periods" in r.result
        assert len(r.result["periods"]) == 2
    finally:
        q.shutdown(wait=False)
