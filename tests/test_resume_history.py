import csv

import pytest

from pfn_ts.synthetic import runner


FIELDS = ['global_update', 'loss', 'lr', 'next_lr']


def _write(path, updates, fields=FIELDS):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for update in updates:
            writer.writerow(dict(global_update=update, loss=update / 100))


def _read(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def test_resume_archives_exact_history_and_removes_only_unsaved_updates(tmp_path):
    history = tmp_path / 'history.csv'
    _write(history, [6819, 6820, 6821, 6822])
    original = history.read_bytes()

    runner._upgrade_history(history, FIELDS, resume_update=6820)

    assert [int(row['global_update']) for row in _read(history)] == [6819, 6820]
    backups = list((tmp_path / 'history_archives').glob('*.csv'))
    assert len(backups) == 1
    assert backups[0].read_bytes() == original
    reconciled = history.read_bytes()
    runner._upgrade_history(history, FIELDS, resume_update=6820)
    assert history.read_bytes() == reconciled
    assert list((tmp_path / 'history_archives').glob('*.csv')) == backups


def test_resume_can_upgrade_legacy_header_and_reconcile_together(tmp_path):
    history = tmp_path / 'history.csv'
    _write(history, [1, 2, 3], fields=['global_update', 'loss'])
    original = history.read_bytes()

    runner._upgrade_history(history, FIELDS, resume_update=2)

    rows = _read(history)
    assert [int(row['global_update']) for row in rows] == [1, 2]
    assert all(row['lr'] == row['next_lr'] == '' for row in rows)
    assert next((tmp_path / 'history_archives').glob('*.csv')).read_bytes() == original


def test_resume_leaves_aligned_history_unchanged(tmp_path):
    history = tmp_path / 'history.csv'
    _write(history, [1, 2])
    original = history.read_bytes()

    runner._upgrade_history(history, FIELDS, resume_update=2)

    assert history.read_bytes() == original
    assert not (tmp_path / 'history_archives').exists()


def test_archive_failure_never_trims_history(tmp_path, monkeypatch):
    history = tmp_path / 'history.csv'
    _write(history, [1, 2, 3])
    original = history.read_bytes()

    def fail_copy(*args, **kwargs):
        raise OSError('simulated full disk')

    monkeypatch.setattr(runner.shutil, 'copy2', fail_copy)
    with pytest.raises(OSError, match='full disk'):
        runner._upgrade_history(history, FIELDS, resume_update=2)

    assert history.read_bytes() == original
    assert not list((tmp_path / 'history_archives').glob('*.csv'))


def test_invalid_history_is_not_modified(tmp_path):
    history = tmp_path / 'history.csv'
    history.write_text('unexpected,header\n1,2\n')
    original = history.read_bytes()

    with pytest.raises(ValueError, match='history header'):
        runner._upgrade_history(history, FIELDS, resume_update=2)

    assert history.read_bytes() == original
    assert not (tmp_path / 'history_archives').exists()
