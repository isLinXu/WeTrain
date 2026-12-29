"""Cloud failures must never authorize a fresh run or destructive cleanup.

Clients are simulated; SDK-specific cases use real exception types / Stubber
when optional storage packages are available. No credentials or cloud I/O.
"""
from __future__ import annotations

import io
import json
from unittest.mock import MagicMock

import pytest

from wetrain import Experiment, StorageConfig
from wetrain.memory.checkpoint import CheckpointManager, ResumeConfig
from wetrain.memory.storage import GCSStorageBackend, InMemoryStorageBackend, LocalStorageBackend, S3StorageBackend


def cloud(kind, objects=None):
    objects = {} if objects is None else objects
    client = MagicMock()
    if kind == 's3':
        backend = S3StorageBackend('test-bucket', prefix='runs')
        backend._client = client
        client.get_paginator.return_value.paginate.side_effect = lambda **kwargs: [{
            'Contents': [{'Key': key} for key in objects if key.startswith(kwargs['Prefix'])]}]
        client.get_object.side_effect = lambda **kw: {'Body': io.BytesIO(objects[kw['Key']])}
        client.put_object.side_effect = lambda **kw: objects.__setitem__(kw['Key'], kw['Body'])
        client.delete_object.side_effect = lambda **kw: objects.pop(kw['Key'], None)
        return backend, client
    backend = GCSStorageBackend('test-bucket', prefix='runs')
    backend._client = object()
    backend._bucket = client
    client.list_blobs.side_effect = lambda **kw: [
        type('ListedBlob', (), {'name': key})() for key in objects if key.startswith(kw['prefix'])]

    def blob(key):
        result = MagicMock()
        result.download_as_bytes.side_effect = lambda: objects[key]
        result.upload_from_string.side_effect = lambda data: objects.__setitem__(key, data)
        result.delete.side_effect = lambda: objects.pop(key, None)
        result.exists.side_effect = lambda: key in objects
        return result
    client.blob.side_effect = blob
    return backend, client


def fail_operation(kind, backend, client, operation, error):
    if kind == 's3':
        method = {'load': 'get_object', 'delete': 'delete_object', 'exists': 'head_object'}[operation]
        getattr(client, method).side_effect = error
    else:
        blob = MagicMock()
        method = {'load': 'download_as_bytes', 'delete': 'delete', 'exists': 'exists'}[operation]
        getattr(blob, method).side_effect = error
        client.blob.side_effect = None
        client.blob.return_value = blob


@pytest.mark.parametrize('kind', ['s3', 'gcs'])
@pytest.mark.parametrize('operation', ['load', 'exists', 'delete'])
@pytest.mark.parametrize('error_type', [PermissionError, ConnectionError, TimeoutError, RuntimeError])
def test_cloud_errors_preserve_original_exception(kind, operation, error_type):
    backend, client = cloud(kind)
    error = error_type('404 NotFound is only text, not a service absence response')
    fail_operation(kind, backend, client, operation, error)
    with pytest.raises(error_type) as raised:
        getattr(backend, operation)('checkpoint')
    assert raised.value is error


@pytest.mark.parametrize('kind', ['s3', 'gcs'])
@pytest.mark.parametrize('operation', ['load', 'exists', 'delete'])
def test_client_initialization_error_is_not_absence(kind, operation, monkeypatch):
    backend, _ = cloud(kind)
    error = ImportError('optional SDK unavailable')
    def fail():
        raise error
    monkeypatch.setattr(backend, '_get_client' if kind == 's3' else '_get_bucket', fail)
    with pytest.raises(ImportError) as raised:
        getattr(backend, operation)('checkpoint')
    assert raised.value is error


@pytest.mark.parametrize('operation', ['load', 'exists', 'delete'])
@pytest.mark.parametrize('code,status,missing', [
    ('NoSuchKey', 404, True), ('NotFound', 404, True), ('404', 404, True),
    ('NoSuchBucket', 404, False), ('AccessDenied', 403, False),
    ('SlowDown', 503, False), ('InternalError', 500, False), ('ExpiredToken', 400, False),
])
def test_s3_sdk_error_matrix(operation, code, status, missing):
    boto3 = pytest.importorskip('boto3')
    stub = pytest.importorskip('botocore.stub')
    exceptions = pytest.importorskip('botocore.exceptions')
    client = boto3.client('s3', region_name='us-east-1',
                          aws_access_key_id='test', aws_secret_access_key='test')
    backend = S3StorageBackend('test-bucket', prefix='runs')
    backend._client = client
    method = {'load': 'get_object', 'exists': 'head_object', 'delete': 'delete_object'}[operation]
    with stub.Stubber(client) as stubber:
        stubber.add_client_error(method, service_error_code=code, http_status_code=status,
                                 expected_params={'Bucket': 'test-bucket', 'Key': 'runs/checkpoint'})
        if missing:
            assert getattr(backend, operation)('checkpoint') is (None if operation == 'load' else False)
        else:
            with pytest.raises(exceptions.ClientError) as raised:
                getattr(backend, operation)('checkpoint')
            assert raised.value.response['Error']['Code'] == code
        stubber.assert_no_pending_responses()


@pytest.mark.parametrize('operation', ['load', 'exists', 'delete'])
@pytest.mark.parametrize('name', ['NotFound', 'Forbidden', 'ServiceUnavailable', 'DeadlineExceeded', 'TooManyRequests'])
def test_gcs_sdk_error_matrix(operation, name):
    exceptions = pytest.importorskip('google.api_core.exceptions')
    backend, client = cloud('gcs')
    error = getattr(exceptions, name)('injected SDK response')
    fail_operation('gcs', backend, client, operation, error)
    if name == 'NotFound':
        assert getattr(backend, operation)('checkpoint') is (None if operation == 'load' else False)
    else:
        with pytest.raises(type(error)) as raised:
            getattr(backend, operation)('checkpoint')
        assert raised.value is error


@pytest.mark.parametrize('cleanup_fails', [False, True])
def test_s3_stream_failure_is_preserved_and_body_closed(cleanup_fails):
    backend, client = cloud('s3')
    body = MagicMock()
    error = ConnectionError('truncated response')
    body.read.side_effect = error
    if cleanup_fails:
        body.close.side_effect = OSError('cleanup failure')
    client.get_object.side_effect = None
    client.get_object.return_value = {'Body': body}
    with pytest.raises(ConnectionError) as raised:
        backend.load('checkpoint')
    assert raised.value is error
    body.close.assert_called_once()


@pytest.mark.parametrize('storage_kind', ['direct', 'local', 'memory'])
def test_listed_checkpoint_disappears_must_not_return_empty(tmp_path, monkeypatch, storage_kind):
    storage = {'direct': None, 'local': LocalStorageBackend(tmp_path / 'storage'),
               'memory': InMemoryStorageBackend()}[storage_kind]
    manager = CheckpointManager(tmp_path / 'checkpoints', storage)
    manager.save(2, {'step': 2})
    original = CheckpointManager.list_steps
    def disappear(self):
        steps = original(self)
        self.delete_step(2)
        return steps
    monkeypatch.setattr(CheckpointManager, 'list_steps', disappear)
    with pytest.raises(ValueError, match='listed checkpoint'):
        manager.load_latest()


@pytest.mark.parametrize('content', [b'null', b'[]', b'12', b'"text"', b'{bad', b'\xff'])
@pytest.mark.parametrize('storage_kind', ['direct', 'memory'])
def test_corrupt_checkpoint_is_not_absence(tmp_path, content, storage_kind):
    storage = None if storage_kind == 'direct' else InMemoryStorageBackend()
    manager = CheckpointManager(tmp_path, storage)
    if storage is None:
        manager.path_for_step(2).write_bytes(content)
    else:
        storage.save('checkpoints/step-00002', content)
    with pytest.raises((ValueError, UnicodeError)):
        manager.load_latest()
    with pytest.raises((ValueError, UnicodeError)):
        ResumeConfig().latest_step_from(manager)


@pytest.mark.parametrize('payload', [
    {}, {'state': {}}, {'step': None}, {'step': True}, {'step': '2'}, {'step': 2.0},
    {'step': -1}, {'step': 1}, {'step': 2, 'state': {'step': 1}},
])
@pytest.mark.parametrize('from_step', [None, 2])
def test_resume_requires_consistent_step_identity(tmp_path, payload, from_step):
    manager = CheckpointManager(tmp_path)
    manager.path_for_step(2).write_text(json.dumps(payload), encoding='utf-8')
    with pytest.raises(ValueError, match='checkpoint step'):
        ResumeConfig(from_step=from_step).latest_step_from(manager)


@pytest.mark.parametrize('kind', ['s3', 'gcs'])
@pytest.mark.parametrize('entry', ['experiment', 'torch', 'bridge'])
@pytest.mark.parametrize('fault', ['permission', 'listing', 'disappeared', 'null', 'no_step'])
def test_failed_cloud_resume_never_starts_training_or_writes(tmp_path, monkeypatch, kind, entry, fault):
    objects = {'runs/run/checkpoints/step-00002': b'{"state":{"step":2}}'}
    backend, client = cloud(kind, objects)
    monkeypatch.setattr(StorageConfig, 'create_backend', lambda _: backend)
    # Simulated cloud transport, actual builder/manager/resume path.
    error = PermissionError('checkpoint access denied')
    if fault == 'permission':
        fail_operation(kind, backend, client, 'load', error)
    elif fault == 'listing':
        if kind == 's3':
            client.get_paginator.side_effect = error
        else:
            client.list_blobs.side_effect = error
    elif fault == 'disappeared':
        monkeypatch.setattr(backend, 'load', lambda key: None)
    else:
        objects['runs/run/checkpoints/step-00002'] = b'null' if fault == 'null' else b'{"state":{}}'
    writes = []
    monkeypatch.setattr(backend, 'save', lambda *args: writes.append(args))
    calls = []
    if entry == 'torch':
        torch = pytest.importorskip('torch')
        from wetrain import TorchExperiment
        model = torch.nn.Linear(1, 1)
        loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.ones(2, 1), torch.zeros(2, 1)))
        exp = TorchExperiment('run').torch(model=model, optimizer=torch.optim.SGD(model.parameters(), lr=.01),
                                          dataloader=loader, loss_fn=torch.nn.MSELoss())
        initial = model.weight.detach().clone()
        original = exp.torch_adapter.step
        def step(ctx):
            calls.append(ctx)
            return original(ctx)
        monkeypatch.setattr(exp.torch_adapter, 'step', step)
    else:
        exp = (Experiment('run').optimizer('sgd', learning_rate=.01)
               .runtime(lambda ctx: calls.append(ctx) or {'metrics': {'loss': 1.}}))
    exp.artifacts(tmp_path).storage(StorageConfig(backend_type=kind, bucket='test-bucket'))
    exp.goal(primary_metric='loss', direction='min', max_steps=4).resume(enabled=True)
    with pytest.raises((PermissionError, ValueError)):
        exp.bridge() if entry == 'bridge' else exp.run()
    assert calls == []
    assert writes == []
    assert 'runs/run/checkpoints/step-00002' in objects
    if entry == 'torch':
        torch.testing.assert_close(model.weight.detach(), initial, rtol=0, atol=0)


def test_storage_json_null_is_corruption_not_missing():
    backend = InMemoryStorageBackend()
    assert backend.load_json('missing') is None
    backend.save('null', b'null')
    with pytest.raises(ValueError, match='JSON must be an object'):
        backend.load_json('null')
    backend.save('valid', json.dumps({'step': 2}).encode())
    assert backend.load_json('valid') == {'step': 2}


@pytest.mark.parametrize('kind', ['s3', 'gcs'])
@pytest.mark.parametrize('entry', ['experiment', 'torch', 'bridge'])
def test_cloud_empty_store_starts_and_valid_checkpoint_resumes(tmp_path, monkeypatch, kind, entry):
    objects = {}
    backend, _ = cloud(kind, objects)
    monkeypatch.setattr(StorageConfig, 'create_backend', lambda _: backend)
    calls = []

    def experiment(max_steps):
        if entry == 'torch':
            torch = pytest.importorskip('torch')
            from wetrain import TorchExperiment
            model = torch.nn.Linear(1, 1)
            loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.ones(2, 1), torch.zeros(2, 1)))
            exp = TorchExperiment('run').torch(model=model, optimizer=torch.optim.SGD(model.parameters(), lr=.01),
                                              dataloader=loader, loss_fn=torch.nn.MSELoss())
            original = exp.torch_adapter.step
            def step(ctx):
                calls.append(ctx)
                return original(ctx)
            monkeypatch.setattr(exp.torch_adapter, 'step', step)
        else:
            exp = (Experiment('run').optimizer('sgd', learning_rate=.01)
                   .runtime(lambda ctx: calls.append(ctx) or {'metrics': {'loss': 1.}}))
        return (exp.artifacts(tmp_path).storage(StorageConfig(backend_type=kind, bucket='test-bucket'))
                .goal(primary_metric='loss', direction='min', target=-1., max_steps=max_steps)
                .resume(enabled=True, prune_old=False))

    if entry == 'bridge':
        first = experiment(2).bridge()
        assert first.state.step == 0
        first.observe_step(metrics={'loss': 1.}, step=2)
        first.save_checkpoint()
        saved = dict(objects)
        original_load = backend.load
        def unavailable(key):
            if '/checkpoints/' in key:
                raise ConnectionError('temporary outage')
            return original_load(key)
        with monkeypatch.context() as patch:
            patch.setattr(backend, 'load', unavailable)
            with pytest.raises(ConnectionError, match='temporary outage'):
                experiment(3).bridge()
        assert objects == saved
        second = experiment(3).bridge()
        assert second.state.step == 2
        second.observe_step(metrics={'loss': .5}, step=3)
        assert second.state.step == 3
    else:
        assert experiment(2).run().state.step == 2
        assert len(calls) == 2
        calls.clear()
        saved = dict(objects)
        original_load = backend.load
        def unavailable(key):
            if '/checkpoints/' in key:
                raise ConnectionError('temporary outage')
            return original_load(key)
        with monkeypatch.context() as patch:
            patch.setattr(backend, 'load', unavailable)
            with pytest.raises(ConnectionError, match='temporary outage'):
                experiment(3).run()
        assert calls == []
        assert objects == saved
        assert experiment(3).run().state.step == 3
        assert len(calls) == 1


@pytest.mark.parametrize('kind', ['s3', 'gcs'])
def test_metadata_delete_error_preserves_native_weights(tmp_path, kind):
    objects = {}
    backend, client = cloud(kind, objects)
    manager = CheckpointManager(tmp_path, backend, 'run')
    manager.save_with_weights(2, {'state': {'step': 2}}, b'native weights')
    original = dict(objects)
    error = PermissionError('deletion forbidden')
    fail_operation(kind, backend, client, 'delete', error)
    with pytest.raises(PermissionError) as raised:
        manager.delete_step(2)
    assert raised.value is error
    assert objects == original


@pytest.mark.parametrize('operation,method', [('load', 'read_bytes'), ('exists', 'stat'), ('delete', 'unlink')])
def test_local_permission_error_is_not_absence(tmp_path, monkeypatch, operation, method):
    from pathlib import Path
    backend = LocalStorageBackend(tmp_path)
    error = PermissionError('unreadable file')
    def fail(*args):
        raise error
    monkeypatch.setattr(Path, method, fail)
    with pytest.raises(PermissionError) as raised:
        getattr(backend, operation)('checkpoint')
    assert raised.value is error
