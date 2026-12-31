"""Full local processing smoke test; identity is injected, Cognito is not tested.

Run setup_local_aws.py and worker.py first. Uses real OpenAI calls. Removes only
its uniquely named test records, objects, chunks and caches on exit.
"""
from __future__ import annotations

import io
import json
import os
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import config

for name, value in {
    'OpenSearch': config.OPENSEARCH_URL,
    'S3': os.environ.get('AWS_ENDPOINT_URL_S3', ''),
    'SQS': os.environ.get('AWS_ENDPOINT_URL_SQS', ''),
    'queue': os.environ.get('SQS_QUEUE_URL', ''),
    'Redis': config.REDIS_URL,
}.items():
    if urlsplit(value).hostname not in {'localhost', '127.0.0.1'}:
        raise SystemExit(f'{name} must use localhost for this test.')
if config.MYSQL_HOST not in {'localhost', '127.0.0.1'}:
    raise SystemExit('MySQL must use localhost for this test.')
if os.environ.get('AWS_ACCESS_KEY_ID') != 'offline':
    raise SystemExit('Use dummy offline AWS credentials for this test.')

from app.main import create_app
from app.db import db_cursor
from app.auth import owner_filter
from app.object_store import delete_object
from app.vector_store import get_vector_store
from app.semantic_cache import CACHE_INDEX_NAME, clear_cache
from app.retrieval_cache import RETRIEVAL_CACHE_INDEX_NAME, clear_retrieval_cache

run = uuid4().hex
owners = {label: f'flow-{label}-{run}' for label in ('a', 'b')}
codes = {'a': 'ORCHID-731', 'b': 'CEDAR-482'}
app = create_app(token_verifier=lambda token: owners[token])
app.testing = True
api = app.test_client()
client = get_vector_store().client
jobs = {}


def request(label, method, path, **kwargs):
    return api.open(path, method=method,
                    headers={'Authorization': f'Bearer {label}'}, **kwargs)


def check(response, expected):
    assert response.status_code == expected, (response.status_code, response.get_json())
    return response.get_json()


try:
    for label in owners:
        body = f'The private launch code is {codes[label]}. The launch location is Fern Harbor.'
        data = check(request(label, 'POST', '/api/ingest/file', data={
            'file': (io.BytesIO(body.encode()), f'flow-{label}.txt'),
        }, content_type='multipart/form-data'), 201)
        jobs[label] = data
        path = f"/api/ingest/jobs/{data['job_id']}"
        download = request(label, 'GET', path + '/file')
        assert download.status_code == 200 and download.data == body.encode()
        check(request(label, 'POST', path + '/vectorize'), 202)
    print('PASS: two uploads, storage round trips and queue submissions', flush=True)

    deadline = time.monotonic() + 180
    while True:
        completed = []
        for label, job in jobs.items():
            rows = check(request(label, 'GET', '/api/ingest/jobs'), 200)['jobs']
            assert {row['id'] for row in rows} == {job['job_id']}
            row = rows[0]
            assert row['status'] != 'failed', row.get('error_message')
            completed.append(row['status'] == 'chunked' and row['chunk_count'] > 0)
        if all(completed):
            break
        assert time.monotonic() < deadline, 'Worker did not finish within 180 seconds'
        time.sleep(2)
    print('PASS: separate worker completed both jobs with indexed chunks', flush=True)

    for label, other in [('a', 'b'), ('b', 'a')]:
        path = f"/api/ingest/jobs/{jobs[other]['job_id']}"
        check(request(label, 'GET', path + '/file'), 404)
        check(request(label, 'POST', path + '/vectorize'), 404)
    for method, path in [('GET', '/api/me'), ('GET', '/api/ingest/jobs'),
                         ('GET', f"/api/ingest/jobs/{jobs['a']['job_id']}/file"),
                         ('POST', f"/api/ingest/jobs/{jobs['a']['job_id']}/vectorize"),
                         ('POST', '/api/chat'), ('POST', '/api/chat/stream')]:
        check(api.open(path, method=method), 401)
    print('PASS: owner-only lists, cross-owner 404, unauthenticated 401', flush=True)

    payload = {'messages': [{'role': 'user', 'content': 'What is the private launch code?'}]}
    for label, other in [('a', 'b'), ('b', 'a')]:
        answer = check(request(label, 'POST', '/api/chat', json=payload), 200)
        text = answer['message']['content']
        assert codes[label] in text and codes[other] not in text, text
        client.indices.refresh(index=CACHE_INDEX_NAME)
        cached = check(request(label, 'POST', '/api/chat', json=payload), 200)
        assert cached.get('cached') is True and cached['message']['content'] == text
        print(f'PASS: {label.upper()} grounded answer and repeat cache hit; other secret absent', flush=True)

    for label, other in [('a', 'b'), ('b', 'a')]:
        clear_cache(owner_id=owners[label])
        clear_retrieval_cache(owner_id=owners[label])
        response = request(label, 'POST', '/api/chat/stream', json=payload)
        assert response.status_code == 200
        events = [json.loads(line[6:]) for line in response.data.decode().splitlines()
                  if line.startswith('data: ')]
        assert not any(e['type'] == 'error' for e in events), events
        done = [e for e in events if e['type'] == 'done'][-1]
        assert codes[label] in done['text'] and codes[other] not in done['text'], done
        assert any(e['type'] == 'token' for e in events), 'No generated tokens streamed'
        print(f'PASS: {label.upper()} uncached streamed answer stays private', flush=True)
finally:
    for index in (config.COLLECTION_NAME, CACHE_INDEX_NAME, RETRIEVAL_CACHE_INDEX_NAME):
        if client.indices.exists(index=index):
            for owner in owners.values():
                client.delete_by_query(index=index, body={'query': owner_filter(owner)}, refresh=True)
    for job in jobs.values():
        delete_object(job['file_path'])
    with db_cursor() as cur:
        for owner in owners.values():
            cur.execute('DELETE FROM ingestion_jobs WHERE owner_id = %s', (owner,))
    print('Removed synthetic test rows, stored files, chunks and caches.', flush=True)
