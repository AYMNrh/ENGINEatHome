"""Agentic coding evaluation: one frozen SWE-bench Verified task, solved by the DSH agent against any OpenAI-compatible
endpoint, graded by the task's real unit tests in Docker (bench/agent_tasks.grade).

Measures task correctness (grade), whether the agent finished on its own, completion time, tool usage (calls, errors,
duplicates) and the model traffic the agent generated (requests, time in model, token usage when the endpoint reports it).

  python bench/qwen4/agent_eval.py --task-index 0 --label qwen4-iq4xs-server --model-id qwen4-35b-a3b-256k \
      --upstream http://gateway.example:8080 --api-key-file <file with the gateway key> --context 262144

The agent container is network-isolated (qah-dsh-isolated). It reaches the model only through a node proxy on that
network -> a host proxy (this script) -> the upstream. The host proxy adds the API key, so no key enters the container.
"""
import argparse
import http.client
import http.server
import json
import socketserver
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'bench'))
sys.path.insert(0, str(ROOT / 'src'))
from agent_tasks import checked, command, create_container, grade  # noqa: E402
from campaign_report import atomic_json  # noqa: E402

PROMPT = ('Fix the repository issue below. Inspect and edit the workspace and run focused offline tests. '
          'Make the smallest correct change, do not modify tests to hide failures, and finish once verified. '
          'You have {timeout} seconds; avoid repeated identical commands and long waits. The sandbox has no internet, so do not '
          'use web_fetch or try to look up upstream fixes. Once the relevant tests pass, stop and give your final answer instead '
          'of running broader test suites.\n\n')


class Traffic:
    def __init__(self):
        self.lock = threading.Lock()
        self.rows = []


def make_proxy(upstream, api_key, traffic):
    up = urllib.parse.urlparse(upstream)

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.0'

        def log_message(self, *a):
            pass

        def _forward(self):
            length = int(self.headers.get('Content-Length') or 0)
            body = self.rfile.read(length) if length else None
            headers = {k: v for k, v in self.headers.items() if k.lower() not in ('host', 'authorization', 'content-length', 'connection')}
            if api_key:
                headers['Authorization'] = 'Bearer ' + api_key
            if body is not None:
                headers['Content-Length'] = str(len(body))
            t0 = time.time()
            conn = (http.client.HTTPSConnection if up.scheme == 'https' else http.client.HTTPConnection)(up.hostname, up.port, timeout=3600)
            usage, first, nbytes, status = None, None, 0, 0
            try:
                conn.request(self.command, self.path, body=body, headers=headers)
                resp = conn.getresponse()
                status = resp.status
                self.send_response(resp.status)
                for k, v in resp.getheaders():
                    if k.lower() not in ('transfer-encoding', 'content-length', 'connection'):
                        self.send_header(k, v)
                self.end_headers()
                tail = b''
                while True:
                    chunk = resp.read1(65536) if hasattr(resp, 'read1') else resp.read(65536)
                    if not chunk:
                        break
                    if first is None:
                        first = time.time()
                    nbytes += len(chunk)
                    tail = (tail + chunk)[-65536:]
                    self.wfile.write(chunk)
                    self.wfile.flush()
                for line in reversed(tail.decode('utf-8', 'replace').splitlines()):
                    line = line.strip()
                    if line.startswith('data:'):
                        line = line[5:].strip()
                    if '"usage"' in line:
                        try:
                            usage = json.loads(line).get('usage')
                            break
                        except Exception:
                            continue
            except Exception as error:
                try:
                    self.send_error(502, str(error)[:200])
                except Exception:
                    pass
            finally:
                conn.close()
                if self.path.endswith('/chat/completions'):
                    with traffic.lock:
                        traffic.rows.append(dict(t=round(t0, 3), status=status, seconds=round(time.time() - t0, 3),
                                                 ttft=round((first or time.time()) - t0, 3), bytes=nbytes, usage=usage,
                                                 request_bytes=len(body or b'')))

        do_GET = do_POST = _forward

    class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    return Server, Handler


def audit(events):
    calls, results, errors, seen, dup = 0, 0, 0, {}, 0
    names = {}
    for e in events:
        t = e.get('type', '')
        if t in ('tool_use', 'tool_call') or t.endswith('tool_use'):
            calls += 1
            name = e.get('name') or e.get('tool') or (e.get('tool_call') or {}).get('name') or '?'
            names[name] = names.get(name, 0) + 1
            key = json.dumps([name, e.get('input') or e.get('arguments')], sort_keys=True, default=str)
            dup += key in seen
            seen[key] = True
        elif t in ('tool_result',) or t.endswith('tool_result'):
            results += 1
            errors += bool(e.get('is_error') or e.get('error'))
    return dict(tool_calls=calls, tool_results=results, tool_errors=errors, duplicate_calls=dup, tools_by_name=names)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task-index', type=int, required=True, choices=range(6))
    ap.add_argument('--label', required=True)
    ap.add_argument('--model-id', required=True)
    ap.add_argument('--upstream', required=True, help='e.g. http://gateway.example:8080 (gateway) or http://127.0.0.1:8097 (local Strata)')
    ap.add_argument('--api-key-file')
    ap.add_argument('--context', type=int, default=262144)
    ap.add_argument('--max-tokens', type=int, default=32768)
    ap.add_argument('--timeout', type=int, default=2400)
    ap.add_argument('--proxy-port', type=int, default=18092)
    ap.add_argument('--output-root', default='bench/results/agent-eval')
    a = ap.parse_args()
    api_key = Path(a.api_key_file).read_text().strip() if a.api_key_file else ''

    task = json.loads((ROOT / 'bench/results/campaign-64k/tasks/manifest.json').read_text())['tasks'][a.task_index]
    if task['oracle_path'].startswith('/mnt/c/'):
        task['oracle_path'] = 'C:/' + task['oracle_path'][7:]
    out = Path(a.output_root) / a.label / f'task{a.task_index}-{time.strftime("%Y%m%d-%H%M%S")}'
    out.mkdir(parents=True)
    workspace = out / 'workspace'
    workspace.mkdir()
    copied = create_container(task['image_id'], uuid.uuid4().hex[:12])
    try:
        checked(['docker', 'cp', copied + ':/workspace/.', workspace])
    finally:
        command(['docker', 'rm', '-f', copied])

    image = 'qah-bonsai-dsh-ready' if a.task_index == 0 else f'qah-bonsai-dsh-task{a.task_index}'
    if command(['docker', 'image', 'inspect', image])['returncode']:
        raise RuntimeError(f'agent image {image} missing')
    proxy_name = 'qah-dsh-proxy-' + str(a.proxy_port)
    config = out / 'cordis.patch.yml'
    config.write_text(f'''- id: agent-default-model
  config:
    provider: local-model
    model: {a.model_id}
- id: llm-pi-ai
  config:
    providers:
      local-model:
        apiKeyEnv: LOCAL_MODEL_KEY
        api: openai-completions
        baseURL: http://{proxy_name}:8080/v1
        compat:
          supportsDeveloperRole: false
        models:
          - id: {a.model_id}
            contextWindow: {a.context}
            maxTokens: {a.max_tokens}
''', encoding='utf-8')

    traffic = Traffic()
    Server, Handler = make_proxy(a.upstream, api_key, traffic)
    server = Server(('0.0.0.0', a.proxy_port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    proxy, container = proxy_name, 'qah-dsh-eval-' + uuid.uuid4().hex[:8]
    command(['docker', 'rm', '-f', proxy])
    js = ("const h=require('http');h.createServer((q,s)=>{const r=h.request({hostname:'host.docker.internal',port:" + str(a.proxy_port) +
          ",path:q.url,method:q.method,headers:q.headers},x=>{s.writeHead(x.statusCode,x.headers);x.pipe(s)});r.on('error',()=>{s.writeHead(502);s.end()});q.pipe(r)}).listen(8080,'0.0.0.0')")
    start = time.time()
    atomic_json(out / 'status.json', dict(status='running', task=task['instance_id'], label=a.label, started=start))
    try:
        checked(['docker', 'run', '-d', '--name', proxy, '--network', 'bridge', 'node:24-slim', 'node', '-e', js])
        checked(['docker', 'network', 'connect', 'qah-dsh-isolated', proxy])
        args = ['docker', 'run', '--name', container, '--network', 'qah-dsh-isolated', '--cap-drop', 'ALL',
                '--security-opt', 'no-new-privileges', '--pids-limit', '256', '--memory', '4g', '--cpus', '2',
                '--mount', 'type=bind,source=%s,target=/workspace' % workspace.resolve(),
                '--mount', 'type=bind,source=%s,target=/opt/dshhome/profiles/headless/cordis.patch.yml,readonly' % config.resolve(),
                '-e', 'DSH_HOME=/opt/dshhome', '-e', 'LOCAL_MODEL_KEY=local-only', '-w', '/workspace',
                image, 'dsh', '--profile', 'headless', '--json', '--permission-mode', 'workspace-write', '--approval-policy', 'never',
                PROMPT.format(timeout=a.timeout) + task['problem_statement']]
        timed_out = False
        try:
            r = subprocess.run(args, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=a.timeout)
            stdout, stderr, rc = r.stdout, r.stderr, r.returncode
        except subprocess.TimeoutExpired as e:
            timed_out, rc = True, 124
            stdout = e.stdout.decode('utf-8', 'replace') if isinstance(e.stdout, bytes) else (e.stdout or '')
            stderr = f'timed out after {a.timeout} s'
            command(['docker', 'rm', '-f', container])
        agent_seconds = time.time() - start
        (out / 'dsh.stdout.jsonl').write_text(stdout, encoding='utf-8')
        (out / 'dsh.stderr.log').write_text(stderr, encoding='utf-8')
        events = []
        for line in stdout.splitlines():
            if line.startswith('{'):
                try:
                    events.append(json.loads(line))
                except Exception:
                    pass
        final = next((e for e in reversed(events) if e.get('type') == 'final'), None)
        finished = bool(final and final.get('reason', {}).get('kind') == 'completed' and rc == 0)
        verdict = grade(task, workspace, out)
        rows = list(traffic.rows)
        usage = [r['usage'] for r in rows if r.get('usage')]
        result = dict(label=a.label, model_id=a.model_id, task=task['instance_id'], task_index=a.task_index,
                      passed=bool(verdict.get('passed')), strict_passed=bool(finished and verdict.get('passed')), agent_finished=finished,
                      timed_out=timed_out, agent_seconds=round(agent_seconds, 1), grade=verdict,
                      finish_reason=final.get('reason') if final else None, **audit(events),
                      model_requests=len(rows), model_errors=sum(r['status'] != 200 for r in rows),
                      model_seconds=round(sum(r['seconds'] for r in rows), 1),
                      prompt_tokens=sum((u.get('prompt_tokens') or 0) for u in usage),
                      completion_tokens=sum((u.get('completion_tokens') or 0) for u in usage),
                      usage_reported_requests=len(usage), context_capacity=a.context, max_tokens=a.max_tokens)
        atomic_json(out / 'traffic.json', rows)
        atomic_json(out / 'result.json', result)
        with open(Path(a.output_root) / 'results.jsonl', 'a', encoding='utf-8') as f:
            f.write(json.dumps({k: v for k, v in result.items() if k != 'grade'}) + '\n')
        print(json.dumps({k: result[k] for k in ('label', 'task', 'passed', 'strict_passed', 'agent_seconds', 'tool_calls',
                                                 'tool_errors', 'model_requests', 'completion_tokens')}))
    finally:
        command(['docker', 'rm', '-f', container])
        command(['docker', 'rm', '-f', proxy])
        server.shutdown()


if __name__ == '__main__':
    main()
