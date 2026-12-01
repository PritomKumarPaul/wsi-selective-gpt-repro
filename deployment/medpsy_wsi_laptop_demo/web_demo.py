#!/usr/bin/env python3
"""Run the MedPsy whole-slide review app on the local machine."""

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import gc
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from threading import Lock, Thread
from time import perf_counter
from urllib.parse import unquote, urlsplit
from uuid import uuid4
import webbrowser

import openslide

import gallery
import wsi_demo as pipeline

ROOT = Path(__file__).resolve().parent
WEB = ROOT / 'web'
STEPS = 7
STATIC = {'/': ('index.html', 'text/html; charset=utf-8'),
          '/app.js': ('app.js', 'text/javascript; charset=utf-8'),
          '/style.css': ('style.css', 'text/css; charset=utf-8')}
OUTPUT_TYPES = {'summary.png': 'image/png', 'overview.jpg': 'image/jpeg', 'result.json': 'application/json'}
RUN_FILE = re.compile(r'/runs/([a-f0-9]{32})/(summary\.png|overview\.jpg|result\.json|P[1-8]\.jpg)')


class ReviewCancelled(Exception):
    pass


class App:
    def __init__(self, args, temporary, key=None):
        self.args = args
        self.temporary = temporary
        self.key = key
        self.jobs = {}
        self.preview = None
        self.lock = Lock()
        self.current = None
        self.worker = None

    def status(self, job_id):
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                return None
            now = perf_counter()
            public = {key: value for key, value in job.items() if not key.startswith('_')}
            public['elapsed_seconds'] = job.get('_finished', now) - job['_started']
            if '_gpt_started' in job:
                public['gpt_elapsed_seconds'] = job.get('_gpt_finished', now) - job['_gpt_started']
            return public

    def prepare(self, data, uploaded=None):
        """Create one preview and keep the corresponding input until confirmation or discard."""
        source = data.get('source')
        temporary = uploaded is not None
        if temporary:
            slide, name = uploaded
        elif source == 'path':
            path = str(data.get('path', '')).strip().strip('"\x27')
            if not path:
                raise ValueError('Enter a local whole-slide image path.')
            slide = Path(path).expanduser().resolve()
            name = slide.name
        else:
            raise ValueError('Choose a slide.')

        try:
            with self.lock:
                if self.current is not None:
                    raise BlockingIOError('Wait for the current review to finish or cancel it.')
                if not slide.is_file() or openslide.OpenSlide.detect_format(str(slide)) is None:
                    raise ValueError('OpenSlide could not recognize that whole-slide image. Try a pyramidal TIFF or SVS.')
                stat = slide.stat()
                with openslide.OpenSlide(str(slide)) as image, BytesIO() as buffer:
                    image.get_thumbnail((1100, 590)).convert('RGB').save(buffer, 'JPEG', quality=92)
                    thumb, dimensions = buffer.getvalue(), list(image.dimensions)
                if self.preview is not None and self.preview['temporary']:
                    self.preview['path'].unlink(missing_ok=True)
                preview_id = uuid4().hex
                self.preview = {'id': preview_id, 'path': slide, 'file_name': name, 'temporary': temporary,
                                'thumbnail': thumb, 'dimensions': dimensions,
                                'signature': (stat.st_size, stat.st_mtime_ns)}
        except Exception:
            if temporary:
                slide.unlink(missing_ok=True)
            raise
        return {'preview_id': preview_id, 'file_name': name, 'dimensions': dimensions,
                'thumbnail': f'/api/previews/{preview_id}.jpg'}

    def thumbnail(self, preview_id):
        with self.lock:
            if self.preview is not None and preview_id == self.preview['id']:
                return self.preview['thumbnail']
        return None

    def discard_preview(self, preview_id):
        with self.lock:
            if self.preview is not None and preview_id == self.preview['id']:
                if self.preview['temporary']:
                    self.preview['path'].unlink(missing_ok=True)
                self.preview = None

    def start(self, data):
        question = data.get('question')
        if not isinstance(question, str) or not question.strip() or len(question.strip()) > 1000:
            raise ValueError('Enter a yes/no question with up to 1,000 characters.')
        live = data.get('live') is True
        if live and self.key is None:
            raise ValueError('Start the server with --live to enable GPT calls.')
        with self.lock:
            if self.current is not None:
                raise BlockingIOError('A slide is already being processed.')
            if self.preview is None or data.get('preview_id') != self.preview['id']:
                raise ValueError('Preview the slide before confirming the review.')
            selected = self.preview
            stat = selected['path'].stat()
            if (stat.st_size, stat.st_mtime_ns) != selected['signature']:
                raise ValueError('The slide changed after preview. Preview it again.')
            job_id = uuid4().hex
            self.jobs[job_id] = {'state': 'running', 'message': 'Starting slide review…', 'step': 1,
                                 'progress': 0, 'cancellable': True, '_started': perf_counter()}
            self.current = job_id
            self.worker = Thread(target=self.process, args=(job_id, selected, question.strip(), live),
                                 name=f'WSI-{job_id[:8]}')
            self.worker.start()
            self.preview = None
        return job_id

    def cancel(self, job_id):
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                raise ValueError('Unknown review.')
            if job['state'] != 'running':
                return
            if not job['cancellable']:
                message = 'The GPT request is already in flight. The result will be saved when it returns.'
                if job['step'] == STEPS:
                    message = 'The review is saving its results.'
                raise BlockingIOError(message)
            job.update(state='cancelling', message='Cancelling and releasing the slide…', cancellable=False)

    def process(self, job_id, selected, question, live):
        directory = self.args.output / job_id
        slide = selected['path']
        device = encoder = None
        job = self.jobs[job_id]

        def check_cancel():
            with self.lock:
                if job['state'] == 'cancelling':
                    raise ReviewCancelled()

        def stage(step, text, fraction=0, *, cancellable=True):
            with self.lock:
                if job['state'] == 'cancelling':
                    raise ReviewCancelled()
                job.update(step=step, message=text, progress=step - 1 + fraction, cancellable=cancellable)
            if fraction == 0:
                print(f'[{job_id[:8]}] {text}', flush=True)

        def begin_gpt():
            with self.lock:
                if job['state'] == 'cancelling':
                    raise ReviewCancelled()
                job.update(cancellable=False, _gpt_started=perf_counter())

        finish = {'state': 'error', 'message': 'The review did not finish.'}
        try:
            check_cancel()
            directory.mkdir()
            for model in (self.args.medpsy_model, self.args.conch_model):
                if not all((model / name).is_file() for name in ('config.json', 'model.safetensors')):
                    raise ValueError(f'Model files are missing under {model}. Point --models-dir to the laptop demo models.')
            device, quantized = pipeline.select_backend(self.args.device, self.args.precision)
            pipeline.torch.set_num_threads(self.args.cpu_threads)
            stage(1, 'Generating MedPsy search cues…')
            cues, timings = pipeline.generate_cues(self.args.medpsy_model, question, device, quantized,
                                                   check_cancel=check_cancel)
            stage(2, 'Loading CONCH-Z and encoding the cues…')
            phase = perf_counter()
            encoder = pipeline.load_conch(self.args.conch_model, device, quantized)
            timings['conch_load_seconds'] = perf_counter() - phase
            check_cancel()
            phase = perf_counter()
            with pipeline.torch.inference_mode():
                tokens = encoder.tokenizer(['H&E histology showing ' + cue for cue in cues]).to(device)
                queries = pipeline.normalize(encoder.encode_text(tokens).float().cpu().numpy())
            timings['cue_encoding_seconds'] = perf_counter() - phase
            timings['total_shared_setup_seconds'] = perf_counter() - job['_started']

            client = nullcontext()
            if live:
                from openai import OpenAI
                client = OpenAI(api_key=self.key, max_retries=0, timeout=120)

            with client as api:
                result = pipeline.process_slide(
                    slide, question, cues, queries, encoder, device, api, self.args,
                    on_stage=stage, check_cancel=check_cancel, before_gpt=begin_gpt,
                    on_request=lambda request, patches: gallery.save_crops(directory, request, patches),
                )
            with self.lock:
                if '_gpt_started' in job:
                    job['_gpt_finished'] = job['_gpt_started'] + result['seconds']['gpt_seconds']
            stage(7, 'Saving the crop gallery and summary image…', cancellable=False)
            with openslide.OpenSlide(str(slide)) as wsi:
                overview = wsi.get_thumbnail((800, 580))
            overview = gallery.annotate_overview(overview, result['dimensions_level0'], result['patches'],
                                                 set(result.get('patch_ids', [])))
            overview.save(directory / 'overview.jpg', quality=93)
            result.pop('file')
            result.update(file_name=selected['file_name'], question=question, cues=cues, shared_setup=timings,
                          device=str(device), quantized=quantized,
                          created_utc=datetime.now(timezone.utc).isoformat())
            gallery.save_summary(directory, result)
            result['total_run_seconds'] = perf_counter() - job['_started']
            pipeline.save_json(directory / 'result.json', result)
            finish = {'state': 'done', 'message': 'Run complete', 'result': result, 'files': f'/runs/{job_id}/',
                      'progress': STEPS}
            print(f'[{job_id[:8]}] {result["status"]}  {directory}', flush=True)
        except ReviewCancelled:
            finish = {'state': 'cancelled', 'message': 'Review cancelled. You can preview another slide.'}
        except Exception as exc:
            message = str(exc) or type(exc).__name__
            finish = {'state': 'error', 'message': message}
            print(f'[{job_id[:8]}] {type(exc).__name__}: {message}', flush=True)
        finally:
            try:
                if finish['state'] == 'cancelled' and directory.is_dir():
                    shutil.rmtree(directory)
                if selected['temporary']:
                    slide.unlink(missing_ok=True)
                del encoder
                gc.collect()
                if device is not None and device.type == 'cuda':
                    pipeline.torch.cuda.empty_cache()
            except OSError as exc:
                finish['message'] += f' Cleanup could not remove a temporary file: {exc}'
            finally:
                with self.lock:
                    if '_gpt_started' in job and '_gpt_finished' not in job:
                        job['_gpt_finished'] = perf_counter()
                    job.update(finish, _finished=perf_counter(), cancellable=False)
                    self.current = None


class Handler(BaseHTTPRequestHandler):
    @property
    def app(self):
        return self.server.app

    def log_message(self, *args):
        pass

    def send_bytes(self, body, content_type, status=HTTPStatus.OK):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Security-Policy',
                         "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def send_json(self, value, status=HTTPStatus.OK):
        self.send_bytes(json.dumps(value, allow_nan=False).encode('utf-8'), 'application/json; charset=utf-8', status)

    def local_request(self, *, post=False):
        host = self.headers.get('Host')
        port = self.server.server_port
        valid_hosts = {f'127.0.0.1:{port}', f'localhost:{port}'}
        origins = {f'http://{value}' for value in valid_hosts}
        origin = self.headers.get('Origin')
        if (host not in valid_hosts or (origin is not None and origin not in origins)
                or (post and self.headers.get('X-WSI-Local') != '1')):
            self.send_json({'error': 'Use the local demo address printed in the terminal.'}, HTTPStatus.FORBIDDEN)
            return False
        return True

    def do_GET(self):
        if not self.local_request():
            return
        path = urlsplit(self.path).path
        if path in STATIC:
            filename, content_type = STATIC[path]
            self.send_bytes((WEB / filename).read_bytes(), content_type)
        elif path == '/api/config':
            self.send_json({'question': pipeline.QUESTION, 'live_enabled': self.app.key is not None,
                            'steps': STEPS})
        elif (preview := re.fullmatch(r'/api/previews/([a-f0-9]{32})\.jpg', path)):
            thumbnail = self.app.thumbnail(preview[1])
            if thumbnail is None:
                self.send_json({'error': 'Preview is unavailable.'}, HTTPStatus.NOT_FOUND)
            else:
                self.send_bytes(thumbnail, 'image/jpeg')
        elif re.fullmatch(r'/api/runs/[a-f0-9]{32}', path):
            job = self.app.status(path.rsplit('/', 1)[-1])
            self.send_json(job or {'error': 'Unknown run.'}, HTTPStatus.OK if job else HTTPStatus.NOT_FOUND)
        elif (match := RUN_FILE.fullmatch(path)):
            run_id, filename = match.groups()
            target = self.app.args.output / run_id / filename
            if target.is_file():
                self.send_bytes(target.read_bytes(), OUTPUT_TYPES.get(filename, 'image/jpeg'))
            else:
                self.send_json({'error': 'Output is not available.'}, HTTPStatus.NOT_FOUND)
        else:
            self.send_json({'error': 'Page not found.'}, HTTPStatus.NOT_FOUND)

    def read_json(self):
        length = int(self.headers.get('Content-Length', '0'))
        if not 0 < length <= 16 * 1024:
            raise ValueError('Invalid run request.')
        data = json.loads(self.rfile.read(length))
        if not isinstance(data, dict):
            raise ValueError('Invalid run request.')
        return data

    def upload(self):
        length = int(self.headers.get('Content-Length', '0'))
        name = unquote(self.headers.get('X-File-Name', '')).replace('\\', '/').rsplit('/', 1)[-1]
        if length <= 0 or not name:
            raise ValueError('Choose a nonempty whole-slide image.')
        if length > shutil.disk_usage(self.app.temporary).free:
            raise ValueError('There is insufficient temporary disk space. Try entering a local file path.')
        suffix = Path(name).suffix.lower()
        upload_id = uuid4().hex
        path = self.app.temporary / (upload_id + (suffix if re.fullmatch(r'\.[a-z0-9]{1,12}', suffix) else '.tif'))
        try:
            with path.open('xb') as handle:
                remaining = length
                while remaining:
                    chunk = self.rfile.read(min(1024**2, remaining))
                    if not chunk:
                        raise ValueError('Upload was interrupted.')
                    handle.write(chunk)
                    remaining -= len(chunk)
        except (OSError, ValueError):
            path.unlink(missing_ok=True)
            raise
        return self.app.prepare({'source': 'upload'}, (path, name))

    def do_POST(self):
        if not self.local_request(post=True):
            return
        path = urlsplit(self.path).path
        try:
            if path == '/api/uploads':
                self.send_json(self.upload(), HTTPStatus.CREATED)
            elif path == '/api/previews':
                self.send_json(self.app.prepare(self.read_json()), HTTPStatus.CREATED)
            elif path == '/api/previews/discard':
                self.app.discard_preview(self.read_json().get('preview_id'))
                self.send_json({'ok': True})
            elif path == '/api/runs':
                self.send_json({'job_id': self.app.start(self.read_json())}, HTTPStatus.ACCEPTED)
            elif (cancel := re.fullmatch(r'/api/runs/([a-f0-9]{32})/cancel', path)):
                self.app.cancel(cancel[1])
                self.send_json(self.app.status(cancel[1]))
            else:
                self.send_json({'error': 'Page not found.'}, HTTPStatus.NOT_FOUND)
        except BlockingIOError as exc:
            self.send_json({'error': str(exc)}, HTTPStatus.CONFLICT)
        except (OSError, ValueError, openslide.OpenSlideError) as exc:
            self.send_json({'error': str(exc)}, HTTPStatus.BAD_REQUEST)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models-dir', type=Path, default=ROOT / 'models')
    parser.add_argument('--medpsy-model', type=Path)
    parser.add_argument('--conch-model', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'runs')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--precision', choices=('auto', 'quantized', 'fp32'), default='auto')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--cpu-threads', type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument('--gpt-model', default=pipeline.GPT_MODEL)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--live', action='store_true', help='Enable the optional Ask GPT control.')
    parser.add_argument('--open', action='store_true', help='Open the local browser automatically.')
    args = parser.parse_args()
    if not 0 <= args.port < 65536 or min(args.batch_size, args.cpu_threads) < 1:
        parser.error('Choose a valid port and positive batch and thread counts.')
    args.medpsy_model = (args.medpsy_model or args.models_dir / 'medpsy-1.7b').expanduser().resolve()
    args.conch_model = (args.conch_model or args.models_dir / 'conch-z').expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        key = pipeline.get_key() if args.live else None
        with TemporaryDirectory(prefix='medpsy-wsi-upload-') as temporary:
            with ThreadingHTTPServer(('127.0.0.1', args.port), Handler) as server:
                server.app = App(args, Path(temporary), key)
                url = f'http://127.0.0.1:{server.server_port}'
                print(f'Open {url}  |  Press Ctrl+C to stop.', flush=True)
                if args.open:
                    webbrowser.open(url)
                try:
                    server.serve_forever()
                finally:
                    worker = server.app.worker
                    if worker is not None and worker.is_alive():
                        current = server.app.current
                        if current is not None:
                            try:
                                server.app.cancel(current)
                            except BlockingIOError:
                                pass
                        print('Waiting for review cleanup…', flush=True)
                        worker.join()
    except KeyboardInterrupt:
        print('Web demo stopped.', flush=True)
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from None


if __name__ == '__main__':
    main()
