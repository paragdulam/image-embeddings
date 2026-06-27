import os
import json
import threading
from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.conf import settings
from .utils.embedding_models import AVAILABLE_MODELS

_snapshot_progress = {'status': 'idle', 'current': 0, 'total': 0, 'message': ''}
_embedding_progress = {'status': 'idle', 'current': 0, 'total': 0, 'message': ''}


def _snap_count():
    d = settings.SNAPS_DIR
    if not os.path.exists(d):
        return 0
    return len([f for f in os.listdir(d) if f.endswith('.png')])


def index(request):
    count = _snap_count()
    return render(request, 'embeddings/index.html', {
        'snaps_exist': count > 0,
        'snap_count': count,
        'models': AVAILABLE_MODELS,
        'pdf_name': os.path.basename(settings.PDF_PATH),
    })


def snap_status(request):
    d = settings.SNAPS_DIR
    if not os.path.exists(d):
        return JsonResponse({'exists': False, 'count': 0, 'snaps': []})
    snaps = sorted(f for f in os.listdir(d) if f.endswith('.png'))
    return JsonResponse({'exists': bool(snaps), 'count': len(snaps), 'snaps': snaps[:12]})


def snapshot_progress_view(request):
    return JsonResponse(_snapshot_progress)


@csrf_exempt
def create_snapshots(request):
    global _snapshot_progress
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)
    if _snapshot_progress.get('status') == 'running':
        return JsonResponse({'error': 'Already running'}, status=400)

    def run():
        global _snapshot_progress
        try:
            from .utils.pdf_processor import create_snaps
            create_snaps(settings.PDF_PATH, settings.SNAPS_DIR, _snapshot_progress)
        except Exception as e:
            _snapshot_progress.update({'status': 'error', 'message': str(e)})

    threading.Thread(target=run, daemon=True).start()
    return JsonResponse({'success': True})


@csrf_exempt
def compute_embeddings(request):
    global _embedding_progress
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)
    if _embedding_progress.get('status') == 'running':
        return JsonResponse({'error': 'Already running'}, status=400)

    try:
        body = json.loads(request.body)
    except Exception:
        body = {}
    model_id = body.get('model_id', '')
    if not model_id:
        return JsonResponse({'error': 'model_id required'}, status=400)

    def run():
        global _embedding_progress
        try:
            from .utils.pdf_processor import get_snap_files
            from .utils.embedding_models import get_model
            from .utils.qdrant_helper import compute_and_store_embeddings

            snap_files = get_snap_files(settings.SNAPS_DIR)
            if not snap_files:
                _embedding_progress.update({'status': 'error', 'message': 'No snapshots found. Generate snapshots first.'})
                return

            _embedding_progress.update({
                'status': 'running', 'current': 0,
                'total': len(snap_files), 'message': f'Loading {model_id}...',
            })

            model = get_model(model_id)
            compute_and_store_embeddings(model, snap_files, _embedding_progress)
            _embedding_progress['status'] = 'done'
            _embedding_progress['message'] = f'Done! Stored {len(snap_files)} embeddings in Qdrant.'
        except Exception as e:
            _embedding_progress.update({'status': 'error', 'message': str(e)})

    _embedding_progress = {'status': 'starting', 'current': 0, 'total': 0, 'message': 'Initializing...'}
    threading.Thread(target=run, daemon=True).start()
    return JsonResponse({'success': True})


def embedding_progress_view(request):
    return JsonResponse(_embedding_progress)


@csrf_exempt
def search(request):
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)
    try:
        body = json.loads(request.body)
    except Exception:
        body = {}

    query = body.get('query', '').strip()
    model_id = body.get('model_id', '')
    limit = int(body.get('limit', 5))

    if not query:
        return JsonResponse({'error': 'query is required'}, status=400)
    if not model_id:
        return JsonResponse({'error': 'model_id is required'}, status=400)

    try:
        from .utils.embedding_models import get_model
        from .utils.qdrant_helper import search_collection
        model = get_model(model_id)
        results = search_collection(query, model, limit)
        return JsonResponse({'results': results})
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)
