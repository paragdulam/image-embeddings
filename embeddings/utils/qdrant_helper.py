import os
import time
from django.conf import settings
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

BATCH_SIZE = 32

_client = None


def get_client():
    global _client
    if _client is None:
        _client = QdrantClient(url=settings.QDRANT_URL, timeout=120)
    return _client


def _upsert_with_retry(client, points, max_retries=3):
    global _client
    for attempt in range(max_retries):
        try:
            client.upsert(collection_name=settings.QDRANT_COLLECTION, points=points)
            return
        except Exception as e:
            if attempt < max_retries - 1:
                _client = None  # drop and recreate the connection
                client = get_client()
                time.sleep(1.5 * (attempt + 1))
            else:
                raise e


def ensure_collection(client, dim):
    name = settings.QDRANT_COLLECTION
    try:
        info = client.get_collection(name)
        # vectors config may be a VectorParams or a dict in different client versions
        vectors = info.config.params.vectors
        existing_dim = vectors.size if hasattr(vectors, 'size') else list(vectors.values())[0].size
        if existing_dim != dim:
            client.delete_collection(name)
            client.create_collection(
                collection_name=name,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )
    except Exception:
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )


def compute_and_store_embeddings(model, snap_files, progress):
    client = get_client()
    pdf_name = os.path.basename(settings.PDF_PATH)

    progress['message'] = 'Computing first embedding to determine vector size...'
    first_embedding = model.encode_image(snap_files[0])
    dim = len(first_embedding)

    ensure_collection(client, dim)

    batch = []

    for i, snap_path in enumerate(snap_files):
        progress.update({
            'current': i + 1,
            'total': len(snap_files),
            'message': f'Embedding page {i + 1} / {len(snap_files)}',
        })

        embedding = first_embedding if i == 0 else model.encode_image(snap_path)

        basename = os.path.basename(snap_path)
        try:
            page_num = int(basename.replace('page_', '').replace('.png', ''))
        except ValueError:
            page_num = i + 1

        batch.append(PointStruct(
            id=page_num,
            vector=embedding,
            payload={
                'page_num': page_num,
                'image_path': f'/snaps/{basename}',
                'filename': pdf_name,
                'model_id': model.model_id,
            },
        ))

        if len(batch) >= BATCH_SIZE or i == len(snap_files) - 1:
            _upsert_with_retry(get_client(), batch)
            batch = []


def search_collection(query, model, limit=5):
    client = get_client()
    query_vector = model.encode_text(query)

    response = client.query_points(
        collection_name=settings.QDRANT_COLLECTION,
        query=query_vector,
        limit=limit,
        with_payload=True,
    )

    return [
        {
            'page_num': r.payload.get('page_num', 0),
            'image_path': r.payload.get('image_path', ''),
            'score': round(r.score, 4),
            'filename': r.payload.get('filename', ''),
            'model_id': r.payload.get('model_id', ''),
        }
        for r in response.points
    ]
