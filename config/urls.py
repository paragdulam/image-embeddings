from django.urls import path, include
from django.views.static import serve
from django.conf import settings

urlpatterns = [
    path('', include('embeddings.urls')),
    path('snaps/<path:path>', serve, {'document_root': settings.SNAPS_DIR}),
]
