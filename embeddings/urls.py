from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),
    path('api/snap-status/', views.snap_status, name='snap_status'),
    path('api/create-snapshots/', views.create_snapshots, name='create_snapshots'),
    path('api/snapshot-progress/', views.snapshot_progress_view, name='snapshot_progress'),
    path('api/compute-embeddings/', views.compute_embeddings, name='compute_embeddings'),
    path('api/embedding-progress/', views.embedding_progress_view, name='embedding_progress'),
    path('api/search/', views.search, name='search'),
]
