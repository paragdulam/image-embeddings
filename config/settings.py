from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

SECRET_KEY = 'django-insecure-openbook-embeddings-local-dev-key'

DEBUG = True
ALLOWED_HOSTS = ['*']

INSTALLED_APPS = [
    'django.contrib.contenttypes',
    'django.contrib.staticfiles',
    'embeddings',
]

MIDDLEWARE = [
    'django.middleware.security.SecurityMiddleware',
    'django.middleware.common.CommonMiddleware',
    'django.middleware.clickjacking.XFrameOptionsMiddleware',
]

ROOT_URLCONF = 'config.urls'

TEMPLATES = [
    {
        'BACKEND': 'django.template.backends.django.DjangoTemplates',
        'DIRS': [],
        'APP_DIRS': True,
        'OPTIONS': {
            'context_processors': [
                'django.template.context_processors.debug',
                'django.template.context_processors.request',
            ],
        },
    },
]

WSGI_APPLICATION = 'config.wsgi.application'

DATABASES = {}

STATIC_URL = '/static/'

PDF_PATH = str(BASE_DIR / 'Bishop-Pattern-Recognition-and-Machine-Learning-2006.pdf')
SNAPS_DIR = str(BASE_DIR / 'snaps')

QDRANT_URL = 'http://10.0.10.65:6333'
QDRANT_COLLECTION = 'paragdulam_bishop_image_embeddings'
