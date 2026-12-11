import os

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

DATABASE_URI = os.environ.get('DATABASE_URL', f'sqlite:///{os.path.join(BASE_DIR, "bioguard.db")}')

SECRET_KEY = os.environ.get('SECRET_KEY', 'bioguard-secret-key')

DEBUG = True
