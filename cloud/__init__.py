"""Allow Modal's entrypoint copy and mounted /app helpers to share this package."""
from pkgutil import extend_path

__path__ = extend_path(__path__, __name__)
