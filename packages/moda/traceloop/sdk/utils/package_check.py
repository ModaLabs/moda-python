import re
from importlib.metadata import Distribution, distributions


def _normalize(name: str) -> str:
    # Packages spell their own name with "-", "_" or "." (PEP 503), and it varies by release.
    return re.sub(r"[-_.]+", "-", name).lower()


def _get_package_name(dist: Distribution) -> str | None:
    try:
        return _normalize(dist.name)
    except (KeyError, AttributeError, TypeError):
        return None


installed_packages = {name for dist in distributions() if (name := _get_package_name(dist)) is not None}


def is_package_installed(package_name: str) -> bool:
    return _normalize(package_name) in installed_packages
