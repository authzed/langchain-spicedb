"""Package metadata."""

from importlib.metadata import version

import langchain_spicedb


def test_version_matches_installed_package():
    assert langchain_spicedb.__version__ == version("langchain-spicedb")
