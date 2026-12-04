"""Shared fixtures; the market_data marker flags tests that need the live rate inputs."""

import os

import pytest
from dotenv import load_dotenv

from src.market import build_market

load_dotenv()


def pytest_configure(config):
    config.addinivalue_line("markers", "market_data: needs MASSIVE_API_KEY and a live market-data call")


@pytest.fixture(scope="session")
def market(request):
    """Market inputs built once per session and cached between runs by the pytest cache."""
    if not os.environ.get("MASSIVE_API_KEY"):
        pytest.skip("MASSIVE_API_KEY not set")
    return build_market()
