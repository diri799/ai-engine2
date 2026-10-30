from __future__ import annotations

import pytest

from tests.helpers import make_request


@pytest.fixture
def request_payload():
    return make_request()
