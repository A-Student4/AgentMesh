import pytest

from tests.fakes import FakeDriver, FakePool, FakeRedis


@pytest.fixture
def pool():
    return FakePool()


@pytest.fixture
def driver():
    return FakeDriver()


@pytest.fixture
def redis():
    return FakeRedis()
