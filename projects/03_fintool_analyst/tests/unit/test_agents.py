import pytest

from src.agents.fintool_analyst import FinToolAnalyst


@pytest.mark.asyncio
async def test_fintool_analyst_initializes_specialized_agents():
    analyst = FinToolAnalyst()
    await analyst.initialize()
    assert analyst.specialized_agents, "Specialized agents should be initialized"
    assert set(analyst.specialized_agents.keys()) == {
        "market",
        "portfolio",
        "risk",
        "research",
    }
