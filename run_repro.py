import os
import sys
import asyncio
from livekit.agents.voice import agent_session

orig_update_activity = agent_session.AgentSession._update_activity
async def wrapped_update_activity(self, agent, *args, **kwargs):
    import traceback
    print(f"!!! _update_activity called with {agent.__class__.__name__}, args={args} kwargs={kwargs}")
    traceback.print_stack()
    return await orig_update_activity(self, agent, *args, **kwargs)

agent_session.AgentSession._update_activity = wrapped_update_activity

import pytest
sys.exit(pytest.main(["tests/test_repro_realllm_5990.py", "-q", "-s"]))
