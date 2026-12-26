from integrations.base_agent import BaseAgent
from schemas.agents.general_agent import AgentOutput
from configs.settings import settings

# Agent creation
GeneralAgent = BaseAgent(
  system_prompt=settings.general_agent_prompt_path.read_text(encoding="utf-8"),
  response_model=AgentOutput
)

# Agent invocation method
def invoke_general_agent(state: dict) -> AgentOutput:
  response = GeneralAgent.invoke(state)

  if isinstance(response, AgentOutput):
    return response

  else:
    return AgentOutput(
      type="error",
      error="LLM returned invalid response_model"
    )