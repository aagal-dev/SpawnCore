from agents.general_agent import invoke_general_agent

state = {
  "user": "Hey"
}

print(invoke_general_agent(state).model_dump_json(indent=2))


