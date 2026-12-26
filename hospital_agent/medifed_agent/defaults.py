"""The API address pre-filled in the agent's window (the operator can change it, and the agent remembers it).

Empty in the source, so that no particular coordinator's address is built in: the operator types the address
their coordinator sends them. A release build can pre-fill one: build_agent.py --server writes it here for that
build only (the agent-release workflow passes the repository variable MEDIFED_API_URL).
"""

DEFAULT_SERVER = ""
