import os

# Keep the budget agents from registering themselves during tests; the existing tests configure their own.
os.environ["DISABLE_AGENT_REGISTRATION"] = "1"