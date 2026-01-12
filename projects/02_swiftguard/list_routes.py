import sys

sys.path.insert(0, ".")
from src.api.main import app

print("Registered routes:")
for route in app.routes:
    print(f"  {route.path if hasattr(route, 'path') else type(route)}")
