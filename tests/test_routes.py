# -*- coding: utf-8 -*-
"""Frontend fetch() paths must all exist as backend routes in app.py."""
import os
import re
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class RouteConsistencyTest(unittest.TestCase):
    def test_frontend_api_paths_exist_on_backend(self):
        with open(os.path.join(ROOT, "web", "app.js"), encoding="utf-8") as f:
            js = f.read()
        with open(os.path.join(ROOT, "app.py"), encoding="utf-8") as f:
            py = f.read()
        frontend = set(re.findall(r'["\'](/api/[a-z0-9/._-]+)', js))
        backend = set(re.findall(r'["\'](/api/[a-z0-9/._-]+)["\']', py))
        # stream/frame URLs are built with query strings in JS
        frontend = {p.split("?")[0] for p in frontend}
        missing = sorted(p for p in frontend if p not in backend)
        self.assertEqual(missing, [], f"frontend calls missing backend routes: {missing}")

    def test_new_v150_routes_present(self):
        with open(os.path.join(ROOT, "app.py"), encoding="utf-8") as f:
            py = f.read()
        for route in ("/api/products", "/api/products/upsert", "/api/products/onair",
                      "/api/queue/pause", "/api/queue/clear", "/api/queue/remove",
                      "/api/queue/reorder"):
            self.assertIn(route, py)

    def test_new_v140_routes_present(self):
        with open(os.path.join(ROOT, "app.py"), encoding="utf-8") as f:
            py = f.read()
        for route in ("/api/scripts/upsert", "/api/queue/play", "/api/danmaku",
                      "/api/rules/upsert", "/api/voices/upsert", "/api/voices/preview",
                      "/api/lipsync", "/api/lipsync/test", "/api/lipsync/calibrate"):
            self.assertIn(route, py)

    def test_new_v170_neural_routes_present(self):
        with open(os.path.join(ROOT, "app.py"), encoding="utf-8") as f:
            py = f.read()
        for route in ("/api/neural/status", "/api/neural/settings",
                      "/api/neural/install", "/api/neural/download",
                      "/api/neural/cancel", "/api/neural/test",
                      "/api/neural/prepare"):
            self.assertIn(route, py)


if __name__ == "__main__":
    unittest.main()
