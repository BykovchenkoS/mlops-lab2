#!/usr/bin/env python3
"""
Locust load test for Wildlife Detection API.
Tests both /predict and /health endpoints.
Run:  locust -f locustfile.py --host http://localhost:5002
Headless: locust -f locustfile.py --host http://localhost:5002 --headless -u 10 -r 2 -t 30s --csv=load_test_results
"""

import random
import os
import glob
from locust import HttpUser, task, between


class WildlifeDetectionUser(HttpUser):
    """Simulates users sending images for detection."""

    wait_time = between(1, 3)
    host = "http://localhost:5002"

    # Find validation images
    val_dir = os.environ.get(
        "VAL_IMAGES_DIR",
        "/workspace/test_images",
    )
    image_files = []
    for pattern in ["*.jpg", "*.jpeg", "*.png"]:
        image_files.extend(glob.glob(os.path.join(val_dir, pattern)))

    @task(10)
    def predict(self):
        """Send a random image for detection."""
        if not self.image_files:
            print("WARNING: No validation images found!")
            return

        filepath = random.choice(self.image_files)
        filename = os.path.basename(filepath)

        with open(filepath, "rb") as f:
            self.client.post(
                "/predict",
                files={"file": (filename, f, "image/jpeg")},
                name="/predict",
            )

    @task(1)
    def health(self):
        """Check health endpoint."""
        self.client.get("/health", name="/health")
