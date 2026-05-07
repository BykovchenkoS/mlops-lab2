#!/usr/bin/env python3
"""
Kafka Producer – sends image file paths to the 'wildlife-input' topic.
Simulates a stream of images from the validation dataset.
"""

import json
import time
import os
import glob
import logging

from confluent_kafka import Producer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("kafka-producer")

# --- Config ---
KAFKA_BOOTSTRAP = os.environ.get("KAFKA_BOOTSTRAP", "kafka:9092")
INPUT_TOPIC = "wildlife-input"
VAL_IMAGES_DIR = "/workspace/test_images"

# Delivery callback
def delivery_report(err, msg):
    if err:
        logger.error("Delivery FAILED: %s", err)
    else:
        logger.info("Sent to %s [partition %d]", msg.topic(), msg.partition())


def main():
    producer = Producer({
        "bootstrap.servers": KAFKA_BOOTSTRAP,
        "client.id": "wildlife-producer",
    })

    # Find all validation images
    patterns = ["*.jpg", "*.jpeg", "*.png"]
    images = []
    for p in patterns:
        images.extend(glob.glob(os.path.join(VAL_IMAGES_DIR, p)))
    images.sort()

    if not images:
        logger.error("No images found in %s", VAL_IMAGES_DIR)
        return

    logger.info("Found %d images. Sending to topic '%s' ...", len(images), INPUT_TOPIC)

    for img_path in images:
        payload = {
            "image_path": img_path,
            "timestamp": time.time(),
        }
        producer.produce(
            INPUT_TOPIC,
            key=os.path.basename(img_path).encode(),
            value=json.dumps(payload).encode(),
            callback=delivery_report,
        )
        producer.poll(0)  # trigger delivery callbacks
        time.sleep(0.1)  # simulate stream interval

    producer.flush()
    logger.info("Done – sent %d messages.", len(images))


if __name__ == "__main__":
    main()
