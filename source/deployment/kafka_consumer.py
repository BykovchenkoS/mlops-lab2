#!/usr/bin/env python3
"""
Kafka Consumer – reads image paths from 'wildlife-input' topic,
sends each image to the Detection API for inference,
and publishes results to 'wildlife-output' topic.
"""

import json
import sys
import logging
import urllib.request
import urllib.error
import base64
import os

from confluent_kafka import Consumer, KafkaError, KafkaException

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("kafka-consumer")

# --- Config ---
KAFKA_BOOTSTRAP = os.environ.get("KAFKA_BOOTSTRAP", "kafka:9092")
INPUT_TOPIC = "wildlife-input"
OUTPUT_TOPIC = "wildlife-output"
API_URL = "http://detection-api:5002/predict"
CONSUMER_GROUP = "wildlife-detection-group"
MAX_MESSAGES = int(os.environ.get("MAX_MESSAGES", "30"))


def read_image_base64(image_path: str) -> str:
    """Read image file and encode to base64."""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def call_detection_api(image_path: str) -> dict:
    """Send image to the detection REST API."""
    b64 = read_image_base64(image_path)

    # Build multipart form data manually (no requests library needed)
    boundary = "----PythonBoundary123456"
    body = (
        f'--{boundary}\r\n'
        f'Content-Disposition: form-data; name="file"; filename="{os.path.basename(image_path)}"\r\n'
        f'Content-Type: image/jpeg\r\n\r\n'
    ).encode()

    # Append binary image data
    body += base64.b64decode(b64)
    body += f'\r\n--{boundary}--\r\n'.encode()

    req = urllib.request.Request(
        API_URL,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            result = json.loads(resp.read().decode())
            result["image_path"] = image_path
            return result
    except urllib.error.HTTPError as e:
        logger.error("API returned %d for %s: %s", e.code, image_path, e.read())
        return {"error": str(e), "image_path": image_path}
    except Exception as e:
        logger.error("API call failed for %s: %s", image_path, e)
        return {"error": str(e), "image_path": image_path}


def main():
    consumer = Consumer({
        "bootstrap.servers": KAFKA_BOOTSTRAP,
        "group.id": CONSUMER_GROUP,
        "auto.offset.reset": "earliest",
        "enable.auto.commit": True,
    })

    producer_conf = {"bootstrap.servers": KAFKA_BOOTSTRAP}
    from confluent_kafka import Producer
    producer = Producer(producer_conf)

    consumer.subscribe([INPUT_TOPIC])
    logger.info("Consumer started. Subscribed to '%s'. Will process max %d messages.",
                INPUT_TOPIC, MAX_MESSAGES)

    processed = 0
    try:
        while processed < MAX_MESSAGES:
            msg = consumer.poll(timeout=10.0)
            if msg is None:
                continue
            if msg.error():
                if msg.error().code() == KafkaError._PARTITION_EOF:
                    logger.info("Reached end of partition")
                    continue
                raise KafkaException(msg.error())

            # Parse incoming message
            data = json.loads(msg.value().decode())
            image_path = data["image_path"]
            logger.info("[%d/%d] Processing: %s", processed + 1, MAX_MESSAGES, image_path)

            # Call detection API
            result = call_detection_api(image_path)
            result["kafka_timestamp"] = data.get("timestamp")

            # Publish result to output topic
            producer.produce(
                OUTPUT_TOPIC,
                key=msg.key(),
                value=json.dumps(result).encode(),
            )
            producer.poll(0)
            processed += 1

    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    finally:
        consumer.close()
        producer.flush()
        logger.info("Done – processed %d messages.", processed)


if __name__ == "__main__":
    main()
