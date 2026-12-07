#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""
AWS IoT MQTT Publisher Script (Simple Version)
Sends centroid data to AWS IoT Core using certificate authentication
"""

import json
import time
import random
import logging
import argparse
import ssl
import uuid
from datetime import datetime
from pathlib import Path
import paho.mqtt.client as mqtt

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SimpleIoTPublisher:
    """Simple AWS IoT MQTT Publisher for centroid data"""

    def __init__(self, endpoint: str, cert_path: str, key_path: str, ca_path: str,
                 client_id: str = None, topic: str = "jetson/data"):
        """
        Initialize the IoT publisher

        Args:
            endpoint: AWS IoT Core endpoint
            cert_path: Path to device certificate file
            key_path: Path to device private key file
            ca_path: Path to Amazon Root CA certificate
            client_id: MQTT client ID
            topic: MQTT topic to publish to
        """
        self.endpoint = endpoint
        self.cert_path = str(Path(cert_path).expanduser())
        self.key_path = str(Path(key_path).expanduser())
        self.ca_path = str(Path(ca_path).expanduser())
        self.client_id = client_id or f"jetson-nano-{str(uuid.uuid4())[:8]}"
        self.topic = topic
        self.client = None
        self.is_connected = False

    def on_connect(self, client, userdata, flags, rc, properties=None):
        """Callback for when the client receives a CONNACK response from the server"""
        if rc == 0:
            logger.info("Successfully connected to AWS IoT Core")
            self.is_connected = True
        else:
            logger.error(f"Failed to connect to AWS IoT Core. Return code: {rc}")
            self.is_connected = False

    def on_disconnect(self, client, userdata, flags, rc, properties=None):
        """Callback for when the client disconnects from the server"""
        logger.info("Disconnected from AWS IoT Core")
        self.is_connected = False

    def on_publish(self, client, userdata, mid, reason_code=None, properties=None):
        """Callback for when a message is published"""
        logger.debug(f"Message {mid} published successfully")

    def connect(self) -> bool:
        """
        Connect to AWS IoT Core

        Returns:
            bool: True if connection successful, False otherwise
        """
        try:
            logger.info(f"Connecting to AWS IoT Core endpoint: {self.endpoint}")
            logger.info(f"Client ID: {self.client_id}")
            logger.info(f"Topic: {self.topic}")

            # Create MQTT client (using callback API v2)
            self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=self.client_id)

            # Set callbacks
            self.client.on_connect = self.on_connect
            self.client.on_disconnect = self.on_disconnect
            self.client.on_publish = self.on_publish

            # Configure SSL/TLS using paho-mqtt's built-in method
            self.client.tls_set(ca_certs=self.ca_path,
                              certfile=self.cert_path,
                              keyfile=self.key_path,
                              cert_reqs=ssl.CERT_REQUIRED,
                              tls_version=ssl.PROTOCOL_TLSv1_2,
                              ciphers=None)

            # Connect to AWS IoT
            self.client.connect(self.endpoint, 8883, 60)

            # Start the network loop
            self.client.loop_start()

            # Wait for connection
            timeout = 10
            while not self.is_connected and timeout > 0:
                time.sleep(0.1)
                timeout -= 0.1

            return self.is_connected

        except Exception as e:
            logger.error(f"Failed to connect to AWS IoT Core: {str(e)}")
            return False

    def disconnect(self):
        """Disconnect from AWS IoT Core"""
        if self.client:
            logger.info("Disconnecting from AWS IoT Core")
            self.client.loop_stop()
            self.client.disconnect()
            self.is_connected = False

    def generate_centroid_data(self) -> dict:
        """
        Generate centroid data matching the screenshot structure

        Returns:
            dict: Centroid data with random coordinates and timestamp
        """
        # Generate random number of centroids (2-6 for variety)
        num_centroids = random.randint(2, 6)
        centroids = []

        for _ in range(num_centroids):
            # Generate two random decimal numbers between -20 and 20 with 15 decimal places
            x_coord = round(random.uniform(-20.0, 20.0), 15)
            y_coord = round(random.uniform(-20.0, 20.0), 15)
            centroids.append([x_coord, y_coord])

        return {
            "timeOfCapture": datetime.utcnow().isoformat() + "Z",
            "centroids": centroids
        }

    def publish_message(self, data: dict) -> bool:
        """
        Publish data to AWS IoT Core

        Args:
            data: Dictionary containing the data to publish

        Returns:
            bool: True if publish successful, False otherwise
        """
        if not self.is_connected:
            logger.error("Not connected to AWS IoT Core")
            return False

        try:
            # Create message payload (compact format for analytics)
            message_payload = json.dumps(data, separators=(',', ':'))

            # Publish message
            logger.info(f"Publishing message to topic: {self.topic}")
            logger.debug(f"Message payload: {message_payload}")
            # For readable logging, show formatted version
            if logger.isEnabledFor(logging.INFO):
                logger.info(f"Message content:\n{json.dumps(data, indent=2)}")

            result = self.client.publish(self.topic, message_payload, qos=1)

            if result.rc == mqtt.MQTT_ERR_SUCCESS:
                logger.info("Message published successfully")
                return True
            else:
                logger.error(f"Failed to publish message. Return code: {result.rc}")
                return False

        except Exception as e:
            logger.error(f"Failed to publish message: {str(e)}")
            return False

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='AWS IoT Centroid Data Publisher (Simple Version)')
    parser.add_argument('--endpoint', required=True, help='AWS IoT Core endpoint')
    parser.add_argument('--cert', default='~/iot-cert/device-cert.pem', help='Path to device certificate')
    parser.add_argument('--key', default='~/iot-cert/device-private-key.pem', help='Path to device private key')
    parser.add_argument('--ca', default='~/iot-cert/amazon-root-ca-1.pem', help='Path to Amazon Root CA certificate')
    parser.add_argument('--client-id', help='MQTT client ID')
    parser.add_argument('--topic', default='jetson/data', help='MQTT topic')
    parser.add_argument('--interval', type=int, default=2, help='Publish interval in seconds')
    parser.add_argument('--count', type=int, default=0, help='Number of messages to send (0 for infinite)')

    args = parser.parse_args()

    # Create IoT publisher
    publisher = SimpleIoTPublisher(
        endpoint=args.endpoint,
        cert_path=args.cert,
        key_path=args.key,
        ca_path=args.ca,
        client_id=args.client_id,
        topic=args.topic
    )

    # Connect to AWS IoT Core
    if not publisher.connect():
        logger.error("Failed to connect to AWS IoT Core")
        return 1

    try:
        message_count = 0
        while True:
            # Generate centroid data
            centroid_data = publisher.generate_centroid_data()

            # Publish data
            if publisher.publish_message(centroid_data):
                message_count += 1
                logger.info(f"Published message #{message_count}")
            else:
                logger.error("Failed to publish message")

            # Check if we've sent enough messages
            if args.count > 0 and message_count >= args.count:
                logger.info(f"Sent {message_count} messages, exiting")
                break

            # Wait before next publish
            logger.info(f"Waiting {args.interval} seconds before next publish...")
            time.sleep(args.interval)

    except KeyboardInterrupt:
        logger.info("Received interrupt signal, shutting down...")
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}")
        return 1
    finally:
        publisher.disconnect()

    logger.info("Publisher shutdown complete")
    return 0

if __name__ == "__main__":
    exit(main())
