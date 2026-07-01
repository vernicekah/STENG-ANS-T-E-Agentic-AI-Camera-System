import json
import sqlite3
from datetime import datetime, timezone

from confluent_kafka import Consumer

from config import KAFKA_BOOTSTRAP_SERVERS, DB_FILE


TOPIC_REGEX = r"^.*(CameraEvent|SystemHealth)$"


def init_db():
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS kafka_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            topic TEXT NOT NULL,
            message_key TEXT,
            payload TEXT NOT NULL,
            kafka_partition INTEGER,
            kafka_offset INTEGER,
            stored_at TEXT NOT NULL
        )
    """)

    cur.execute("""
        CREATE INDEX IF NOT EXISTS idx_topic_id
        ON kafka_events(topic, id)
    """)

    cur.execute("""
        CREATE INDEX IF NOT EXISTS idx_stored_at
        ON kafka_events(stored_at)
    """)

    conn.commit()
    conn.close()


def save_event(topic, key, payload, partition, offset):
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()

    cur.execute(
        """
        INSERT INTO kafka_events
        (topic, message_key, payload, kafka_partition, kafka_offset, stored_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            topic,
            key,
            json.dumps(payload),
            partition,
            offset,
            datetime.now(timezone.utc).isoformat(),
        ),
    )

    conn.commit()
    conn.close()


init_db()

consumer = Consumer({
    "bootstrap.servers": KAFKA_BOOTSTRAP_SERVERS,
    "group.id": "storage-consumer-dynamic-topics-v1",
    "auto.offset.reset": "earliest",
})

consumer.subscribe([TOPIC_REGEX])

print(f"Storage consumer running. Saving events to {DB_FILE}...")
print(f"Subscribed using regex: {TOPIC_REGEX}")

try:
    while True:
        msg = consumer.poll(1.0)

        if msg is None:
            continue

        if msg.error():
            print("Consumer error:", msg.error())
            continue

        topic = msg.topic()
        key = msg.key().decode("utf-8") if msg.key() else None
        payload = json.loads(msg.value().decode("utf-8"))

        save_event(topic, key, payload, msg.partition(), msg.offset())

        print(f"Saved {topic} from {key} offset={msg.offset()}")

except KeyboardInterrupt:
    print("Stopping storage consumer...")

finally:
    consumer.close()