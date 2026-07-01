from confluent_kafka.admin import AdminClient, NewTopic
from config import KAFKA_BOOTSTRAP_SERVERS, TOPICS

admin_client = AdminClient({
    "bootstrap.servers": KAFKA_BOOTSTRAP_SERVERS
})

new_topics = [
    NewTopic(topic, num_partitions=3, replication_factor=1)
    for topic in TOPICS
]

results = admin_client.create_topics(new_topics)

for topic, future in results.items():
    try:
        future.result()
        print(f"Created topic: {topic}")
    except Exception as e:
        if "already exists" in str(e).lower():
            print(f"Topic already exists: {topic}")
        else:
            print(f"Failed to create topic {topic}: {e}")