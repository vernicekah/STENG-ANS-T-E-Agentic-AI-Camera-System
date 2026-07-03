import base64
import json
import os
import time
import urllib.request

import cv2

CAPTURE_INTERVAL_SEC = float(os.environ.get("CAPTURE_INTERVAL_SEC", "1"))
NPU_HANDLER_URL = os.environ.get("NPU_HANDLER_URL", "http://npu_handler:8084/infer/dino")


def send_image_to_npu(image, timeout=5):
    ok, buf = cv2.imencode(".jpg", image)
    if not ok:
        return {"status": "error", "message": "failed to encode image"}

    payload = json.dumps({"image_b64": base64.b64encode(buf.tobytes()).decode("ascii")}).encode("utf-8")
    request = urllib.request.Request(
        NPU_HANDLER_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


def main():
    pass


if __name__ == "__main__":
    main()
