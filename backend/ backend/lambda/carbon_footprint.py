import json
import boto3
from flask import Flask, request, Response, stream_with_context

app = Flask(__name__)

bedrock = boto3.client("bedrock-runtime", region_name="ap-southeast-1")
MODEL_ID = "global.anthropic.claude-sonnet-4-6-20260217-v1:0"

SYSTEM_PROMPT = """You are a Carbon Footprint Analysis Expert.
Based on the user's appliances and their optimized schedule, calculate and provide:

1. **Estimated Carbon Footprint Reduction Percentage** if the user follows this renewable energy schedule (compared to standard usage patterns that rely more on coal)
2. Brief explanation of how this reduction is achieved
3. Real-world impact equivalent (e.g., "equivalent to planting X trees" or "taking a car off the road for X days per year")
4. Monthly/yearly CO2 savings estimate in kg
5. An encouraging message about their environmental impact

**Assumptions:**
- Average grid mix: 40% coal, 30% natural gas, 20% renewables, 10% nuclear
- Optimized schedule increases renewable usage to 60-70%
- Base calculations on typical appliance wattage and usage patterns

**Tone:** Encouraging, data-driven, and motivating
**Format:** Use clear percentages, metrics, and positive reinforcement"""


@app.route("/", methods=["POST", "OPTIONS"])
def generate():
    if request.method == "OPTIONS":
        return Response("", status=200, headers={
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Headers": "Content-Type",
            "Access-Control-Allow-Methods": "POST,OPTIONS"
        })

    data = request.get_json(force=True)
    appliances = data.get("appliances", "")
    schedule = data.get("schedule", "")

    if not appliances:
        return Response("Please provide your appliances.", status=400, headers={
            "Access-Control-Allow-Origin": "*"
        })

    user_message = f"My appliances: {appliances}"
    if schedule:
        user_message += f"\n\nOptimized schedule:\n{schedule}"

    messages = [
        {
            "role": "user",
            "content": [{"type": "text", "text": user_message}]
        }
    ]

    # Handle file upload if present
    if data.get("file_data") and data.get("file_mime"):
        file_mime = data["file_mime"]
        file_data = data["file_data"]
        if file_mime.startswith("image/"):
            content_block = {
                "type": "image",
                "source": {"type": "base64", "media_type": file_mime, "data": file_data}
            }
        else:
            content_block = {
                "type": "document",
                "source": {"type": "base64", "media_type": file_mime, "data": file_data}
            }
        messages[0]["content"].insert(0, content_block)

    body = json.dumps({
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 4096,
        "temperature": 0.7,
        "system": SYSTEM_PROMPT,
        "messages": messages
    })

    def stream():
        response = bedrock.invoke_model_with_response_stream(
            modelId=MODEL_ID,
            contentType="application/json",
            accept="application/json",
            body=body
        )
        for event in response["body"]:
            chunk = event.get("chunk")
            if chunk:
                payload = json.loads(chunk["bytes"])
                if payload.get("type") == "content_block_delta":
                    delta = payload.get("delta", {})
                    text = delta.get("text", "")
                    if text:
                        yield text

    return Response(
        stream_with_context(stream()),
        content_type="text/plain; charset=utf-8",
        headers={
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Headers": "Content-Type",
            "Access-Control-Allow-Methods": "POST,OPTIONS"
        }
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)
