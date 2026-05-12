import json
import boto3
import random

bedrock = boto3.client("bedrock-runtime", region_name="us-east-1")
MODEL_ID = "amazon.nova-canvas-v1:0"

IMAGE_PROMPT = """A futuristic and professional squad of 3-4 digital avatars representing a sustainability AI app, 3D render style like Disney-Pixar or Apple Memoji. The squad includes: 1. An 'Energy Guardian' glowing with yellow solar patterns, 2. A 'Circular Architect' wearing a green recycling-themed tech suit, 3. A 'Repair Specialist' holding holographic tools. High-quality 8k resolution, vibrant eco-friendly colors (emerald green, solar yellow, clean white), clean studio background, modern tech aesthetic, friendly and heroic poses, cinematic lighting."""


def handler(event, context):
    # Handle CORS preflight
    if event.get("httpMethod") == "OPTIONS":
        return {
            "statusCode": 200,
            "headers": {
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Headers": "Content-Type",
                "Access-Control-Allow-Methods": "POST,OPTIONS"
            },
            "body": ""
        }

    seed = random.randint(0, 2147483647)

    body = json.dumps({
        "taskType": "TEXT_IMAGE",
        "textToImageParams": {
            "text": IMAGE_PROMPT
        },
        "imageGenerationConfig": {
            "numberOfImages": 1,
            "height": 720,
            "width": 1280,
            "seed": seed
        }
    })

    try:
        response = bedrock.invoke_model(
            modelId=MODEL_ID,
            contentType="application/json",
            accept="application/json",
            body=body
        )

        result = json.loads(response["body"].read())
        image_base64 = result["images"][0]

        return {
            "statusCode": 200,
            "headers": {
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Headers": "Content-Type",
                "Access-Control-Allow-Methods": "POST,OPTIONS",
                "Content-Type": "application/json"
            },
            "body": json.dumps({"image": image_base64})
        }
    except Exception as e:
        return {
            "statusCode": 500,
            "headers": {
                "Access-Control-Allow-Origin": "*",
                "Content-Type": "application/json"
            },
            "body": json.dumps({"error": str(e)})
        }
