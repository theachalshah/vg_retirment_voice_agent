"""
Voice Agent Server - Integrates with LangGraph agent logic
Sarah - Vanguard Client Planning Advisor
"""

import os
import re
from pathlib import Path

import httpx
import boto3
from botocore.exceptions import ClientError
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from openai import OpenAI

load_dotenv()

app = FastAPI(title="Vanguard Voice Advisor")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
openai_client = OpenAI(api_key=OPENAI_API_KEY)

# Load Vanguard knowledge base
PLANS_FILE = Path(__file__).parent / "vanguard_plans_details.txt"
PRODUCTS_FILE = Path(__file__).parent / "vanguard_products_detailed.txt"

PLANS_KNOWLEDGE = PLANS_FILE.read_text(encoding="utf-8") if PLANS_FILE.exists() else ""
PRODUCTS_KNOWLEDGE = PRODUCTS_FILE.read_text(encoding="utf-8") if PRODUCTS_FILE.exists() else ""

# Topics to cover (from agent.py)
TOPICS = [
    "age and investment timeline",
    "income and capacity to invest regularly",
    "lump sum amount available to invest",
    "investment goals (retirement, home, education)",
    "risk tolerance and comfort with volatility",
    "employment status",
    "existing investment accounts",
    "tax preferences"
]


def markdown_to_html(text: str) -> str:
    """Convert markdown formatting to HTML for email display"""
    # Convert headers (## and ###)
    text = re.sub(r'^### (.+)$', r'<h3>\1</h3>', text, flags=re.MULTILINE)
    text = re.sub(r'^## (.+)$', r'<h2>\1</h2>', text, flags=re.MULTILINE)
    text = re.sub(r'^# (.+)$', r'<h1>\1</h1>', text, flags=re.MULTILINE)

    # Convert bold **text** to <strong>text</strong>
    text = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', text)

    # Convert italic *text* to <em>text</em>
    text = re.sub(r'\*(.+?)\*', r'<em>\1</em>', text)

    # Convert bullet points (- item) to list items
    lines = text.split('\n')
    result = []
    in_list = False

    for line in lines:
        stripped = line.strip()
        if stripped.startswith('- ') or stripped.startswith('* '):
            if not in_list:
                result.append('<ul>')
                in_list = True
            result.append(f'<li>{stripped[2:]}</li>')
        else:
            if in_list:
                result.append('</ul>')
                in_list = False
            if stripped:
                result.append(line)
            else:
                result.append('<br>')

    if in_list:
        result.append('</ul>')

    return '\n'.join(result)


def lookup_vanguard_info(query: str) -> str:
    """Use GPT to answer questions about Vanguard products"""
    try:
        response = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": f"""You are a Vanguard product expert. Answer concisely (2-3 sentences) based on:

=== ACCOUNT TYPES ===
{PLANS_KNOWLEDGE}

=== INVESTMENT PRODUCTS ===
{PRODUCTS_KNOWLEDGE}"""
                },
                {"role": "user", "content": query}
            ],
            max_tokens=200
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Sorry, I couldn't look that up: {str(e)}"


def generate_recommendation(investor_profile: str) -> str:
    """Generate detailed recommendation using GPT"""
    try:
        response = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": f"""You are an expert Vanguard investment advisor. Based on the investor's profile
and the Vanguard knowledge base, provide personalized recommendations.

INVESTOR PROFILE:
{investor_profile}

VANGUARD KNOWLEDGE BASE:
=== VANGUARD ACCOUNT TYPES & PLANS ===
{PLANS_KNOWLEDGE}

=== VANGUARD INVESTMENT PRODUCTS (DETAILED) ===
{PRODUCTS_KNOWLEDGE}

Provide a comprehensive, personalized recommendation that includes:

1. **Recommended Account Type(s)**
   - Which account (Traditional IRA, Roth IRA, 401k, SEP-IRA, brokerage, 529, etc.)
   - Why this account fits their situation
   - Contribution limits if applicable

2. **Recommended Investment Products**
   - Specific funds/ETFs with ticker symbols (e.g., VTI, VOO, VTSAX)
   - For each fund include:
     * Expense ratio
     * Benchmark index it tracks
     * Recent performance (1-year and 10-year returns if available)
     * Performance vs benchmark (if available)
     * Tracking error for index funds (if available)
   - Explain why each fund fits their goals and risk tolerance
   - Consider their timeline when selecting funds

3. **Suggested Asset Allocation**
   - Specific percentage split (e.g., 80% stocks / 20% bonds)
   - Breakdown by fund if recommending multiple
   - Reasoning based on their age, timeline, and risk tolerance

4. **Tax Considerations**
   - Tax benefits of recommended accounts
   - Tax-efficiency of recommended funds
   - Any strategies to minimize taxes

5. **Next Steps**
   - How to open an account with Vanguard
   - Minimum investments required
   - How to set up automatic contributions

Be specific with fund names, tickers, and numbers. Tailor everything to their specific situation.
Format with clear headers and bullet points for readability."""
                },
                {"role": "user", "content": "Please provide your investment recommendations."}
            ],
            max_tokens=16384
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error generating recommendation: {str(e)}"


def send_email(recommendation: str, investor_profile: str) -> dict:
    """Send recommendation email via Amazon SES"""
    sender = os.getenv("SES_SENDER_EMAIL")
    recipient = os.getenv("SES_RECIPIENT_EMAIL")
    aws_region = os.getenv("AWS_REGION", "us-east-2")

    if not sender or not recipient:
        return {"success": False, "error": "Email not configured"}

    html_body = f"""
    <html>
    <head>
        <style>
            body {{ font-family: Arial, sans-serif; line-height: 1.6; color: #333; }}
            .header {{ background-color: #c41230; color: white; padding: 20px; text-align: center; }}
            .content {{ padding: 20px; }}
            .profile {{ background-color: #f5f5f5; padding: 15px; border-radius: 5px; margin: 20px 0; }}
            .footer {{ background-color: #333; color: white; padding: 15px; text-align: center; font-size: 12px; }}
        </style>
    </head>
    <body>
        <div class="header">
            <h1>Your Vanguard Investment Recommendation</h1>
            <p>From Sarah, Your Client Planning Advisor</p>
        </div>
        <div class="content">
            {markdown_to_html(recommendation)}
        </div>
        <div class="footer">
            <p>Disclaimer: This is for informational purposes only and should not be considered financial advice.</p>
        </div>
    </body>
    </html>
    """

    try:
        client = boto3.client(
            'ses',
            region_name=aws_region,
            aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
            aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY")
        )

        response = client.send_email(
            Destination={'ToAddresses': [recipient]},
            Message={
                'Body': {
                    'Html': {'Charset': 'UTF-8', 'Data': html_body},
                    'Text': {'Charset': 'UTF-8', 'Data': f"Your Personalized Investment Strategy\n\n{recommendation}"},
                },
                'Subject': {'Charset': 'UTF-8', 'Data': 'Your Vanguard Investment Recommendation from Sarah'},
            },
            Source=sender,
        )
        return {"success": True, "message_id": response['MessageId']}

    except ClientError as e:
        return {"success": False, "error": e.response['Error']['Message']}
    except Exception as e:
        return {"success": False, "error": str(e)}


@app.get("/")
async def serve_index():
    """Serve the main HTML page"""
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/token")
async def get_ephemeral_token():
    """Get an ephemeral token for the Realtime API"""
    try:
        async with httpx.AsyncClient() as client:
            response = await client.post(
                "https://api.openai.com/v1/realtime/sessions",
                headers={
                    "Authorization": f"Bearer {OPENAI_API_KEY}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": "gpt-4o-realtime-preview-2024-12-17",
                    "voice": "alloy"
                }
            )

            if response.status_code == 200:
                data = response.json()
                return JSONResponse({"token": data.get("client_secret", {}).get("value")})
            else:
                return JSONResponse({"error": response.text}, status_code=response.status_code)

    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/function/{function_name}")
async def handle_function_call(function_name: str, request: Request):
    """Handle function calls from the Realtime API"""
    try:
        body = await request.json()

        if function_name == "lookup_vanguard_info":
            result = lookup_vanguard_info(body.get("query", ""))
            return JSONResponse({"result": result})

        elif function_name == "generate_recommendation_summary":
            profile = body.get("investor_profile", "")
            # Generate personalized investment guidance for voice
            response = openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "system",
                        "content": f"""Based on this investor profile, provide personalized investment guidance in a conversational tone (4-6 sentences). Include:
- Recommended account type(s) and why
- 1-3 specific fund recommendations with brief rationale
- Suggested allocation approach

Keep it natural for spoken delivery. This will be shared verbally during a consultation.

VANGUARD KNOWLEDGE BASE:
=== ACCOUNT TYPES & PLANS ===
{PLANS_KNOWLEDGE}

=== INVESTMENT PRODUCTS ===
{PRODUCTS_KNOWLEDGE}"""
                    },
                    {"role": "user", "content": profile}
                ],
                max_tokens=500
            )
            return JSONResponse({"result": response.choices[0].message.content})

        elif function_name == "send_recommendation_email":
            profile = body.get("investor_profile", "")
            # Generate full detailed recommendation
            recommendation = generate_recommendation(profile)
            print(f"Generated recommendation length: {len(recommendation)}")
            # Send email
            email_result = send_email(recommendation, profile)
            print(f"Email result: {email_result}")
            return JSONResponse(email_result)

        else:
            return JSONResponse({"error": f"Unknown function: {function_name}"}, status_code=400)

    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


# Mount static files
static_dir = Path(__file__).parent / "static"
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
