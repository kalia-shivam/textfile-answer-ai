import functions_framework
from openai import OpenAI
from PyPDF2 import PdfReader
import io
import requests
from flask import jsonify

@functions_framework.http
def get_answer_from_pdf(request):
    request_json = request.get_json(silent=True)

    if not request_json or 'pdf_url' not in request_json or 'question' not in request_json:
        return jsonify({"error": "Missing 'pdf_url' or 'question'"}), 400

    pdf_url = request_json['pdf_url']
    question = request_json['question']

    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

    # Fetch the PDF file from the URL
    response = requests.get(pdf_url, stream=True)
    response.raise_for_status()

    # Read PDF content
    text = ''
    with io.BytesIO(response.content) as pdf_file:
        pdf_reader = PdfReader(pdf_file)
        for page_num in range(len(pdf_reader.pages)):
            page = pdf_reader.pages[page_num]
            text += page.extract_text()

    # Create a prompt and get answer using OpenAI
    response = client.chat.completions.create(
        model="gpt-4",
        messages=[
            {
                "role": "system",
                "content": "You are a helpful assistant that goes through text file and answers questions"
            },
            {
                "role": "user",
                "content": "\n\nTEXT: " + text + "\n\nQUESTION: " + question
            }
        ],
        temperature=0.64,
        max_tokens=1000,
        top_p=1,
        frequency_penalty=0,
        presence_penalty=0
    )

    answer = response.choices[0].message.content
    result = {"answer": answer}
    return jsonify(result)
