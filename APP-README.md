🧠 LLM-Powered Data Assistant
An intuitive, conversational AI chatbot that allows you to upload your datasets (CSV or Excel) and get instant insights by asking questions in plain English. This tool is designed for non-technical users, providing verifiable, enterprise-grade answers with a single click.

Note: You can take a screenshot of your running application and replace the URL above to showcase your project.

✨ Features
Natural Language Querying: Ask complex questions about your data in plain English.

AI-Powered Code Generation: Uses a powerful, free, open-source model (google/gemma-2-9b-it) via the Hugging Face API to generate Python (pandas) code on the fly.

Versatile File Support: Upload your data in .csv or .xlsx/.xls formats.

Verifiable Checkpoints: Get direct answers and then click "Show Evidence" to see the exact data used for the calculation.

Downloadable Evidence: Download any data checkpoint as a CSV file with a single click.

Smart Data Handling:

Performance Optimized: Automatically uses a 50,000-row random sample for large files to ensure the interface is always fast and responsive.

Handles Messy Data: Intelligently manages files that are missing header rows.

Accessible Interface:

Text-to-Speech: Listen to the chatbot's responses.

Modern UI: A clean, user-friendly interface built with Gradio.

🛠️ How It Works
This application combines a simple user interface with a powerful AI backend.

Frontend: The interface is built with Gradio, a fast and easy way to create UIs for machine learning applications.

Data Handling: Pandas is used for all data manipulation, including loading files, cleaning column names, and executing the analysis code.

AI Brain: The core of the application is the Hugging Face Inference API. When you ask a question, the app sends your query and your data's structure to a powerful open-source Large Language Model (LLM). The LLM then generates the correct Python code to answer your question, which the application executes securely.

🚀 Getting Started
Follow these steps to run the application on your local machine.

Prerequisites
Python 3.8 or higher.

A Hugging Face account and API Token.

1. Set Up the Project
First, download the project files (gradio_app.py, requirements.txt) into a new folder.

2. Create a Virtual Environment
It's highly recommended to use a virtual environment to keep your project dependencies isolated.

# Create the environment
python -m venv venv

# Activate it
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

3. Install Dependencies
Install all the required libraries using the requirements.txt file.

pip install -r requirements.txt

4. Add Your API Key
Create a new file in your project folder named .env.

Get your Hugging Face API Token from your account settings: huggingface.co/settings/tokens.

Add your token to the .env file like this:

HUGGINGFACE_HUB_API_TOKEN="hf_YourSecretTokenGoesHere"

💻 How to Use
Launch the App: Run the following command in your terminal from the project folder.

python gradio_app.py

Open in Browser: Open the local URL provided by Gradio (usually http://127.0.0.1:7860) in your web browser.

Upload Your Data:

Click the "Upload Dataset" button to select a CSV or Excel file.

If your file is missing a header row, check the "File has no header row" box.

Click the "Load Data" button.

Start Chatting: Ask questions about your data in the message box and press Enter or click "Send".

🌐 Deployment
You can deploy this application for free on Hugging Face Spaces.

Create a New Space: Go to "New Space" on Hugging Face, select the Gradio SDK, and choose the free CPU hardware.

Upload Files: In the "Files" tab of your new Space, upload your gradio_app.py and requirements.txt files.

Add Your Secret: In the "Settings" tab, scroll to "Secrets management" and add a new secret.

Name: HUGGINGFACE_HUB_API_TOKEN

Secret value: Paste your Hugging Face API token.

Hugging Face will automatically build and launch your application, making it publicly accessible.

📄 License
This project is licensed under the MIT License. See the LICENSE file for details.