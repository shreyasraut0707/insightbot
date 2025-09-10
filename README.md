# InsightBot - Web Content Q&A Assistant

An AI-powered tool that processes content from up to 3 URLs (articles, blogs, documentation) and allows you to ask questions directly based on the extracted text.

## Features

- Extract content from web articles and documentation
- AI-powered question answering using Google Gemini
- Interactive Streamlit interface
- Support for multiple URL sources

## Technologies Used

- **Python** - Core programming language
- **Streamlit** - Interactive web interface
- **LangChain** - LLM text processing
- **Google Gemini** - Advanced embeddings
- **FAISS** - Vector storage and similarity search
- **BeautifulSoup** - Web scraping
- **Requests** - HTTP requests

## Installation

1. Clone the repository:

```bash
git clone https://github.com/shreyasraut0707/insightbot.git
cd insightbot
```

2. Create virtual environment:

```bash
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # macOS/Linux
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Set up your Google Gemini API key:
   - Get your API key from [Google AI Studio](https://makersuite.google.com/app/apikey)
   - Add it to your environment or directly in the app

## Usage

1. Run the Streamlit app:

```bash
streamlit run app.py
```

2. Open your browser and go to the provided local URL

3. Enter up to 3 URLs in the sidebar

4. Click "Process URLs" to extract content

5. Ask questions about the content!

## Example URLs to Test

- Technical documentation (W3Schools, GeeksforGeeks)
- Blog articles
- Educational content

## Contributing

Feel free to submit issues and enhancement requests!

## License

This project is open source and available under the [MIT License](LICENSE).
