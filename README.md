# PDF chatbot
Search text PDFs by keyword and optionally use a local language model to answer questions with page references. Each question is independent.

## First run
Install Python 3.12. Open a terminal in this extracted folder. On Windows you can type cmd into the File Explorer address bar and press Enter. Run each line separately. If Windows only recognizes py, use py in place of python.

```sh
python -m pip install -r requirements.txt
python app.py
```

Ask **When should I return the laptop?** Look for page 2 and "within seven days". Press Enter on a blank line to exit. This mode returns excerpts only.

## Generate answers with RAG
Install [Ollama](https://ollama.com/) on your computer and start the app. The model download needs internet and disk space. Run these commands in the project folder.

```sh
ollama pull llama3.2:1b
python app.py sample.pdf --model llama3.2:1b
```

Ask the same question and check the generated answer against the excerpt. Replace sample.pdf with the quoted path of your own text PDF to try another document. Keep private documents outside your repository.

## How it works
The app extracts text by page, splits long pages into overlapping passages and ranks them by TF-IDF cosine similarity to the question. With --model it sends up to three matching passages and the question to the local Ollama server. It displays the source passages for verification.

Scanned images require OCR first. Keyword search can miss synonyms or return irrelevant matches. Models can misread sources or invent information. Try changing the wording of a question and comparing the results.
